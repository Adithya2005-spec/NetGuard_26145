"""NetGuard SIH26145 FastAPI service.

The original flow-evaluation and risk routes remain compatible. The service
adds measured SOC telemetry, temporal behavior, evidence, model/performance
reports, and a safe replay controller that still calls the same evaluation
function used by live JSON and CSV ingestion.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict

from database import connect_db, disconnect_db, get_db_client
from data_loader import CORE_FEATURES
from inference import AnomalyDetector
from risk_engine import RiskScorer
from telemetry import store

load_dotenv()
logging.basicConfig(format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S", level=logging.INFO)
logger = logging.getLogger(__name__)


class AppState:
    detector: Optional[AnomalyDetector] = None
    risk_scorer: Optional[RiskScorer] = None
    db_connected: bool = False
    replay_task: Optional[asyncio.Task] = None
    demo_status: dict[str, Any] = {"status": "IDLE", "processed": 0, "source_path": None, "error": None}


_state = AppState()


async def _auto_seed_demo():
    await asyncio.sleep(1.0)
    demo_csv = Path("data/demo/demo_traffic.csv")
    if demo_csv.exists() and _state.detector is not None:
        try:
            logger.info("Auto-evaluating demo dataset: %s", demo_csv)
            frame = pd.read_csv(demo_csv)
            frame.columns = frame.columns.str.strip()
            flows = [FlowRecord(**row) for row in frame.to_dict(orient="records")]
            await _run_evaluation(flows)
            logger.info("Auto-evaluation complete: %d flows pre-loaded into SOC telemetry store", len(flows))
        except Exception as exc:
            logger.warning("Failed to load demo dataset on startup: %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== NetGuard startup ===")
    if os.getenv("DATABASE_URL"):
        try:
            await connect_db(); _state.db_connected = True
        except Exception as exc:
            logger.warning("Database unavailable; API will keep measured in-memory telemetry only: %s", exc)
    else:
        logger.warning("DATABASE_URL is not set; persistence routes remain empty until a database is configured.")
    artifacts = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
    try:
        _state.detector = AnomalyDetector(model_path=artifacts / "autoencoder.pt", scaler_path=artifacts / "scaler.joblib", meta_path=artifacts / "model_meta.json")
    except Exception as exc:
        logger.warning("Model artifacts unavailable: %s", exc)
    _state.risk_scorer = RiskScorer(alpha=float(os.getenv("RISK_ALPHA", "0.85")))
    asyncio.create_task(_auto_seed_demo())
    yield
    if _state.replay_task and not _state.replay_task.done():
        _state.replay_task.cancel()
        try: await _state.replay_task
        except asyncio.CancelledError: pass
    if _state.db_connected: await disconnect_db()
    logger.info("=== NetGuard shutdown ===")


app = FastAPI(title="NetGuard SIH26145 SOC API", version="2.0.0", description="AI-based anomaly detection for unidirectional and bidirectional IP traffic.", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class FlowRecord(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="allow")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    srcIp: str = Field(..., min_length=1)
    dstIp: str = Field(default="0.0.0.0")
    srcPort: int = Field(default=0, ge=0, le=65535)
    dstPort: int = Field(default=0, ge=0, le=65535)
    protocol: str = Field(default="UNKNOWN", min_length=1)
    flow_duration: float = Field(0.0, alias="Flow Duration", ge=0)
    tot_fwd_pkts: float = Field(0.0, alias="Tot Fwd Pkts", ge=0)
    tot_bwd_pkts: float = Field(0.0, alias="Tot Bwd Pkts", ge=0)
    tot_len_fwd_pkts: float = Field(0.0, alias="TotLen Fwd Pkts", ge=0)
    tot_len_bwd_pkts: float = Field(0.0, alias="TotLen Bwd Pkts", ge=0)
    fwd_pkt_len_mean: float = Field(0.0, alias="Fwd Pkt Len Mean", ge=0)
    bwd_pkt_len_mean: float = Field(0.0, alias="Bwd Pkt Len Mean", ge=0)
    flow_iat_mean: float = Field(0.0, alias="Flow IAT Mean", ge=0)
    flow_iat_std: float = Field(0.0, alias="Flow IAT Std", ge=0)
    syn_flag_cnt: float = Field(0.0, alias="SYN Flag Cnt", ge=0)
    ack_flag_cnt: float = Field(0.0, alias="ACK Flag Cnt", ge=0)
    byte_asymmetry_ratio: float = Field(0.0, alias="Byte_Asymmetry_Ratio", ge=0)
    traffic_mode: str = Field(default="bidirectional")


class FlowBatchRequest(BaseModel):
    flows: List[FlowRecord] = Field(..., min_length=1)


class FlowResult(BaseModel):
    srcIp: str; dstIp: str; srcPort: int; dstPort: int; protocol: str
    reconstructionLoss: float; isAnomaly: bool; anomalyConfidence: float; updatedRiskScore: float
    traffic_mode: str = "bidirectional"; threat_score: float = 0.0; severity: str = "LOW"; behavior: str = "Normal"; evidence: list[dict[str, Any]] = Field(default_factory=list)


class EvaluateResponse(BaseModel):
    total_flows: int; anomaly_count: int; anomaly_rate: float; results: List[FlowResult]; risk_scores: Dict[str, float]


class RiskScoreResponse(BaseModel):
    ipAddress: str; riskScore: float; anomalyCount: int; lastUpdated: str; severity: str; riskTrend: str = "STABLE"; previousRisk: float = 0.0


class DemoStartRequest(BaseModel):
    source_path: str = Field(..., min_length=1)
    batch_size: int = Field(25, ge=1, le=500)
    interval_seconds: float = Field(0.0, ge=0, le=60)


def _records_to_dataframe(flows: List[FlowRecord]) -> pd.DataFrame:
    alt_map = {
        "Total Fwd Packets": ["Total Fwd Packets", "Tot Fwd Pkts", "tot_fwd_pkts"],
        "Total Backward Packets": ["Total Backward Packets", "Tot Bwd Pkts", "tot_bwd_pkts"],
        "Total Length of Fwd Packets": ["Total Length of Fwd Packets", "TotLen Fwd Pkts", "tot_len_fwd_pkts"],
        "Total Length of Bwd Packets": ["Total Length of Bwd Packets", "TotLen Bwd Pkts", "tot_len_bwd_pkts"],
        "Fwd Packet Length Mean": ["Fwd Packet Length Mean", "Fwd Pkt Len Mean", "fwd_pkt_len_mean"],
        "Bwd Packet Length Mean": ["Bwd Packet Length Mean", "Bwd Pkt Len Mean", "bwd_pkt_len_mean"],
        "SYN Flag Count": ["SYN Flag Count", "SYN Flag Cnt", "syn_flag_cnt"],
        "ACK Flag Count": ["ACK Flag Count", "ACK Flag Cnt", "ack_flag_cnt"],
    }
    rows = []
    for record in flows:
        data = record.model_dump(by_alias=True)
        data_raw = record.model_dump(by_alias=False)
        row = {}
        for col in CORE_FEATURES:
            val = data.get(col)
            if val is None and col in alt_map:
                for alt in alt_map[col]:
                    if alt in data: val = data[alt]; break
                    if alt in data_raw: val = data_raw[alt]; break
            row[col] = float(val if val is not None else 0.0)
        rows.append(row)
    return pd.DataFrame(rows)


def _db_ready() -> bool:
    return bool(_state.db_connected and os.getenv("DATABASE_URL"))


def _severity_label(score: float) -> str:
    return RiskScorer.severity(score)


@app.get("/", include_in_schema=False)
async def dashboard() -> Any:
    from fastapi.responses import FileResponse
    path = Path(__file__).parent / "static" / "index.html"
    headers = {"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    return FileResponse(path, headers=headers) if path.exists() else {"service": "NetGuard", "dashboard": "not installed"}


@app.get("/health", tags=["Health"])
async def health_check() -> Dict[str, Any]:
    return {"status": "ok", "service": "NetGuard SIH26145 SOC API", "model_loaded": _state.detector is not None, "database_connected": _state.db_connected}


@app.post("/api/v1/flows/evaluate", response_model=EvaluateResponse, tags=["Flows"])
async def evaluate_flows(request: FlowBatchRequest) -> EvaluateResponse:
    return await _run_evaluation(request.flows)


@app.post("/api/v1/flows/evaluate/csv", response_model=EvaluateResponse, tags=["Flows"])
async def evaluate_flows_csv(file: UploadFile = File(...)) -> EvaluateResponse:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Only .csv files are accepted.")
    try: frame = pd.read_csv(io.StringIO((await file.read()).decode("utf-8"))); frame.columns = frame.columns.str.strip()
    except Exception as exc: raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc
    required = {"srcIp", "dstIp", "srcPort", "dstPort", "protocol", *CORE_FEATURES}
    missing = sorted(required - set(frame.columns))
    if missing: raise HTTPException(status_code=422, detail=f"CSV missing required columns: {missing}")
    flows = []
    for row in frame.to_dict(orient="records"):
        try: flows.append(FlowRecord(**row))
        except Exception as exc: logger.warning("Skipping malformed CSV row: %s", exc)
    if not flows: raise HTTPException(status_code=422, detail="No valid flow records could be parsed from the CSV.")
    return await _run_evaluation(flows)


@app.get("/api/v1/risk/{ip}", response_model=RiskScoreResponse, tags=["Risk Scores"])
async def get_risk_score(ip: str) -> RiskScoreResponse:
    if _state.risk_scorer is not None and _db_ready():
        record = await _state.risk_scorer.get_score(ip)
        if record: return RiskScoreResponse(**record, severity=_severity_label(record["riskScore"]))
    host = store.host(ip)
    if not host: raise HTTPException(status_code=404, detail=f"No risk record found for IP: {ip}")
    return RiskScoreResponse(ipAddress=ip, riskScore=host["currentRisk"], anomalyCount=host["anomalyCount"], lastUpdated=host["lastUpdated"], severity=host["severity"], riskTrend=host.get("riskTrend", "STABLE"), previousRisk=host.get("previousRisk", 0.0))


async def _run_evaluation(flows: List[FlowRecord]) -> EvaluateResponse:
    if _state.detector is None: raise HTTPException(status_code=503, detail="ML artifacts are not loaded. Run the training command or set ARTIFACTS_DIR.")
    started = datetime.now(timezone.utc)
    predictions = _state.detector.predict(_records_to_dataframe(flows))
    losses = predictions["reconstruction_loss"].to_numpy(); anomalies = predictions["is_anomaly"].to_numpy(); confidences = predictions["anomaly_confidence"].to_numpy()
    scores: dict[str, float] = {}
    if _state.risk_scorer is not None and _db_ready():
        _state.risk_scorer.clear_cache(); scores = await _state.risk_scorer.update_batch([f.srcIp for f in flows], confidences.tolist(), anomalies.tolist())
    results: list[FlowResult] = []
    for index, flow in enumerate(flows):
        event = store.record(flow.model_dump(by_alias=True), reconstruction_loss=float(losses[index]), is_anomaly=bool(anomalies[index]), confidence=float(confidences[index]), threshold=_state.detector.tau, traffic_mode=flow.traffic_mode, timestamps={"capture_time": flow.timestamp.isoformat(), "inference_start": started.isoformat(), "inference_end": datetime.now(timezone.utc).isoformat()})
        scores[flow.srcIp] = float(scores.get(flow.srcIp, event["risk_score"]))
        results.append(FlowResult(srcIp=flow.srcIp, dstIp=flow.dstIp, srcPort=flow.srcPort, dstPort=flow.dstPort, protocol=flow.protocol, reconstructionLoss=float(losses[index]), isAnomaly=bool(anomalies[index]), anomalyConfidence=float(confidences[index]), updatedRiskScore=scores[flow.srcIp], traffic_mode=flow.traffic_mode, threat_score=float(event["threat_score"]), severity=str(event["severity"]), behavior=str(event["behavior"]), evidence=event["evidence"]))
    if _db_ready():
        try:
            db = get_db_client(); await db.networkflowlog.create_many(data=[{"timestamp": f.timestamp if f.timestamp.tzinfo else f.timestamp.replace(tzinfo=timezone.utc), "srcIp": f.srcIp, "dstIp": f.dstIp, "srcPort": f.srcPort, "dstPort": f.dstPort, "protocol": f.protocol, "reconstructionLoss": float(losses[i]), "isAnomaly": bool(anomalies[i]), "confidence": float(confidences[i])} for i, f in enumerate(flows)])
        except Exception as exc: logger.exception("Database persistence failed after inference: %s", exc)
    anomaly_count = int(anomalies.sum())
    return EvaluateResponse(total_flows=len(flows), anomaly_count=anomaly_count, anomaly_rate=round(anomaly_count / len(flows), 4), results=results, risk_scores=scores)


@app.get("/api/v1/alerts", tags=["SOC"])
async def alerts(limit: int = 100, severity: str | None = None) -> dict[str, Any]:
    items = store.alerts[-max(1, min(limit, 500)):]
    if severity: items = [item for item in items if item.get("severity") == severity.upper()]
    return {"count": len(items), "alerts": list(reversed(items))}


@app.get("/api/v1/alerts/{alert_id}", tags=["SOC"])
async def alert_detail(alert_id: str) -> dict[str, Any]:
    for item in store.alerts:
        if item["id"] == alert_id: return item
    raise HTTPException(status_code=404, detail="Alert not found")


@app.get("/api/v1/hosts", tags=["SOC"])
async def hosts() -> dict[str, Any]: return {"count": len(store.host_list()), "hosts": store.host_list()}


@app.get("/api/v1/hosts/{ip}/timeline", tags=["SOC"])
async def host_timeline(ip: str) -> dict[str, Any]:
    host = store.host(ip)
    if not host: raise HTTPException(status_code=404, detail="Host not found")
    return {"ipAddress": ip, "host": host, "timeline": host.get("timeline", [])}


@app.get("/api/v1/threats", tags=["SOC"])
async def threats(limit: int = 100) -> dict[str, Any]: return {"count": len(store.alerts), "threats": list(reversed(store.alerts[-max(1, min(limit, 500)):]))}


@app.get("/api/v1/system/metrics", tags=["Metrics"])
async def system_metrics() -> dict[str, Any]: return store.summary()


@app.get("/api/v1/model/metrics", tags=["Metrics"])
async def model_metrics() -> dict[str, Any]: return _load_result("evaluation_results.json", {"status": "NOT_MEASURED", "message": "Run scripts/evaluate_model.py with real CIC-IDS2017 data."})


@app.get("/api/v1/model/status", tags=["Metrics"])
async def model_status() -> dict[str, Any]:
    return {"loaded": _state.detector is not None, "artifact_directory": os.getenv("ARTIFACTS_DIR", "artifacts"), "threshold": _state.detector.tau if _state.detector else None, "traffic_modes": ["bidirectional", "unidirectional"] if _state.detector else [], "status": "READY" if _state.detector else "NOT_MEASURED"}


@app.get("/api/v1/dataset/statistics", tags=["Dataset"])
async def dataset_statistics() -> dict[str, Any]:
    return store.dataset_statistics() or {"status": "NOT_MEASURED", "message": "Run scripts/prepare_dataset.py with real CIC-IDS2017 CSV files."}


@app.get("/api/v1/performance", tags=["Metrics"])
async def performance() -> dict[str, Any]:
    latency = _load_result("latency_results.json", None); throughput = _load_result("performance_results.json", None)
    return {"latency": latency or {"status": "NOT_MEASURED", "message": "Run scripts/benchmark_latency.py."}, "throughput": throughput or {"status": "NOT_MEASURED", "message": "Run scripts/benchmark_throughput.py."}, "queue_depth": None, "cpu": None, "memory": None}


@app.post("/api/v1/demo/start", tags=["Demo"])
async def demo_start(request: DemoStartRequest) -> dict[str, Any]:
    path = Path(request.source_path).resolve(); allowed_root = Path(os.getenv("DATASET_DIR", "data")).resolve()
    if not path.exists() or path.suffix.lower() != ".csv" or allowed_root not in path.parents: raise HTTPException(status_code=400, detail="Replay source must be an existing CSV inside DATASET_DIR/data.")
    if _state.replay_task and not _state.replay_task.done(): raise HTTPException(status_code=409, detail="A replay is already running.")
    _state.demo_status = {"status": "RUNNING", "processed": 0, "source_path": str(path), "error": None}
    _state.replay_task = asyncio.create_task(_replay(path, request.batch_size, request.interval_seconds))
    return _state.demo_status


@app.post("/api/v1/demo/stop", tags=["Demo"])
async def demo_stop() -> dict[str, Any]:
    if _state.replay_task and not _state.replay_task.done(): _state.replay_task.cancel(); _state.demo_status["status"] = "STOPPED"
    return _state.demo_status


@app.get("/api/v1/demo/status", tags=["Demo"])
async def demo_status() -> dict[str, Any]: return _state.demo_status


async def _replay(path: Path, batch_size: int, interval: float) -> None:
    try:
        frame = pd.read_csv(path); frame.columns = frame.columns.str.strip()
        for start in range(0, len(frame), batch_size):
            flows = [FlowRecord(**row) for row in frame.iloc[start:start + batch_size].to_dict(orient="records")]
            await _run_evaluation(flows); _state.demo_status["processed"] += len(flows)
            if interval: await asyncio.sleep(interval)
        _state.demo_status["status"] = "COMPLETED"
    except asyncio.CancelledError: raise
    except Exception as exc:
        logger.exception("Replay failed"); _state.demo_status.update({"status": "FAILED", "error": str(exc)})


def _load_result(name: str, default: Any) -> Any:
    path = Path(os.getenv("RESULTS_DIR", "artifacts/results")) / name
    if not path.exists(): return default
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError): return default
