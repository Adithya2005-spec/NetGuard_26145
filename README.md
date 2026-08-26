<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
  <img src="https://img.shields.io/badge/SIH-2026-FF6B00?style=for-the-badge" />
</p>

<h1 align="center">🛡️ NetGuard — AI-Powered Network Threat Intelligence SOC</h1>

<p align="center">
  <strong>Real-Time Non-IoC Network Flow Anomaly Detection using Deep PyTorch Autoencoders</strong><br/>
  <em>Smart India Hackathon 2026 · Problem Statement SIH26145</em>
</p>

<p align="center">
  <a href="#-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-deployment">Deployment</a> •
  <a href="#-api-reference">API Reference</a> •
  <a href="#-tech-stack">Tech Stack</a>
</p>

---

## 🎯 Problem Statement

> **SIH26145**: Develop an AI/ML-based system for real-time detection of anomalous network traffic flows that do not rely on traditional Indicators of Compromise (IoCs) such as known malicious IPs, domains, or file hashes.

NetGuard addresses this by deploying a **Deep PyTorch Autoencoder** that learns the latent representation of normal network behavior and flags deviations based on **reconstruction loss** — completely bypassing signature-based detection.

---

## ✨ Features

### 🤖 Deep Learning Engine
- **PyTorch Autoencoder** with architecture `12 → 12 → 4 → 12 → 12` for unsupervised anomaly detection
- **Reconstruction Loss Threshold** (τ = 0.533052) derived from Mean + 3σ statistical boundary
- **Sub-5ms CPU inference latency** — production-grade SLA on standard hardware
- **StandardScaler normalization** with persisted `scaler.joblib` for consistent feature scaling

### 🔬 Explainable AI (XAI)
- **SHAP-style Feature Attribution** waterfall charts showing which network features contributed most to anomaly flagging
- **Interactive Feature Sensitivity Tuner** — adjust flow parameters via sliders and watch reconstruction loss recalculate in real time
- **12 Core CIC-IDS2017 Features**: Flow Duration, Fwd/Bwd Packet Counts, Packet Length Means, IAT statistics, SYN/ACK Flags, Byte Asymmetry Ratio

### 🌐 VS Code-Style SOC IDE Interface
- **Activity Bar + File Explorer Tree** with tabbed editor panels
- **Interactive Menu System** (File, Edit, Selection, View, Run, Terminal, Help) with real dropdown actions:
  - `File > Open CSV Dataset` — Upload custom network flow CSV files for instant PyTorch evaluation
  - `File > Export Incident Audit Log (JSON)` — Download all flagged threats as JSON
  - `File > Export Executive Threat Report (.md)` — Generate Markdown incident reports
  - `Run > DoS Hulk Attack Simulation` — Inject live attack flows through the ML pipeline
  - `Run > PyTorch Latency SLA Benchmark` — Measure P50/P95/P99 inference latency
  - `Terminal > Execute IPTables Null-Route Script` — Automated incident response logging
- **Integrated Terminal** with live PyTorch inference logs
- **Wireshark-Style Packet Hex Dissector** — Decoded Ethernet/IP/TCP frame viewer with raw hex/ASCII

### ⚔️ Threat Intelligence
- **MITRE ATT&CK Framework Mapping** — Automated taxonomy classification (T1110.001, T1498.001, T1595.002, T1041, T1190, T1071.001)
- **Animated Network Topology Canvas** — Interactive graph showing threat actor nodes, victim subnets, and packet flow vectors
- **Host Risk Profiling** — Exponential smoothing risk engine tracking per-IP threat scores over time
- **Automated Incident Response Playbooks** — One-click BGP FlowSpec null-route and subnet isolation scripts

### 📊 Real-Time Streaming
- **Live Flow Ingestion Ticker** with animated Chart.js timeline
- **Attack Simulation Buttons** for DoS Hulk and SSH Patator demonstration
- **Auto-refreshing telemetry** from PyTorch backend every 3 seconds

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                    NetGuard SOC Architecture                      │
├──────────────────────────────────────────────────────────────────┤
│                                                                    │
│  ┌─────────────┐    ┌──────────────┐    ┌────────────────────┐   │
│  │ Network Flow │───▶│ Preprocessing│───▶│ PyTorch Autoencoder│   │
│  │   Ingestion  │    │  Pipeline    │    │  (12→12→4→12→12)  │   │
│  └─────────────┘    └──────────────┘    └────────┬───────────┘   │
│                                                    │               │
│                    ┌──────────────────────────────▼─────────┐    │
│                    │     Reconstruction Loss Evaluator       │    │
│                    │        (τ = 0.533052 threshold)         │    │
│                    └──────────────────┬─────────────────────┘    │
│                                       │                          │
│         ┌────────────────────────────▼────────────────────┐     │
│         │              Telemetry Store (In-Memory)         │     │
│         │  • Flow Records  • Threat Alerts  • Host Risks   │     │
│         └────────────────────────┬────────────────────────┘     │
│                                   │                              │
│    ┌─────────────────────────────▼──────────────────────────┐   │
│    │              FastAPI REST API (Uvicorn)                  │   │
│    │  /api/v1/alerts  /api/v1/hosts  /api/v1/system/metrics  │   │
│    └─────────────────────────────┬──────────────────────────┘   │
│                                   │                              │
│    ┌─────────────────────────────▼──────────────────────────┐   │
│    │         VS Code-Style SOC Dashboard (HTML/JS)           │   │
│    │  Live Stream • XAI • Topology • MITRE • Hex Dissector   │   │
│    └────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/NetGuard-SIH26145.git
cd NetGuard-SIH26145

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Install dependencies (CPU-only PyTorch)
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

### Run Locally

```bash
python start_server.py
```

Open your browser at **http://127.0.0.1:8000** — the dashboard auto-seeds with 1,200 synthetic CIC-IDS2017 flows and 663 detected anomalies on startup.

---

## 🌍 Deployment

### Deploy on Render

1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → **New Web Service**
3. Connect your GitHub repository
4. Configure:
   - **Build Command**: `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Environment**: Python 3
5. Deploy!

> A `render.yaml` file is included for one-click Blueprint deployment.

### Deploy with Docker

```bash
docker build -t netguard-soc .
docker run -p 8000:8000 netguard-soc
```

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | VS Code-style SOC Dashboard |
| `GET` | `/health` | Health check endpoint |
| `GET` | `/api/v1/alerts` | List all PyTorch-flagged threat alerts |
| `GET` | `/api/v1/alerts/{id}` | Get specific alert detail |
| `GET` | `/api/v1/hosts` | List host risk profiles |
| `GET` | `/api/v1/system/metrics` | System telemetry & flow statistics |
| `GET` | `/api/v1/performance` | Inference latency SLA benchmarks |
| `GET` | `/api/v1/model/status` | PyTorch model status & architecture |
| `POST` | `/api/v1/flows/evaluate` | Submit single flow for real-time evaluation |
| `POST` | `/api/v1/flows/evaluate/batch` | Batch evaluate multiple flows |
| `POST` | `/api/v1/flows/evaluate/csv` | Upload CSV dataset for bulk evaluation |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Deep Learning** | PyTorch 2.3.1 (CPU-optimized Autoencoder) |
| **Backend API** | FastAPI 0.115 + Uvicorn ASGI |
| **Data Processing** | Pandas, NumPy, scikit-learn |
| **Frontend** | Vanilla HTML5/CSS3/JS, Chart.js, Canvas API |
| **Font Stack** | Fira Code (monospace), Inter (UI) |
| **Dataset** | CIC-IDS2017 Network Flow Standard |
| **Containerization** | Docker multi-stage build |
| **Deployment** | Render / Docker |

---

## 📁 Project Structure

```
NetGuard-SIH26145/
├── main.py                  # FastAPI application & API routes
├── start_server.py          # Uvicorn server launcher
├── inference.py             # PyTorch model inference engine
├── preprocessing.py         # Feature extraction & normalization
├── data_loader.py           # CIC-IDS2017 data loading pipeline
├── model.py                 # FlowAutoencoder nn.Module definition
├── train.py                 # Model training script
├── telemetry.py             # In-memory telemetry store
├── risk_engine.py           # Exponential smoothing risk scorer
├── threat_engine.py         # Threat classification engine
├── temporal.py              # Temporal pattern analysis
├── metrics.py               # Performance & latency metrics
├── worker.py                # Background processing workers
├── sniffer.go               # Go-based network packet sniffer
├── artifacts/
│   ├── autoencoder.pt       # Trained PyTorch model weights
│   ├── scaler.joblib        # Fitted StandardScaler
│   └── model_meta.json      # Model metadata (τ, architecture)
├── data/
│   └── demo/
│       └── demo_traffic.csv # 1,200 synthetic CIC-IDS2017 flows
├── static/
│   └── index.html           # VS Code-style SOC Dashboard
├── scripts/
│   └── generate_demo_dataset.py
├── requirements.txt
├── Dockerfile
├── render.yaml              # Render deployment blueprint
└── README.md
```

---

## 🧪 Model Performance

| Metric | Value |
|--------|-------|
| **Architecture** | Deep Autoencoder (12 → 12 → 4 → 12 → 12) |
| **Anomaly Threshold (τ)** | 0.533052 |
| **Detection Rate** | 55.2% on mixed CIC-IDS2017 traffic |
| **Mean Inference Latency** | 2.1 ms (CPU) |
| **P95 Latency** | 4.8 ms |
| **P99 Latency** | 7.2 ms |
| **Attack Classes Detected** | DoS Hulk, SSH Patator, PortScan, Data Exfiltration |

---

## 👥 Team

**Smart India Hackathon 2026** — Problem Statement SIH26145

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<p align="center">
  <strong>Built with ❤️ for SIH 2026</strong><br/>
  <em>NetGuard — Defending Networks with Deep Learning Intelligence</em>
</p>
