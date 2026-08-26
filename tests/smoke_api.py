from pathlib import Path
import os
import sys

os.environ.pop("DATABASE_URL", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
import main

with TestClient(main.app) as client:
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200
    assert client.get("/api/v1/model/status").json()["status"] == "READY"
    assert client.get("/api/v1/dataset/statistics").json()["status"] == "NOT_MEASURED"
    assert client.get("/api/v1/performance").json()["latency"]["status"] == "NOT_MEASURED"
    assert client.get("/api/v1/alerts").json()["count"] == 0
    assert client.get("/api/v1/hosts").json()["count"] == 0
print("api smoke ok")
