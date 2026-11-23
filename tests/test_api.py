from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_analyze_mock():
    response = client.post("/analyze", json={"text": "This calibration report measures a device."})
    assert response.status_code == 200
    assert response.json()["document_type"] == "calibration_report"

def test_stats_counts_text():
    response = client.post("/stats", json={"text": "Hello  Python"})
    assert response.status_code == 200
    assert response.json()["word_count"] == 2, ["character_count"] == 13

def test_stats_rejects_short_text():
    assert client.post("/stats", json={"text": "hello"}).status_code == 422


def test_too_short():
    assert client.post("/analyze", json={"text": "short"}).status_code == 422


def test_missing_text():
    assert client.post("/analyze", json={}).status_code == 422
