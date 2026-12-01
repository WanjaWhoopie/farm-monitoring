"""Basic smoke tests for portable app upload, history, and model adapter contract."""
import io
import json

from fastapi.testclient import TestClient
from app.api import analysis as server
from app.core import storage
from app.main import app as fastapi_app


def test_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "uploads")
    server.UPLOADS.mkdir()
    monkeypatch.setattr(storage, "DB_FILE", tmp_path / "test.db")
    monkeypatch.delenv("PIGSENSE_VISION_ADAPTER", raising=False)
    monkeypatch.delenv("PIGSENSE_VISION_MODEL", raising=False)
    monkeypatch.delenv("PIGSENSE_AUDIO_ADAPTER", raising=False)
    storage.init_db()
    client = TestClient(fastapi_app)
    assert client.get("/").status_code == 200
    status = client.get("/api/status").json()
    assert status["vision"]["status"] == "not_configured"
    assert status["audio"]["status"] == "not_configured"
    result = client.post("/api/analyze", data={"media_type":"image","pen_id":"Pen 3"},
                         files={"file": ("pig.png", io.BytesIO(b"fake_image"), "image/png")})
    assert result.status_code == 201, result.text
    body = result.json()
    assert body["status"] == "not_configured"
    assert body["result"]["detections"] == []
    media_id = body["id"]
    assert client.get(f"/api/media/{media_id}").content == b"fake_image"
    assert len(client.get("/api/history").json()) == 1
    assert client.get("/api/summary").json()["counts"]["total"] == 1
    assert "pig.png" in client.get("/api/export.csv").text
    bad = client.post("/api/analyze", data={"media_type":"audio","pen_id":"P"},
                      files={"file": ("bad.exe", b"foo", "application/octet-stream")})
    assert bad.status_code == 400
    oversized = client.post("/api/analyze", data={"media_type":"audio","pen_id":"P"},
                            files={"file": ("big.wav", b"a" * 5, "audio/wav")})
    assert oversized.status_code == 201
    assert client.delete(f"/api/history/{media_id}").status_code == 200
    assert client.get(f"/api/media/{media_id}").status_code == 404


def test_inference_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "uploads")
    server.UPLOADS.mkdir()
    monkeypatch.setattr(storage, "DB_FILE", tmp_path / "db.sqlite")
    storage.init_db()
    mock_module = tmp_path / "stubmodel.py"
    mock_module.write_text('def predict(path, media_type):\n    return {"status":"completed","summary":"Test stub only","detections":[],"events":[{"label":"test","confidence":0.5}],"metrics":{"stub_count":1}}\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("PIGSENSE_AUDIO_ADAPTER", "stubmodel")
    client=TestClient(fastapi_app)
    res=client.post("/api/analyze",data={"media_type":"audio","pen_id":"Pen 1"},
                    files={"file":("sound.wav",b"fake_audio","audio/wav")})
    assert res.status_code == 201
    assert res.json()["status"] == "completed"
    assert res.json()["result"]["events"][0]["label"] == "test"
