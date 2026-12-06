"""The Frame rate control: validated before any file is stored, and handed to adapters that accept it."""
import io

import pytest
from fastapi.testclient import TestClient

from app.api import analysis as server
from app.api import monitoring
from app.core import storage
from app.main import app as fastapi_app
from app.services import inference


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Test client with an empty temporary database and no model adapters configured."""
    monkeypatch.setattr(storage, "DB_FILE", tmp_path / "t.sqlite")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "uploads")
    server.UPLOADS.mkdir(exist_ok=True)
    storage.init_db()
    monitoring.setup(storage.db_connection, tmp_path)
    for name in ("PIGSENSE_VISION_ADAPTER", "PIGSENSE_AUDIO_ADAPTER", "PIGSENSE_VISION_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return TestClient(fastapi_app)


def post(client, fps):
    """Uploads a tiny fake video with the given frame rate text and returns the response."""
    return client.post("/api/analyze", files={"file": ("a.mp4", io.BytesIO(b"x" * 64), "video/mp4")},
                       data={"media_type": "video", "pen_id": "Pen 1", "source_fps": fps})


@pytest.mark.parametrize("bad", ["abc", "0", "-3", "500"])
def test_bad_frame_rate_is_a_400_and_nothing_is_stored(client, bad):
    assert post(client, bad).status_code == 400
    assert list(server.UPLOADS.iterdir()) == []


def test_empty_or_valid_frame_rate_is_accepted(client):
    assert post(client, "").status_code == 201
    assert post(client, "6.04").status_code == 201


def test_run_inference_hands_options_only_to_adapters_that_accept_them(monkeypatch, tmp_path):
    import sys, types
    calls = {}
    new = types.ModuleType("fake_new"); new.predict = lambda path, media_type, pen_id="x", options=None: calls.update(new=(pen_id, options)) or {"status": "completed"}
    old = types.ModuleType("fake_old"); old.predict = lambda path, media_type: calls.update(old=True) or {"status": "completed"}
    sys.modules.update(fake_new=new, fake_old=old)
    monkeypatch.setenv("PIGSENSE_VISION_ADAPTER", "fake_new")
    inference.run_inference(tmp_path / "a.mp4", "video", "Pen 9", {"source_fps": 6.04})
    assert calls["new"] == ("Pen 9", {"source_fps": 6.04})
    monkeypatch.setenv("PIGSENSE_VISION_ADAPTER", "fake_old")
    inference.run_inference(tmp_path / "a.mp4", "video", "Pen 9", {"source_fps": 6.04})   # must not raise
    assert calls["old"] is True
