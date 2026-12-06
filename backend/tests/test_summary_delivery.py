"""Event summary delivery: dry run by default, httpSMS, Twilio untouched, nothing sent by accident."""
import inspect
import io
import json
from urllib.error import URLError

import pytest
from fastapi.testclient import TestClient

from app.api import analysis as server
from app.api import monitoring
from app.core import storage
from app.main import app as fastapi_app
from app.services import summary_delivery as sd
from custom_models import _event_record, _fusion

ENV = ["PIGSENSE_SUMMARY_PROVIDER", "PIGSENSE_HTTPSMS_KEY", "PIGSENSE_HTTPSMS_FROM", "PIGSENSE_HTTPSMS_TO",
       "PIGSENSE_TWILIO_SID", "PIGSENSE_TWILIO_TOKEN", "PIGSENSE_TWILIO_FROM", "PIGSENSE_NOTIFY_SMS_TO"]
SECRET = "super-secret-key-123"


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Test client with temporary storage and every delivery setting cleared; any real network call fails the test."""
    monkeypatch.setattr(storage, "DB_FILE", tmp_path / "test.sqlite")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "uploads")
    server.UPLOADS.mkdir(exist_ok=True)
    storage.init_db()
    monitoring.setup(storage.db_connection, tmp_path)
    monkeypatch.setattr(_fusion, "DATA", tmp_path)
    for name in ENV:
        monkeypatch.delenv(name, raising=False)

    def no_network(*a, **k):
        """Stands in for the network and fails the test if anything tries to use it."""
        raise AssertionError("network used when it should not have been")
    monkeypatch.setattr(sd.request, "urlopen", no_network)
    return TestClient(fastapi_app)


def make_window(pen="Pen 07"):
    """Saves one urgent "fewer pigs" window for a pen so there is a summary to send, and returns the pen name."""
    _fusion.save_history(pen, [{"bucket": 5_987_702, "hour": 17, "pigs_seen": 2.9, "motion_px_s": 6.5,
                                "sleep": 0.0, "investigating": 0.4, "eat": 0.02, "standing": 0.3, "lying": 0.0,
                                "walk": 0.2, "drink": 0.08, "calls": 1, "neg_valence": 0.1,
                                "_fired": {"count": True}, "_severity": 3, "_evaluated": True}])
    return pen


def configure_httpsms(monkeypatch):
    """Sets a complete, valid httpSMS configuration (with a fake key) for the test."""
    monkeypatch.setenv("PIGSENSE_SUMMARY_PROVIDER", "httpsms")
    monkeypatch.setenv("PIGSENSE_HTTPSMS_KEY", SECRET)
    monkeypatch.setenv("PIGSENSE_HTTPSMS_FROM", "+250780000000")
    monkeypatch.setenv("PIGSENSE_HTTPSMS_TO", "+250788123456")


def test_summary_endpoint_404_until_a_window_exists(client):
    assert client.get("/api/event-summary", params={"pen_id": "Nobody"}).status_code == 404


def test_summary_endpoint_returns_the_decodable_record(client):
    pen = make_window()
    s = client.get("/api/event-summary", params={"pen_id": pen}).json()
    d = _event_record.decode_binary(bytes.fromhex(s["binary_hex"]))
    assert s["severity_name"] == "urgent" and d["flags"] == ["count"] and d["pen"] == 7
    assert "fewer pigs seen" in s["message"].lower()


def test_default_is_dry_run_and_never_touches_the_network(client):
    pen = make_window()
    assert client.get("/api/event-summary/provider").json()["provider"] == "dry_run"
    r = client.post("/api/event-summary/send", json={"pen_id": pen}).json()
    assert r["status"] == "dry_run" and r["sent"] is False and r["summary"]["message"]


def test_httpsms_without_settings_is_not_configured(client, monkeypatch):
    monkeypatch.setenv("PIGSENSE_SUMMARY_PROVIDER", "httpsms")
    st = client.get("/api/event-summary/provider").json()
    assert st["ready"] is False and set(st["missing"]) == set(sd.HTTPSMS_ENV)
    r = client.post("/api/event-summary/send", json={"pen_id": make_window(), "confirm": True}).json()
    assert r["status"] == "not_configured" and r["sent"] is False


def test_httpsms_rejects_badly_formed_numbers(client, monkeypatch):
    configure_httpsms(monkeypatch)
    monkeypatch.setenv("PIGSENSE_HTTPSMS_TO", "0788123456")
    assert client.get("/api/event-summary/provider").json()["ready"] is False


def test_a_real_provider_needs_explicit_confirmation(client, monkeypatch):
    configure_httpsms(monkeypatch)
    r = client.post("/api/event-summary/send", json={"pen_id": make_window()}).json()
    assert r["status"] == "confirm_required" and r["sent"] is False


def test_httpsms_sends_exactly_the_documented_request(client, monkeypatch):
    configure_httpsms(monkeypatch)
    seen = {}

    class Reply(io.BytesIO):
        """A fake provider answer that can be used in a `with` block."""
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=None):
        """Records the request the app would have sent and returns a success answer."""
        seen.update(url=req.full_url, method=req.get_method(), headers={k.lower(): v for k, v in req.header_items()},
                    body=json.loads(req.data), timeout=timeout)
        return Reply(b'{"status":"success"}')
    monkeypatch.setattr(sd.request, "urlopen", fake_urlopen)
    r = client.post("/api/event-summary/send", json={"pen_id": make_window(), "confirm": True}).json()
    assert r["status"] == "submitted" and r["sent"] is True
    assert seen["url"] == "https://api.httpsms.com/v1/messages/send" and seen["method"] == "POST"
    assert seen["headers"]["x-api-key"] == SECRET and seen["headers"]["content-type"] == "application/json"
    assert seen["body"] == {"content": r["summary"]["message"], "from": "+250780000000", "to": "+250788123456"}
    log = client.get("/api/notifications/log").json()
    assert any(row["channel"] == "summary-httpsms" and row["status"] == "submitted" for row in log)


def test_provider_errors_never_leak_the_key(client, monkeypatch):
    configure_httpsms(monkeypatch)

    def boom(req, timeout=None):
        """Fails like a broken connection, with the secret key inside the error text."""
        raise URLError(f"cannot reach host with key {SECRET}")
    monkeypatch.setattr(sd.request, "urlopen", boom)
    r = client.post("/api/event-summary/send", json={"pen_id": make_window(), "confirm": True}).json()
    assert r["status"] == "failed" and "URLError" in r["message"] and SECRET not in json.dumps(r)


def test_unknown_provider_is_reported_not_guessed(client, monkeypatch):
    monkeypatch.setenv("PIGSENSE_SUMMARY_PROVIDER", "carrier-pigeon")
    assert client.get("/api/event-summary/provider").json()["valid"] is False
    r = client.post("/api/event-summary/send", json={"pen_id": make_window(), "confirm": True}).json()
    assert r["status"] == "not_configured"


def test_twilio_provider_only_delegates_to_the_existing_implementation(client, monkeypatch):
    monkeypatch.setenv("PIGSENSE_SUMMARY_PROVIDER", "twilio")
    pen = make_window()
    assert client.post("/api/event-summary/send", json={"pen_id": pen, "confirm": True}).json()["status"] == "not_configured"
    sent = []
    monkeypatch.setattr(monitoring, "notification_settings", lambda: {"sms_ready": True})
    monkeypatch.setattr(monitoring, "_send_sms", lambda body: sent.append(body))
    r = client.post("/api/event-summary/send", json={"pen_id": pen, "confirm": True}).json()
    assert r["status"] == "submitted" and sent == [r["summary"]["message"]]


def test_twilio_implementation_knows_nothing_about_this_feature():
    source = inspect.getsource(monitoring).lower()
    assert "httpsms" not in source and "event_summary" not in source and "summary_delivery" not in source
