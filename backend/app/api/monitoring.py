"""Demo, alert, notification and IP-camera HTTP routes for PigSense.

Demo scenarios are synthetic. Only attached inference adapters produce real predictions.
The local server is not authenticated: never bind it publicly or port-forward it.
"""
from __future__ import annotations

import base64
import ipaddress
import json
import os
import re
import shutil
import smtplib
import ssl
import subprocess
import time
import uuid
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from urllib import parse, request

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api")
_db_connection = None
_root = None


def setup(db_connection, root):
    global _db_connection, _root
    _db_connection = db_connection
    _root = Path(root)
    with _db_connection() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS alerts (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, pen_id TEXT NOT NULL,
            origin TEXT NOT NULL, level TEXT NOT NULL, kind TEXT NOT NULL,
            title TEXT NOT NULL, reason TEXT NOT NULL, actions_json TEXT NOT NULL,
            analysis_id TEXT, acknowledged INTEGER NOT NULL DEFAULT 0,
            last_notified TEXT
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS notification_log (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, alert_id TEXT NOT NULL,
            channel TEXT NOT NULL, status TEXT NOT NULL, note TEXT NOT NULL
        )""")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")



from app.services.guidance import GUIDANCE, guidance_for, DEMO_SCENARIOS


class DemoStep(BaseModel):
    step: int = Field(ge=0, le=5)
    pen_id: str = Field(default="Demo Pen A", min_length=1, max_length=80)


@router.get("/demo/scenarios")
def demo_scenarios():
    return {"scenarios": DEMO_SCENARIOS, "simulation": True}


def _alert_row(row):
    item = dict(row)
    item["actions"] = json.loads(item.pop("actions_json"))
    item["acknowledged"] = bool(item["acknowledged"])
    return item


def register_alert(pen_id, origin, assessment, analysis_id=None, *, dedupe=True):
    if assessment["level"] not in ("observe", "inspect", "urgent"):
        return None, False
    with _db_connection() as db:
        if dedupe:
            cutoff = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat(timespec="seconds")
            found = db.execute("""SELECT * FROM alerts WHERE pen_id=? AND origin=? AND kind=?
                    AND created_at>=? ORDER BY created_at DESC LIMIT 1""",
                               (pen_id, origin, assessment["kind"], cutoff)).fetchone()
            if found:
                return _alert_row(found), False
        alert_id = str(uuid.uuid4())
        db.execute("""INSERT INTO alerts
          (id,created_at,pen_id,origin,level,kind,title,reason,actions_json,analysis_id)
          VALUES (?,?,?,?,?,?,?,?,?,?)""",
                   (alert_id, now(), pen_id, origin, assessment["level"], assessment["kind"],
                    assessment["title"], assessment["reason"], json.dumps(assessment["actions"]), analysis_id))
        row = db.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
        return _alert_row(row), True


@router.post("/demo/step")
def demo_step(item: DemoStep):
    scenario = DEMO_SCENARIOS[item.step]
    kind = scenario["kind"]
    assessment = {**GUIDANCE[kind], "kind": kind, "provenance": "simulation",
                  "requires_confirmation": True}
    alert, _ = register_alert(item.pen_id, "demo", assessment)
    return {"step": item.step, "scenario": scenario, "assessment": assessment,
            "alert": alert, "simulation": True, "model_used": False, "created_at": now()}


class SeedBaseline(BaseModel):
    pen_id: str = Field(min_length=1, max_length=80)


@router.post("/demo/seed-baseline")
def seed_baseline(item: SeedBaseline):
    """Write synthetic normal history for one pen so real uploads have a baseline to z-score
    against. See custom_models/_fusion.py's seed_demo_baseline docstring: this never fabricates
    a rule firing, only the week of normal history the real rules need by design. No terminal
    needed -- this is what the "Seed demo baseline" button on AI Analysis calls.
    """
    from custom_models import _fusion
    n = _fusion.seed_demo_baseline(item.pen_id)
    return {"pen_id": item.pen_id, "windows_seeded": n}


@router.get("/alerts")
def list_alerts(limit: int = 80):
    limit = min(max(limit, 1), 200)
    with _db_connection() as db:
        rows = db.execute("SELECT * FROM alerts ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
    return [_alert_row(row) for row in rows]


@router.post("/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: uuid.UUID):
    with _db_connection() as db:
        res = db.execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (str(alert_id),))
        if not res.rowcount:
            raise HTTPException(404, "Alert not found")
    return {"acknowledged": str(alert_id)}


def _get_alert(alert_id):
    with _db_connection() as db:
        row = db.execute("SELECT * FROM alerts WHERE id=?", (str(alert_id),)).fetchone()
    if row is None:
        raise HTTPException(404, "Alert not found")
    return _alert_row(row)


def notification_settings():
    email_env = ["PIGSENSE_SMTP_HOST", "PIGSENSE_SMTP_FROM", "PIGSENSE_NOTIFY_EMAIL_TO"]
    sms_env = ["PIGSENSE_TWILIO_SID", "PIGSENSE_TWILIO_TOKEN", "PIGSENSE_TWILIO_FROM", "PIGSENSE_NOTIFY_SMS_TO"]
    email = all(os.getenv(name, "").strip() for name in email_env)
    sms = all(os.getenv(name, "").strip() for name in sms_env)
    return {"email_ready": email, "sms_ready": sms, "auto_enabled": os.getenv("PIGSENSE_AUTO_NOTIFY") == "1",
            "configured_email": bool(os.getenv("PIGSENSE_NOTIFY_EMAIL_TO")),
            "configured_phone": bool(os.getenv("PIGSENSE_NOTIFY_SMS_TO")),
            "demo_auto_send": False}


@router.get("/notifications/config")
def notification_config():
    return notification_settings()


def compose_alert(alert):
    demo = alert["origin"] == "demo"
    prefix = "[PIGSENSE DEMO — TEST ONLY]" if demo else "[PIGSENSE FARM INSPECTION ALERT]"
    subject = f"{prefix} {alert['title']} — {alert['pen_id']}"
    actions = "\n".join(f"{i}. {action}" for i, action in enumerate(alert["actions"], 1))
    message = (f"{subject}\n\n"
               f"Time (UTC): {alert['created_at']}\nPen: {alert['pen_id']}\n"
               f"Source: {'SIMULATED scenario, NOT a real animal observation' if demo else 'Connected AI model output (unverified)'}\n"
               f"Observation: {alert['reason']}\n\nSuggested next actions:\n{actions}\n\n"
               "This is a screening alert only, not a veterinary diagnosis. Verify the animals in person.")
    sms = (f"{prefix} {alert['pen_id']}: {alert['title']}. "
           f"Action: {alert['actions'][0]} "
           "Verify on site; seek veterinary support if needed.")
    return {"subject": subject, "email_body": message, "sms_body": sms[:460], "simulation": demo}


@router.get("/notifications/preview/{alert_id}")
def preview_notification(alert_id: uuid.UUID):
    return {**compose_alert(_get_alert(alert_id)), "configuration": notification_settings()}


def _send_email(subject, body):
    smtp_host = os.environ["PIGSENSE_SMTP_HOST"]
    port = int(os.environ.get("PIGSENSE_SMTP_PORT", "587"))
    sender = os.environ["PIGSENSE_SMTP_FROM"]
    recipient = os.environ["PIGSENSE_NOTIFY_EMAIL_TO"]
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", recipient):
        raise ValueError("Invalid notification email address")
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)
    if port == 465:
        with smtplib.SMTP_SSL(smtp_host, port, context=ssl.create_default_context(), timeout=12) as smtp:
            if os.getenv("PIGSENSE_SMTP_USER"):
                smtp.login(os.environ["PIGSENSE_SMTP_USER"], os.environ.get("PIGSENSE_SMTP_PASSWORD", ""))
            smtp.send_message(message)
    else:
        with smtplib.SMTP(smtp_host, port, timeout=12) as smtp:
            smtp.starttls(context=ssl.create_default_context())
            if os.getenv("PIGSENSE_SMTP_USER"):
                smtp.login(os.environ["PIGSENSE_SMTP_USER"], os.environ.get("PIGSENSE_SMTP_PASSWORD", ""))
            smtp.send_message(message)


def _send_sms(body):
    sid = os.environ["PIGSENSE_TWILIO_SID"]
    token = os.environ["PIGSENSE_TWILIO_TOKEN"]
    values = {"To": os.environ["PIGSENSE_NOTIFY_SMS_TO"],
              "From": os.environ["PIGSENSE_TWILIO_FROM"], "Body": body}
    creds = base64.b64encode(f"{sid}:{token}".encode()).decode()
    url = f"https://api.twilio.com/2010-04-01/Accounts/{parse.quote(sid, safe='')}/Messages.json"
    req = request.Request(url, data=parse.urlencode(values).encode(),
                          headers={"Authorization": "Basic " + creds}, method="POST")
    with request.urlopen(req, timeout=15) as res:
        payload = json.load(res)
        if not payload.get("sid"):
            raise ValueError("Provider did not return a message ID")


def _record_notification(alert_id, channel, status, note):
    with _db_connection() as db:
        db.execute("INSERT INTO notification_log VALUES (?,?,?,?,?,?)",
                   (str(uuid.uuid4()), now(), alert_id, channel, status, note[:250]))


def dispatch_alert(alert, channels):
    settings = notification_settings()
    content = compose_alert(alert)
    results = {}
    for channel in channels:
        if channel not in ("email", "sms"):
            continue
        if not settings[channel + "_ready"]:
            results[channel] = {"status": "not_configured", "message": "Provider/recipient not configured"}
            _record_notification(alert["id"], channel, "not_configured", "Credentials/recipient missing")
            continue
        try:
            if channel == "email":
                _send_email(content["subject"], content["email_body"])
            else:
                _send_sms(content["sms_body"])
            results[channel] = {"status": "submitted", "message": "Submitted to mail/SMS provider; delivery not verified"}
            _record_notification(alert["id"], channel, "submitted", "Submitted to provider")
        except Exception as exc:
            # Never return exception text, which could contain provider credentials or recipient details.
            results[channel] = {"status": "failed", "message": "Provider request failed; check local configuration and connectivity"}
            _record_notification(alert["id"], channel, "failed", type(exc).__name__)
    if any(x["status"] == "submitted" for x in results.values()):
        with _db_connection() as db:
            db.execute("UPDATE alerts SET last_notified=? WHERE id=?", (now(), alert["id"]))
    return results


class SendNotification(BaseModel):
    email: bool = True
    sms: bool = True


@router.post("/notifications/send/{alert_id}")
async def send_notification(alert_id: uuid.UUID, req: SendNotification):
    alert = _get_alert(alert_id)
    channels = [ch for ch, chosen in (("email", req.email), ("sms", req.sms)) if chosen]
    if not channels:
        raise HTTPException(400, "Select at least one delivery channel")
    results = await run_in_threadpool(dispatch_alert, alert, channels)
    return {"results": results, "is_demo_test": alert["origin"] == "demo", "preview": compose_alert(alert)}


@router.get("/notifications/log")
def notification_log(limit: int = 30):
    with _db_connection() as db:
        rows = db.execute("""SELECT created_at,alert_id,channel,status,note
                  FROM notification_log ORDER BY created_at DESC LIMIT ?""", (min(max(limit, 1), 100),)).fetchall()
    return [dict(row) for row in rows]


def notify_real_alert_if_enabled(alert):
    if alert and alert["origin"] == "model" and notification_settings()["auto_enabled"]:
        dispatch_alert(alert, ["email", "sms"])


CAMERA_FILE = "cameras.json"


def _camera_file():
    return _root / CAMERA_FILE


def _read_cameras():
    path = _camera_file()
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return []


def _public_camera(c):
    parsed = parse.urlsplit(c["url"])
    return {"id": c["id"], "name": c["name"], "pen_id": c["pen_id"],
            "protocol": parsed.scheme, "host": parsed.hostname or "", "ready": bool(shutil.which("ffmpeg"))}


def _validate_camera_url(raw):
    url = parse.urlsplit(raw)
    if url.scheme not in {"rtsp", "http", "https"} or not url.hostname:
        raise ValueError("Use a valid RTSP, HTTP or HTTPS camera stream URL")
    if url.fragment:
        raise ValueError("Camera URL must not contain a fragment")
    hostname = url.hostname.lower()
    try:
        host_ip = ipaddress.ip_address(hostname)
        # Only private LAN addresses. No public endpoints or cloud streams by default.
        allowed = host_ip.is_private and not host_ip.is_loopback and not host_ip.is_link_local
    except ValueError:
        allowed = hostname.endswith(".local") and len(hostname) <= 253
    if not allowed:
        raise ValueError("For security, only private LAN IPs or .local cameras are supported")
    if not (url.path or url.scheme == "rtsp"):
        raise ValueError("Enter the full camera stream path")
    return raw


class AddCamera(BaseModel):
    name: str = Field(min_length=1, max_length=70)
    pen_id: str = Field(default="Pen 01", min_length=1, max_length=80)
    url: str = Field(min_length=8, max_length=600)


@router.get("/cameras")
def cameras():
    return {"devices": [_public_camera(c) for c in _read_cameras()],
            "ffmpeg_installed": bool(shutil.which("ffmpeg"))}


@router.post("/cameras", status_code=201)
def add_camera(item: AddCamera):
    try:
        raw = _validate_camera_url(item.url.strip())
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    devices = _read_cameras()
    if len(devices) >= 12:
        raise HTTPException(400, "Maximum of 12 cameras reached")
    camera = {"id": str(uuid.uuid4()), "url": raw, "name": item.name.strip(), "pen_id": item.pen_id.strip()}
    devices.append(camera)
    _camera_file().write_text(json.dumps(devices, indent=2), encoding="utf-8")
    return _public_camera(camera)


@router.delete("/cameras/{camera_id}")
def delete_camera(camera_id: uuid.UUID):
    devices = _read_cameras()
    kept = [c for c in devices if c["id"] != str(camera_id)]
    if len(kept) == len(devices):
        raise HTTPException(404, "Camera not found")
    _camera_file().write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return {"deleted": str(camera_id)}


def _mjpeg_from_ffmpeg(url):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if url.startswith("rtsp:"):
        command += ["-rtsp_transport", "tcp"]
    command += ["-i", url, "-vf", "fps=2,scale=640:-2", "-an", "-q:v", "5",
                "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
    buffer = bytearray()
    try:
        while process.poll() is None:
            chunk = process.stdout.read(32768)
            if not chunk:
                break
            buffer.extend(chunk)
            if len(buffer) > 8_000_000:
                # Defend against malformed or non-video streams.
                break
            while True:
                start = buffer.find(b"\xff\xd8")
                if start < 0:
                    buffer.clear()
                    break
                end = buffer.find(b"\xff\xd9", start + 2)
                if end < 0:
                    if start:
                        del buffer[:start]
                    break
                jpeg = bytes(buffer[start:end+2])
                del buffer[:end+2]
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n"
    finally:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
        process.stdout.close()


@router.get("/cameras/{camera_id}/stream")
def camera_stream(camera_id: uuid.UUID):
    if not shutil.which("ffmpeg"):
        raise HTTPException(503, "FFmpeg is required for IP/RTSP camera viewing")
    camera = next((c for c in _read_cameras() if c["id"] == str(camera_id)), None)
    if not camera:
        raise HTTPException(404, "Camera not found")
    return StreamingResponse(_mjpeg_from_ffmpeg(camera["url"]), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.get("/cameras/{camera_id}/audio-sample")
def camera_audio_sample(camera_id: uuid.UUID):
    """Capture one seven-second, mono WAV sample from a configured IP camera mic.

    Requires a camera RTSP/HTTP feed that actually contains an audio track.
    No inference occurs here; frontend submits the WAV via /api/analyze.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise HTTPException(503, "Install FFmpeg to capture IP camera audio")
    camera = next((c for c in _read_cameras() if c["id"] == str(camera_id)), None)
    if not camera:
        raise HTTPException(404, "Camera not found")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
    if camera["url"].startswith("rtsp:"):
        command += ["-rtsp_transport", "tcp"]
    command += ["-i", camera["url"], "-t", "7", "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le", "-f", "wav", "pipe:1"]
    try:
        proc = subprocess.run(command, capture_output=True, timeout=20, check=False)
        if proc.returncode != 0 or len(proc.stdout) < 128 or len(proc.stdout) > 600_000:
            raise HTTPException(502, "No usable audio track. Check the camera microphone and stream URL.")
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Camera audio timed out")
    return Response(proc.stdout, media_type="audio/wav", headers={"Cache-Control": "no-store"})
