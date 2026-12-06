"""Routes for alerts, notifications, the demo baseline and IP cameras.

* **Alerts.** When the models and rules find something, an alert is stored and listed here, where the
  farmer can acknowledge it. Repeats of the same alert within 15 minutes are merged into one.
* **Notifications.** An alert can be turned into an email and an SMS (Twilio) and sent. Credentials
  are read from environment variables only, never from the web page.
* **Demo baseline.** `POST /api/demo/seed-baseline` writes stand-in normal history for a pen.
* **Cameras.** Local-network (RTSP/HTTP) cameras can be added, viewed through FFmpeg and sampled for
  sound. Only private network addresses are accepted.

The demo scenario routes (`/api/demo/scenarios`, `/api/demo/step`) produce simulated alerts, not model
output. The local server has no login: never expose it to the internet or forward a port to it.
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
    """Connects this module to the database and data folder, and creates its tables.

    Called once when the app starts.

    Args:
        db_connection: The function that opens a database connection (`app.core.storage.db_connection`).
        root: Folder where this module keeps its files (the camera list).
    """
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
    """Returns the current time in UTC as ISO text."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")



from app.services.guidance import GUIDANCE, guidance_for, DEMO_SCENARIOS


class DemoStep(BaseModel):
    """Request body for a simulated demo step.

    Attributes:
        step: Which scenario to play, 0 to 5.
        pen_id: Pen name to attach the simulated alert to.
    """
    step: int = Field(ge=0, le=5)
    pen_id: str = Field(default="Demo Pen A", min_length=1, max_length=80)


@router.get("/demo/scenarios")
def demo_scenarios():
    """Lists the simulated demo scenarios. They are not real observations."""
    return {"scenarios": DEMO_SCENARIOS, "simulation": True}


def _alert_row(row):
    """Converts an `alerts` database row into a dict, unpacking its action list and flags.

    Args:
        row: A row from the `alerts` table.

    Returns:
        The alert as a dict, with `actions` as a list and `acknowledged` as True/False.
    """
    item = dict(row)
    item["actions"] = json.loads(item.pop("actions_json"))
    item["acknowledged"] = bool(item["acknowledged"])
    return item


def register_alert(pen_id, origin, assessment, analysis_id=None, *, dedupe=True):
    """Stores an alert if the assessment is serious enough.

    Only the levels "observe", "inspect" and "urgent" create an alert. With `dedupe`, an alert of the
    same kind for the same pen and origin created in the last 15 minutes is returned instead of
    creating a second one.

    Args:
        pen_id: Pen name.
        origin: Where the alert came from: "model" (a real analysis) or "demo" (a simulation).
        assessment: The guidance dict from `guidance_for` (level, kind, title, reason, actions).
        analysis_id: Id of the analysis that caused the alert, if any.
        dedupe: Merge with a recent identical alert.

    Returns:
        A tuple of the alert dict (None if no alert was needed) and a flag that is True only when a
        new alert was created.
    """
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
    """Plays one simulated scenario and stores its alert. The result is marked as a simulation."""
    scenario = DEMO_SCENARIOS[item.step]
    kind = scenario["kind"]
    assessment = {**GUIDANCE[kind], "kind": kind, "provenance": "simulation",
                  "requires_confirmation": True}
    alert, _ = register_alert(item.pen_id, "demo", assessment)
    return {"step": item.step, "scenario": scenario, "assessment": assessment,
            "alert": alert, "simulation": True, "model_used": False, "created_at": now()}


class SeedBaseline(BaseModel):
    """Request body for seeding a pen's baseline.

    Attributes:
        pen_id: Pen to give stand-in normal history.
    """
    pen_id: str = Field(min_length=1, max_length=80)


@router.post("/demo/seed-baseline")
def seed_baseline(item: SeedBaseline):
    """Gives a pen stand-in "normal" history so the alert rules have something to compare against.

    The app no longer has a button for this: a pen with no history is seeded automatically on its
    first analysis when `PIGSENSE_AUTO_SEED_BASELINE` is on. This route stays for scripts and manual
    resets. It never makes a rule fire; see `custom_models._fusion.seed_demo_baseline` for exactly
    what is written.

    Args:
        item: The pen to seed.

    Returns:
        A dict with the pen name and the number of windows written.
    """
    from custom_models import _fusion
    n = _fusion.seed_demo_baseline(item.pen_id)
    return {"pen_id": item.pen_id, "windows_seeded": n}


@router.get("/alerts")
def list_alerts(limit: int = 80):
    """Lists alerts, newest first.

    Args:
        limit: How many to return, from 1 to 200.

    Returns:
        A list of alert dicts.
    """
    limit = min(max(limit, 1), 200)
    with _db_connection() as db:
        rows = db.execute("SELECT * FROM alerts ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
    return [_alert_row(row) for row in rows]


@router.post("/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: uuid.UUID):
    """Marks an alert as seen by the farmer.

    Args:
        alert_id: Id of the alert.

    Returns:
        A dict naming the acknowledged alert id.

    Raises:
        HTTPException: 404 if the alert does not exist.
    """
    with _db_connection() as db:
        res = db.execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (str(alert_id),))
        if not res.rowcount:
            raise HTTPException(404, "Alert not found")
    return {"acknowledged": str(alert_id)}


def _get_alert(alert_id):
    """Loads one alert by id.

    Args:
        alert_id: Id of the alert.

    Returns:
        The alert dict.

    Raises:
        HTTPException: 404 if the alert does not exist.
    """
    with _db_connection() as db:
        row = db.execute("SELECT * FROM alerts WHERE id=?", (str(alert_id),)).fetchone()
    if row is None:
        raise HTTPException(404, "Alert not found")
    return _alert_row(row)


def notification_settings():
    """Checks which delivery channels are set up, without revealing any secret.

    Email needs the SMTP host, sender and recipient settings. SMS (Twilio) needs the account id,
    token, sender and recipient settings.

    Returns:
        A dict with `email_ready`, `sms_ready`, whether automatic sending is on (`auto_enabled`) and
        whether a recipient address and phone number are configured.
    """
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
    """Returns which notification channels are set up (see `notification_settings`)."""
    return notification_settings()


def compose_alert(alert):
    """Writes the email and SMS text for an alert.

    Simulated alerts are clearly marked "DEMO — TEST ONLY". Every message says it is a screening alert,
    not a veterinary diagnosis.

    Args:
        alert: The alert dict.

    Returns:
        A dict with the email `subject`, `email_body`, the `sms_body` (at most 460 characters) and a
        `simulation` flag.
    """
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
    """Shows the message that would be sent for an alert, without sending anything."""
    return {**compose_alert(_get_alert(alert_id)), "configuration": notification_settings()}


def _send_email(subject, body):
    """Sends an email through the SMTP server named in the environment settings.

    Uses an encrypted connection (SSL on port 465, otherwise STARTTLS) and logs in only if a user is set.

    Args:
        subject: Email subject.
        body: Email text.

    Raises:
        ValueError: If the recipient address is not a valid email address.
        KeyError: If a required setting is missing.
    """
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
    """Sends an SMS through Twilio using the account in the environment settings.

    Args:
        body: Text of the message.

    Raises:
        ValueError: If Twilio does not return a message id.
        KeyError: If a required setting is missing.
    """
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
    """Writes one line to the notification log.

    Args:
        alert_id: Alert (or summary) the notification belongs to.
        channel: "email", "sms" or a summary channel name.
        status: "submitted", "failed", "not_configured" or "dry_run".
        note: Short remark. Never put secrets here; it is cut to 250 characters.
    """
    with _db_connection() as db:
        db.execute("INSERT INTO notification_log VALUES (?,?,?,?,?,?)",
                   (str(uuid.uuid4()), now(), alert_id, channel, status, note[:250]))


def dispatch_alert(alert, channels):
    """Sends an alert on the chosen channels and logs what happened.

    A channel that is not configured is skipped and reported. A failure never exposes the provider's
    error text, which could hold credentials or phone numbers; only the error type is logged.

    Args:
        alert: The alert dict.
        channels: Names to use, any of "email" and "sms".

    Returns:
        A dict with one entry per channel: `status` ("submitted", "failed" or "not_configured") and a
        message. "submitted" means the provider accepted it, not that anyone received it.
    """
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
    """Request body for sending an alert notification.

    Attributes:
        email: Send by email.
        sms: Send by SMS.
    """
    email: bool = True
    sms: bool = True


@router.post("/notifications/send/{alert_id}")
async def send_notification(alert_id: uuid.UUID, req: SendNotification):
    """Sends an alert notification by the channels chosen in the request.

    Args:
        alert_id: Id of the alert.
        req: Which channels to use.

    Returns:
        The per-channel results, whether the alert was a demo, and the message preview.

    Raises:
        HTTPException: 400 if no channel was chosen; 404 if the alert does not exist.
    """
    alert = _get_alert(alert_id)
    channels = [ch for ch, chosen in (("email", req.email), ("sms", req.sms)) if chosen]
    if not channels:
        raise HTTPException(400, "Select at least one delivery channel")
    results = await run_in_threadpool(dispatch_alert, alert, channels)
    return {"results": results, "is_demo_test": alert["origin"] == "demo", "preview": compose_alert(alert)}


@router.get("/notifications/log")
def notification_log(limit: int = 30):
    """Lists recent notification attempts, newest first (at most 100)."""
    with _db_connection() as db:
        rows = db.execute("""SELECT created_at,alert_id,channel,status,note
                  FROM notification_log ORDER BY created_at DESC LIMIT ?""", (min(max(limit, 1), 100),)).fetchall()
    return [dict(row) for row in rows]


def notify_real_alert_if_enabled(alert):
    """Sends a real alert by email and SMS if automatic sending is switched on.

    Simulated (demo) alerts are never sent automatically.

    Args:
        alert: The alert dict, or None.
    """
    if alert and alert["origin"] == "model" and notification_settings()["auto_enabled"]:
        dispatch_alert(alert, ["email", "sms"])


CAMERA_FILE = "cameras.json"


def _camera_file():
    """Returns the path of the JSON file that stores the configured cameras."""
    return _root / CAMERA_FILE


def _read_cameras():
    """Loads the configured cameras.

    Returns:
        A list of camera dicts, or an empty list if the file is missing or unreadable.
    """
    path = _camera_file()
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return []


def _public_camera(c):
    """Describes a camera for the web page without its full stream address.

    The address can contain a username and password, so only the protocol and host are shown.

    Args:
        c: The stored camera dict.

    Returns:
        A dict with the camera's id, name, pen, protocol, host and whether FFmpeg is installed.
    """
    parsed = parse.urlsplit(c["url"])
    return {"id": c["id"], "name": c["name"], "pen_id": c["pen_id"],
            "protocol": parsed.scheme, "host": parsed.hostname or "", "ready": bool(shutil.which("ffmpeg"))}


def _validate_camera_url(raw):
    """Checks that a camera address is safe to use.

    Only RTSP, HTTP and HTTPS addresses on a private local network (or a ".local" name) are allowed.
    Public hosts, loopback and link-local addresses are refused so the server cannot be pointed at
    the internet or at itself.

    Args:
        raw: The address typed by the user.

    Returns:
        The same address, if it is acceptable.

    Raises:
        ValueError: With a plain-language reason if it is not acceptable.
    """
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
    """Request body for adding a camera.

    Attributes:
        name: Display name, for example "Barn camera 1".
        pen_id: Pen the camera watches.
        url: Full stream address, for example `rtsp://192.168.1.50:554/stream1`.
    """
    name: str = Field(min_length=1, max_length=70)
    pen_id: str = Field(default="Pen 01", min_length=1, max_length=80)
    url: str = Field(min_length=8, max_length=600)


@router.get("/cameras")
def cameras():
    """Lists configured cameras (without full addresses) and says whether FFmpeg is installed."""
    return {"devices": [_public_camera(c) for c in _read_cameras()],
            "ffmpeg_installed": bool(shutil.which("ffmpeg"))}


@router.post("/cameras", status_code=201)
def add_camera(item: AddCamera):
    """Adds a camera after checking its address. At most 12 cameras are allowed.

    Args:
        item: The camera's name, pen and stream address.

    Returns:
        The new camera, described without its full address (see `_public_camera`).

    Raises:
        HTTPException: 400 if the address is not allowed or the limit is reached.
    """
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
    """Removes a camera.

    Args:
        camera_id: Id of the camera.

    Returns:
        A dict naming the deleted camera id.

    Raises:
        HTTPException: 404 if the camera does not exist.
    """
    devices = _read_cameras()
    kept = [c for c in devices if c["id"] != str(camera_id)]
    if len(kept) == len(devices):
        raise HTTPException(404, "Camera not found")
    _camera_file().write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return {"deleted": str(camera_id)}


def _mjpeg_from_ffmpeg(url):
    """Turns a camera stream into a live motion-JPEG stream a browser can show.

    Starts FFmpeg to read the camera at 2 frames per second and 640 pixels wide, cuts its output into
    single JPEG pictures, and yields each as one part of a multipart stream. FFmpeg is always stopped
    when the viewer disconnects. A stream that sends too much non-picture data is cut off.

    Args:
        url: The camera's stream address.

    Yields:
        One multipart chunk (header plus JPEG bytes) per picture. Yields nothing if FFmpeg is missing.
    """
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
    """Streams a configured camera's live picture.

    Args:
        camera_id: Id of the camera.

    Returns:
        A live multipart JPEG stream the browser can show in an image tag.

    Raises:
        HTTPException: 503 if FFmpeg is not installed; 404 if the camera does not exist.
    """
    if not shutil.which("ffmpeg"):
        raise HTTPException(503, "FFmpeg is required for IP/RTSP camera viewing")
    camera = next((c for c in _read_cameras() if c["id"] == str(camera_id)), None)
    if not camera:
        raise HTTPException(404, "Camera not found")
    return StreamingResponse(_mjpeg_from_ffmpeg(camera["url"]), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.get("/cameras/{camera_id}/audio-sample")
def camera_audio_sample(camera_id: uuid.UUID):
    """Records seven seconds of sound from a camera's microphone as a mono WAV file.

    The camera's stream must contain an audio track. Nothing is analysed here: the web page sends the
    WAV to `/api/analyze` afterwards.

    Args:
        camera_id: Id of the configured camera.

    Returns:
        The WAV audio.

    Raises:
        HTTPException: 503 if FFmpeg is missing; 404 if the camera does not exist; 502 if the stream
            has no usable audio; 504 if the camera takes too long.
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
