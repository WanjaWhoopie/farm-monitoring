"""Sends the event summary to the farmer as a text message.

One delivery method ("provider") is chosen with the `PIGSENSE_SUMMARY_PROVIDER` setting:

* `dry_run` (the default) builds the message and sends nothing.
* `httpsms` sends through the httpSMS service, which uses your own Android phone and SIM as the sender.
* `twilio` uses the existing Twilio code in `app/api/monitoring.py`, which is left unchanged.

httpSMS settings, kept in `backend/.env` and never typed into the web page:

* `PIGSENSE_HTTPSMS_KEY`: API key from your httpSMS account.
* `PIGSENSE_HTTPSMS_FROM`: the sending phone's number, for example `+250780000000`.
* `PIGSENSE_HTTPSMS_TO`: who receives the summary (a different phone), for example `+250788123456`.
"""
from __future__ import annotations

import json
import os
import re
from urllib import request

PROVIDERS = ("dry_run", "httpsms", "twilio")
HTTPSMS_ENV = ("PIGSENSE_HTTPSMS_KEY", "PIGSENSE_HTTPSMS_FROM", "PIGSENSE_HTTPSMS_TO")
HTTPSMS_URL = "https://api.httpsms.com/v1/messages/send"
E164 = re.compile(r"\+[1-9]\d{6,14}")


def _env(name: str) -> str:
    """Reads an environment setting, with surrounding spaces removed.

    Args:
        name: Name of the environment variable.

    Returns:
        Its value, or an empty string if it is not set.
    """
    return os.environ.get(name, "").strip()


def provider_status() -> dict:
    """Says which delivery provider is active and whether it is ready to send.

    The result is safe to show on the page: it never contains keys or phone numbers.

    Returns:
        A dict with the `provider` name, whether it is a known one (`valid`), whether it is `ready`,
        whether it `sends_real_messages`, the names of any `missing` settings and a short `note`.
    """
    name = _env("PIGSENSE_SUMMARY_PROVIDER").lower() or "dry_run"
    status = {"provider": name, "valid": name in PROVIDERS, "ready": False, "sends_real_messages": False, "missing": []}
    if name not in PROVIDERS:
        status["note"] = "Unknown provider. Use one of: " + ", ".join(PROVIDERS)
    elif name == "dry_run":
        status["ready"] = True
        status["note"] = "Dry run: nothing is sent. Set PIGSENSE_SUMMARY_PROVIDER to httpsms or twilio to send."
    elif name == "httpsms":
        status["sends_real_messages"] = True
        status["missing"] = [n for n in HTTPSMS_ENV if not _env(n)]
        bad = [n for n in HTTPSMS_ENV[1:] if _env(n) and not E164.fullmatch(_env(n))]
        status["ready"] = not status["missing"] and not bad
        status["note"] = ("Numbers must look like +250788123456: " + ", ".join(bad)) if bad else \
            ("httpSMS: your Android phone sends the SMS." if status["ready"] else "httpSMS is not configured.")
    else:
        from app.api import monitoring  # existing Twilio settings, read only
        status["sends_real_messages"] = True
        status["ready"] = bool(monitoring.notification_settings()["sms_ready"])
        status["missing"] = [] if status["ready"] else ["the existing PIGSENSE_TWILIO_* and PIGSENSE_NOTIFY_SMS_TO settings"]
        status["note"] = "Twilio (existing implementation)." if status["ready"] else "Twilio is not configured."
    return status


def _send_httpsms(body: str) -> None:
    """Sends one SMS through the httpSMS service.

    Args:
        body: Text of the message.

    Raises:
        urllib.error.URLError: If the service cannot be reached or answers with an error.
    """
    payload = {"content": body, "from": _env("PIGSENSE_HTTPSMS_FROM"), "to": _env("PIGSENSE_HTTPSMS_TO")}
    req = request.Request(HTTPSMS_URL, data=json.dumps(payload).encode("utf-8"), method="POST",
                          headers={"x-api-key": _env("PIGSENSE_HTTPSMS_KEY"),
                                   "Content-Type": "application/json", "Accept": "application/json"})
    with request.urlopen(req, timeout=15) as res:  # raises on a non-2xx answer
        json.load(res)


def send(body: str) -> dict:
    """Sends one message through the active provider. It never raises an error.

    Provider errors can contain keys or phone numbers, so a failure reports only the error type.

    Args:
        body: Text of the message.

    Returns:
        A dict with `provider`, `status`, `sent` (True only for a real send) and a `message` for the
        person. `status` is one of "dry_run", "submitted", "not_configured" or "failed". "submitted"
        means the provider accepted the message, not that a phone received it.
    """
    st = provider_status()
    name = st["provider"]
    if not st["valid"] or (name != "dry_run" and not st["ready"]):
        return {"provider": name, "status": "not_configured", "sent": False, "message": st["note"]}
    if name == "dry_run":
        return {"provider": name, "status": "dry_run", "sent": False, "message": st["note"]}
    try:
        if name == "httpsms":
            _send_httpsms(body)
        else:
            from app.api import monitoring
            monitoring._send_sms(body)
    except Exception as exc:
        # Provider errors can contain keys or numbers, so only the exception type is reported.
        return {"provider": name, "status": "failed", "sent": False,
                "message": f"The provider request failed ({type(exc).__name__}). Check the settings and connectivity."}
    return {"provider": name, "status": "submitted", "sent": True,
            "message": "Submitted to the provider. Delivery to the phone is not confirmed."}
