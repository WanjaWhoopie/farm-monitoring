"""Routes for the event summary: read the latest one for a pen and send it to the farmer.

The summary is the short message and 24-byte record built from a pen's newest window (video, sound
and rules together). Sending goes through the delivery provider chosen in `backend/.env`; by default
that is a dry run that sends nothing.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api import monitoring
from app.services import summary_delivery
from custom_models import _event_record, _fusion

router = APIRouter(prefix="/api")


def _latest_summary(pen_id: str) -> dict:
    """Builds the event summary for a pen's newest real window.

    Args:
        pen_id: Pen name.

    Returns:
        The event summary dict (see `_event_record.build_summary`).

    Raises:
        HTTPException: 404 if the pen has no analysed window yet.
    """
    pen_id = pen_id.strip()
    window = _fusion.latest_window(pen_id)
    if window is None:
        raise HTTPException(404, "No analysed window for this pen yet. Upload a video or audio clip for it first.")
    return _event_record.build_summary(pen_id, window, window.get("_fired", {}), window.get("_severity", 0),
                                       window.get("_evaluated", False))


@router.get("/event-summary")
def event_summary(pen_id: str):
    """Returns the latest event summary (message and 24-byte record) for a pen."""
    return _latest_summary(pen_id)


@router.get("/event-summary/provider")
def summary_provider():
    """Says how summaries will be delivered: which provider, whether it is ready, and whether it sends real messages."""
    return summary_delivery.provider_status()


class SendSummary(BaseModel):
    """Request body for sending a summary.

    Attributes:
        pen_id: Pen whose latest summary should be sent.
        confirm: Must be true to send through a real provider. It protects against sending a real
            message by accident.
    """
    pen_id: str = Field(min_length=1, max_length=80)
    confirm: bool = False


@router.post("/event-summary/send")
async def send_summary(req: SendSummary):
    """Sends a pen's latest summary as a message.

    With a real provider active, nothing is sent unless `confirm` is true. The outcome is also written
    to the notification log, but a logging problem never makes the send fail.

    Args:
        req: The pen and the confirmation flag.

    Returns:
        The provider's result (status and message) plus the `summary` that was sent. When
        confirmation is missing, `status` is "confirm_required" and nothing is sent.
    """
    summary = _latest_summary(req.pen_id)
    status = summary_delivery.provider_status()
    if status["sends_real_messages"] and status["ready"] and not req.confirm:
        return {"sent": False, "status": "confirm_required", "provider": status["provider"],
                "message": "A real provider is active; send needs confirm=true.", "summary": summary}
    result = await run_in_threadpool(summary_delivery.send, summary["message"])
    try:
        monitoring._record_notification(f"summary:{summary['pen_id']}:{summary['record']['t']}",
                                        f"summary-{result['provider']}", result["status"], result["message"])
    except Exception:
        pass  # the log is informational; never fail or retry a send because of it
    return {**result, "summary": summary}
