"""Event summary routes: the latest fused summary for a pen, and sending it (the last step)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.api import monitoring
from app.services import summary_delivery
from custom_models import _event_record, _fusion

router = APIRouter(prefix="/api")


def _latest_summary(pen_id: str) -> dict:
    pen_id = pen_id.strip()
    window = _fusion.latest_window(pen_id)
    if window is None:
        raise HTTPException(404, "No analysed window for this pen yet. Upload a video or audio clip for it first.")
    return _event_record.build_summary(pen_id, window, window.get("_fired", {}), window.get("_severity", 0),
                                       window.get("_evaluated", False))


@router.get("/event-summary")
def event_summary(pen_id: str):
    return _latest_summary(pen_id)


@router.get("/event-summary/provider")
def summary_provider():
    return summary_delivery.provider_status()


class SendSummary(BaseModel):
    pen_id: str = Field(min_length=1, max_length=80)
    confirm: bool = False


@router.post("/event-summary/send")
async def send_summary(req: SendSummary):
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
