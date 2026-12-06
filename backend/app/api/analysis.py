"""Routes for uploading a recording, running the models on it and reading the results back.

* `POST /api/analyze` is the main route: it saves the upload, runs the vision or audio model, stores
  the result in the database and raises an alert if the rules fired.
* `GET /api/history`, `/api/summary`, `/api/media/{id}` and `/api/export.csv` read what was stored.
* `DELETE /api/history/{id}` removes a recording and its file.
* `GET /api/status` says whether each model is ready.
"""
from __future__ import annotations
import csv
import io
import json
import mimetypes
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from app.core.config import ROOT, UPLOADS, MAX_BYTES, SUPPORTED
from app.core.storage import db_connection
from app.services.inference import model_state, run_inference
from app.api import monitoring
router = APIRouter()
def utc_now():
    """Returns the current time in UTC as an ISO text such as "2026-12-05T10:15:00+00:00"."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")



@router.get("/api/status")
def status():
    """Reports the app version, whether the vision and audio models are ready, and the upload limits."""
    return {
        "app": "PigSense Modular", "version": "2.0", "mode": "local",
        "vision": model_state("vision"), "audio": model_state("audio"),
        "accepted": {k: sorted(v) for k, v in SUPPORTED.items()},
        "max_upload_mb": MAX_BYTES // (1024 * 1024),
    }



@router.get("/api/summary")
def summary():
    """Returns the counts and the six newest analyses shown on the Overview page.

    Returns:
        A dict with `counts` (total, completed, images, audio and videos) and `recent` (the newest
        analyses, newest first).
    """
    with db_connection() as conn:
        totals = conn.execute("""SELECT COUNT(*) as total,
                SUM(CASE WHEN status='completed' THEN 1 ELSE 0 END) as completed,
                SUM(CASE WHEN media_type='image' THEN 1 ELSE 0 END) as images,
                SUM(CASE WHEN media_type='audio' THEN 1 ELSE 0 END) as audio,
                SUM(CASE WHEN media_type='video' THEN 1 ELSE 0 END) as videos
                FROM analyses""").fetchone()
        recent = conn.execute("""SELECT id, created_at, pen_id, media_type, original_name,
                size_bytes, status, result_json FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT 6""").fetchall()
    return {"counts": {k: totals[k] or 0 for k in totals.keys()},
            "recent": [serialize_row(row) for row in recent]}



def serialize_row(row: sqlite3.Row) -> dict[str, Any]:
    """Converts a database row into a dict, unpacking the stored result text into real data.

    Args:
        row: A row from the `analyses` table.

    Returns:
        The row as a dict, with `result_json` replaced by a parsed `result` entry.
    """
    obj = dict(row)
    obj["result"] = json.loads(obj.pop("result_json"))
    return obj



@router.get("/api/history")
def history(limit: int = 100, media_type: str | None = None):
    """Lists saved analyses, newest first.

    Args:
        limit: How many to return, from 1 to 250.
        media_type: Only return this kind ("image", "video" or "audio"); all kinds if omitted.

    Returns:
        A list of analysis dicts (see `serialize_row`).

    Raises:
        HTTPException: 400 if `media_type` is not a known kind.
    """
    limit = min(max(limit, 1), 250)
    if media_type and media_type not in SUPPORTED:
        raise HTTPException(400, "Invalid media_type")
    with db_connection() as conn:
        if media_type:
            rows = conn.execute("""SELECT id,created_at,pen_id,media_type,original_name,
                  size_bytes,status,result_json FROM analyses WHERE media_type=?
                  ORDER BY created_at DESC, rowid DESC LIMIT ?""", (media_type, limit)).fetchall()
        else:
            rows = conn.execute("""SELECT id,created_at,pen_id,media_type,original_name,
                  size_bytes,status,result_json FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT ?""",
                                (limit,)).fetchall()
    return [serialize_row(row) for row in rows]



@router.get("/api/media/{analysis_id}")
def media(analysis_id: uuid.UUID):
    """Sends back the original file of a saved analysis so the browser can display it.

    Args:
        analysis_id: Id of the analysis.

    Returns:
        The stored file, shown inline.

    Raises:
        HTTPException: 404 if the analysis or its file does not exist.
    """
    with db_connection() as conn:
        record = conn.execute("SELECT stored_name,original_name FROM analyses WHERE id=?", (str(analysis_id),)).fetchone()
    if not record:
        raise HTTPException(404, "Media not found")
    path = UPLOADS / record["stored_name"]
    if not path.is_file():
        raise HTTPException(404, "Media file missing")
    mime = mimetypes.guess_type(record["original_name"])[0] or "application/octet-stream"
    return FileResponse(path, media_type=mime, filename=record["original_name"], content_disposition_type="inline")



@router.post("/api/analyze", status_code=201)
async def analyze(background_tasks: BackgroundTasks, file: UploadFile = File(...), media_type: str = Form(...), pen_id: str = Form("Pen 01"),
                  source_fps: str = Form("")):
    """Saves an uploaded recording, analyses it and stores the result.

    The file is checked (type, size, not empty), written to the uploads folder and passed to the
    models in a worker thread. If the model fails, the recording is still saved and the error is
    stored as the result, so an upload is never lost. The farmer guidance for the result is worked
    out, and an alert is registered when the rules found something. If anything unexpected goes
    wrong, the saved file is removed again.

    Args:
        background_tasks: Lets the route send an alert notification after the response is returned.
        file: The uploaded image, video or sound file.
        media_type: "image", "video" or "audio".
        pen_id: Name of the pen the recording came from (1 to 80 characters).
        source_fps: Frame rate of a video in real time, as text. Empty means use the file's own.

    Returns:
        A dict with the `result` of the models, the farmer `assessment`, any `alert`, and the
        identifiers of the saved record.

    Raises:
        HTTPException: 400 for a bad media type, frame rate, pen name, file type or empty file; 413 if
            the file is larger than the upload limit.
    """
    if media_type not in SUPPORTED:
        raise HTTPException(400, "media_type must be image, video, or audio")
    options = None
    if source_fps.strip():  # frame rate of this recording in real time; only videos use it
        try:
            fps_value = float(source_fps)
        except ValueError:
            fps_value = 0.0
        if not 0 < fps_value <= 240:
            raise HTTPException(400, "Frame rate must be a number between 0 and 240")
        options = {"source_fps": fps_value}
    pen_id = pen_id.strip()
    if not (1 <= len(pen_id) <= 80):
        raise HTTPException(400, "Pen name must be between 1 and 80 characters")
    original = Path((file.filename or "upload").replace("\\", "/")).name
    extension = Path(original).suffix.lower()
    if extension not in SUPPORTED[media_type]:
        raise HTTPException(400, f"Unsupported {media_type} file type. Try: {', '.join(sorted(SUPPORTED[media_type]))}")
    analysis_id = str(uuid.uuid4())
    stored_name = f"{analysis_id}{extension}"
    target = UPLOADS / stored_name
    size = 0
    try:
        with target.open("wb") as dest:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, f"Maximum upload size is {MAX_BYTES // (1024 * 1024)} MB")
                dest.write(chunk)
        if not size:
            raise HTTPException(400, "Uploaded file is empty")
        # A bad or unavailable model does not make you lose the recording.
        try:
            output = await run_in_threadpool(run_inference, target, media_type, pen_id, options)
        except Exception as exc:
            output = normalize_result({"status": "error", "summary": "AI inference failed",
                                       "message": f"{type(exc).__name__}: {exc}"[:500]})
        assessment = monitoring.guidance_for(output, media_type)
        timestamp = utc_now()
        with db_connection() as conn:
            conn.execute("""INSERT INTO analyses (id, created_at, pen_id, media_type,
                        original_name, stored_name, size_bytes, status, result_json)
                        VALUES (?,?,?,?,?,?,?,?,?)""",
                         (analysis_id, timestamp, pen_id, media_type, original, stored_name,
                          size, output["status"], json.dumps(output)))
        alert, created = monitoring.register_alert(pen_id, "model", assessment, analysis_id)
        if alert is not None and created:
            background_tasks.add_task(monitoring.notify_real_alert_if_enabled, alert)
        return {"assessment": assessment, "alert": alert,
                "id": analysis_id, "created_at": timestamp, "original_name": original,
                "size_bytes": size, "pen_id": pen_id, "media_type": media_type,
                "status": output["status"], "result": output}
    except Exception:
        target.unlink(missing_ok=True)
        raise
    finally:
        await file.close()



@router.delete("/api/history/{analysis_id}")
def delete_analysis(analysis_id: uuid.UUID):
    """Deletes a saved analysis and its uploaded file.

    Args:
        analysis_id: Id of the analysis.

    Returns:
        A dict naming the deleted id.

    Raises:
        HTTPException: 404 if the analysis does not exist.
    """
    with db_connection() as conn:
        row = conn.execute("SELECT stored_name FROM analyses WHERE id=?", (str(analysis_id),)).fetchone()
        if not row:
            raise HTTPException(404, "Analysis not found")
        conn.execute("DELETE FROM analyses WHERE id=?", (str(analysis_id),))
    (UPLOADS / row["stored_name"]).unlink(missing_ok=True)
    return {"deleted": str(analysis_id)}



@router.get("/api/export.csv")
def export_csv():
    """Downloads every analysis as a CSV file (time, pen, file, status, summary, metrics, events)."""
    with db_connection() as conn:
        rows = conn.execute("""SELECT created_at,pen_id,media_type,original_name,status,result_json
                               FROM analyses ORDER BY created_at DESC""").fetchall()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["timestamp_utc", "pen", "media_type", "filename", "status", "summary", "metrics_json", "events_json"])
    for row in rows:
        result = json.loads(row["result_json"])
        writer.writerow([row["created_at"], row["pen_id"], row["media_type"], row["original_name"],
                         row["status"], result.get("summary", ""), json.dumps(result.get("metrics", {})),
                         json.dumps(result.get("events", []))])
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=pigsense-history.csv"})

