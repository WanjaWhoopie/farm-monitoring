# PigSense API contract

Backend API root: `http://127.0.0.1:8000/api/`. Interactive schema: `/api/docs`.

| Route | Method | Description |
|---|---|---|
| `/api/health` | GET | health check |
| `/api/status` | GET | active model adapter state |
| `/api/summary` | GET | recent analyses and aggregate counts |
| `/api/analyze` | POST | multipart media upload + optional inference |
| `/api/history` | GET | stored analysis results |
| `/api/media/{id}` | GET | uploaded media for an analysis |
| `/api/history/{id}` | DELETE | delete one analysis and its media |
| `/api/export.csv` | GET | export analysis history |
| `/api/demo/scenarios` | GET | scripted scenarios with `simulation=true` |
| `/api/demo/step` | POST | advance one scripted scenario |
| `/api/alerts` | GET | demo and real-model alert inbox |
| `/api/alerts/{id}/acknowledge` | POST | mark alert acknowledged |
| `/api/notifications/config` | GET | provider readiness without secrets |
| `/api/notifications/preview/{id}` | GET | preview email and SMS text |
| `/api/notifications/send/{id}` | POST | explicit provider submission |
| `/api/notifications/log` | GET | provider submission log |
| `/api/cameras` | GET / POST | list/register private-LAN camera streams |
| `/api/cameras/{id}` | DELETE | remove camera |
| `/api/cameras/{id}/stream` | GET | FFmpeg MJPEG stream (if supported) |
| `/api/cameras/{id}/audio-sample` | GET | seven-second camera audio clip |

## POST /api/analyze

`multipart/form-data` with `file` (binary), `media_type` = `image|audio|video`, and `pen_id` text. Maximum file size 100 MB. Result includes `status`, `result`, `assessment`, and an optional `alert`.

Example model adapter response (illustrative schema only):

```json
{
  "status": "completed",
  "summary": "2 pigs detected in sample",
  "detections": [{"label":"pig","confidence":0.93,"box":[20,40,210,280]}],
  "events": [],
  "metrics": {"pig_count":2}
}
```

Model adapter `predict(path, media_type)` should return a JSON-serializable Python dict. Bounding boxes are pixel coordinates relative to the original uploaded image. For behavior and acoustic screening, the `events` field can include standardized `label` and `confidence` values. **Object detection by itself does not indicate whether an animal is healthy.**

## Demo vs inference

`POST /api/demo/step` takes `{"step":0..5,"pen_id":"Demo Pen A"}` and returns `simulation=true`, `model_used=false`. These values are scripted and not derived from genuine video playback. Actual model output is available only through `/api/analyze` once adapters are installed.
