# PigSense backend

FastAPI + SQLite implementation. Python 3.10+.

## Install and run

From `backend/`:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- Documentation: http://127.0.0.1:8000/api/docs
- Health: http://127.0.0.1:8000/api/health
- Local SQLite: `data/pigsense.db`
- Uploaded media: `data/uploads/`
- IP-camera credentials: `data/cameras.json` (unencrypted, protect this file)
- Environment variables: copy `.env.example` to `.env`

## Key boundaries

`app/api/analysis.py`: HTTP upload/history/records API.
`app/api/monitoring.py`: demo events, alerts, outbound notification routes, LAN camera routes.
`app/core`: configuration, SQLite storage.
`app/services/inference.py`: imported model adapter and optional YOLO runtime.
`app/services/guidance.py`: interprets **model-reported signals only**, without diagnostic claims.
`custom_models`: teammate-provided model integration points.

## Notification safety

Email/SMS needs explicit SMTP/Twilio credentials and recipients. Automatic notification is off by default and applies only to qualifying real-model alerts. Demo alerts cannot auto-send, though an operator may deliberately submit a labeled DEMO TEST message.

The API is **local-only and unauthenticated**. Do not bind it to a public interface or expose it to the Internet.
