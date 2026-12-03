# PigSense v2.0 — Modular AI pig-farm monitor

A portable, local-first web app with **separate frontend and backend**. Features carried forward from v1.2: media analysis, model adapters, history, camera/microphone preview, local RTSP/HTTP cameras via FFmpeg, alert inbox, SMTP/Twilio message submission, and a scripted farmer-guidance demo.

## Run locally (no Node required)

**Windows:** Extract the ZIP. Double-click `start_windows.bat`, then open http://127.0.0.1:8000.

**macOS/Linux:** `bash start_mac_linux.sh`, then open http://127.0.0.1:8000.

Python 3.10+ is needed for the API and web server. Pip downloads packages on first run. The server binds to localhost only. FFmpeg is optional for IoT/IP cameras.

## Projects and code layout

```
PigSense_Modular_v2/
├── frontend/
│   ├── index.html                   # standalone browser UI
│   ├── public/static/css/style.css  # styling
│   ├── public/static/js/app.js      # analysis, history, navigation
│   ├── public/static/js/monitoring.js # Live monitoring and Farmer alerts UI
│   ├── public/static/media/        # optional cached genuine footage, fallback
│   ├── package.json                # optional Vite development tooling
│   └── vite.config.js              # proxies /api to FastAPI
├── backend/
│   ├── app/main.py                 # FastAPI app wiring only
│   ├── app/api/analysis.py         # uploads, inference, history, export
│   ├── app/api/monitoring.py       # alert, messaging, IP-camera endpoints
│   ├── app/core/config.py          # environment paths and limits
│   ├── app/core/storage.py         # SQLite persistence
│   ├── app/services/inference.py   # model execution boundary
│   ├── app/services/guidance.py    # conservative signal-to-guidance mapping
│   ├── custom_models/             # your team's vision/audio adapters
│   ├── models/                    # optional model checkpoints
│   ├── data/                      # local DB, recorded media, camera configs
│   └── tests/                     # backend API tests
├── start_windows.bat
└── start_mac_linux.sh
```

## Independent frontend development (optional)

In one terminal: `cd backend && python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`

In another: `cd frontend && npm install && npm run dev`

Open http://127.0.0.1:5173 . Vite proxies `/api` to backend, and the frontend can be built with `npm run build`. Otherwise the Python server serves the original frontend files directly (no Node required for the portable launch).

## Recording from a camera or microphone

In **AI Analysis**, the Video tab has *Record from your camera* (optionally with sound) and the Audio tab has *Record from your microphone*. A recording becomes a file and goes through exactly the same analysis as an upload (tracking, activity budget, fusion rules, event summary). Browser recordings need `localhost` or HTTPS, and FFmpeg on the PATH so the sound can be decoded. The **Live cameras & audio** page does the same continuously: it records the live camera in back-to-back clips and sends each through the upload analysis. There is no scripted demo data in the app; see `docs/TESTING_GUIDE.md`.

## Model connection

Copy `backend/.env.example` to `backend/.env`, then edit:

```
PIGSENSE_VISION_ADAPTER=custom_models.vision_model
PIGSENSE_AUDIO_ADAPTER=custom_models.audio_model
```

Implement `predict(path,media_type)` in the relevant `backend/custom_models` adapter. The expected return is a JSON-serializable dict containing `status`, `summary`, `detections`, `events`, `metrics`. Install model-specific Python dependencies separately. The provided templates intentionally return `not_configured`; they **do not infer pig state**. An optional `PIGSENSE_VISION_MODEL=models/pig-detector.pt` enables built-in Ultralytics detection on images with the optional `ultralytics` package.

## IoT cameras, alerts and safety

Saved local RTSP/HTTP IoT cameras require FFmpeg. Browser cameras require localhost or HTTPS. Notification settings are in `backend/.env.example`; email uses SMTP and SMS uses Twilio. Credentials stay in the local `.env`; outbound messages use the configured services. Auto-send is OFF by default; demo events never auto-send.

Local cameras are limited to private LAN addresses. Camera URLs (including embedded passwords) are saved **unencrypted** in `backend/data/cameras.json`; protect that file and do not expose the server to the internet. This prototype does not include authentication, at-rest encryption, verified alert delivery or medical diagnostics. Validate models and welfare rules against labeled farm observations and consult veterinarians for concerning signs.

## Verification

Run `python -m pytest` from the project root (install `pytest`, `httpx`, `python-multipart` if absent). Tests cover API upload/history, example alert provenance, model contracts and local camera safeguards.

To confirm the real models and fusion rules end to end (detection, tracking, behaviour, audio, fusion, alerts), follow [`docs/TESTING_GUIDE.md`](docs/TESTING_GUIDE.md) or run `python backend/scripts/smoke_test.py` against a running server.

For implementation details, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md).
