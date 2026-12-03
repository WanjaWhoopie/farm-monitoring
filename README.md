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
│   ├── public/static/js/monitoring.js # demo, camera/mic, alerts UI
│   ├── public/static/media/        # optional cached genuine footage, fallback
│   ├── package.json                # optional Vite development tooling
│   └── vite.config.js              # proxies /api to FastAPI
├── backend/
│   ├── app/main.py                 # FastAPI app wiring only
│   ├── app/api/analysis.py         # uploads, inference, history, export
│   ├── app/api/monitoring.py       # camera, demo, alert, messaging endpoints
│   ├── app/core/config.py          # environment paths and limits
│   ├── app/core/storage.py         # SQLite persistence
│   ├── app/services/inference.py   # model execution boundary
│   ├── app/services/guidance.py    # conservative signal-to-guidance mapping
│   ├── custom_models/             # your team's vision/audio adapters
│   ├── models/                    # optional model checkpoints
│   ├── data/                      # local DB, recorded media, camera configs
│   └── tests/                     # backend API tests
├── scripts/download_demo_media.py  # optional genuine footage offline cache
├── start_windows.bat
└── start_mac_linux.sh
```

## Independent frontend development (optional)

In one terminal: `cd backend && python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`

In another: `cd frontend && npm install && npm run dev`

Open http://127.0.0.1:5173 . Vite proxies `/api` to backend, and the frontend can be built with `npm run build`. Otherwise the Python server serves the original frontend files directly (no Node required for the portable launch).

## Real pig demo imagery vs example predictions

The demo now uses **genuine recorded pig footage** (Appleton Farms, 2024, Oakley413, CC BY-SA 4.0) sourced from Wikimedia Commons; if the local media cache is absent, it streams the genuine clip while online. If footage fails, it attempts a real photo (`Group pig pen 2`, Nom d'util, CC0). Only if neither can load does it show an **AI-generated photorealistic still**, explicitly marked as such. There are **no cartoon pigs**.

You can also select **Use my farm video** in the demo to play your own locally saved genuine farm recording directly in the browser (without uploading it to the server).

To make the Wikimedia video work **offline**, run `python scripts/download_demo_media.py` once while online and then restart the app/browser. This caches the small transcoded video locally. Media provenance and license details are in `frontend/public/static/media/README.md`. You may replace it with your own farm footage with permission.

**The six scenario labels, counts, sound percentages, alerts and advice are scripted and ARE NOT generated from or validated against the footage.** They are a user-interface demo and MUST NOT be used to infer pig health or make farming decisions. Real welfare screening depends on a trained and validated model. Demo alerts are never automatically sent.

## Model connection

Copy `backend/.env.example` to `backend/.env`, then edit:

```
PIGSENSE_VISION_ADAPTER=custom_models.vision_model
PIGSENSE_AUDIO_ADAPTER=custom_models.audio_model
```

Implement `predict(path,media_type)` in the relevant `backend/custom_models` adapter. The expected return is a JSON-serializable dict containing `status`, `summary`, `detections`, `events`, `metrics`. Install model-specific Python dependencies separately. The provided templates intentionally return `not_configured`; they **do not infer pig state**. An optional `PIGSENSE_VISION_MODEL=models/pig-detector.pt` enables built-in Ultralytics detection on images with the optional `ultralytics` package.

## IoT cameras, alerts and safety

The live page supports browser webcam and microphone sampling via permissions. Saved local RTSP/HTTP IoT cameras require FFmpeg. Browser cameras require localhost or HTTPS. Notification settings are in `backend/.env.example`; email uses SMTP and SMS uses Twilio. Credentials stay in the local `.env`; outbound messages use the configured services. Auto-send is OFF by default; demo events never auto-send.

Local cameras are limited to private LAN addresses. Camera URLs (including embedded passwords) are saved **unencrypted** in `backend/data/cameras.json`; protect that file and do not expose the server to the internet. This prototype does not include authentication, at-rest encryption, verified alert delivery or medical diagnostics. Validate models and welfare rules against labeled farm observations and consult veterinarians for concerning signs.

## Verification

Run `python -m pytest` from the project root (install `pytest`, `httpx`, `python-multipart` if absent). Tests cover API upload/history, example alert provenance, model contracts and local camera safeguards.

To confirm the real models and fusion rules end to end (detection, tracking, behaviour, audio, fusion, alerts), follow [`docs/TESTING_GUIDE.md`](docs/TESTING_GUIDE.md) or run `python backend/scripts/smoke_test.py` against a running server.

For implementation details, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md).
