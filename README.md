# PigSense v2.0 — Modular AI pig-farm monitor

A local-first web app with **separate frontend and backend** that runs the project's models on a video, image or sound and shows what they found: tracked pigs, a pen activity budget, the sound's spectrogram, the alert rules and a short event summary that can be sent as an SMS. Everything runs on the machine, offline; only the optional SMS step uses the network.

## Quick start

1. **Python 3.10+** is required. Optional: **FFmpeg** on the PATH (needed to analyse the sound of a recording and for IP cameras).
2. **Model files.** They are not in git. Copy them into `backend/models/` as listed in [`backend/models/README.md`](backend/models/README.md).
3. **Settings.** Copy `backend/.env.example` to `backend/.env`. The defaults work for a demo (real models on, SMS dry run, demo baseline on).
4. **Start.**
   - Windows: double-click `start_windows.bat` (or run `start_windows.bat 8001` to use another port).
   - macOS/Linux: `bash start_mac_linux.sh` (or `bash start_mac_linux.sh 8001`).

   The first run creates `backend/.venv` and installs the packages, which takes a few minutes. Then open http://127.0.0.1:8000.
5. **Check it.** http://127.0.0.1:8000/api/status must show `"status":"ready"` for the vision and audio adapters.

If you see `[Errno 10048]`, port 8000 is already in use: stop the other server or start on another port as above.

The server binds to localhost only. Browser camera and microphone recording needs `localhost` or HTTPS.

## Try it in two minutes

Open **AI Analysis**, choose the **Video** tab, pick `backend/tests/assets/pig_clip_25s.mp4`, leave the pen name, and click **Run AI analysis**. After about 20 seconds the Summary tab shows the tracked video, the activity budget and the alert level. For the full walkthrough and what to expect at each step see [`docs/TESTING_GUIDE.md`](docs/TESTING_GUIDE.md). For presenting it, see [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md) and [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md). The demo video itself (`demo/pig-video-pen-1min.mp4`, 234 MB) is not in git; ask the team for it.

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

`backend/.env.example` turns on the two real adapters (copy it to `backend/.env`):

```
PIGSENSE_VISION_ADAPTER=custom_models.vision_model   # detector + tracker + behaviour model + alert rules
PIGSENSE_AUDIO_ADAPTER=custom_models.audio_model     # EfficientNet-B0 valence model + spectrogram
```

An adapter implements `predict(path, media_type, pen_id, options)` and returns a JSON-serializable dict with `status`, `summary`, `detections`, `events`, `metrics`. The other settings in `.env.example` are explained next to each line: `PIGSENSE_DETECTOR_CONF` (detector threshold), `PIGSENSE_AUTO_SEED_BASELINE` (demo history for a new pen), `PIGSENSE_SOURCE_FPS` (only for footage whose file frame rate is wrong) and `PIGSENSE_SUMMARY_PROVIDER` (`dry_run`, `httpsms` or `twilio`).

## IoT cameras, alerts and safety

Saved local RTSP/HTTP IoT cameras require FFmpeg. Browser cameras require localhost or HTTPS. Notification settings are in `backend/.env.example`; email uses SMTP and SMS uses httpSMS (your own Android phone as the gateway) or Twilio. Credentials stay in the local `.env`; outbound messages use the configured services. Nothing is sent unless `PIGSENSE_SUMMARY_PROVIDER` is `httpsms` or `twilio` and someone clicks Send. Auto-send is OFF by default.

Local cameras are limited to private LAN addresses. Camera URLs (including embedded passwords) are saved **unencrypted** in `backend/data/cameras.json`; protect that file and do not expose the server to the internet. This prototype does not include authentication, at-rest encryption, verified alert delivery or medical diagnostics. Validate models and welfare rules against labeled farm observations and consult veterinarians for concerning signs.

## Verification

Automated tests (from the project root, using the virtual environment the start script created):

```
backend\.venv\Scripts\python.exe -m pip install pytest httpx
backend\.venv\Scripts\python.exe -m pytest -q
```

On macOS/Linux use `backend/.venv/bin/python`. The tests need the model files in `backend/models/`. They cover the API, the models' output contracts, video timing, the alert rules, the event summary and SMS delivery (dry run only), and the camera safeguards.

To confirm the real models and rules end to end (detection, tracking, behaviour, audio, fusion, alerts) with the server running, run `backend\.venv\Scripts\python.exe backend/scripts/smoke_test.py` (add `--base http://127.0.0.1:8001` for another port), or follow [`docs/TESTING_GUIDE.md`](docs/TESTING_GUIDE.md).

For implementation details, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md).
