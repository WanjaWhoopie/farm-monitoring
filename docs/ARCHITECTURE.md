# Architecture and data flow

```text
  PC webcam/microphone  IoT RTSP/HTTP camera  Media upload
             \             |              /
                      Frontend
          (browser, frontend/index.html)
                          |
                    HTTP /api/*
                          |
                  FastAPI backend
             /             |            \
    Model adapter       SQLite        FFmpeg bridge
       vision/audio    history/alerts   LAN cameras
           |                |
     Inference result   guidance rules
             \              /
                   farmer alerts
                          |
           explicitly configured SMTP/Twilio
```

**Portability:** normal launch uses one localhost Python process for the backend and frontend, no Node runtime needed. Frontend developers can optionally use Vite on port 5173 while the API runs on port 8000.

**Boundaries:** frontend does not hold Python models or service credentials; backend does not contain HTML templates. AI inference lives behind an adapter, and welfare guidance is based on explicitly reported model event labels. Live monitoring collects independent visual and audio samples but does **not** automatically infer multimodal diagnosis. The demo is pre-recorded documentary media with entirely scripted sample predictions.

**Production gap:** no authentication or roles, encrypted camera credentials, HTTPS reverse proxy, durable worker queue, data-retention policy, health-vetted alert rules, or verified delivery confirmations. Do not use the prototype as a sole animal-health decision-making mechanism.
