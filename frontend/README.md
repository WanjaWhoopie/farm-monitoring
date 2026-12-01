# PigSense frontend

This is an independent browser UI. No AI models or notification credentials live here.

- Entry: `index.html`
- Global layout and responsive design: `public/static/css/style.css`
- Navigation, uploads, history, result rendering: `public/static/js/app.js`
- Documentary/demo playback, webcams/microphones, IP-camera controls, alerts: `public/static/js/monitoring.js`
- Static media and licensing: `public/static/media/README.md`

## Run the frontend for development

From the `frontend` directory:

```sh
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` requests to the separately running FastAPI backend at `http://127.0.0.1:8000`.

`npm run build` generates `dist`. For a simple portable launch you do **not** need Node: the Python backend serves this frontend directly.

## Real footage demo

The bundled `demo-fallback.jpg` is photorealistic but AI-generated. It is only an offline fallback. Online, the demo requests **genuine documentary pig footage** from Wikimedia Commons; you can cache a smaller copy using `python scripts/download_demo_media.py` from the project root. You can also click **Use my farm video** and select any local video file. That local video is played directly in the browser and is not uploaded by this control.

Demo statistics, welfare suggestions, and alerts are *scripted examples*, not AI output derived from the video. Use the AI Analysis or Live monitoring page to run actual connected model inference.
