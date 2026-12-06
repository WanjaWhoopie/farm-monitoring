# PigSense frontend

This is an independent browser UI. No AI models or notification credentials live here.

- Entry: `index.html`
- Global layout and responsive design: `public/static/css/style.css`
- Navigation, uploads, history, result rendering: `public/static/js/app.js`
- Live camera / microphone monitoring and Farmer alerts: `public/static/js/monitoring.js`
- Static media and licensing: `public/static/media/README.md`

## Run the frontend for development

From the `frontend` directory:

```sh
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api` requests to the separately running FastAPI backend at `http://127.0.0.1:8000`.

`npm run build` generates `dist`. For a simple portable launch you do **not** need Node: the Python backend serves this frontend directly.

## Recording from a camera or microphone

AI Analysis records from the camera (Video tab) or microphone (Audio tab) and sends the recording through the same path as an upload. The Live page records the camera in clips the same way. There is no scripted demo data.
