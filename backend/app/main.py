"""FastAPI application wiring. The frontend is a standalone project."""
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.core.config import FRONTEND, DATA
from app.core.storage import db_connection, init_db
from app.api import analysis, monitoring, summary

app = FastAPI(title='PigSense API', version='2.0.0', docs_url='/api/docs', openapi_url='/api/openapi.json')
app.include_router(analysis.router)
app.include_router(monitoring.router)
app.include_router(summary.router)

# Vite's compiled dist is optional. The backend can directly serve frontend/public
# for a simple Python-only portable launch.
FRONTEND_DIST = FRONTEND / 'dist'
STATIC = FRONTEND_DIST / 'static' if (FRONTEND_DIST / 'static').exists() else FRONTEND / 'public' / 'static'
INDEX = FRONTEND_DIST / 'index.html' if (FRONTEND_DIST / 'index.html').is_file() else FRONTEND / 'index.html'
class RevalidatedStatic(StaticFiles):
    """Static files are revalidated on every load (cheap 304s), so an updated script is never paired with an old page."""
    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers['Cache-Control'] = 'no-cache'
        return response

app.mount('/static', RevalidatedStatic(directory=STATIC), name='frontend-static')

@app.get('/', include_in_schema=False)
def home():
    # Always revalidate the page: a cached index.html paired with newer JavaScript breaks the UI.
    return FileResponse(INDEX, headers={'Cache-Control': 'no-cache'})

@app.get('/api/health')
def health():
    return {'status': 'ok', 'service': 'pigsense-api'}

init_db()
monitoring.setup(db_connection, DATA)
