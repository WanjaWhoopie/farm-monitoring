"""Builds the web application: connects the routes and serves the web page.

Importing this module creates `app`, which the server (uvicorn) runs. It attaches the three groups of
routes (analysis, monitoring and summary), serves the page and its scripts from the `frontend`
folder, and prepares the database. The page is always revalidated so a new script is never paired
with an old page.
"""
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
    """Serves the frontend's files but asks the browser to check for updates on every load.

    The check is cheap (the server answers "not modified" when nothing changed) and it stops a browser
    from running an old script against a new page.
    """
    async def get_response(self, path, scope):
        """Returns the file for `path` with a `Cache-Control: no-cache` header added."""
        response = await super().get_response(path, scope)
        response.headers['Cache-Control'] = 'no-cache'
        return response

app.mount('/static', RevalidatedStatic(directory=STATIC), name='frontend-static')

@app.get('/', include_in_schema=False)
def home():
    """Serves the single web page of the app."""
    # Always revalidate the page: a cached index.html paired with newer JavaScript breaks the UI.
    return FileResponse(INDEX, headers={'Cache-Control': 'no-cache'})

@app.get('/api/health')
def health():
    """Tells a monitor that the server is running."""
    return {'status': 'ok', 'service': 'pigsense-api'}

init_db()
monitoring.setup(db_connection, DATA)
