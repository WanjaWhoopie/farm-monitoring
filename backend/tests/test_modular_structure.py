"""No cartoon rendering or unlabelled AI results in the documentary demo."""
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app
from app.core.config import FRONTEND

def test_modular_frontend_assets_are_served():
    client=TestClient(app)
    assert client.get('/api/health').json()['status']=='ok'
    index=client.get('/')
    assert index.status_code==200
    assert 'demoFootage' in index.text
    assert 'SCRIPTED ANALYTICS' in index.text
    for asset in ['/static/css/style.css','/static/js/app.js','/static/js/monitoring.js','/static/media/demo-fallback.jpg']:
        response=client.get(asset)
        assert response.status_code==200 and len(response.content)>100

def test_no_fake_cartoons_or_generated_health_claim():
    index=(FRONTEND/'index.html').read_text(encoding='utf-8')
    script=(FRONTEND/'public/static/js/monitoring.js').read_text(encoding='utf-8')
    assert 'demoCanvas' not in index
    assert 'drawPig(' not in script
    assert 'SIMULATED' in index
    assert 'not observations or AI inference from that footage' in index
    assert 'AI-GENERATED STILL' in script
