"""The frontend is served, and it contains no scripted demo pages or generated imagery."""
from fastapi.testclient import TestClient
from app.main import app
from app.core.config import FRONTEND


def test_modular_frontend_assets_are_served():
    client = TestClient(app)
    assert client.get('/api/health').json()['status'] == 'ok'
    index = client.get('/')
    assert index.status_code == 200
    assert index.headers['cache-control'] == 'no-cache'   # a stale page must never pair with newer JavaScript
    for asset in ['/static/css/style.css', '/static/js/app.js', '/static/js/monitoring.js']:
        response = client.get(asset)
        assert response.status_code == 200 and len(response.content) > 100
        assert response.headers['cache-control'] == 'no-cache'


def test_no_scripted_demo_or_generated_imagery_in_the_app():
    index = (FRONTEND / 'index.html').read_text(encoding='utf-8')
    scripts = [(FRONTEND / f'public/static/js/{n}.js').read_text(encoding='utf-8') for n in ('app', 'monitoring')]
    for gone in ('demoFootage', 'SCRIPTED', 'page-demo', 'demo-fallback', 'real-pigs', 'drawPig(', 'demoCanvas'):
        assert gone not in index and not any(gone in s for s in scripts), gone
    assert not (FRONTEND / 'public/static/media/demo-fallback.jpg').exists()


def test_camera_and_microphone_recording_use_the_upload_path():
    """Recordings become a selected file and go through Run AI analysis (/api/analyze), nothing separate."""
    index = (FRONTEND / 'index.html').read_text(encoding='utf-8')
    app_js = (FRONTEND / 'public/static/js/app.js').read_text(encoding='utf-8')
    assert 'id="camBtn"' in index and 'id="recordBtn"' in index
    assert "selectFile(file)" in app_js and "/api/analyze" in app_js
    assert "noiseSuppression:false" in app_js   # animal sounds must not be filtered like a voice


def test_live_page_is_kept_and_records_clips_for_the_upload_analysis():
    """Real-time monitoring: the camera is recorded in clips and each clip goes through /api/analyze (the upload path)."""
    index = (FRONTEND / 'index.html').read_text(encoding='utf-8')
    monitoring = (FRONTEND / 'public/static/js/monitoring.js').read_text(encoding='utf-8')
    app_js = (FRONTEND / 'public/static/js/app.js').read_text(encoding='utf-8')
    assert 'id="page-live"' in index and 'data-page="live"' in index and 'id="liveClipLen"' in index
    assert "inferenceFile(file,'video')" in monitoring and "/api/analyze" in monitoring
    assert 'window.PigSenseUI' in app_js            # same tracking / budget / summary panels as AI Analysis


def test_video_and_sound_can_be_chosen_together_and_land_in_one_summary(tmp_path, monkeypatch):
    from pathlib import Path
    from custom_models import _fusion, audio_model, vision_model
    index = (FRONTEND / 'index.html').read_text(encoding='utf-8')
    app_js = (FRONTEND / 'public/static/js/app.js').read_text(encoding='utf-8')
    assert 'id="pairAudioInput"' in index and 'state.pairAudio' in app_js and 'analyseSound(sound,pen)' in app_js

    monkeypatch.setattr(_fusion, 'DATA', tmp_path)
    assets = Path(__file__).parent / 'assets'
    vision_model.predict(assets / 'pig_clip_25s.mp4', 'video', pen_id='Pair Pen')
    sound = audio_model.predict(assets / 'pig_call.wav', 'audio', pen_id='Pair Pen')
    message = sound['event_summary']['message']
    assert 'Pigs seen' in message and 'Activity:' in message and '1 call(s)' in message
    spec = sound['spectrogram']                     # the picture the model scored, for the page to draw
    import base64
    assert (spec['rows'], spec['cols']) == (64, 101) and spec['seconds'] == 1.0 and spec['clip_seconds'] > 0
    assert len(base64.b64decode(spec['data'])) == 64 * 101
    assert 'spectrogramPanel' in app_js and 'class="result-tabs"' in app_js
