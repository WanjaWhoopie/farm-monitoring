"""Test synthetic provenance, conservative interpretation, alert workflow and camera protections."""
import io
from fastapi.testclient import TestClient
from app.api import analysis as server
from app.core import storage
from app.main import app as fastapi_app
from app.api import monitoring


def fresh_client(tmp_path, monkeypatch):
    """Builds a test client with an empty temporary database and uploads folder, with no models connected."""
    monkeypatch.setattr(storage, 'DB_FILE', tmp_path / 'test.sqlite')
    monkeypatch.setattr(server, 'UPLOADS', tmp_path / 'uploads')
    server.UPLOADS.mkdir(exist_ok=True)
    storage.init_db()
    monitoring.setup(storage.db_connection, tmp_path)
    for name in (
        'PIGSENSE_VISION_ADAPTER','PIGSENSE_AUDIO_ADAPTER','PIGSENSE_VISION_MODEL',
        'PIGSENSE_AUTO_NOTIFY','PIGSENSE_SMTP_HOST','PIGSENSE_SMTP_FROM',
        'PIGSENSE_NOTIFY_EMAIL_TO','PIGSENSE_TWILIO_SID','PIGSENSE_TWILIO_TOKEN',
        'PIGSENSE_TWILIO_FROM','PIGSENSE_NOTIFY_SMS_TO',
    ):
        monkeypatch.delenv(name, raising=False)
    return TestClient(fastapi_app)


def test_demo_creates_labeled_alert_without_sending(tmp_path, monkeypatch):
    client=fresh_client(tmp_path, monkeypatch)
    normal=client.post('/api/demo/step',json={'step':0,'pen_id':'Demo Pen A'}).json()
    assert normal['simulation'] is True and normal['model_used'] is False
    assert normal['alert'] is None
    cough=client.post('/api/demo/step',json={'step':2,'pen_id':'Demo Pen A'}).json()
    assert cough['assessment']['kind']=='cough'
    alert_id=cough['alert']['id']
    assert cough['alert']['origin']=='demo'
    preview=client.get('/api/notifications/preview/'+alert_id).json()
    assert '[PIGSENSE DEMO' in preview['subject']
    assert 'NOT a real animal observation' in preview['email_body']
    assert client.get('/api/notifications/log').json()==[]
    result=client.post('/api/notifications/send/'+alert_id,json={'email':True,'sms':True}).json()
    assert result['is_demo_test'] is True
    assert result['results']['email']['status']=='not_configured'
    assert result['results']['sms']['status']=='not_configured'
    assert client.post('/api/alerts/'+alert_id+'/acknowledge').json()['acknowledged']==alert_id
    assert client.get('/api/alerts').json()[0]['acknowledged'] is True


def test_real_model_cough_alert_and_no_false_pig_health_claim(tmp_path, monkeypatch):
    client=fresh_client(tmp_path, monkeypatch)
    stub=tmp_path/'stub_cough.py'
    stub.write_text('def predict(path, media_type):\n    return {"status":"completed","summary":"Cough reported","events":[{"label":"cough","confidence":0.96}],"detections":[],"metrics":{}}\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv('PIGSENSE_AUDIO_ADAPTER','stub_cough')
    first=client.post('/api/analyze',data={'pen_id':'Barn A','media_type':'audio'},files={'file':('microphone.wav',io.BytesIO(b'test'), 'audio/wav')})
    assert first.status_code==201
    result=first.json()
    assert result['assessment']['kind']=='cough'
    assert result['alert']['origin']=='model'
    second=client.post('/api/analyze',data={'pen_id':'Barn A','media_type':'audio'},files={'file':('recording.wav',io.BytesIO(b'test'), 'audio/wav')})
    assert second.json()['alert']['id']==result['alert']['id']
    assert len(client.get('/api/alerts').json())==1
    plain=monitoring.guidance_for({'status':'completed','detections':[{'label':'pig','confidence':.99}], 'events':[]},'image')
    assert plain['level']=='unknown' and plain['kind']=='unassessed'
    assert monitoring.guidance_for({'status':'not_configured'}, 'image')['level']=='unknown'


def test_lan_camera_registration_and_reject_external_urls(tmp_path, monkeypatch):
    client=fresh_client(tmp_path, monkeypatch)
    created=client.post('/api/cameras',json={'name':'Barn 1','pen_id':'P1','url':'rtsp://user:secret@192.168.1.50:554/stream1'})
    assert created.status_code==201, created.text
    body=created.json()
    assert 'secret' not in str(body)
    listed=client.get('/api/cameras').json()['devices'][0]
    assert listed['protocol']=='rtsp' and listed['host']=='192.168.1.50'
    for url in ('https://example.com/video.mjpeg','http://127.0.0.1:8000/stream','file:///etc/passwd'):
        assert client.post('/api/cameras',json={'name':'evil','pen_id':'P1','url':url}).status_code==400
    assert client.delete('/api/cameras/'+body['id']).status_code==200
    assert client.get('/api/cameras').json()['devices']==[]


def test_explicit_demo_test_uses_providers_and_marks_test(tmp_path, monkeypatch):
    client=fresh_client(tmp_path, monkeypatch)
    generated=client.post('/api/demo/step',json={'step':3, 'pen_id':'DEMO'}).json()
    alert_id=generated['alert']['id']
    monkeypatch.setenv('PIGSENSE_SMTP_HOST','smtp.example.test')
    monkeypatch.setenv('PIGSENSE_SMTP_FROM','alert@example.test')
    monkeypatch.setenv('PIGSENSE_NOTIFY_EMAIL_TO','farmer@example.test')
    monkeypatch.setenv('PIGSENSE_TWILIO_SID','AC123456')
    monkeypatch.setenv('PIGSENSE_TWILIO_TOKEN','secret')
    monkeypatch.setenv('PIGSENSE_TWILIO_FROM','+15551234567')
    monkeypatch.setenv('PIGSENSE_NOTIFY_SMS_TO','+250700000000')
    sent=[]
    monkeypatch.setattr(monitoring,'_send_email',lambda subject,body: sent.append(('email',subject,body)))
    monkeypatch.setattr(monitoring,'_send_sms',lambda body: sent.append(('sms',body)))
    result=client.post('/api/notifications/send/'+alert_id,json={'email':True,'sms':True})
    assert result.status_code==200
    assert all(x['status']=='submitted' for x in result.json()['results'].values())
    assert len(sent)==2 and 'DEMO' in sent[0][1] and 'DEMO' in sent[1][1]
    assert len(client.get('/api/notifications/log').json())==2


def test_remote_ip_stream_not_registered_and_audio_url_checked(tmp_path, monkeypatch):
    client=fresh_client(tmp_path, monkeypatch)
    assert client.get('/api/cameras/00000000-0000-0000-0000-000000000000/audio-sample').status_code==404
    assert client.post('/api/cameras',json={'name':'Public','pen_id':'A','url':'rtsp://8.8.8.8/live'}).status_code==400
