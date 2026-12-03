(() => {
  'use strict';
  // Farmer alerts page: the inbox of alerts raised by the models and fusion rules, message preview, acknowledge, and the
  // manual email/SMS send. (The scripted farm demo was removed.)
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];
  const escape = x => String(x ?? '').replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let selectedAlert = null, lastAlerts = [];

  async function api(path, options={}) {
    const r=await fetch(path,options);
    let j;try{j=await r.json()}catch{j={detail:r.statusText}}
    if(!r.ok)throw new Error(typeof j.detail==='string'?j.detail:'Request failed');
    return j;
  }
  const post = (path, obj) => api(path, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(obj)});
  function note(msg) {
    const el=$('#toast'); el.textContent=msg;el.classList.add('visible');clearTimeout(window.pigsenseMessageTimer);
    window.pigsenseMessageTimer=setTimeout(()=>el.classList.remove('visible'),4300);
  }

  // Alerts are traced to a real model adapter (origin "model").
  async function loadAlerts(targetId=null){
    try{
      lastAlerts=await api('/api/alerts');
      $('#alertList').innerHTML=lastAlerts.length?lastAlerts.map(a=>`<button class="alert-item ${selectedAlert===a.id?'selected':''}" data-alert="${escape(a.id)}"><span class="alert-symbol">${a.acknowledged?'✓':'!'}</span><span class="alert-main"><strong>${escape(a.title)}</strong><small>${escape(a.pen_id)} · ${escape(new Date(a.created_at).toLocaleString())}</small><small>${a.origin==='demo'?'SIMULATED — TEST DATA':'MODEL OUTPUT — INSPECTION REQUIRED'} ${a.acknowledged?'· Acknowledged':''}</small></span><span class="alert-mini-badge">${escape(a.level)}</span></button>`).join(''):'<div class="empty-activity">No alerts yet. A rule that fires on an upload or a recording appears here.</div>';
      if(targetId || selectedAlert){const match=lastAlerts.find(a=>a.id===(targetId||selectedAlert));if(match)await openAlert(match.id)}
      const settings=await api('/api/notifications/config');
      for(const [name,id] of [['email','#emailProvider'],['sms','#smsProvider']]){
        $(id).textContent=settings[name+'_ready']?'Configured':'Not configured';
        $(id).className='status status-'+(settings[name+'_ready']?'ready':'warning');
      }
      $('#autoNotifyState').textContent=settings.auto_enabled?'Automatic notifications enabled for new real-model inspection alerts.':'Automatic sending is OFF. You can preview and manually send messages after configuring providers.';
      $('#alertSendHint').textContent=(!settings.email_ready&&!settings.sms_ready)?'No email/SMS provider configured yet. Add credentials in your local .env file.':'Sending requires your explicit click. Provider submission does not guarantee delivery.';
    }catch(err){note('Could not load alerts: '+err.message)}
  }
  async function openAlert(id){
    selectedAlert=id;const a=lastAlerts.find(x=>x.id===id);if(!a)return;
    $$('.alert-item').forEach(el=>el.classList.toggle('selected',el.dataset.alert===id));
    const preview=await api('/api/notifications/preview/'+encodeURIComponent(id));
    const cont=$('#alertPreview');cont.innerHTML='';
    const heading=document.createElement('h4');heading.textContent=preview.subject;heading.style.margin='0 0 12px';heading.style.fontSize='13px';cont.appendChild(heading);
    const body=document.createElement('div');body.className='alert-preview-content';body.textContent=preview.email_body;cont.appendChild(body);
    const acknowledge=document.createElement('button');acknowledge.className='btn btn-outline full';acknowledge.style.marginTop='10px';acknowledge.textContent=a.acknowledged?'✓ Already acknowledged':'✓ Mark reviewed / acknowledged';
    acknowledge.disabled=a.acknowledged;
    acknowledge.addEventListener('click',async()=>{try{await post('/api/alerts/'+encodeURIComponent(id)+'/acknowledge',{});note('Alert acknowledged.');loadAlerts(id)}catch(err){note(err.message)}});
    cont.appendChild(acknowledge);
    $('#notifyActions').classList.remove('hidden');
    $('#alertSend').textContent=a.origin==='demo'?'Send DEMO TEST notification':'Send farmer notification';
  }
  $('#alertList').addEventListener('click',e=>{const id=e.target.closest('[data-alert]')?.dataset.alert;if(id)openAlert(id).catch(err=>note(err.message))});
  $('#alertRefresh').addEventListener('click',()=>loadAlerts());
  $('#alertSend').addEventListener('click',async()=>{
    if(!selectedAlert)return;
    const chosen={email:$('#notifyEmail').checked,sms:$('#notifySms').checked};
    if(!chosen.email&&!chosen.sms){note('Select email or SMS.');return}
    const a=lastAlerts.find(x=>x.id===selectedAlert);
    const wording=a?.origin==='demo'?'Send a clearly labeled DEMO TEST notification to your configured contact(s)?':'Send this real-model screening alert to your configured contact(s)?';
    if(!confirm(wording))return;
    $('#alertSend').disabled=true;
    try{
      const result=await post('/api/notifications/send/'+encodeURIComponent(selectedAlert),chosen);
      const statuses=Object.entries(result.results).map(([channel,r])=>`${channel}: ${r.status}`);
      note(statuses.join(' · '));await loadAlerts(selectedAlert);
    }catch(err){note('Notification failed: '+err.message)}finally{$('#alertSend').disabled=false}
  });

  // Hook for the original router: load the inbox whenever the page is opened.
  document.querySelectorAll('[data-page="alerts"]').forEach(button=>button.addEventListener('click',()=>loadAlerts()));
  document.querySelectorAll('[data-go="alerts"]').forEach(button=>button.addEventListener('click',()=>loadAlerts()));

  // ---- Live monitoring page: browser webcam / IP camera / microphone.
  const clock = () => new Date().toLocaleTimeString();
  const adviceHtml = a => `<ol class="advice-list">${(a?.actions||[]).map(x=>`<li>${escape(x)}</li>`).join('')}</ol>`;
  const stateText=a=>a?.level==='inspect'?'Inspect pen':a?.level==='observe'?'Watch / inspect':a?.level==='normal'?'Routine':'Awaiting model';
  const badgeHtml=(a)=>`<span class="status status-${a?.level==='inspect'?'error':a?.level==='observe'?'warning':a?.level==='normal'?'ready':'muted'}">${escape(stateText(a))}</span>`;
  let modelStatus = {vision:{status:'not_configured'}, audio:{status:'not_configured'}};
  let liveStream=null, liveCamTimer=null, liveFrameBusy=false, liveSource=null, micStream=null;
  let micRecorder=null, micTimer=null, micCtx=null, micAnalyser=null, micAnimation=null, micActive=false, micSegmentBusy=false;
  let cameraInventory=[];
  async function refreshModelStatus(){try{modelStatus=await api('/api/status');$('#liveModelBadge').textContent=[modelStatus.vision.status==='ready'?'Vision connected':'Vision not connected',modelStatus.audio.status==='ready'?'Audio connected':'Audio not connected'].join(' · ');$('#liveModelBadge').className=`status status-${modelStatus.vision.status==='ready'||modelStatus.audio.status==='ready'?'ready':'warning'}`;}catch{}}
  setInterval(()=>{if($('#page-live')&&!$('#page-live').classList.contains('hidden'))refreshModelStatus()}, 25000);
  setInterval(()=>{$('#liveClock').textContent=clock()},1000);
  // Connect browsers to real hardware; inference is a separate, model-gated step.
  async function listCameras(){
    try{
      const data=await api('/api/cameras');cameraInventory=data.devices;
      const select=$('#cameraSource'), chosen=select.value;
      select.innerHTML='<option value="webcam">Computer / USB camera</option>'+cameraInventory.map(c=>`<option value="${escape(c.id)}">${escape(c.name)} — ${escape(c.pen_id)} (${escape(c.protocol)})</option>`).join('');
      if([...select.options].some(x=>x.value===chosen))select.value=chosen;
      $('#cameraList').innerHTML=cameraInventory.length?cameraInventory.map(c=>`<div class="camera-device"><span><strong>${escape(c.name)}</strong><small>${escape(c.host)} · ${escape(c.pen_id)} · ${escape(c.protocol)}</small></span><button type="button" data-camera-delete="${escape(c.id)}" title="Remove camera">×</button></div>`).join(''):'<div class="microcopy">No IP cameras saved.</div>';
      if(!data.ffmpeg_installed)$('#cameraList').insertAdjacentHTML('afterbegin','<div class="hint-strip">FFmpeg not found. IP camera streams will need FFmpeg installed.</div>');
      $('#pcCameraSelect').disabled=select.value!=='webcam';
    }catch(err){note('Camera setup error: '+err.message)}
  }
  async function enumeratePcCameras(){
    if(!navigator.mediaDevices?.enumerateDevices)return;
    const devices=await navigator.mediaDevices.enumerateDevices();
    const opts=devices.filter(d=>d.kind==='videoinput');
    $('#pcCameraSelect').innerHTML='<option value="">Default camera</option>'+opts.map((d,i)=>`<option value="${escape(d.deviceId)}">${escape(d.label || `Camera ${i+1}`)}</option>`).join('');
  }
  $('#cameraSource').addEventListener('change',()=>{$('#pcCameraSelect').disabled=$('#cameraSource').value!=='webcam'});
  $('#addCameraForm').addEventListener('submit',async e=>{
    e.preventDefault();try{
      await post('/api/cameras',{name:$('#iotName').value,url:$('#iotUrl').value,pen_id:$('#iotPen').value});
      $('#iotName').value='';$('#iotUrl').value='';await listCameras();note('Local camera added. Choose it from Camera source.');
    }catch(err){note('Could not add camera: '+err.message)}
  });
  $('#cameraList').addEventListener('click',async e=>{
    const id=e.target.closest('button')?.dataset.cameraDelete;if(!id)return;
    if(!confirm('Remove this camera from PigSense?'))return;
    if(liveSource===id)stopCamera();
    try{await api('/api/cameras/'+encodeURIComponent(id),{method:'DELETE'});await listCameras()}catch(err){note('Removal failed: '+err.message)}
  });
  function stopCamera(){
    stopLiveClips();
    clearInterval(liveCamTimer);liveCamTimer=null;
    liveStream?.getTracks().forEach(t=>t.stop());liveStream=null;
    const video=$('#liveVideo');video.pause();video.srcObject=null;video.classList.add('hidden');
    const img=$('#ipCameraFrame');img.src='';img.classList.add('hidden');liveSource=null;
    $('#cameraOffline').classList.remove('hidden');$('#cameraStart').disabled=false;$('#cameraStop').disabled=true;
    $('#liveSnapshot').disabled=true;$('#liveClipNow').disabled=true;$('#iotAudioSample').disabled=true;$('#liveTag').textContent='◉ CAMERA OFFLINE';
  }
  async function startCamera(){
    stopCamera();const source=$('#cameraSource').value;
    if(source==='webcam'){
      if(!navigator.mediaDevices?.getUserMedia){note('Your browser requires localhost or HTTPS for webcam access.');return}
      try{
        const id=$('#pcCameraSelect').value;
        liveStream=await navigator.mediaDevices.getUserMedia({video:id?{deviceId:{exact:id}}:{width:{ideal:1280},height:{ideal:720}},audio:false});
        const video=$('#liveVideo');video.srcObject=liveStream;video.classList.remove('hidden');await video.play();
        await enumeratePcCameras();liveSource='webcam';
      }catch(err){note('Could not access camera: '+err.message);stopCamera();return}
    }else{
      const c=cameraInventory.find(x=>x.id===source);if(!c){note('Camera not found');return}
      if(!c.ready){note('Install FFmpeg to view this camera. See the README.');return}
      const img=$('#ipCameraFrame');img.src='/api/cameras/'+encodeURIComponent(source)+'/stream?ts='+Date.now();img.classList.remove('hidden');
      img.onerror=()=>note('Camera stream unavailable. Check its URL and network connection.');
      liveSource=source;$('#livePen').value=c.pen_id;
    }
    $('#cameraOffline').classList.add('hidden');$('#cameraStart').disabled=true;$('#cameraStop').disabled=false;
    $('#liveSnapshot').disabled=false;$('#iotAudioSample').disabled=liveSource==='webcam';$('#liveTag').textContent='● LIVE CAMERA · '+(liveSource==='webcam'?'PC / USB':'IP / IOT');
    if(modelStatus.vision.status!=='ready')note('Live preview active. No vision AI model is connected.');
    $('#liveClipNow').disabled=false;
    if($('#liveAuto').checked&&modelStatus.vision.status==='ready')startLiveClips();
  }
  $('#cameraStart').addEventListener('click',startCamera);
  $('#cameraStop').addEventListener('click',stopCamera);
  async function imageFileFromCamera(){
    const element=liveSource==='webcam'?$('#liveVideo'):$('#ipCameraFrame');
    const w=liveSource==='webcam'?element.videoWidth:element.naturalWidth;
    const h=liveSource==='webcam'?element.videoHeight:element.naturalHeight;
    if(!w||!h)throw new Error('Camera has no frame ready. Try again in a moment.');
    const canvas=document.createElement('canvas');canvas.width=Math.min(960,w);canvas.height=Math.round(h*canvas.width/w);
    canvas.getContext('2d').drawImage(element,0,0,canvas.width,canvas.height);
    const blob=await new Promise((resolve,reject)=>canvas.toBlob(b=>b?resolve(b):reject(new Error('Could not capture camera frame')),'image/jpeg',.82));
    return new File([blob],`camera-${Date.now()}.jpg`,{type:'image/jpeg'});
  }
  async function inferenceFile(file, type){
    const form=new FormData();form.append('file',file);form.append('media_type',type);form.append('pen_id',$('#livePen').value.trim()||'Pen 01');
    return api('/api/analyze',{method:'POST',body:form});
  }
  function showLiveResult(data, type){
    if(type==='audio'){showLiveAudio(data);return}
    const a=data.assessment;
    const origin=type==='audio'?'Microphone':'Camera';
    $('#liveResult').innerHTML=badgeHtml(a,false)+`<h4>${escape(a.title)}</h4><p>${escape(a.reason)}</p>`+
      `<div class="microcopy">${escape(origin)} · ${new Date().toLocaleTimeString()} · ${data.status==='completed'?'AI model response':'No model prediction'}</div>`+
      (data.status==='completed'?adviceHtml(a):'<div class="hint-strip">Connect the corresponding model to produce state assessments.</div>');
  }
  async function snapshotAndInfer(manual){
    if(!liveSource||liveFrameBusy)return;
    if(!manual && modelStatus.vision.status!=='ready')return;
    liveFrameBusy=true;$('#liveSnapshot').disabled=true;
    try{
      const file=await imageFileFromCamera();const data=await inferenceFile(file,'image');showLiveResult(data,'vision');
      if(data.alert)note('Inspection alert created. Review Farmer alerts.');
      else if(manual)note(data.status==='completed'?'Camera frame analyzed.':'Frame saved. No compatible vision model connected.');
    }catch(err){note('Camera inference failed: '+err.message)}
    finally{liveFrameBusy=false;$('#liveSnapshot').disabled=!liveSource}
  }
  $('#liveSnapshot').addEventListener('click',()=>snapshotAndInfer(true));

  // ---- Live clips: the camera is recorded in back-to-back clips and each clip goes through exactly the same analysis as an
  // upload (detect, track, behaviour, activity budget, fusion rules, event summary). The microphone's clips (below) go to the
  // same pen, so a clip and a sound heard in the same moment fuse into one window.
  const UI=()=>window.PigSenseUI;
  const live={recorder:null,timer:null,tick:null,start:0,len:15,running:false,once:false,discard:false,busy:false,pending:null,url:null,ipCanvas:null,ipTimer:null,count:0,skipped:0};
  const mmss=s=>`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,'0')}`;
  const liveIdleTag=()=>'● LIVE CAMERA · '+(liveSource==='webcam'?'PC / USB':'IP / IOT');
  function liveCaptureStream(){
    if(liveSource==='webcam')return liveStream;
    const img=$('#ipCameraFrame');if(!img.naturalWidth)return null;   // an IP camera arrives as pictures: draw them and record the canvas
    if(!live.ipCanvas){live.ipCanvas=document.createElement('canvas');live.ipTimer=setInterval(()=>{const c=live.ipCanvas,i=$('#ipCameraFrame');if(!c||!i.naturalWidth)return;c.width=i.naturalWidth;c.height=i.naturalHeight;c.getContext('2d').drawImage(i,0,0)},100);}
    return live.ipCanvas.captureStream(10);
  }
  function startLiveClips(){
    if(live.running||!liveSource)return;
    if(!window.MediaRecorder){note('This browser cannot record the camera. Use AI Analysis and upload a video.');return}
    live.running=true;live.once=false;recordLiveClip();
  }
  function stopLiveClips(){
    live.running=false;live.once=false;clearTimeout(live.timer);clearInterval(live.tick);live.timer=live.tick=null;
    clearInterval(live.ipTimer);live.ipTimer=null;live.ipCanvas=null;
    if(live.recorder&&live.recorder.state==='recording'){live.discard=true;live.recorder.stop();}
    live.pending=null;
  }
  function recordLiveClip(){
    if(!live.running||!liveSource||live.recorder)return;
    const stream=liveCaptureStream();if(!stream){setTimeout(recordLiveClip,500);return}
    const mime=['video/webm;codecs=vp9','video/webm;codecs=vp8','video/webm'].find(t=>MediaRecorder.isTypeSupported(t));
    if(!mime){note('This browser cannot record WebM video.');live.running=false;return}
    const chunks=[];live.len=Number($('#liveClipLen').value)||15;live.discard=false;
    const rec=live.recorder=new MediaRecorder(new MediaStream(stream.getVideoTracks()),{mimeType:mime,videoBitsPerSecond:2500000});
    rec.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
    rec.onstop=()=>{
      clearInterval(live.tick);clearTimeout(live.timer);live.recorder=null;const keep=!live.discard&&chunks.length;
      const again=live.running&&!live.once;if(live.once){live.once=false;live.running=false}
      if(liveSource&&!again)$('#liveTag').textContent=liveIdleTag();
      if(again)recordLiveClip();                        // the next clip starts at once; analysis runs alongside it
      if(keep)queueLiveClip(new File(chunks,`live-${Date.now()}.webm`,{type:'video/webm'}));
    };
    live.start=Date.now();
    try{rec.start(1000)}catch(err){live.recorder=null;live.running=false;note('Could not record the camera: '+err.message);return}
    live.tick=setInterval(()=>{$('#liveTag').textContent=`● LIVE · RECORDING CLIP ${mmss((Date.now()-live.start)/1000)} / ${mmss(live.len)}`},500);
    live.timer=setTimeout(()=>{if(rec.state==='recording')rec.stop()},live.len*1000);
  }
  function queueLiveClip(file){
    if(live.busy){if(live.pending)live.skipped++;live.pending=file;return}   // analysis is slower than recording: keep only the newest waiting clip
    analyseLiveClip(file);
  }
  async function analyseLiveClip(file){
    live.busy=true;
    try{
      const data=await inferenceFile(file,'video');live.count++;renderLiveClip(file,data);
      if(data.alert)note('Inspection alert created. Review Farmer alerts.');
    }catch(err){note('Clip analysis failed: '+err.message)}
    finally{live.busy=false;if(live.pending){const f=live.pending;live.pending=null;analyseLiveClip(f)}}
  }
  function renderLiveClip(file,data){
    const U=UI(),r=data.result||{},m=r.metrics||{};
    if(live.url)URL.revokeObjectURL(live.url);live.url=URL.createObjectURL(file);
    const ok=r.status==='completed';
    $('#liveResult').innerHTML=`<span class="status status-${ok?'ready':'warning'}">${ok?'Clip analysed':'Not analysed'} · ${new Date().toLocaleTimeString()}</span>
      <div class="result-title">${escape(r.summary||r.message||'No result')}</div>
      <div class="microcopy">Clip ${live.count}${live.skipped?` · ${live.skipped} skipped while a clip was still being analysed`:''}. Play it to see the tracked pigs.</div>
      <div class="image-wrap" style="margin:8px 0"><video class="preview-media" controls muted playsinline src="${live.url}"></video><canvas class="bbox-canvas"></canvas></div>
      ${U.fusionPanel(m)}${U.summaryPanel(r.event_summary)}${U.budgetPanel(m.budget)}${U.tracksPanel((m.tracks||[]).slice(0,8))}`;
    const video=$('#liveResult video');
    video.addEventListener('loadedmetadata',()=>{if(video.duration===Infinity){video.currentTime=1e101;video.addEventListener('timeupdate',()=>{video.currentTime=0},{once:true})}});
    U.attachTrackOverlay(video,$('#liveResult canvas'),r.detections);
    U.hydrateSummaryProvider();
  }
  // A sound heard through the microphone: its valence, and the event summary that now holds both video and sound.
  function showLiveAudio(data){
    const U=UI(),r=data.result||{},m=r.metrics||{};
    const ok=r.status==='completed';
    $('#liveAudio').innerHTML=`<div class="sound-strip"><strong>Sound ${new Date().toLocaleTimeString()}</strong><br>${escape(ok?(r.summary||'Analysed'):(r.message||r.summary||'No model prediction'))}</div>`;
    const card=$('#liveResult .summary-card'),rule=$('#liveResult .rule-strip');
    if(ok&&r.event_summary&&U){if(card)card.outerHTML=U.summaryPanel(r.event_summary);if(rule&&U.fusionPanel(m))rule.outerHTML=U.fusionPanel(m);U.hydrateSummaryProvider()}
  }
  $('#liveClipNow').addEventListener('click',()=>{
    if(!liveSource)return;
    if(live.recorder?.state==='recording'){live.recorder.stop();return}   // finish the clip being recorded now
    live.once=!live.running;live.running=true;recordLiveClip();
  });
  $('#liveAuto').addEventListener('change',()=>{
    if(!liveSource)return;
    if($('#liveAuto').checked&&modelStatus.vision.status==='ready')startLiveClips();
    else{live.running=false;if(!live.recorder)$('#liveTag').textContent=liveIdleTag()}
  });

  $('#iotAudioSample').addEventListener('click',async()=>{
    if(!liveSource || liveSource==='webcam')return;
    $('#iotAudioSample').disabled=true;$('#iotAudioSample').textContent='◎ Capturing 7 seconds...';
    try{
      const response=await fetch('/api/cameras/'+encodeURIComponent(liveSource)+'/audio-sample');
      if(!response.ok){const detail=await response.json();throw new Error(detail.detail||'Camera audio unavailable')}
      const recording=await response.blob();
      const audio=new File([recording],`iot-camera-audio-${Date.now()}.wav`,{type:'audio/wav'});
      const data=await inferenceFile(audio,'audio');showLiveResult(data,'audio');
      note(data.status==='completed'?'IP camera audio analyzed.':'IP camera audio saved. No audio AI model connected.');
    }catch(err){note('IP camera audio: '+err.message)}
    finally{$('#iotAudioSample').disabled=!liveSource||liveSource==='webcam';$('#iotAudioSample').textContent='◎ Capture IP camera audio (7s)'}
  });

  function drawMicWave(){
    const canvas=$('#micWave'),c=canvas.getContext('2d'),w=canvas.width,h=canvas.height;c.fillStyle='#edf7f1';c.fillRect(0,0,w,h);
    c.strokeStyle='#3a9773';c.lineWidth=2;c.beginPath();
    const data=new Uint8Array(micAnalyser?.frequencyBinCount||128);
    if(micAnalyser)micAnalyser.getByteTimeDomainData(data);else data.fill(128);
    for(let i=0;i<data.length;i++){const x=i/(data.length-1)*w;const y=h/2+(data[i]-128)/128*(h*.75);if(!i)c.moveTo(x,y);else c.lineTo(x,y)}
    c.stroke();micAnimation=requestAnimationFrame(drawMicWave);
  }
  function audioRecordingCycle(){
    if(!micActive || modelStatus.audio.status!=='ready'||micRecorder)return;
    const mime=MediaRecorder.isTypeSupported('audio/webm')?'audio/webm':MediaRecorder.isTypeSupported('audio/ogg')?'audio/ogg':'';
    if(!mime){note('Live audio requires WebM or OGG recording support in this browser.');return}
    const chunks=[], recorder=new MediaRecorder(micStream,{mimeType:mime});micRecorder=recorder;
    recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)};
    recorder.onstop=async()=>{
      micRecorder=null;if(!micActive)return;
      const file=new File(chunks,`microphone-${Date.now()}.${mime.includes('ogg')?'ogg':'webm'}`,{type:mime});
      try{
        micSegmentBusy=true;const result=await inferenceFile(file,'audio');showLiveResult(result,'audio');
        if(result.alert)note('Audio inspection alert created. Review Farmer alerts.');
      }catch(err){note('Audio inference failed: '+err.message)}finally{micSegmentBusy=false}
      if(micActive)audioRecordingCycle();
    };
    recorder.start();micTimer=setTimeout(()=>{if(recorder.state==='recording')recorder.stop()},7000);
  }
  async function startMic(){
    if(!navigator.mediaDevices?.getUserMedia){note('Microphone requires localhost or HTTPS.');return}
    try{
      // Voice processing off: noise suppression and auto-gain are meant for speech and would flatten animal sounds.
      micStream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
      micCtx=new (window.AudioContext||window.webkitAudioContext)();
      const src=micCtx.createMediaStreamSource(micStream);micAnalyser=micCtx.createAnalyser();micAnalyser.fftSize=256;src.connect(micAnalyser);
      micActive=true;$('#micStart').disabled=true;$('#micStop').disabled=false;
      $('#micStatus').textContent=modelStatus.audio.status==='ready'?'Live AI listening':'Mic preview only';
      $('#micStatus').className='status status-'+(modelStatus.audio.status==='ready'?'ready':'warning');
      drawMicWave();
      if(modelStatus.audio.status==='ready'&&window.MediaRecorder)audioRecordingCycle();
      else note('Microphone active. Connect audio AI to analyze sound.');
    }catch(err){note('Microphone access denied/unavailable: '+err.message);stopMic()}
  }
  function stopMic(){
    micActive=false;clearTimeout(micTimer);
    if(micRecorder&&micRecorder.state==='recording')micRecorder.stop();micRecorder=null;
    micStream?.getTracks().forEach(t=>t.stop());micStream=null;
    micCtx?.close().catch(()=>{});micCtx=null;micAnalyser=null;
    cancelAnimationFrame(micAnimation);micAnimation=null;drawMicWave();cancelAnimationFrame(micAnimation);micAnimation=null;
    $('#micStart').disabled=false;$('#micStop').disabled=true;
    $('#micStatus').textContent='Stopped';$('#micStatus').className='status status-muted';
  }
  $('#micStart').addEventListener('click',startMic);
  $('#micStop').addEventListener('click',stopMic);

  document.querySelectorAll('[data-page="live"]').forEach(button=>button.addEventListener('click',()=>{refreshModelStatus();listCameras();enumeratePcCameras().catch(()=>{})}));
  document.querySelectorAll('[data-go="live"]').forEach(button=>button.addEventListener('click',()=>{refreshModelStatus();listCameras()}));
  // Stop media when the tab becomes hidden to avoid unattended sensing or recording.
  document.addEventListener('visibilitychange',()=>{if(document.hidden){if(micActive)stopMic();if(liveSource)stopCamera();}});
  window.addEventListener('beforeunload',()=>{stopCamera();stopMic()});
  refreshModelStatus();listCameras();drawMicWave();cancelAnimationFrame(micAnimation);micAnimation=null;
})();
