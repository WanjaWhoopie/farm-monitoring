(() => {
  'use strict';
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];
  const escape = x => String(x ?? '').replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const clock = () => new Date().toLocaleTimeString();
  const adviceHtml = a => `<ol class="advice-list">${(a?.actions||[]).map(x=>`<li>${escape(x)}</li>`).join('')}</ol>`;
  let modelStatus = {vision:{status:'not_configured'}, audio:{status:'not_configured'}};
  let demoTimer = null, demoFrame = 0, demoCurrent = null, demoIsPlaying = false;
  const demoTimeline = [];
  let currentDemoAlertId = null, selectedAlert = null, lastAlerts = [];
  let liveStream=null, liveCamTimer=null, liveFrameBusy=false, liveSource=null, micStream=null;
  let micRecorder=null, micTimer=null, micCtx=null, micAnalyser=null, micAnimation=null, micActive=false, micSegmentBusy=false;
  let cameraInventory=[];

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
  const stateText=a=>a?.level==='inspect'?'Inspect pen':a?.level==='observe'?'Watch / inspect':a?.level==='normal'?'Routine':'Awaiting model';
  const badgeHtml=(a, simulation)=>`<span class="status status-${a?.level==='inspect'?'error':a?.level==='observe'?'warning':a?.level==='normal'?'ready':'muted'}">${simulation?'DEMO · ':''}${escape(stateText(a))}</span>`;
  async function refreshModelStatus(){try{modelStatus=await api('/api/status');$('#liveModelBadge').textContent=[modelStatus.vision.status==='ready'?'Vision connected':'Vision not connected',modelStatus.audio.status==='ready'?'Audio connected':'Audio not connected'].join(' · ');$('#liveModelBadge').className=`status status-${modelStatus.vision.status==='ready'||modelStatus.audio.status==='ready'?'ready':'warning'}`;}catch{}}
  setInterval(()=>{if($('#page-live')&&!$('#page-live').classList.contains('hidden'))refreshModelStatus()}, 25000);

  // Use real documented pig footage. Scenario responses below remain scripted and
  // are not computed from the video or photographs. No fake detection boxes.
  const demoVideo = $('#demoFootage');
  const demoPhoto = $('#demoRealPhoto');
  const demoFallback = $('#demoLocalFallback');
  const demoMediaStatus = $('#demoMediaStatus');
  const localClip = '/static/media/real-pigs.webm';
  const publicClip = 'https://upload.wikimedia.org/wikipedia/commons/transcoded/f/ff/Pigs_eating_AppletonFarms_Massachusetts_2024-10.webm/Pigs_eating_AppletonFarms_Massachusetts_2024-10.webm.360p.vp9.webm';
  let demoMediaAttempt = 0;
  let userDemoFile = null;
  let userVideoUrl = null;
  function showPhotoFallback(){
    demoVideo.classList.add('hidden');
    demoPhoto.classList.remove('hidden');
    demoMediaStatus.textContent='Real pig photograph · Group pig pen 2 · CC0';
    $('#demoMediaTopLabel').textContent='REAL PIG PHOTOGRAPH';
    $('#demoMediaOverlayLabel').textContent='REAL PIG PHOTOGRAPH · SCRIPTED ANALYTICS';
  }
  function showGeneratedFallback(){
    demoPhoto.classList.add('hidden');
    demoFallback.classList.remove('hidden');
    demoMediaStatus.textContent='Offline fallback: photorealistic AI-generated still (not real footage)';
    $('#demoMediaTopLabel').textContent='AI-GENERATED STILL';
    $('#demoMediaOverlayLabel').textContent='AI-GENERATED STILL · SCRIPTED ANALYTICS';
  }
  demoPhoto.addEventListener('error',showGeneratedFallback);
  demoVideo.addEventListener('loadeddata',()=>{
    demoVideo.classList.remove('hidden'); demoPhoto.classList.add('hidden'); demoFallback.classList.add('hidden');
    demoMediaStatus.textContent=userDemoFile ? `Your local recording · ${userDemoFile.name} · stays in this browser` : 'Real pre-recorded pigs · Appleton Farms 2024 · Oakley413 / CC BY-SA 4.0';
    $('#demoMediaTopLabel').textContent=userDemoFile ? 'YOUR FARM RECORDING' : 'REAL RECORDED PIG FOOTAGE';
    $('#demoMediaOverlayLabel').textContent=userDemoFile ? 'YOUR VIDEO · SCRIPTED ANALYTICS' : 'REAL PIG FOOTAGE · SCRIPTED ANALYTICS';
    demoVideo.play().catch(()=>{});
  });
  demoVideo.addEventListener('error',()=>{
    demoMediaAttempt++;
    if(demoMediaAttempt===1 && !userDemoFile){ demoVideo.src=publicClip; demoVideo.load(); }
    else showPhotoFallback();
  });
  demoVideo.src=localClip;
  demoVideo.load();
  $('#demoOwnVideo').addEventListener('click',()=>$('#demoOwnFile').click());
  $('#demoOwnFile').addEventListener('change',event=>{
    const file=event.target.files?.[0];
    if(!file)return;
    if(!file.type.startsWith('video/')){note('Please choose a video file.');return}
    if(userVideoUrl)URL.revokeObjectURL(userVideoUrl);
    userDemoFile=file;
    userVideoUrl=URL.createObjectURL(file);
    demoMediaAttempt=2;  // Never fall back to a remote source after a user-selected file.
    demoVideo.src=userVideoUrl;
    demoVideo.load();
    demoMediaStatus.textContent=`Loading your local video: ${file.name}`;
    note('Local video selected. Demo labels remain scripted, not AI predictions.');
  });
  window.addEventListener('beforeunload',()=>{if(userVideoUrl)URL.revokeObjectURL(userVideoUrl)});

  function renderTimeline(){
    $('#demoTimeline').innerHTML=demoTimeline.length ? demoTimeline.map(e=>`<div class="timeline-item"><div class="timeline-dot ${e.assessment.level==='normal'?'':'warn'}">${e.assessment.level==='normal'?'✓':'!'}</div><div class="timeline-body"><strong>${escape(e.scenario.label)} · ${escape(stateText(e.assessment))}</strong><small>${escape(e.time)} · SIMULATED · ${escape(e.scenario.description)}</small></div></div>`).join('') : '<div class="empty-activity">Start the demo to generate example events.</div>';
  }
  async function runDemoStep(step){
    try{
      const data=await post('/api/demo/step',{step,pen_id:'Demo Pen A'});
      demoCurrent=data; demoFrame=step;currentDemoAlertId=data.alert?.id||null;
      $('#demoStep').textContent=`${step+1} / 6`;$('#demoPigCount').textContent=data.scenario.count;
      $('#demoActivity').textContent=data.scenario.activity+'%';$('#demoSound').textContent=data.scenario.sound+'%';
      $('#demoFrameLabel').textContent=data.scenario.label;$('#demoAssessmentTitle').textContent=data.assessment.title;
      $('#demoAssessmentReason').textContent=data.assessment.reason;
      $('#demoAdvice').innerHTML=data.assessment.actions.map(a=>`<li>${escape(a)}</li>`).join('');
      const level=data.assessment.level;
      $('#demoSeverity').className='status status-'+(level==='inspect'?'error':level==='observe'?'warning':'ready');
      $('#demoSeverity').textContent='SIMULATED · '+stateText(data.assessment).toUpperCase();
      $('#demoNotify').disabled=!currentDemoAlertId;
      const last=demoTimeline[0];if(!last || last.step!==step || Date.now()-last.ms>4000){
        demoTimeline.unshift({...data,time:clock(),ms:Date.now()});if(demoTimeline.length>9)demoTimeline.pop();renderTimeline();
      }
    }catch(err){note('Cannot run demo: '+err.message);stopDemo()}
  }
  function stopDemo(){clearInterval(demoTimer);demoTimer=null;demoIsPlaying=false;$('#demoPlay').textContent='▶ Resume live demo'}
  $('#demoPlay').addEventListener('click',async()=>{
    if(demoIsPlaying){stopDemo();return}
    demoIsPlaying=true;$('#demoPlay').textContent='Ⅱ Pause demo';
    if(!demoCurrent)await runDemoStep(0);
    clearInterval(demoTimer);demoTimer=setInterval(()=>runDemoStep((demoFrame+1)%6),8500);
  });
  $('#demoNext').addEventListener('click',()=>runDemoStep(demoCurrent?(demoFrame+1)%6:0));
  $('[data-demo-reset]').addEventListener('click',()=>{stopDemo();demoFrame=0;demoCurrent=null;demoTimeline.length=0;renderTimeline();runDemoStep(0)});
  $('#demoNotify').addEventListener('click',async()=>{
    if(!currentDemoAlertId)return;
    stopDemo();window.PigSenseNavigate?.('alerts');await loadAlerts(currentDemoAlertId);
  });
  setInterval(()=>{$('#demoClock').textContent=clock();$('#liveClock').textContent=clock()},1000);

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
    clearInterval(liveCamTimer);liveCamTimer=null;
    liveStream?.getTracks().forEach(t=>t.stop());liveStream=null;
    const video=$('#liveVideo');video.pause();video.srcObject=null;video.classList.add('hidden');
    const img=$('#ipCameraFrame');img.src='';img.classList.add('hidden');liveSource=null;
    $('#cameraOffline').classList.remove('hidden');$('#cameraStart').disabled=false;$('#cameraStop').disabled=true;
    $('#liveSnapshot').disabled=true;$('#iotAudioSample').disabled=true;$('#liveTag').textContent='◉ CAMERA OFFLINE';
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
    clearInterval(liveCamTimer);liveCamTimer=setInterval(()=>{
      if($('#liveAuto').checked&&modelStatus.vision.status==='ready')snapshotAndInfer(false);
    },8000);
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
      micStream=await navigator.mediaDevices.getUserMedia({audio:true});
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

  // Alerts are always traced to either a real model adapter or a synthetic demo.
  async function loadAlerts(targetId=null){
    try{
      lastAlerts=await api('/api/alerts');
      $('#alertList').innerHTML=lastAlerts.length?lastAlerts.map(a=>`<button class="alert-item ${selectedAlert===a.id?'selected':''}" data-alert="${escape(a.id)}"><span class="alert-symbol">${a.acknowledged?'✓':'!'}</span><span class="alert-main"><strong>${escape(a.title)}</strong><small>${escape(a.pen_id)} · ${escape(new Date(a.created_at).toLocaleString())}</small><small>${a.origin==='demo'?'SIMULATED — TEST DATA':'MODEL OUTPUT — INSPECTION REQUIRED'} ${a.acknowledged?'· Acknowledged':''}</small></span><span class="alert-mini-badge">${escape(a.level)}</span></button>`).join(''):'<div class="empty-activity">No inspection alerts yet. Try the demo to see examples.</div>';
      if(targetId || selectedAlert){const match=lastAlerts.find(a=>a.id===(targetId||selectedAlert));if(match)await openAlert(match.id)}
      const settings=await api('/api/notifications/config');
      for(const [name,id] of [['email','#emailProvider'],['sms','#smsProvider']]){
        $(id).textContent=settings[name+'_ready']?'Configured':'Not configured';
        $(id).className='status status-'+(settings[name+'_ready']?'ready':'warning');
      }
      $('#autoNotifyState').textContent=settings.auto_enabled?'Automatic notifications enabled for new real-model inspection alerts. Demo events never auto-send.':'Automatic sending is OFF. You can preview and manually send messages after configuring providers.';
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

  // Add a small extension hook for the original router without changing upload/history behavior.
  document.querySelectorAll('[data-page="demo"],[data-page="live"],[data-page="alerts"]').forEach(button=>{
    button.addEventListener('click',()=>{const page=button.dataset.page;
      if(page!=='demo'&&demoIsPlaying)stopDemo();
      if(page==='live'){refreshModelStatus();listCameras();enumeratePcCameras().catch(()=>{})}
      if(page==='alerts')loadAlerts();
    });
  });
  document.querySelectorAll('[data-go="live"],[data-go="alerts"],[data-go="demo"]').forEach(button=>button.addEventListener('click',()=>{
    if(button.dataset.go==='live'){refreshModelStatus();listCameras()}
    if(button.dataset.go==='alerts')loadAlerts();
  }));
  // Stop media when tab becomes hidden to avoid unattended sensing or recording.
  document.addEventListener('visibilitychange',()=>{if(document.hidden){if(micActive)stopMic();if(liveSource)stopCamera();}});
  window.addEventListener('beforeunload',()=>{stopCamera();stopMic();stopDemo();cancelAnimationFrame(demoRAF)});
  refreshModelStatus();listCameras();drawMicWave();cancelAnimationFrame(micAnimation);micAnimation=null;
})();
