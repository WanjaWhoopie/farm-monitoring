/**
 * Alerts and Live monitoring pages.
 *
 * Part 1, Farmer alerts: lists the alerts the rules raised, shows the message for the selected alert,
 * lets the farmer acknowledge it, and sends it by email or SMS (only when the person clicks).
 *
 * Part 2, Live cameras and audio: shows a webcam or a local IP camera and the microphone. The camera is
 * recorded in back-to-back short clips; each clip goes through exactly the same analysis as an upload
 * (detect, track, behaviour, activity budget, rules, event summary). Microphone clips go to the same
 * pen, so a clip and a sound heard at the same moment join into one summary.
 *
 * Uses `window.PigSenseUI` from `app.js` to draw results the same way as the AI Analysis page.
 */
(() => {
  'use strict';
  /**
   * Finds the first element that matches a CSS selector.
   *
   * @param {string} s CSS selector.
   * @returns {Element|null} The element, or null.
   */
  const $ = s => document.querySelector(s);
  /**
   * Finds every element that matches a CSS selector.
   *
   * @param {string} s CSS selector.
   * @returns {Element[]} A real array.
   */
  const $$ = s => [...document.querySelectorAll(s)];
  /**
   * Makes text safe to place inside HTML.
   *
   * @param {*} x Any value (null becomes an empty string).
   * @returns {string} The text with & < > " ' replaced by HTML codes.
   */
  const escape = x => String(x ?? '').replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  /**
   * The alert currently open in the preview, and the latest list loaded from the server.
   */
  let selectedAlert = null, lastAlerts = [];

  /**
   * Calls the server and returns its JSON answer.
   *
   * @param {string} path Address to call.
   * @param {RequestInit} [options] Fetch options.
   * @returns {Promise<object>} The parsed answer.
   * @throws {Error} With the server's message when the answer is not OK.
   */
  async function api(path, options={}) {
    const r=await fetch(path,options);
    let j;try{j=await r.json()}catch{j={detail:r.statusText}}
    if(!r.ok)throw new Error(typeof j.detail==='string'?j.detail:'Request failed');
    return j;
  }
  /**
   * Sends JSON to the server with POST.
   *
   * @param {string} path Address to call.
   * @param {object} obj Data to send.
   * @returns {Promise<object>} The parsed answer.
   */
  const post = (path, obj) => api(path, {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(obj)});
  /**
   * Shows a short message at the bottom of the page for a few seconds.
   *
   * @param {string} msg The text to show.
   */
  function note(msg) {
    const el=$('#toast'); el.textContent=msg;el.classList.add('visible');clearTimeout(window.pigsenseMessageTimer);
    window.pigsenseMessageTimer=setTimeout(()=>el.classList.remove('visible'),4300);
  }

  /**
   * ---- Farmer alerts page.
   */
  /**
   * Loads the alert inbox and the notification settings, and draws them.
   *
   * @param {string|null} [targetId=null] Alert to open in the preview afterwards (the one already open is kept).
   */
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
  /**
   * Shows one alert's message in the preview, with the Acknowledge button and the right Send label.
   *
   * @param {string} id Id of the alert.
   */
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
  /**
   * Clicking an alert in the list opens it in the preview.
   */
  $('#alertList').addEventListener('click',e=>{const id=e.target.closest('[data-alert]')?.dataset.alert;if(id)openAlert(id).catch(err=>note(err.message))});
  $('#alertRefresh').addEventListener('click',()=>loadAlerts());
  /**
   * Send button: after confirmation, sends the open alert by the ticked channels (email and/or SMS)
   * and reports the result per channel.
   */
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

  /**
   * Reloads the inbox whenever the Alerts page is opened from the menu or from a shortcut button.
   */
  document.querySelectorAll('[data-page="alerts"]').forEach(button=>button.addEventListener('click',()=>loadAlerts()));
  document.querySelectorAll('[data-go="alerts"]').forEach(button=>button.addEventListener('click',()=>loadAlerts()));

  /**
   * ---- Live cameras and audio page.
   */
  /**
   * The current time of day, for the clock on the live picture.
   *
   * @returns {string} The time in the viewer's format.
   */
  const clock = () => new Date().toLocaleTimeString();
  /**
   * Builds the numbered list of suggested actions for an assessment.
   *
   * @param {object} a The guidance returned with an analysis.
   * @returns {string} HTML.
   */
  const adviceHtml = a => `<ol class="advice-list">${(a?.actions||[]).map(x=>`<li>${escape(x)}</li>`).join('')}</ol>`;
  /**
   * Gives a short label for an assessment's level.
   *
   * @param {object} a The guidance returned with an analysis.
   * @returns {string} For example "Inspect pen" or "Routine".
   */
  const stateText=a=>a?.level==='inspect'?'Inspect pen':a?.level==='observe'?'Watch / inspect':a?.level==='normal'?'Routine':'Awaiting model';
  /**
   * Builds the coloured label for an assessment's level.
   *
   * @param {object} a The guidance returned with an analysis.
   * @returns {string} HTML.
   */
  const badgeHtml=(a)=>`<span class="status status-${a?.level==='inspect'?'error':a?.level==='observe'?'warning':a?.level==='normal'?'ready':'muted'}">${escape(stateText(a))}</span>`;
  /**
   * Whether the vision and audio models are ready, refreshed from the server.
   */
  let modelStatus = {vision:{status:'not_configured'}, audio:{status:'not_configured'}};
  /**
   * Live camera state: the webcam stream, timers, which camera is selected and the microphone stream.
   */
  let liveStream=null, liveCamTimer=null, liveFrameBusy=false, liveSource=null, micStream=null;
  /**
   * Microphone state: recorder, timer, level meter and whether listening is on.
   */
  let micRecorder=null, micTimer=null, micCtx=null, micAnalyser=null, micAnimation=null, micActive=false, micSegmentBusy=false;
  /**
   * The saved IP cameras returned by the server.
   */
  let cameraInventory=[];
  /**
   * Asks the server whether the models are ready and shows it in the badge on the Live page.
   */
  async function refreshModelStatus(){try{modelStatus=await api('/api/status');$('#liveModelBadge').textContent=[modelStatus.vision.status==='ready'?'Vision connected':'Vision not connected',modelStatus.audio.status==='ready'?'Audio connected':'Audio not connected'].join(' · ');$('#liveModelBadge').className=`status status-${modelStatus.vision.status==='ready'||modelStatus.audio.status==='ready'?'ready':'warning'}`;}catch{}}
  setInterval(()=>{if($('#page-live')&&!$('#page-live').classList.contains('hidden'))refreshModelStatus()}, 25000);
  setInterval(()=>{$('#liveClock').textContent=clock()},1000);
  /**
   * Cameras and the microphone.
   */
  /**
   * Loads the saved IP cameras into the camera drop-down and the list under "IoT / IP cameras".
   */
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
  /**
   * Fills the PC camera drop-down with the cameras the browser can see.
   */
  async function enumeratePcCameras(){
    if(!navigator.mediaDevices?.enumerateDevices)return;
    const devices=await navigator.mediaDevices.enumerateDevices();
    const opts=devices.filter(d=>d.kind==='videoinput');
    $('#pcCameraSelect').innerHTML='<option value="">Default camera</option>'+opts.map((d,i)=>`<option value="${escape(d.deviceId)}">${escape(d.label || `Camera ${i+1}`)}</option>`).join('');
  }
  $('#cameraSource').addEventListener('change',()=>{$('#pcCameraSelect').disabled=$('#cameraSource').value!=='webcam'});
  /**
   * Add camera form: saves a local network camera (the server checks the address is private).
   */
  $('#addCameraForm').addEventListener('submit',async e=>{
    e.preventDefault();try{
      await post('/api/cameras',{name:$('#iotName').value,url:$('#iotUrl').value,pen_id:$('#iotPen').value});
      $('#iotName').value='';$('#iotUrl').value='';await listCameras();note('Local camera added. Choose it from Camera source.');
    }catch(err){note('Could not add camera: '+err.message)}
  });
  /**
   * Removes a saved IP camera after confirmation.
   */
  $('#cameraList').addEventListener('click',async e=>{
    const id=e.target.closest('button')?.dataset.cameraDelete;if(!id)return;
    if(!confirm('Remove this camera from PigSense?'))return;
    if(liveSource===id)stopCamera();
    try{await api('/api/cameras/'+encodeURIComponent(id),{method:'DELETE'});await listCameras()}catch(err){note('Removal failed: '+err.message)}
  });
  /**
   * Stops the live camera, any clip recording and the clip analysis, and returns the screen to "No camera connected".
   */
  function stopCamera(){
    stopLiveClips();
    clearInterval(liveCamTimer);liveCamTimer=null;
    liveStream?.getTracks().forEach(t=>t.stop());liveStream=null;
    const video=$('#liveVideo');video.pause();video.srcObject=null;video.classList.add('hidden');
    const img=$('#ipCameraFrame');img.src='';img.classList.add('hidden');liveSource=null;
    $('#cameraOffline').classList.remove('hidden');$('#cameraStart').disabled=false;$('#cameraStop').disabled=true;
    $('#liveSnapshot').disabled=true;$('#liveClipNow').disabled=true;$('#iotAudioSample').disabled=true;$('#liveTag').textContent='◉ CAMERA OFFLINE';
  }
  /**
   * Starts the chosen camera (webcam or IP camera) and, if the vision model is ready and automatic
   * analysis is ticked, starts recording clips.
   */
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
  /**
   * Captures the current camera picture as a JPEG file (at most 960 pixels wide).
   *
   * @returns {Promise<File>} The picture.
   * @throws {Error} If the camera has no picture ready yet.
   */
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
  /**
   * Sends a file to be analysed under the Live page's pen name.
   *
   * @param {File} file The picture, video clip or sound.
   * @param {string} type "image", "video" or "audio".
   * @returns {Promise<object>} The server's answer (result, assessment, alert).
   */
  async function inferenceFile(file, type){
    const form=new FormData();form.append('file',file);form.append('media_type',type);form.append('pen_id',$('#livePen').value.trim()||'Pen 01');
    return api('/api/analyze',{method:'POST',body:form});
  }
  /**
   * Shows the farmer guidance for a single-frame or sound analysis in the result box.
   *
   * @param {object} data The server's answer.
   * @param {string} type "audio" or "vision".
   */
  function showLiveResult(data, type){
    if(type==='audio'){showLiveAudio(data);return}
    const a=data.assessment;
    const origin=type==='audio'?'Microphone':'Camera';
    $('#liveResult').innerHTML=badgeHtml(a,false)+`<h4>${escape(a.title)}</h4><p>${escape(a.reason)}</p>`+
      `<div class="microcopy">${escape(origin)} · ${new Date().toLocaleTimeString()} · ${data.status==='completed'?'AI model response':'No model prediction'}</div>`+
      (data.status==='completed'?adviceHtml(a):'<div class="hint-strip">Connect the corresponding model to produce state assessments.</div>');
  }
  /**
   * Counts the pigs in one frame of the live camera.
   *
   * @param {boolean} manual True when the person clicked the button, so feedback is always shown.
   */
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

  /**
   * ---- Live clips: the camera is recorded in back-to-back clips and each one is analysed like an upload.
   */
  /**
   * The shared panel builders exported by `app.js`.
   */
  const UI=()=>window.PigSenseUI;
  /**
   * State of the clip recording and analysis: current recorder, timers, clip length, the clip waiting its turn
   * and counts of analysed and skipped clips.
   */
  const live={recorder:null,timer:null,tick:null,start:0,len:15,running:false,once:false,discard:false,busy:false,pending:null,url:null,ipCanvas:null,ipTimer:null,count:0,skipped:0};
  /**
   * Writes seconds as minutes:seconds.
   *
   * @param {number} s Seconds.
   * @returns {string} For example "0:15".
   */
  const mmss=s=>`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,'0')}`;
  /**
   * The label shown on the live picture while no clip is being recorded.
   *
   * @returns {string} The label text.
   */
  const liveIdleTag=()=>'● LIVE CAMERA · '+(liveSource==='webcam'?'PC / USB':'IP / IOT');
  /**
   * Gives the stream to record clips from. A webcam is recorded directly. An IP camera arrives as
   * pictures, so they are drawn onto a hidden canvas and the canvas is recorded.
   *
   * @returns {MediaStream|null} The stream, or null if the camera has no picture yet.
   */
  function liveCaptureStream(){
    if(liveSource==='webcam')return liveStream;
    const img=$('#ipCameraFrame');if(!img.naturalWidth)return null;   // an IP camera arrives as pictures: draw them and record the canvas
    if(!live.ipCanvas){live.ipCanvas=document.createElement('canvas');live.ipTimer=setInterval(()=>{const c=live.ipCanvas,i=$('#ipCameraFrame');if(!c||!i.naturalWidth)return;c.width=i.naturalWidth;c.height=i.naturalHeight;c.getContext('2d').drawImage(i,0,0)},100);}
    return live.ipCanvas.captureStream(10);
  }
  /**
   * Starts recording and analysing clips one after another.
   */
  function startLiveClips(){
    if(live.running||!liveSource)return;
    if(!window.MediaRecorder){note('This browser cannot record the camera. Use AI Analysis and upload a video.');return}
    live.running=true;live.once=false;recordLiveClip();
  }
  /**
   * Stops clip recording and drops any clip waiting for analysis.
   */
  function stopLiveClips(){
    live.running=false;live.once=false;clearTimeout(live.timer);clearInterval(live.tick);live.timer=live.tick=null;
    clearInterval(live.ipTimer);live.ipTimer=null;live.ipCanvas=null;
    if(live.recorder&&live.recorder.state==='recording'){live.discard=true;live.recorder.stop();}
    live.pending=null;
  }
  /**
   * Records one clip of the chosen length. When it ends, the next clip starts at once (if still running)
   * and the finished clip is queued for analysis alongside it.
   */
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
  /**
   * Analyses a finished clip now, or keeps it waiting if a clip is still being analysed.
   * Analysis is slower than recording, so only the newest waiting clip is kept and older ones are skipped.
   *
   * @param {File} file The recorded clip.
   */
  function queueLiveClip(file){
    if(live.busy){if(live.pending)live.skipped++;live.pending=file;return}   // analysis is slower than recording: keep only the newest waiting clip
    analyseLiveClip(file);
  }
  /**
   * Sends a clip to be analysed, shows the result, then analyses the clip that was waiting (if any).
   *
   * @param {File} file The recorded clip.
   */
  async function analyseLiveClip(file){
    live.busy=true;
    try{
      const data=await inferenceFile(file,'video');live.count++;renderLiveClip(file,data);
      if(data.alert)note('Inspection alert created. Review Farmer alerts.');
    }catch(err){note('Clip analysis failed: '+err.message)}
    finally{live.busy=false;if(live.pending){const f=live.pending;live.pending=null;analyseLiveClip(f)}}
  }
  /**
   * Shows a clip's result: summary line, the clip with tracked boxes over it, alert rules, event summary,
   * activity budget and the longest-followed pigs.
   *
   * @param {File} file The clip, played back in the result.
   * @param {object} data The server's answer.
   */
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
  /**
   * A sound heard through the microphone: shows its result and refreshes the summary, which now holds
   * both the video and the sound.
   */
  /**
   * Shows the sound result and updates the event summary and alert rules on screen.
   *
   * @param {object} data The server's answer for the sound.
   */
  function showLiveAudio(data){
    const U=UI(),r=data.result||{},m=r.metrics||{};
    const ok=r.status==='completed';
    $('#liveAudio').innerHTML=`<div class="sound-strip"><strong>Sound ${new Date().toLocaleTimeString()}</strong><br>${escape(ok?(r.summary||'Analysed'):(r.message||r.summary||'No model prediction'))}</div>${ok&&U&&r.spectrogram?U.spectrogramPanel(r.spectrogram,null,''):''}`;
    if(U)U.paintSpectrograms($('#liveAudio'));
    const card=$('#liveResult .summary-card'),rule=$('#liveResult .rule-strip');
    if(ok&&r.event_summary&&U){if(card)card.outerHTML=U.summaryPanel(r.event_summary);if(rule&&U.fusionPanel(m))rule.outerHTML=U.fusionPanel(m);U.hydrateSummaryProvider()}
  }
  /**
   * "Record and analyse a clip now" button: ends the clip being recorded, or records a single clip.
   */
  $('#liveClipNow').addEventListener('click',()=>{
    if(!liveSource)return;
    if(live.recorder?.state==='recording'){live.recorder.stop();return}   // finish the clip being recorded now
    live.once=!live.running;live.running=true;recordLiveClip();
  });
  /**
   * Automatic analysis tick box: starts or stops continuous clip recording.
   */
  $('#liveAuto').addEventListener('change',()=>{
    if(!liveSource)return;
    if($('#liveAuto').checked&&modelStatus.vision.status==='ready')startLiveClips();
    else{live.running=false;if(!live.recorder)$('#liveTag').textContent=liveIdleTag()}
  });

  /**
   * "Capture IP camera audio" button: records seven seconds from the camera's microphone and analyses it.
   */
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

  /**
   * Draws the microphone's live sound wave on the small canvas. Runs on every animation frame while listening.
   */
  function drawMicWave(){
    const canvas=$('#micWave'),c=canvas.getContext('2d'),w=canvas.width,h=canvas.height;c.fillStyle='#edf7f1';c.fillRect(0,0,w,h);
    c.strokeStyle='#3a9773';c.lineWidth=2;c.beginPath();
    const data=new Uint8Array(micAnalyser?.frequencyBinCount||128);
    if(micAnalyser)micAnalyser.getByteTimeDomainData(data);else data.fill(128);
    for(let i=0;i<data.length;i++){const x=i/(data.length-1)*w;const y=h/2+(data[i]-128)/128*(h*.75);if(!i)c.moveTo(x,y);else c.lineTo(x,y)}
    c.stroke();micAnimation=requestAnimationFrame(drawMicWave);
  }
  /**
   * Records the microphone in seven-second clips, one after another. Each clip is analysed under the Live page's pen.
   */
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
  /**
   * Starts listening: opens the microphone (voice processing off so animal sounds are not flattened),
   * starts the wave display and, if the audio model is ready, the clip cycle.
   */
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
  /**
   * Stops listening and releases the microphone.
   */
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
  /**
   * Safety: camera and microphone are switched off when the tab is hidden, so nothing records unattended.
   */
  document.addEventListener('visibilitychange',()=>{if(document.hidden){if(micActive)stopMic();if(liveSource)stopCamera();}});
  window.addEventListener('beforeunload',()=>{stopCamera();stopMic()});
  refreshModelStatus();listCameras();drawMicWave();cancelAnimationFrame(micAnimation);micAnimation=null;
})();
