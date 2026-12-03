(() => {
  'use strict';
  const $ = (q) => document.querySelector(q);
  const $$ = (q) => [...document.querySelectorAll(q)];
  const iconFor = (type) => ({image:'▧',video:'▶',audio:'♫'})[type] || '▣';
  const escapeHtml = (s) => String(s ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
  const formatSize = (size) => size >= 1048576 ? `${(size/1048576).toFixed(1)} MB` : `${Math.max(.1,size/1024).toFixed(1)} KB`;
  const formatDate = (s) => s ? new Date(s).toLocaleString(undefined,{dateStyle:'medium',timeStyle:'short'}) : '—';
  const badge = (status) => {
    const label = ({completed:'Analyzed',not_configured:'Not processed',error:'Model error',ready:'Adapter found',missing:'Missing',})[status] || 'Not connected';
    const cls = ({completed:'ready',ready:'ready',error:'error',missing:'error',not_configured:'warning'})[status] || 'muted';
    return `<span class="status status-${cls}">${label}</span>`;
  };
  const state = {mediaType:'image', selectedFile:null, previewUrl:null, currentResult:null, status:null, history:[], recorder:null, stream:null, chunks:[]};
  let toastTimer;
  function toast(message) {
    const node=$('#toast'); node.textContent=message; node.classList.add('visible');
    clearTimeout(toastTimer); toastTimer=setTimeout(()=>node.classList.remove('visible'),4200);
  }
  async function request(url, options) {
    const response=await fetch(url,options);
    let body; try { body=await response.json(); } catch { body={detail:response.statusText}; }
    if (!response.ok) throw new Error(typeof body.detail==='string' ? body.detail : JSON.stringify(body.detail || body));
    return body;
  }
  function navigate(page) {
    $$('.page').forEach(el=>el.classList.toggle('hidden',el.id!==`page-${page}`));
    $$('.nav-item').forEach(el=>el.classList.toggle('active',el.dataset.page===page));
    $('#breadcrumb').textContent=({overview:'Overview',analyze:'AI Analysis',history:'History',models:'Model connections',demo:'Live farm demo',live:'Live cameras & audio',alerts:'Farmer alerts'})[page] || page;
    $('#sidebar').classList.remove('open');
    if(page==='history') loadHistory();
    if(page==='models') loadStatus();
    if(page==='overview') loadOverview();
    window.scrollTo({top:0,behavior:'auto'});
  }
  window.PigSenseNavigate=navigate;
  $$('[data-page]').forEach(el=>el.addEventListener('click',()=>navigate(el.dataset.page)));
  $$('[data-go]').forEach(el=>el.addEventListener('click',()=>navigate(el.dataset.go)));
  $('#menuToggle').addEventListener('click',()=>$('#sidebar').classList.toggle('open'));
  async function loadStatus(){
    try {
      const data=await request('/api/status'); state.status=data;
      for(const type of ['vision','audio']) {
        const model=data[type];
        $(`#overview${type[0].toUpperCase()+type.slice(1)}Name`).textContent=model.name;
        $(`#overview${type[0].toUpperCase()+type.slice(1)}Badge`).outerHTML = `<span id="overview${type[0].toUpperCase()+type.slice(1)}Badge" class="status status-${model.status==='ready'?'ready':model.status==='missing'?'error':'warning'}">${model.status==='ready'?'Adapter found':model.status==='missing'?'Missing':'Not connected'}</span>`;
        $(`#${type}Status`).innerHTML=badge(model.status);
        $(`#${type}Detail`).textContent=`${model.name} · ${model.description}`;
      }
    } catch(err) { toast(`Cannot reach the backend: ${err.message}`); }
  }
  $('#refreshStatus').addEventListener('click',()=>{loadStatus();toast('Connection status refreshed.');});
  async function loadOverview(){
    try {
      const data=await request('/api/summary'); const count=data.counts;
      $('#stat-total').textContent=count.total;
      $('#stat-completed').textContent=count.completed;
      $('#stat-vision').textContent=count.images+count.videos;
      $('#stat-audio').textContent=count.audio;
      $('#recentActivity').innerHTML=data.recent.length ? data.recent.map(r=>`
      <div class="activity-row"><div class="activity-icon">${iconFor(r.media_type)}</div><div class="activity-main"><strong title="${escapeHtml(r.original_name)}">${escapeHtml(r.original_name)}</strong><small>${escapeHtml(r.pen_id)} · ${escapeHtml(formatDate(r.created_at))}</small></div>${badge(r.status)}</div>`).join('') : '<div class="empty-activity"><div class="empty-icon">◫</div>No activity yet. Start by uploading your first recording.</div>';
    } catch(err) { toast(`Could not load overview: ${err.message}`); }
  }
  function clearPreview(){
    if(state.previewUrl?.startsWith('blob:')) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl=null;
    $('#preview').className='preview-empty';
    $('#preview').innerHTML='<div class="preview-icon">◫</div><strong>Nothing to preview yet</strong><p>Choose a recording to see it here.</p>';
    $('#resultPanel').classList.add('hidden'); $('#resultStatus').className='status status-muted';$('#resultStatus').textContent='Awaiting input';
  }
  function changeType(type) {
    state.mediaType=type;
    $$('.type-option').forEach(el=>el.classList.toggle('active',el.dataset.type===type));
    $('#uploadTypes').textContent=({image:'JPG, PNG, WEBP',video:'MP4, MOV, WEBM',audio:'WAV, MP3, M4A, OGG, WEBM'})[type];
    $('#fileInput').accept=({image:'image/jpeg,image/png,image/webp',video:'video/mp4,video/quicktime,video/webm',audio:'audio/wav,audio/mpeg,audio/mp4,audio/ogg,audio/webm,.m4a'})[type];
    $('#recordArea').classList.toggle('hidden',type!=='audio');
    $('#camArea').classList.toggle('hidden',type!=='video');
    $('#fpsField').classList.toggle('hidden',type!=='video');
    stopCamera(true);
    resetSelectedFile();
  }
  $$('.type-option').forEach(el=>el.addEventListener('click',()=>changeType(el.dataset.type)));
  $('#sourceFps').addEventListener('change',()=>$('#sourceFpsCustom').classList.toggle('hidden',$('#sourceFps').value!=='custom'));
  function resetSelectedFile(){
    state.selectedFile=null;$('#fileInput').value='';$('#fileSelected').classList.add('hidden');
    $('#analyzeBtn').disabled=true;$('#analyzeBtnLabel').textContent='Select a file to continue';clearPreview();
  }
  $('#removeFile').addEventListener('click',resetSelectedFile);
  function validate(file){
    const ext=(file.name.split('.').pop() || '').toLowerCase();
    const exts=({image:['jpg','jpeg','png','webp'],video:['mp4','mov','webm'],audio:['wav','mp3','m4a','ogg','webm']})[state.mediaType];
    if(!exts.includes(ext)){toast(`Choose a supported ${state.mediaType} file.`);return false;}
    if(file.size>500*1024*1024){toast('Maximum file size is 500 MB.');return false;}
    if(file.size===0){toast('The selected file is empty.');return false;}
    return true;
  }
  function selectFile(file){
    if(!file || !validate(file)) return;
    state.selectedFile=file;$('#fileName').textContent=file.name;$('#fileSize').textContent=formatSize(file.size);
    $('#fileSelected').classList.remove('hidden');$('#analyzeBtn').disabled=false;
    $('#analyzeBtnLabel').textContent='Run AI analysis';
    showPreview(URL.createObjectURL(file),state.mediaType);
    $('#resultPanel').classList.add('hidden');$('#resultStatus').textContent='Ready to analyze';
    $('#resultStatus').className='status status-muted';
  }
  $('#fileInput').addEventListener('change',e=>selectFile(e.target.files?.[0]));
  $('#dropzone').addEventListener('click',()=>$('#fileInput').click());
  $('#dropzone').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('#fileInput').click();}});
  ['dragover','dragenter'].forEach(event=>$('#dropzone').addEventListener(event,e=>{e.preventDefault();$('#dropzone').classList.add('dragging');}));
  ['dragleave','drop'].forEach(event=>$('#dropzone').addEventListener(event,e=>{e.preventDefault();$('#dropzone').classList.remove('dragging');}));
  $('#dropzone').addEventListener('drop',e=>selectFile(e.dataTransfer?.files?.[0]));
  function showPreview(url,type,result){
    if(state.previewUrl?.startsWith('blob:') && state.previewUrl!==url) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl=url;
    const container=$('#preview');container.className='preview-wrap';
    container.innerHTML='';
    if(type==='image'){
      const wrapper=document.createElement('div');wrapper.className='image-wrap';
      const img=document.createElement('img');img.className='preview-media';img.alt='Uploaded farm image';img.src=url;
      const canvas=document.createElement('canvas');canvas.className='bbox-canvas';
      wrapper.append(img,canvas);container.append(wrapper);
      img.onload=()=>drawBoxes(img,canvas,result?.detections || []);
    } else if(type==='video'){
      const wrapper=document.createElement('div');wrapper.className='image-wrap';
      const video=document.createElement('video');video.className='preview-media';video.controls=true;video.src=url;video.preload='metadata';
      // A browser recording has no length in its header, so it cannot seek until the browser is made to find the end.
      video.addEventListener('loadedmetadata',()=>{if(video.duration===Infinity){video.currentTime=1e101;video.addEventListener('timeupdate',()=>{video.currentTime=0;},{once:true});}});
      const canvas=document.createElement('canvas');canvas.className='bbox-canvas';
      wrapper.append(video,canvas);container.append(wrapper);
      attachTrackOverlay(video,canvas,result?.detections);
    } else {
      const audio=document.createElement('audio');audio.controls=true;audio.src=url;container.append(audio);
    }
  }
  const TRACK_COLORS=['#4bf4a9','#ffb454','#5ab0ff','#ff6b8b','#c792ff','#f9e65c','#40e0d0','#ff8c42','#9be564','#ff5fd2'];
  // Draws each tracked pig's box over the playing video, coloured by track id and labelled
  // "#id behaviour". Detections carry t (seconds) and boxes in the 1280x720 space the models saw.
  function attachTrackOverlay(video,canvas,detections){
    const dets=(detections||[]).filter(d=>typeof d.t==='number'&&Array.isArray(d.box)&&typeof d.track_id==='number');
    if(!video||!canvas||!dets.length)return;
    canvas.width=1280;canvas.height=720;
    const ctx=canvas.getContext('2d');
    const byT=new Map();dets.forEach(d=>{if(!byT.has(d.t))byT.set(d.t,[]);byT.get(d.t).push(d);});
    const times=[...byT.keys()].sort((a,b)=>a-b);
    const draw=()=>{
      ctx.clearRect(0,0,1280,720);
      const cur=video.currentTime;let best=times[0];
      for(const t of times){if(Math.abs(t-cur)<Math.abs(best-cur))best=t;}
      if(Math.abs(best-cur)>0.75)return;
      ctx.lineWidth=4;ctx.font='bold 24px sans-serif';
      byT.get(best).forEach(d=>{
        const [x1,y1,x2,y2]=d.box;const color=TRACK_COLORS[d.track_id%TRACK_COLORS.length];
        ctx.strokeStyle=color;ctx.strokeRect(x1,y1,x2-x1,y2-y1);
        const label=`#${d.track_id} ${d.behaviour||''}`;const w=ctx.measureText(label).width+12;
        ctx.fillStyle=color;ctx.fillRect(x1,Math.max(0,y1-30),w,30);
        ctx.fillStyle='#0b1f1b';ctx.fillText(label,x1+6,Math.max(22,y1-8));
      });
    };
    let raf=0;const loop=()=>{draw();if(!video.paused&&!video.ended)raf=requestAnimationFrame(loop);};
    video.addEventListener('play',()=>{cancelAnimationFrame(raf);loop();});
    ['pause','seeked','timeupdate','loadeddata'].forEach(ev=>video.addEventListener(ev,draw));
    draw();
  }
  const SEVERITY=['normal','watch','alert','urgent'];
  const BUDGET_ORDER=['sleep','investigating','eat','standing','lying','walk','drink'];
  function fusionPanel(m){
    if(!m||typeof m.severity!=='number')return '';
    const fired=(m.fired_rules||[]).map(escapeHtml).join(', ');
    const base=m.baseline_status?Object.entries(m.baseline_status).map(([k,v])=>`${escapeHtml(k)} ${v?'&#10003;':'&#10007;'}`).join(' &middot; '):'';
    const anyBaseline=m.baseline_status&&Object.values(m.baseline_status).some(Boolean);
    if(m.baseline_status&&!anyBaseline)return `<div class="rule-strip"><strong>Fusion rules: not evaluated yet</strong><span>this pen has no history at this hour, so there is nothing to compare against</span><small>Click "Seed demo baseline for this pen" (or keep uploading for this pen) before expecting a rule to fire.</small></div>`;
    return `<div class="rule-strip sev-${m.severity}"><strong>Fusion rules: ${SEVERITY[m.severity]||m.severity}</strong><span>${fired?`fired: ${fired}`:'no rule fired'}</span>${base?`<small>baseline established (&#10003;) or missing (&#10007;): ${base}</small>`:''}</div>`;
  }
  let summaryProvider=null;
  function summaryPanel(es){
    if(!es||!es.record)return '';
    const sev=Number(es.severity)||0;
    return `<div class="summary-card sev-${sev}"><div class="summary-head"><h4>Event summary</h4><span class="chip sev-${sev}">${escapeHtml(es.severity_name)}</span></div>
    <small class="muted">What would leave the farm for this 5-minute window. Delivery rule: ${escapeHtml(es.delivery)}.</small>
    <pre class="summary-msg">${escapeHtml(es.message)}</pre>
    <div class="summary-meta">24-byte record <code>${escapeHtml(es.binary_hex)}</code> &middot; the same data as JSON is ${escapeHtml(es.json_bytes)} bytes</div>
    <details><summary>Record fields</summary><pre class="summary-json">${escapeHtml(JSON.stringify(es.record,null,1))}</pre></details>
    <div class="summary-send"><button class="btn btn-outline" type="button" data-send-summary="${escapeHtml(es.pen_id)}">Send latest summary for this pen</button><small class="muted summary-status">Checking delivery setting...</small></div></div>`;
  }
  async function hydrateSummaryProvider(){
    const els=$$('.summary-status');if(!els.length)return;
    let text;
    try{
      const p=summaryProvider=await request('/api/event-summary/provider');
      text=p.sends_real_messages
        ?`Delivery: ${p.provider}${p.ready?'. Clicking sends a real SMS.':` - not configured (${(p.missing||[]).join(', ')||p.note}).`}`
        :`Delivery: ${p.note||p.provider}`;
    }catch{text='Delivery setting unavailable.';}
    els.forEach(el=>{el.textContent=text;});
  }
  document.addEventListener('click',async e=>{   // the Send button appears on AI Analysis and on the Live page
    const btn=e.target.closest('[data-send-summary]');if(!btn)return;
    if(summaryProvider?.sends_real_messages&&summaryProvider.ready&&!window.confirm(`Send a real SMS through ${summaryProvider.provider}?`))return;
    const status=btn.closest('.summary-card').querySelector('.summary-status');btn.disabled=true;
    try{
      const r=await request('/api/event-summary/send',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pen_id:btn.dataset.sendSummary,confirm:true})});
      const head={submitted:'Submitted',dry_run:'Not sent (dry run)'}[r.status]||'Not sent';
      status.textContent=`${head}: ${r.message}`;toast(`${head}.`);
    }catch(err){status.textContent=`Could not send: ${err.message}`;}
    finally{btn.disabled=false;}
  });
  function budgetPanel(b){
    if(!b||typeof b!=='object')return '';
    const rows=BUDGET_ORDER.filter(k=>k in b).map(k=>`<div class="bar-row"><span>${escapeHtml(k)}</span><div class="bar"><i style="width:${Math.round(b[k]*100)}%"></i></div><b>${Math.round(b[k]*100)}%</b></div>`).join('');
    return `<div class="detection-list"><h4>Pen activity budget</h4><small class="muted">Share of pig-time in each behaviour: every detected pig in every sampled frame counts once.</small>${rows}</div>`;
  }
  function tracksPanel(tracks){
    if(!Array.isArray(tracks)||!tracks.length)return '';
    const rows=tracks.map(t=>`<tr><td><i class="dot" style="background:${TRACK_COLORS[t.track_id%TRACK_COLORS.length]}"></i>#${t.track_id}</td><td>${t.frames_tracked}</td><td>${t.first_seen_s}s &ndash; ${t.last_seen_s}s</td><td>${escapeHtml(t.dominant_behaviour)}</td></tr>`).join('');
    return `<div class="detection-list"><h4>Tracked pigs (${tracks.length})</h4><small class="muted">A pig that is lost and re-found gets a new id, so ${tracks.length} tracks can mean fewer physical pigs.</small><table class="track-table"><thead><tr><th>Track</th><th>Frames</th><th>Followed</th><th>Mostly</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }
  function drawBoxes(img,canvas,detections){
    if(!img.naturalWidth||!img.naturalHeight||!Array.isArray(detections))return;
    canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;
    const ctx=canvas.getContext('2d');ctx.lineWidth=Math.max(2,img.naturalWidth/340*2);ctx.font=`bold ${Math.max(13,img.naturalWidth/55)}px sans-serif`;
    detections.forEach(d=>{
      const box=d.box||d.box_xyxy;if(!Array.isArray(box)||box.length!==4||!box.every(Number.isFinite))return;
      const [x1,y1,x2,y2]=box;
      ctx.strokeStyle='#4bf4a9';ctx.fillStyle='#103f35';ctx.strokeRect(x1,y1,x2-x1,y2-y1);
      const label=String(d.label||'Detected').slice(0,30)+' '+(typeof d.confidence==='number'?`${Math.round(d.confidence*100)}%`:'');
      const textWidth=ctx.measureText(label).width;
      const h=Math.max(19,img.naturalWidth/42);
      ctx.fillRect(x1,Math.max(0,y1-h),textWidth+10,h);
      ctx.fillStyle='white';ctx.fillText(label,x1+5,Math.max(h-5,y1-5));
    });
  }
  function renderResult(result,analysisId){
    const output=normalizeOutput(result);
    state.currentResult=output;
    $('#resultStatus').outerHTML=`<span class="status status-${output.status==='completed'?'ready':output.status==='error'?'error':'warning'}" id="resultStatus">${output.status==='completed'?'AI completed':output.status==='error'?'Inference error':'Awaiting model'}</span>`;
    const metrics=Object.entries(output.metrics||{}).filter(([,v])=>['number','string'].includes(typeof v));
    const events=output.events||[];
    const detections=output.detections||[];
    $('#resultPanel').innerHTML=`<div class="result-title">${escapeHtml(output.summary||'Processing result')}</div>
    ${output.message?`<p class="result-text">${escapeHtml(output.message)}</p>`:''}
    ${output.status==='not_configured'?'<div class="hint-strip">No prediction was made. Visit <strong>Model connections</strong> for integration steps.</div>':''}
    ${fusionPanel(output.metrics)}
    ${summaryPanel(output.event_summary)}
    ${metrics.length?`<div class="metric-grid">${metrics.map(([k,v])=>`<div class="metric"><strong>${escapeHtml(v)}</strong><small>${escapeHtml(k.replaceAll('_',' '))}</small></div>`).join('')}</div>`:''}
    ${budgetPanel(output.metrics?.budget)}
    ${tracksPanel(output.metrics?.tracks)}
    ${detections.length?`<div class="detection-list"><h4>Detections (${detections.length})</h4>${detections.slice(0,40).map(d=>`<div class="detection-item"><span>${escapeHtml(d.label||'Object')}</span><b>${typeof d.confidence==='number'?Math.round(d.confidence*100)+'%':'—'}</b></div>`).join('')}</div>`:''}
    ${events.length?`<div class="detection-list"><h4>Events (${events.length})</h4>${events.slice(0,30).map(e=>`<div class="detection-item"><span>${escapeHtml(e.label||e.type||'Event')}${e.rule?` &middot; ${escapeHtml(e.rule)} rule`:''}</span><b>${typeof e.confidence==='number'?Math.round(e.confidence*100)+'%':''}</b></div>`).join('')}</div>`:''}
    ${analysisId?`<a href="/api/media/${encodeURIComponent(analysisId)}" class="recording-open" target="_blank" rel="noopener">Open saved recording ↗</a>`:''}`;
    $('#resultPanel').classList.remove('hidden');
    hydrateSummaryProvider();
  }
  function normalizeOutput(r){return (r&&typeof r==='object')?r:{status:'error',summary:'Invalid model response',metrics:{},detections:[],events:[]};}
  $('#seedBaselineBtn').addEventListener('click',async()=>{
    const pen=$('#penId').value.trim();if(!pen){toast('Enter a pen or location label first.');return;}
    const btn=$('#seedBaselineBtn');btn.disabled=true;const original=btn.textContent;btn.textContent='Seeding...';
    try {
      const data=await request('/api/demo/seed-baseline',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({pen_id:pen})});
      toast(`Seeded ${data.windows_seeded} normal windows for "${pen}". Upload a real recording now to see the fusion rules evaluate against it.`);
    } catch(err) {toast(`Could not seed baseline: ${err.message}`);}
    finally {btn.disabled=false;btn.textContent=original;}
  });
  $('#analyzeBtn').addEventListener('click',async()=>{
    if(!state.selectedFile)return;
    const pen=$('#penId').value.trim();if(!pen){toast('Enter a pen or location label.');return;}
    const form=new FormData();form.append('file',state.selectedFile);form.append('media_type',state.mediaType);form.append('pen_id',pen);
    if(state.mediaType==='video'){
      // A camera recording carries its own timestamps; the frame-rate choice is for mislabelled files only.
      if(!state.selectedFile._camera){
        const choice=$('#sourceFps').value;const fps=choice==='custom'?$('#sourceFpsCustom').value.trim():choice;
        if(choice==='custom'&&!(Number(fps)>0&&Number(fps)<=240)){toast('Enter a frame rate between 0 and 240.');return;}
        if(fps)form.append('source_fps',fps);
      }
    }
    $('#analyzeBtn').disabled=true;$('#analyzeBtnLabel').textContent='Processing recording...';
    $('#resultStatus').className='status status-warning';$('#resultStatus').textContent='Processing';
    try {
      const data=await request('/api/analyze',{method:'POST',body:form});
      renderResult(data.result,data.id);
      if(data.assessment && data.status==='completed') {
        const actions=(data.assessment.actions||[]).map(a=>`<li>${escapeHtml(a)}</li>`).join('');
        $('#resultPanel').insertAdjacentHTML('beforeend',`<div class="hint-strip" style="margin-top:14px"><strong>Farmer guidance: ${escapeHtml(data.assessment.title)}</strong><p>${escapeHtml(data.assessment.reason)}</p><ol style="padding-left:18px;margin:8px 0">${actions}</ol><small>Screening advice only. Confirm conditions on site.</small></div>`);
      }
      if(state.mediaType==='image'){
        const img=$('#preview img');const canvas=$('#preview canvas');
        if(img&&canvas){if(img.complete)drawBoxes(img,canvas,data.result.detections);else img.onload=()=>drawBoxes(img,canvas,data.result.detections);}
      } else if(state.mediaType==='video'){
        attachTrackOverlay($('#preview video'),$('#preview canvas'),data.result.detections);
        if(state.selectedFile._camera&&state.selectedFile._hasSound)await analyseTakeSound(state.selectedFile,pen);
      }
      toast(data.status==='completed'?'AI analysis finished and saved.':data.status==='error'?'Recording saved, but model inference failed.':'Recording saved. Connect an AI model to generate predictions.');
      loadOverview();
    } catch(err) {$('#resultStatus').textContent='Upload failed';$('#resultStatus').className='status status-error';toast(`Could not upload: ${err.message}`);}
    finally {$('#analyzeBtn').disabled=false;$('#analyzeBtnLabel').textContent='Run AI analysis';}
  });
  async function loadHistory(){
    try {state.history=await request(`/api/history?limit=250${$('#historyFilter').value?`&media_type=${encodeURIComponent($('#historyFilter').value)}`:''}`);renderHistory();}
    catch(err){toast(`Could not load history: ${err.message}`);}
  }
  function renderHistory(){
    $('#historyBody').innerHTML=state.history.length?state.history.map(item=>`<tr><td><div class="table-file"><div class="table-icon">${iconFor(item.media_type)}</div><div><strong>${escapeHtml(item.original_name)}</strong><small>${escapeHtml(formatSize(item.size_bytes))} · ${escapeHtml(item.media_type)}</small></div></div></td><td>${escapeHtml(item.pen_id)}</td><td>${escapeHtml(formatDate(item.created_at))}</td><td>${badge(item.status)}</td><td><button class="table-link" data-open="${item.id}">View</button><button class="table-delete" data-delete="${item.id}" title="Delete recording">×</button></td></tr>`).join(''):'<tr><td colspan="5" class="history-empty">No recordings saved yet.</td></tr>';
  }
  $('#historyFilter').addEventListener('change',loadHistory);
  $('#historyBody').addEventListener('click',async e=>{
    const button=e.target.closest('button');if(!button)return;
    if(button.dataset.open){
      const item=state.history.find(r=>r.id===button.dataset.open);if(!item)return;
      changeType(item.media_type);
      $('#penId').value=item.pen_id;
      showPreview(`/api/media/${item.id}`,item.media_type,item.result);
      renderResult(item.result,item.id);navigate('analyze');
    }
    if(button.dataset.delete){
      const item=state.history.find(r=>r.id===button.dataset.delete);if(!item)return;
      if(!window.confirm(`Permanently delete ${item.original_name} and its saved analysis?`))return;
      try{await request(`/api/history/${item.id}`,{method:'DELETE'});toast('Recording deleted.');await loadHistory();}catch(err){toast(`Delete failed: ${err.message}`);}
    }
  });
  $('#copyCode').addEventListener('click',async()=>{try{await navigator.clipboard.writeText($('#sampleCode').textContent);toast('Example copied to clipboard.');}catch{toast('Select the example code and copy it.');}});
  $('#recordBtn').addEventListener('click',async()=>{
    if(state.recorder&&state.recorder.state==='recording'){state.recorder.stop();$('#recordBtn').textContent='● Start recording';return;}
    if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder){toast('Microphone recording is not supported in this browser. Upload an audio file instead.');return;}
    try{
      // Voice processing is switched off: noise suppression and auto-gain are meant for speech and would flatten animal sounds.
      state.stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:false,noiseSuppression:false,autoGainControl:false}});
      const mime=MediaRecorder.isTypeSupported('audio/webm')?'audio/webm':MediaRecorder.isTypeSupported('audio/ogg')?'audio/ogg':'';
      if(!mime){state.stream.getTracks().forEach(t=>t.stop());toast('Browser cannot create WebM or OGG recordings. Upload a WAV or MP3 file.');return;}
      state.chunks=[];state.recorder=new MediaRecorder(state.stream,{mimeType:mime});
      state.recorder.ondataavailable=e=>{if(e.data.size)state.chunks.push(e.data);};
      state.recorder.onstop=()=>{
        state.stream?.getTracks().forEach(t=>t.stop());
        const ext=mime.endsWith('ogg')?'ogg':'webm';
        const file=new File(state.chunks,`farm-recording-${Date.now()}.${ext}`,{type:mime});
        selectFile(file);
      };
      state.recorder.start();$('#recordBtn').textContent='■ Stop recording';toast('Recording microphone audio...');
    }catch(err){toast(`Could not record microphone: ${err.message}`);}
  });
  // ---- Record from the camera (Video tab): the clip becomes the selected file and goes through the same Run analysis path as an upload.
  const cam={stream:null,recorder:null,chunks:[],stopTimer:null,tick:null,start:0,limit:0,discard:false,sound:false};
  const clock=s=>`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,'0')}`;
  async function listCameras(){
    try{
      const devices=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');const chosen=$('#camDevice').value;
      $('#camDevice').innerHTML='<option value="">Default camera</option>'+devices.map((d,i)=>`<option value="${escapeHtml(d.deviceId)}">${escapeHtml(d.label||`Camera ${i+1}`)}</option>`).join('');
      if([...$('#camDevice').options].some(o=>o.value===chosen))$('#camDevice').value=chosen;
    }catch{}
  }
  function stopCamera(discard=false){
    clearTimeout(cam.stopTimer);clearInterval(cam.tick);cam.stopTimer=cam.tick=null;
    if(cam.recorder&&cam.recorder.state==='recording'){cam.discard=discard;cam.recorder.stop();return;}
    cam.stream?.getTracks().forEach(t=>t.stop());cam.stream=null;cam.recorder=null;
    $('#camBtn').textContent='● Start camera';
  }
  async function startCamera(){
    if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder){toast('This browser cannot record from a camera here (it needs localhost or HTTPS). Upload a video file instead.');return;}
    const id=$('#camDevice').value;const video={deviceId:id?{exact:id}:undefined,width:{ideal:1280},height:{ideal:720}};
    // Noise suppression and auto-gain are switched off: they are meant for voices and would flatten animal sounds.
    const audio={echoCancellation:false,noiseSuppression:false,autoGainControl:false};
    try{
      try{cam.stream=await navigator.mediaDevices.getUserMedia({video,audio:$('#camSound').checked?audio:false});}
      catch(err){
        if(!$('#camSound').checked)throw err;
        cam.stream=await navigator.mediaDevices.getUserMedia({video,audio:false});toast('Microphone unavailable, recording the picture only.');
      }
    }catch(err){toast(`Could not use the camera: ${err.message}`);cam.stream=null;return;}
    cam.sound=cam.stream.getAudioTracks().length>0;
    const picture=['video/webm;codecs=vp9','video/webm;codecs=vp8'];
    const mime=(cam.sound?picture.map(t=>t+',opus'):picture).concat(['video/webm']).find(t=>MediaRecorder.isTypeSupported(t));
    if(!mime){cam.stream.getTracks().forEach(t=>t.stop());toast('This browser cannot record WebM video. Upload a video file instead.');return;}
    listCameras();resetSelectedFile();
    const wrap=$('#preview');wrap.className='preview-wrap';
    wrap.innerHTML='<div class="cam-live"><video muted playsinline autoplay></video><span class="rec-badge"><i></i><b id="recTime">REC 0:00</b></span></div>';
    wrap.querySelector('video').srcObject=cam.stream;
    cam.chunks=[];cam.discard=false;cam.limit=Number($('#camLength').value)||0;
    cam.recorder=new MediaRecorder(cam.stream,{mimeType:mime,videoBitsPerSecond:2500000});
    cam.recorder.ondataavailable=e=>{if(e.data.size)cam.chunks.push(e.data);};
    cam.recorder.onstop=()=>{
      const kept=!cam.discard&&cam.chunks.length;const hadSound=cam.sound;
      cam.stream?.getTracks().forEach(t=>t.stop());cam.stream=null;cam.recorder=null;$('#camBtn').textContent='● Start camera';
      if(!kept){clearPreview();return;}
      const file=new File(cam.chunks,`camera-${Date.now()}.webm`,{type:'video/webm'});file._camera=true;file._hasSound=hadSound;
      selectFile(file);toast(`Recorded ${clock((Date.now()-cam.start)/1000)}. Click "Run AI analysis".`);
    };
    cam.start=Date.now();cam.recorder.start(1000);$('#camBtn').textContent='■ Stop recording';
    $('#analyzeBtn').disabled=true;$('#analyzeBtnLabel').textContent='Recording from the camera...';
    cam.tick=setInterval(()=>{const s=(Date.now()-cam.start)/1000;const el=$('#recTime');if(el)el.textContent=`REC ${clock(s)}${cam.limit?` / ${clock(cam.limit)}`:''}`;},250);
    if(cam.limit)cam.stopTimer=setTimeout(()=>stopCamera(),cam.limit*1000);
  }
  $('#camBtn').addEventListener('click',()=>{if(cam.recorder)stopCamera();else startCamera();});
  window.addEventListener('beforeunload',()=>stopCamera(true));
  // The same recording's sound goes through the audio model on the same pen, so the two fuse into one event summary.
  async function analyseTakeSound(file,pen){
    const form=new FormData();form.append('file',new File([file],file.name.replace(/\.webm$/,'-sound.webm'),{type:'audio/webm'}));
    form.append('media_type','audio');form.append('pen_id',pen);
    let strip;
    try{
      const data=await request('/api/analyze',{method:'POST',body:form});const r=data.result||{};
      if(r.status==='completed'){
        strip=`<div class="sound-strip"><strong>Sound from the same recording</strong><br>${escapeHtml(r.summary||'Analysed')}</div>`;
        const rule=$('#resultPanel .rule-strip'),card=$('#resultPanel .summary-card');
        if(rule&&fusionPanel(r.metrics))rule.outerHTML=fusionPanel(r.metrics);
        if(card&&r.event_summary)card.outerHTML=summaryPanel(r.event_summary);
        hydrateSummaryProvider();
      }else strip=`<div class="sound-strip"><strong>Sound could not be analysed</strong><br>${escapeHtml(r.message||r.summary||'The audio model returned no result.')}</div>`;
    }catch(err){strip=`<div class="sound-strip"><strong>Sound could not be analysed</strong><br>${escapeHtml(err.message)}</div>`;}
    const anchor=$('#resultPanel .rule-strip')||$('#resultPanel .summary-card');
    if(anchor)anchor.insertAdjacentHTML('beforebegin',strip);else $('#resultPanel').insertAdjacentHTML('beforeend',strip);
  }
  // The Live page (monitoring.js) draws its results with the same panels as AI Analysis.
  window.PigSenseUI={fusionPanel,summaryPanel,budgetPanel,tracksPanel,attachTrackOverlay,hydrateSummaryProvider};
  loadStatus();loadOverview();
})();
