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
    resetSelectedFile();
  }
  $$('.type-option').forEach(el=>el.addEventListener('click',()=>changeType(el.dataset.type)));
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
      const video=document.createElement('video');video.className='preview-media';video.controls=true;video.src=url;video.preload='metadata';container.append(video);
    } else {
      const audio=document.createElement('audio');audio.controls=true;audio.src=url;container.append(audio);
    }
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
    const metrics=Object.entries(output.metrics||{});
    const events=output.events||[];
    const detections=output.detections||[];
    $('#resultPanel').innerHTML=`<div class="result-title">${escapeHtml(output.summary||'Processing result')}</div>
    ${output.message?`<p class="result-text">${escapeHtml(output.message)}</p>`:''}
    ${output.status==='not_configured'?'<div class="hint-strip">No prediction was made. Visit <strong>Model connections</strong> for integration steps.</div>':''}
    ${metrics.length?`<div class="metric-grid">${metrics.map(([k,v])=>`<div class="metric"><strong>${escapeHtml(v)}</strong><small>${escapeHtml(k.replaceAll('_',' '))}</small></div>`).join('')}</div>`:''}
    ${detections.length?`<div class="detection-list"><h4>Detections (${detections.length})</h4>${detections.slice(0,40).map(d=>`<div class="detection-item"><span>${escapeHtml(d.label||'Object')}</span><b>${typeof d.confidence==='number'?Math.round(d.confidence*100)+'%':'—'}</b></div>`).join('')}</div>`:''}
    ${events.length?`<div class="detection-list"><h4>Events (${events.length})</h4>${events.slice(0,30).map(e=>`<div class="detection-item"><span>${escapeHtml(e.label||e.type||'Event')}</span><b>${typeof e.confidence==='number'?Math.round(e.confidence*100)+'%':''}</b></div>`).join('')}</div>`:''}
    ${analysisId?`<a href="/api/media/${encodeURIComponent(analysisId)}" class="recording-open" target="_blank" rel="noopener">Open saved recording ↗</a>`:''}`;
    $('#resultPanel').classList.remove('hidden');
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
      state.stream=await navigator.mediaDevices.getUserMedia({audio:true});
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
  loadStatus();loadOverview();
})();
