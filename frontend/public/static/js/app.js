/**
 * Main page script: navigation, the AI Analysis page, results, history and the event summary.
 *
 * What a person does here, and what the script does about it:
 * 1. Chooses an image, video or sound file (or records one) and a pen name.
 * 2. Clicks "Run AI analysis": the file goes to `POST /api/analyze`, and the answer is drawn as boxes
 *    over the picture or video, an activity budget, a tracked-pigs table and the event summary.
 * 3. Can add a sound recording to a video so both end up in one summary.
 * 4. Can send the event summary as an SMS from the summary card.
 *
 * `monitoring.js` (loaded after this file) adds the Live and Alerts pages and reuses the panels
 * exported at the bottom of this file as `window.PigSenseUI`.
 */
(() => {
  'use strict';
  /**
   * Finds the first element that matches a CSS selector.
   *
   * @param {string} q CSS selector.
   * @returns {Element|null} The element, or null.
   */
  const $ = (q) => document.querySelector(q);
  /**
   * Finds every element that matches a CSS selector.
   *
   * @param {string} q CSS selector.
   * @returns {Element[]} A real array (not a NodeList).
   */
  const $$ = (q) => [...document.querySelectorAll(q)];
  /**
   * Picks the small symbol shown beside a recording.
   *
   * @param {string} type "image", "video" or "audio".
   * @returns {string} The symbol.
   */
  const iconFor = (type) => ({image:'▧',video:'▶',audio:'♫'})[type] || '▣';
  /**
   * Makes text safe to place inside HTML, so names and messages can never inject markup.
   *
   * @param {*} s Any value (null becomes an empty string).
   * @returns {string} The text with & < > " ' replaced by HTML codes.
   */
  const escapeHtml = (s) => String(s ?? '').replace(/[&<>"']/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
  /**
   * Writes a file size for people.
   *
   * @param {number} size Size in bytes.
   * @returns {string} For example "3.0 MB" or "37.2 KB".
   */
  const formatSize = (size) => size >= 1048576 ? `${(size/1048576).toFixed(1)} MB` : `${Math.max(.1,size/1024).toFixed(1)} KB`;
  /**
   * Writes a date and time in the viewer's own language and time zone.
   *
   * @param {string} s An ISO date text.
   * @returns {string} For example "Dec 5, 2026, 10:28 AM", or a dash when empty.
   */
  const formatDate = (s) => s ? new Date(s).toLocaleString(undefined,{dateStyle:'medium',timeStyle:'short'}) : '—';
  /**
   * Builds the coloured status label for a model or analysis state.
   *
   * @param {string} status "completed", "ready", "error", "missing" or "not_configured".
   * @returns {string} HTML for the label.
   */
  const badge = (status) => {
    const label = ({completed:'Analyzed',not_configured:'Not processed',error:'Model error',ready:'Adapter found',missing:'Missing',})[status] || 'Not connected';
    const cls = ({completed:'ready',ready:'ready',error:'error',missing:'error',not_configured:'warning'})[status] || 'muted';
    return `<span class="status status-${cls}">${label}</span>`;
  };
  /**
   * Everything the page remembers between clicks.
   *
   * `mediaType` is the chosen tab, `selectedFile` the file waiting to be analysed, `pairAudio` the sound
   * recording to analyse with a video, and `history` the rows shown on the History page.
   */
  const state = {mediaType:'image', selectedFile:null, previewUrl:null, currentResult:null, status:null, history:[], recorder:null, stream:null, chunks:[]};
  let toastTimer;
  /**
   * Shows a short message at the bottom of the page for a few seconds.
   *
   * @param {string} message The text to show.
   */
  function toast(message) {
    const node=$('#toast'); node.textContent=message; node.classList.add('visible');
    clearTimeout(toastTimer); toastTimer=setTimeout(()=>node.classList.remove('visible'),4200);
  }
  /**
   * Calls the server and returns its JSON answer.
   *
   * @param {string} url Address to call.
   * @param {RequestInit} [options] Fetch options (method, headers, body).
   * @returns {Promise<object>} The parsed answer.
   * @throws {Error} With the server's own message when the answer is not OK.
   */
  async function request(url, options) {
    const response=await fetch(url,options);
    let body; try { body=await response.json(); } catch { body={detail:response.statusText}; }
    if (!response.ok) throw new Error(typeof body.detail==='string' ? body.detail : JSON.stringify(body.detail || body));
    return body;
  }
  /**
   * Switches to another page of the app (Overview, AI Analysis, Live, Alerts, History, Models).
   *
   * Shows that page, highlights its menu item, updates the title and refreshes its data.
   *
   * @param {string} page Page name, as in the `data-page` attribute.
   */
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
  /**
   * Asks the server whether the pig detector and the sound model are ready and shows the answer
   * on the Overview and Model connections pages.
   */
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
  /**
   * Fills the Overview page: the four counters and the list of recent activity.
   */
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
  /**
   * Empties the preview and result areas, back to "Nothing to preview yet".
   */
  function clearPreview(){
    if(state.previewUrl?.startsWith('blob:')) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl=null;
    $('#preview').className='preview-empty';
    $('#preview').innerHTML='<div class="preview-icon">◫</div><strong>Nothing to preview yet</strong><p>Choose a recording to see it here.</p>';
    $('#resultPanel').classList.add('hidden'); $('#resultStatus').className='status status-muted';$('#resultStatus').textContent='Awaiting input';
  }
  /**
   * Switches the Image / Video / Audio tab.
   *
   * Updates which file types are accepted and shows only the controls for that kind (microphone for
   * audio; camera, frame rate and the extra sound file for video). Clears any previous file.
   *
   * @param {string} type "image", "video" or "audio".
   */
  function changeType(type) {
    state.mediaType=type;
    $$('.type-option').forEach(el=>el.classList.toggle('active',el.dataset.type===type));
    $('#uploadTypes').textContent=({image:'JPG, PNG, WEBP',video:'MP4, MOV, WEBM',audio:'WAV, MP3, M4A, OGG, WEBM'})[type];
    $('#fileInput').accept=({image:'image/jpeg,image/png,image/webp',video:'video/mp4,video/quicktime,video/webm',audio:'audio/wav,audio/mpeg,audio/mp4,audio/ogg,audio/webm,.m4a'})[type];
    $('#recordArea').classList.toggle('hidden',type!=='audio');
    $('#camArea').classList.toggle('hidden',type!=='video');
    $('#pairAudioField').classList.toggle('hidden',type!=='video');
    clearPairAudio();
    stopCamera(true);
    resetSelectedFile();
  }
  $$('.type-option').forEach(el=>el.addEventListener('click',()=>changeType(el.dataset.type)));
  /**
   * ---- Video tab: an optional sound recording that is analysed together with the video.
   */
  /**
   * Forgets the sound recording that was added to a video.
   */
  function clearPairAudio(){state.pairAudio=null;$('#pairAudioInput').value='';$('#pairAudioName').textContent='None added';$('#pairAudioClear').classList.add('hidden');}
  $('#pairAudioBtn').addEventListener('click',()=>$('#pairAudioInput').click());
  $('#pairAudioClear').addEventListener('click',clearPairAudio);
  $('#pairAudioInput').addEventListener('change',e=>{
    const file=e.target.files?.[0];if(!file)return;
    const ext=(file.name.split('.').pop()||'').toLowerCase();
    if(!['wav','mp3','m4a','ogg','webm'].includes(ext)){toast('Choose a sound file (WAV, MP3, M4A, OGG or WEBM).');clearPairAudio();return;}
    if(file.size===0||file.size>500*1024*1024){toast('The sound file is empty or larger than 500 MB.');clearPairAudio();return;}
    state.pairAudio=file;$('#pairAudioName').textContent=`${file.name} (${formatSize(file.size)})`;$('#pairAudioClear').classList.remove('hidden');
  });
  /**
   * Forgets the chosen file and puts the Run button back to "Select a file to continue".
   */
  function resetSelectedFile(){
    state.selectedFile=null;$('#fileInput').value='';$('#fileSelected').classList.add('hidden');
    $('#analyzeBtn').disabled=true;$('#analyzeBtnLabel').textContent='Select a file to continue';clearPreview();
  }
  $('#removeFile').addEventListener('click',resetSelectedFile);
  /**
   * Checks a chosen file before it is accepted.
   *
   * @param {File} file The file the person picked.
   * @returns {boolean} True if the type and size are fine; otherwise a message is shown and false returned.
   */
  function validate(file){
    const ext=(file.name.split('.').pop() || '').toLowerCase();
    const exts=({image:['jpg','jpeg','png','webp'],video:['mp4','mov','webm'],audio:['wav','mp3','m4a','ogg','webm']})[state.mediaType];
    if(!exts.includes(ext)){toast(`Choose a supported ${state.mediaType} file.`);return false;}
    if(file.size>500*1024*1024){toast('Maximum file size is 500 MB.');return false;}
    if(file.size===0){toast('The selected file is empty.');return false;}
    return true;
  }
  /**
   * Accepts a file for analysis: shows it in the preview and enables the Run button.
   *
   * @param {File} file The picked, dropped or recorded file.
   */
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
  /**
   * Shows a recording in the preview area: a picture, a video player or a sound player.
   *
   * For images and videos a transparent canvas is laid on top so detected boxes can be drawn over it.
   *
   * @param {string} url Where to load the media from.
   * @param {string} type "image", "video" or "audio".
   * @param {object} [result] An earlier analysis result, so its boxes are drawn straight away.
   */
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
  /**
   * One colour per tracked pig, reused in turn when there are more pigs than colours.
   */
  const TRACK_COLORS=['#4bf4a9','#ffb454','#5ab0ff','#ff6b8b','#c792ff','#f9e65c','#40e0d0','#ff8c42','#9be564','#ff5fd2'];
  // Draws each tracked pig's box over the playing video, coloured by track id and labelled
  // "#id behaviour". Detections carry t (seconds) and boxes in the 1280x720 space the models saw.
  /**
   * Draws each tracked pig's box over a playing video.
   *
   * Boxes are coloured by track number and labelled "#number behaviour". While the video plays, the
   * box set closest in time to the playhead is drawn, and nothing is drawn if none is within 0.75 s.
   * Detections carry their time `t` (seconds) and boxes in the 1280x720 space the models used.
   * A "Full screen" button puts the video and its boxes on screen together (the browser's own
   * full-screen button would show the video without them).
   *
   * @param {HTMLVideoElement} video The video player.
   * @param {HTMLCanvasElement} canvas The canvas laid over it.
   * @param {object[]} detections Detections from the analysis result.
   */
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
    // The native full-screen button would show the video alone, without the boxes. Full screen is
    // done on the wrapper instead, so the canvas goes with the video, and the canvas is fitted to
    // the picture itself (the video is letterboxed inside the screen).
    const stage=canvas.parentElement;
    const fit=()=>{
      const vw=video.videoWidth,vh=video.videoHeight,cw=video.clientWidth,ch=video.clientHeight;
      if(!vw||!vh||!cw||!ch)return;
      const k=Math.min(cw/vw,ch/vh),w=vw*k,h=vh*k;
      Object.assign(canvas.style,{left:`${video.offsetLeft+(cw-w)/2}px`,top:`${video.offsetTop+(ch-h)/2}px`,width:`${w}px`,height:`${h}px`});
    };
    video.setAttribute('controlslist','nofullscreen');
    if(stage&&!stage.querySelector('.fs-btn')){
      const btn=document.createElement('button');btn.type='button';btn.className='fs-btn';btn.textContent='⛶ Full screen';
      btn.addEventListener('click',()=>{if(document.fullscreenElement===stage)document.exitFullscreen();else stage.requestFullscreen?.();});
      stage.append(btn);
      document.addEventListener('fullscreenchange',()=>{btn.textContent=document.fullscreenElement===stage?'✕ Exit full screen':'⛶ Full screen';setTimeout(()=>{fit();draw();},60);});
      window.addEventListener('resize',()=>{fit();draw();});
      video.addEventListener('loadedmetadata',()=>{fit();draw();});
    }
    let raf=0;const loop=()=>{draw();if(!video.paused&&!video.ended)raf=requestAnimationFrame(loop);};
    video.addEventListener('play',()=>{cancelAnimationFrame(raf);loop();});
    ['pause','seeked','timeupdate','loadeddata'].forEach(ev=>video.addEventListener(ev,draw));
    fit();draw();
  }
  /**
   * Names for severity 0 to 3, in order.
   */
  const SEVERITY=['normal','watch','alert','urgent'];
  /**
   * The seven behaviours, in the order they are listed.
   */
  const BUDGET_ORDER=['sleep','investigating','eat','standing','lying','walk','drink'];
  /**
   * Builds the "Alert rules" strip: whether the rules were checked, and which fired.
   *
   * @param {object} m The result's `metrics`.
   * @returns {string} HTML, or an empty string when the result has no rule information.
   */
  function fusionPanel(m){
    if(!m||typeof m.severity!=='number')return '';
    const fired=(m.fired_rules||[]).map(escapeHtml).join(', ');
    const anyBaseline=m.baseline_status&&Object.values(m.baseline_status).some(Boolean);
    if(m.baseline_status&&!anyBaseline)return `<div class="rule-strip"><strong>Alert rules: not checked yet</strong><span>this pen has no history to compare with</span></div>`;
    return `<div class="rule-strip sev-${m.severity}"><strong>Alert rules: ${SEVERITY[m.severity]||m.severity}</strong><span>${fired?`triggered: ${fired}`:'nothing triggered'}</span></div>`;
  }
  /**
   * How summaries are delivered (dry run or a real SMS), loaded from the server.
   */
  let summaryProvider=null;
  /**
   * Builds the Event summary card: the message, the 24-byte record and the Send button.
   *
   * @param {object} es The result's `event_summary`.
   * @returns {string} HTML, or an empty string when there is no summary.
   */
  function summaryPanel(es){
    if(!es||!es.record)return '';
    const sev=Number(es.severity)||0;
    return `<div class="summary-card sev-${sev}"><div class="summary-head"><h4>Event summary</h4><span class="chip sev-${sev}">${escapeHtml(es.severity_name)}</span></div>
    <small class="muted">The message for this 5-minute window. Delivery: ${escapeHtml(es.delivery)}.</small>
    <pre class="summary-msg">${escapeHtml(es.message)}</pre>
    <div class="summary-meta">24-byte record <code>${escapeHtml(es.binary_hex)}</code> &middot; the same data as JSON is ${escapeHtml(es.json_bytes)} bytes</div>
    <details><summary>Record fields</summary><pre class="summary-json">${escapeHtml(JSON.stringify(es.record,null,1))}</pre></details>
    <div class="summary-send"><button class="btn btn-outline" type="button" data-send-summary="${escapeHtml(es.pen_id)}">Send latest summary for this pen</button><small class="muted summary-status"></small></div></div>`;
  }
  /**
   * Fills the small status line under the Send button. It says "Clicking sends a real SMS" when SMS is set
   * up, and stays empty in a dry run.
   */
  async function hydrateSummaryProvider(){
    const els=$$('.summary-status');if(!els.length)return;
    let text;
    try{
      const p=summaryProvider=await request('/api/event-summary/provider');
      text=p.sends_real_messages
        ?`${p.ready?'Clicking sends a real SMS.':'SMS is not set up yet.'}`
        :'';
    }catch{text='';}
    els.forEach(el=>{el.textContent=text;});
  }
  /**
   * Send button on any Event summary card (AI Analysis and Live pages).
   * Asks for confirmation first when a real SMS will be sent, then shows the outcome.
   */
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
  /**
   * Builds the Pen activity budget: one bar per behaviour showing its share of the pigs' time.
   *
   * @param {object} b Share (0 to 1) for each behaviour.
   * @returns {string} HTML, or an empty string when there is no budget.
   */
  function budgetPanel(b){
    if(!b||typeof b!=='object')return '';
    const rows=BUDGET_ORDER.filter(k=>k in b).map(k=>`<div class="bar-row"><span>${escapeHtml(k)}</span><div class="bar"><i style="width:${Math.round(b[k]*100)}%"></i></div><b>${Math.round(b[k]*100)}%</b></div>`).join('');
    return `<div class="detection-list"><h4>Pen activity budget</h4><small class="muted">Share of the pigs' time spent on each behaviour.</small>${rows}</div>`;
  }
  /**
   * Builds the table of tracked pigs: id, frames followed, time span and the usual behaviour.
   *
   * @param {object[]} tracks The result's `metrics.tracks`.
   * @returns {string} HTML, or an empty string when there are no tracks.
   */
  function tracksPanel(tracks){
    if(!Array.isArray(tracks)||!tracks.length)return '';
    const rows=tracks.map(t=>`<tr><td><i class="dot" style="background:${TRACK_COLORS[t.track_id%TRACK_COLORS.length]}"></i>#${t.track_id}</td><td>${t.frames_tracked}</td><td>${t.first_seen_s}s &ndash; ${t.last_seen_s}s</td><td>${escapeHtml(t.dominant_behaviour)}</td></tr>`).join('');
    return `<div class="detection-list"><h4>Tracked pigs (${tracks.length})</h4><small class="muted">A pig that goes out of sight and returns gets a new number, so tracks can outnumber pigs.</small><table class="track-table"><thead><tr><th>Track</th><th>Frames</th><th>Followed</th><th>Mostly</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  }
  /**
   * Draws a labelled box around each pig detected in a still image.
   *
   * @param {HTMLImageElement} img The picture.
   * @param {HTMLCanvasElement} canvas The canvas laid over it.
   * @param {object[]} detections Detections with `box` [x1, y1, x2, y2], `label` and `confidence`.
   */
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
  /**
   * Shows an analysis result as a summary line, a row of key figures and tabs (Summary with the alert rules,
   * event summary, sound and activity; Pigs; Details), so nothing needs a long scroll.
   *
   * @param {object} result The result returned by the server.
   * @param {string} [analysisId] Id of the saved analysis, used for links and the sound player.
   */
  function renderResult(result,analysisId){
    const output=normalizeOutput(result);
    state.currentResult=output;
    $('#resultStatus').outerHTML=`<span class="status status-${output.status==='completed'?'ready':output.status==='error'?'error':'warning'}" id="resultStatus">${output.status==='completed'?'AI completed':output.status==='error'?'Inference error':'Awaiting model'}</span>`;
    const m=output.metrics||{};
    const metrics=Object.entries(m).filter(([,v])=>['number','string'].includes(typeof v));
    const events=output.events||[];
    const detections=output.detections||[];
    const isSound=!!output.spectrogram;
    const tiles=[];
    if(typeof m.pig_count==='number')tiles.push(['Pigs seen',Math.round(m.pig_count)]);
    const top=Object.entries(m.budget||{}).sort((a,b)=>b[1]-a[1])[0];
    if(top)tiles.push(['Main activity',`${top[0]} ${Math.round(top[1]*100)}%`]);
    if(isSound)tiles.push(['Chance of distress',Math.round((m.negative_valence||0)*100)+'%']);
    if(typeof m.severity==='number')tiles.push(['Alert level',SEVERITY[m.severity]||m.severity,`sev-${m.severity}`]);
    const details=`${metrics.length?`<div class="metric-grid">${metrics.map(([k,v])=>`<div class="metric"><strong>${escapeHtml(v)}</strong><small>${escapeHtml(k.replaceAll('_',' '))}</small></div>`).join('')}</div>`:''}
    ${detections.length?`<div class="detection-list"><h4>Detections (${detections.length})</h4>${detections.slice(0,40).map(d=>`<div class="detection-item"><span>${escapeHtml(d.label||'Object')}</span><b>${typeof d.confidence==='number'?Math.round(d.confidence*100)+'%':'—'}</b></div>`).join('')}</div>`:''}
    ${events.length?`<div class="detection-list"><h4>Events (${events.length})</h4>${events.slice(0,30).map(e=>`<div class="detection-item"><span>${escapeHtml(e.label||e.type||'Event')}${e.rule?` &middot; ${escapeHtml(e.rule)} rule`:''}</span><b>${typeof e.confidence==='number'?Math.round(e.confidence*100)+'%':''}</b></div>`).join('')}</div>`:''}
    ${analysisId?`<a href="/api/media/${encodeURIComponent(analysisId)}" class="recording-open" target="_blank" rel="noopener">Open saved recording ↗</a>`:''}`;
    const sound=isSound?spectrogramPanel(output.spectrogram,analysisId?`/api/media/${encodeURIComponent(analysisId)}`:state.previewUrl,''):'';
    const panes=[
      ['summary','Summary',`<div class="sum-grid"><div class="sum-col">${fusionPanel(m)}${summaryPanel(output.event_summary)}</div><div class="sum-col"><div class="sound-slot">${sound}</div>${budgetPanel(m.budget)}</div></div>`],
      tracksPanel(m.tracks)?['pigs','Pigs',tracksPanel(m.tracks)]:null,
      ['details','Details',details],
    ].filter(Boolean);
    $('#resultPanel').innerHTML=`<div class="result-title">${escapeHtml(output.summary||'Processing result')}</div>
    ${output.message?`<p class="result-text">${escapeHtml(output.message)}</p>`:''}
    ${output.status==='not_configured'?'<div class="hint-strip">No prediction was made. Visit <strong>Model connections</strong> for integration steps.</div>':''}
    <div class="kpi-row">${tiles.map(([l,v,c])=>`<div class="kpi ${c||''}"><strong>${escapeHtml(v)}</strong><small>${escapeHtml(l)}</small></div>`).join('')}</div>
    <div class="result-tabs" role="tablist">${panes.map(([id,label])=>`<button type="button" role="tab" class="result-tab" data-tab="${id}">${label}</button>`).join('')}</div>
    ${panes.map(([id,,html])=>`<div class="tab-pane" data-pane="${id}">${html}</div>`).join('')}`;
    $('#resultPanel').classList.remove('hidden');
    showResultTab('summary');
    paintSpectrograms($('#resultPanel'));
    hydrateSummaryProvider();
  }
  /**
   * Shows one tab of the result and hides the others.
   *
   * @param {string} id Tab name: "summary", "pigs" or "details".
   */
  function showResultTab(id){
    $$('#resultPanel .result-tab').forEach(b=>b.classList.toggle('active',b.dataset.tab===id));
    $$('#resultPanel .tab-pane').forEach(p=>p.classList.toggle('active',p.dataset.pane===id));
  }
  $('#resultPanel').addEventListener('click',e=>{const b=e.target.closest('.result-tab');if(b)showResultTab(b.dataset.tab);});
  /**
   * Maps a loudness from 0 to 255 to a colour, dark purple (quiet) to yellow (loud).
   *
   * @param {number} v Loudness byte.
   * @returns {number[]} Red, green and blue, each 0 to 255.
   */
  function specColor(v){
    const stops=[[0,[13,8,60]],[85,[120,28,109]],[170,[237,105,37]],[255,[252,255,164]]];
    for(let i=1;i<stops.length;i++){
      if(v<=stops[i][0]){const [a,ca]=stops[i-1],[b,cb]=stops[i],t=(v-a)/(b-a);return ca.map((c,k)=>Math.round(c+(cb[k]-c)*t));}
    }
    return stops[3][1];
  }
  /**
   * Builds the Sound panel: the picture the audio model looked at, with a player whose position moves
   * across it, and a plain-language note on what it shows.
   *
   * @param {object} spec The result's `spectrogram` (rows, cols, fmin, fmax, seconds, clip_seconds, data).
   * @param {string} audioUrl Where to play the sound from.
   * @param {string} summary The one-line verdict, shown under the picture.
   * @returns {string} HTML.
   */
  function spectrogramPanel(spec,audioUrl,summary){
    if(!spec||!spec.data)return '';
    const khz=v=>v>=1000?`${v/1000} kHz`:`${v} Hz`;
    const clip=Number(spec.clip_seconds)||1;
    return `<div class="spec-card"><div class="spec-head"><h4>What the model heard</h4><small class="muted">Sound picture (spectrogram): pitch upwards, time to the right, brighter means louder.</small></div>
    <div class="spec-frame"><div class="spec-axis"><span>${khz(spec.fmax)}</span><span>${khz(spec.fmin)}</span></div>
    <div class="spec-plot"><canvas class="spec-canvas" width="${spec.cols}" height="${spec.rows}" data-rows="${spec.rows}" data-cols="${spec.cols}" data-pixels="${spec.data}" data-clip="${clip}" data-seconds="${spec.seconds||1}"></canvas><div class="spec-playhead"></div></div></div>
    <div class="spec-axis-x"><span>0 s</span><span>${(spec.seconds||1)} s</span></div>
    ${audioUrl?`<audio class="spec-audio" controls preload="metadata" src="${escapeHtml(audioUrl)}"></audio>`:''}
    <small class="muted">${clip>(spec.seconds||1)+0.05?`The model scores the middle ${spec.seconds||1} s of this ${clip.toFixed(1)} s recording; the line shows where playback is inside that part.`:'The model scores this whole recording.'}</small>
    ${summary?`<p class="spec-verdict">${escapeHtml(summary)}</p>`:''}</div>`;
  }
  /**
   * Draws every unpainted spectrogram inside an element and links each one to its player, so a line
   * moves across the picture while the sound plays.
   *
   * @param {Element} root Element that holds the spectrogram panel(s).
   */
  function paintSpectrograms(root){
    root.querySelectorAll('canvas.spec-canvas:not([data-done])').forEach(cv=>{
      cv.dataset.done='1';
      const rows=+cv.dataset.rows,cols=+cv.dataset.cols;
      const bytes=Uint8Array.from(atob(cv.dataset.pixels),c=>c.charCodeAt(0));
      const ctx=cv.getContext('2d'),img=ctx.createImageData(cols,rows);
      for(let r=0;r<rows;r++)for(let c=0;c<cols;c++){
        const [R,G,B]=specColor(bytes[r*cols+c]);const o=((rows-1-r)*cols+c)*4;
        img.data[o]=R;img.data[o+1]=G;img.data[o+2]=B;img.data[o+3]=255;
      }
      ctx.putImageData(img,0,0);
      const card=cv.closest('.spec-card'),audio=card.querySelector('audio'),head=card.querySelector('.spec-playhead');
      if(!audio)return;
      const clip=+cv.dataset.clip,secs=+cv.dataset.seconds,offset=Math.max(0,(clip-secs)/2);
      const move=()=>{
        const x=(audio.currentTime-offset)/secs;
        head.style.display=(x>=0&&x<=1)?'block':'none';head.style.left=`${Math.min(1,Math.max(0,x))*100}%`;
        if(!audio.paused)requestAnimationFrame(move);
      };
      ['play','seeked','timeupdate','loadedmetadata'].forEach(ev=>audio.addEventListener(ev,move));
      head.style.display='none';
    });
  }
  /**
   * Guards against a missing or malformed result so the page never breaks.
   *
   * @param {*} r Whatever the server returned.
   * @returns {object} The result, or a safe "Invalid model response" result.
   */
  function normalizeOutput(r){return (r&&typeof r==='object')?r:{status:'error',summary:'Invalid model response',metrics:{},detections:[],events:[]};}
  /**
   * Run AI analysis button: uploads the file, shows the result, then analyses the added sound (if any)
   * on the same pen so video and sound fuse into one summary.
   */
  $('#analyzeBtn').addEventListener('click',async()=>{
    if(!state.selectedFile)return;
    const pen=$('#penId').value.trim();if(!pen){toast('Enter a pen or location label.');return;}
    const form=new FormData();form.append('file',state.selectedFile);form.append('media_type',state.mediaType);form.append('pen_id',pen);
    $('#analyzeBtn').disabled=true;$('#analyzeBtnLabel').textContent=state.pairAudio?'Processing video and sound...':'Processing recording...';
    $('#resultStatus').className='status status-warning';$('#resultStatus').textContent='Processing';
    try {
      const data=await request('/api/analyze',{method:'POST',body:form});
      renderResult(data.result,data.id);
      if(state.mediaType==='image'){
        const img=$('#preview img');const canvas=$('#preview canvas');
        if(img&&canvas){if(img.complete)drawBoxes(img,canvas,data.result.detections);else img.onload=()=>drawBoxes(img,canvas,data.result.detections);}
      } else if(state.mediaType==='video'){
        attachTrackOverlay($('#preview video'),$('#preview canvas'),data.result.detections);
        const sound=state.pairAudio||(state.selectedFile._camera&&state.selectedFile._hasSound?state.selectedFile:null);
        if(sound)await analyseSound(sound,pen);
      }
      toast(data.status==='completed'?'AI analysis finished and saved.':data.status==='error'?'Recording saved, but model inference failed.':'Recording saved. Connect an AI model to generate predictions.');
      loadOverview();
    } catch(err) {$('#resultStatus').textContent='Upload failed';$('#resultStatus').className='status status-error';toast(`Could not upload: ${err.message}`);}
    finally {$('#analyzeBtn').disabled=false;$('#analyzeBtnLabel').textContent='Run AI analysis';}
  });
  /**
   * Loads the saved recordings for the History page (optionally filtered by kind) and draws them.
   */
  async function loadHistory(){
    try {state.history=await request(`/api/history?limit=250${$('#historyFilter').value?`&media_type=${encodeURIComponent($('#historyFilter').value)}`:''}`);renderHistory();}
    catch(err){toast(`Could not load history: ${err.message}`);}
  }
  /**
   * Draws the History table from `state.history`.
   */
  function renderHistory(){
    $('#historyBody').innerHTML=state.history.length?state.history.map(item=>`<tr><td><div class="table-file"><div class="table-icon">${iconFor(item.media_type)}</div><div><strong>${escapeHtml(item.original_name)}</strong><small>${escapeHtml(formatSize(item.size_bytes))} · ${escapeHtml(item.media_type)}</small></div></div></td><td>${escapeHtml(item.pen_id)}</td><td>${escapeHtml(formatDate(item.created_at))}</td><td>${badge(item.status)}</td><td><button class="table-link" data-open="${item.id}">View</button><button class="table-delete" data-delete="${item.id}" title="Delete recording">×</button></td></tr>`).join(''):'<tr><td colspan="5" class="history-empty">No recordings saved yet.</td></tr>';
  }
  $('#historyFilter').addEventListener('change',loadHistory);
  /**
   * History table buttons: View reopens a saved result; the cross deletes a recording after confirmation.
   */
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
  /**
   * Microphone recording on the Audio tab: starts and stops a recording, which then becomes the selected file.
   */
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
  /**
   * ---- Camera recording on the Video tab. The clip becomes the selected file and goes through the same
   * Run AI analysis path as an upload.
   */
  /**
   * State of the camera recording in progress: stream, recorder, timers and the chosen length.
   */
  const cam={stream:null,recorder:null,chunks:[],stopTimer:null,tick:null,start:0,limit:0,discard:false,sound:false};
  /**
   * Writes seconds as minutes:seconds.
   *
   * @param {number} s Seconds.
   * @returns {string} For example "1:05".
   */
  const clock=s=>`${Math.floor(s/60)}:${String(Math.floor(s%60)).padStart(2,'0')}`;
  /**
   * Fills the camera drop-down with the cameras the browser can see.
   */
  async function listCameras(){
    try{
      const devices=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');const chosen=$('#camDevice').value;
      $('#camDevice').innerHTML='<option value="">Default camera</option>'+devices.map((d,i)=>`<option value="${escapeHtml(d.deviceId)}">${escapeHtml(d.label||`Camera ${i+1}`)}</option>`).join('');
      if([...$('#camDevice').options].some(o=>o.value===chosen))$('#camDevice').value=chosen;
    }catch{}
  }
  /**
   * Stops the camera recording and turns the camera off.
   *
   * @param {boolean} [discard=false] True to throw the recording away instead of keeping it.
   */
  function stopCamera(discard=false){
    clearTimeout(cam.stopTimer);clearInterval(cam.tick);cam.stopTimer=cam.tick=null;
    if(cam.recorder&&cam.recorder.state==='recording'){cam.discard=discard;cam.recorder.stop();return;}
    cam.stream?.getTracks().forEach(t=>t.stop());cam.stream=null;cam.recorder=null;
    $('#camBtn').textContent='● Start camera';
  }
  /**
   * Starts recording from the chosen camera (and the microphone, if ticked).
   *
   * Voice processing is switched off because it would flatten animal sounds. If the microphone is not
   * available the picture alone is recorded. When recording stops, the clip becomes the selected file.
   */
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
  // The sound goes through the audio model on the same pen, so video and sound end up in one event summary.
  /**
   * Sends a sound recording to the audio model on the same pen as the video, then refreshes the alert
   * rules and event summary on screen so they now include the sound.
   *
   * @param {File} file A sound file, or a camera recording whose sound track is analysed.
   * @param {string} pen Pen name.
   */
  async function analyseSound(file,pen){
    const form=new FormData();form.append('file',file._camera?new File([file],file.name.replace(/\.webm$/,'-sound.webm'),{type:'audio/webm'}):file);
    form.append('media_type','audio');form.append('pen_id',pen);
    let pane;
    try{
      const data=await request('/api/analyze',{method:'POST',body:form});const r=data.result||{};
      if(r.status==='completed'){
        const rule=$('#resultPanel .rule-strip'),card=$('#resultPanel .summary-card');
        if(rule&&fusionPanel(r.metrics))rule.outerHTML=fusionPanel(r.metrics);
        if(card&&r.event_summary)card.outerHTML=summaryPanel(r.event_summary);
        hydrateSummaryProvider();
        pane=`<div class="sound-strip"><strong>Sound analysed with this video</strong><br>${escapeHtml(r.summary||'Analysed')}</div>${spectrogramPanel(r.spectrogram,URL.createObjectURL(file),'')}`;
      }else pane=`<div class="sound-strip"><strong>Sound could not be analysed</strong><br>${escapeHtml(r.message||r.summary||'The audio model returned no result.')}</div>`;
    }catch(err){pane=`<div class="sound-strip"><strong>Sound could not be analysed</strong><br>${escapeHtml(err.message)}</div>`;}
    addSoundTab(pane);
  }
  /**
   * Puts the sound (spectrogram, player and verdict) into the Summary tab of the open result.
   *
   * @param {string} html Contents of the tab.
   */
  function addSoundTab(html){
    const slot=$('#resultPanel .sound-slot');if(!slot)return;
    slot.innerHTML=html;paintSpectrograms(slot);showResultTab('summary');
  }

  // The Live page (monitoring.js) draws its results with the same panels as AI Analysis.
  /**
   * The panels that the Live page (monitoring.js) reuses so both pages show results the same way.
   */
  window.PigSenseUI={spectrogramPanel,paintSpectrograms,fusionPanel,summaryPanel,budgetPanel,tracksPanel,attachTrackOverlay,hydrateSummaryProvider};
  loadStatus();loadOverview();
})();
