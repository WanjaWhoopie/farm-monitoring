(() => {
  'use strict';
  // Farmer alerts page: the inbox of alerts raised by the models and fusion rules, message preview, acknowledge, and the
  // manual email/SMS send. (The scripted farm demo and the live-device page were removed: recordings from a camera or
  // microphone now go through AI Analysis, the same path as an upload.)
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
})();
