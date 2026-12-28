const PREFIX = 'mm1.checkpoint-preset.v1.';
const norm = s => typeof s === 'string' ? s.replace(/\\/g,'/').toLowerCase() : '';
const base = s => s.split('/').at(-1);
const cleanHash = s => typeof s === 'string' && /^[a-f0-9]{64}$/i.test(s) && !/^0+$/.test(s) ? s.toLowerCase() : '';
export const sameModel = (a,b) => !!a && !!b && a.file===b.file && a.adapted===b.adapted;
export async function checkpointRecord(file, { signal, fetcher=fetch }={}) {
  const path=norm(file), name=base(path), stem=name.replace(/\.[^.]+$/,'');
  if (!name || !stem || path.split('/').includes('..')) throw Error('Invalid loader selection.');
  const get=async (endpoint, params)=>{
    const r=await fetcher('/api/lm/checkpoints/'+endpoint+'?'+new URLSearchParams(params),{signal,cache:'no-store'});
    if (!r.ok) throw Error('LoRA Manager metadata is unavailable.');
    return r.json();
  };
  const scan=await get('list',{search:stem,page_size:100});
  if (!Array.isArray(scan.items) || !Number.isInteger(scan.total) || scan.total!==scan.items.length) throw Error('Checkpoint search was incomplete; no preset was selected.');
  const candidates=scan.items.filter(x=>{const p=norm(x.file_path);return p===path || p.endsWith('/'+path);});
  if (candidates.length!==1) throw Error(candidates.length?'Multiple matching files in LoRA Manager; no preset was selected.':'The selected file is not indexed in LoRA Manager.');
  const rec=candidates[0], hash=cleanHash(rec.sha256);
  if (!hash) throw Error('This checkpoint does not have a verified hash in LoRA Manager.');
  let notes=rec.civitai?.description || '';
  if (!notes) try { notes=(await get('metadata',{file_path:rec.file_path})).metadata?.description || ''; } catch(e) { if(signal?.aborted) throw e; }
  return {hash, notes:typeof notes==='string'?notes.slice(0,32000):'', version:rec.source_version_id ?? rec.civitai?.id ?? null};
}
export function notesText(html) {
  const inert=document.createElement('template');
  inert.innerHTML=html.replace(/<(?:br\s*\/?|\/(?:p|div|li|tr|h[1-6]))>/gi,'$&\n');
  for (const s of inert.content.querySelectorAll('script,style,template,iframe')) s.remove();
  return (inert.content.textContent ?? '').trim();
}
export function suggestions(text, options) {
  const lines=text.split(/\r?\n/).map(x=>x.replace(/\*\*|`/g,'').trim()).filter(Boolean);
  const stepLines=lines.map((x,i)=>({x,i})).filter(({x})=>/^\W*steps\s*:/i.test(x));
  const samplerLines=lines.map((line,i)=>({line,i})).filter(({line})=>/^\W*sampler\s*(?:\/\s*scheduler)?\s*:/i.test(line));
  // Only treat one explicit nearby Steps heading as describing a paired sampler/scheduler line.
  const samplerMap=new Map(options.sampler_name.map(s=>[s.toLowerCase(),s]));
  const scheduleMap=new Map(options.scheduler.map(s=>[s.toLowerCase(),s]));
  const canonical=s=>s.toLowerCase().replace(/^beta[_ -]57$/,'beta57');
  const result=[];
  for (const {line,i} of samplerLines) {
    const nearby=stepLines.filter(s=>Math.abs(s.i-i)<=2);
    const match=nearby.length===1 && nearby[0].x.match(/:\s*(\d{1,4})(?:\s+steps?)?(?=\s*(?:\(|$))/i);
    const steps=match?Number(match[1]):null;
    const body=line.slice(line.indexOf(':')+1);
    const paired=body.match(/^\s*([\w-]+)\s*\+\s*([\w-]+(?:\s*\/\s*[\w-]+)*)/i);
    if (paired) {for(const s of paired[2].split('/')) add(paired[1],s.trim(),line,steps);continue;}
    // Explicit "sampler (or alternate) + scheduler" applies the listed scheduler to both.
    const alternatives=body.match(/^\s*([\w-]+)\s*\(\s*or\s+([\w-]+)\s*\)\s*\+\s*([\w-]+(?:\s*\/\s*[\w-]+)*)/i);
    if(alternatives) for(const sampler of alternatives.slice(1,3))for(const s of alternatives[3].split('/')) add(sampler,s.trim(),line,steps);
  }
  function add(a,b,line,steps){
    const sampler_name=samplerMap.get(a.toLowerCase()), scheduler=scheduleMap.get(canonical(b));
    if(!sampler_name||!scheduler||result.some(x=>x.sampler_name===sampler_name&&x.scheduler===scheduler&&(x.steps??null)===(steps>0?steps:null)))return;
    result.push({sampler_name,scheduler,...(steps>0?{steps}:{}), source:line});
  }
  return result.slice(0,12);
}
export function getSaved(hash, storage=localStorage) {
  try{return cleanHash(hash) ? JSON.parse(storage.getItem(PREFIX+hash)||'null') : null;}catch{return null;}
}
export function setSaved(hash,preset,storage=localStorage) {
  if (!cleanHash(hash)) throw Error('A verified checkpoint hash is required.');
  storage.setItem(PREFIX+hash,JSON.stringify(preset));
}
const fieldLabels={sampling_mode:'Sampling mode',sampler_name:'Sampler',scheduler:'Scheduler',steps:'Steps',denoise:'Denoise'};
export function reviewDialog({file,record,error,current,native,options,blocked,revalidate,validate,apply}) {
  const make=(tag,text)=>{const n=document.createElement(tag);if(text!=null)n.textContent=text;return n;};
  const modal=make('dialog'); modal.className='mm1-checkpoint-review';
  modal.style.cssText='width:min(620px,94vw);max-height:88vh;overflow:auto;background:#141918;color:#e5eeea;border:1px solid #46665d;border-radius:12px;padding:18px;color-scheme:dark;font:14px system-ui';
  const title=make('h2','Checkpoint settings'); title.id='mm1-checkpoint-review-title';modal.setAttribute('aria-labelledby',title.id);
  const name=make('p',file);name.style.overflowWrap='anywhere';
  const status=make('p',blocked || error || 'No changes until you apply. Saved presets stay in this browser.');status.setAttribute('role','status');
  const scope=make('p','Only the fields below can change. Upstream model shifts and connected wires stay untouched.');
  const bar=make('div');bar.style.cssText='display:flex;flex-wrap:wrap;gap:8px;margin:10px 0';
  const button=(text,handler)=>{const b=make('button',text);b.type='button';b.style.cssText='padding:6px 10px;min-height:30px';b.addEventListener('click',handler);return b;};
  const input={};
  const form=make('div');form.style.cssText='display:grid;grid-template-columns:repeat(auto-fit,minmax(155px,1fr));gap:8px';
  for(const [key,label] of Object.entries(fieldLabels)){
    const row=make('label',label);row.style.cssText='display:grid;gap:4px'; const values=options[key];
    const w=make(values?'select':'input');w.name=key;
    if(values){w.append(new Option('Leave unchanged',''));for(const value of values)w.append(new Option(value,value));}
    else {w.type='number';w.placeholder='Leave unchanged';w.min=key==='steps'?1:0;w.max=key==='steps'?10000:1;w.step=key==='steps'?1:.01;}
    row.append(w); form.append(row);input[key]=w;
  }
  const fill=obj=>{for(const key of Object.keys(input))input[key].value=obj?.[key]??'';};
  const read=()=>Object.fromEntries(Object.entries(input).filter(([,w])=>w.value!=='').map(([k,w])=>[k,w.type==='number'?w.valueAsNumber:w.value]));
  const saved=record&&getSaved(record.hash);
  const text=record?.notes ? notesText(record.notes) : '';
  const recipes=suggestions(text,options);
  const source=make('p',saved?'Saved preset for this checkpoint':native?'Official native preset':'Review or enter sampler settings');source.setAttribute('aria-live','polite');
  fill(saved || native || (recipes.length===1?recipes[0]:{}));
  if(!saved&&!native&&recipes.length===1)source.textContent='Publisher suggestion: '+recipes[0].source;
  if(saved)bar.append(button('Saved preset',()=>{fill(saved);source.textContent='Saved preset for this checkpoint';}));
  if(native)bar.append(button('Official preset',()=>{fill(native);source.textContent='Official native preset';}));
  bar.append(button('Use current settings',()=>{fill(current);source.textContent='Copied from the current sampler; not automatically saved.';}));
  if(recipes.length){const picker=make('select');picker.setAttribute('aria-label','Publisher recipes');picker.append(new Option('Choose a publisher suggestion…',''));recipes.forEach((p,i)=>picker.append(new Option(`${p.sampler_name} · ${p.scheduler}${p.steps?` · ${p.steps} steps`:''}`,String(i))));picker.onchange=()=>{if(picker.value==='')return;const p=recipes[Number(picker.value)];fill(p);source.textContent=p.source;};bar.append(picker);}
  if(text){const details=make('details');details.open=!saved&&!native;details.append(make('summary','LoRA Manager · version-specific publisher notes'));const body=make('pre',text);body.style.cssText='white-space:pre-wrap;overflow-wrap:anywhere;max-height:165px;overflow:auto';details.append(body);modal.append(title,name,status,scope,bar,source,form,details);}
  else modal.append(title,name,status,scope,bar,source,form);
  const end=make('div');end.style.cssText='display:flex;flex-wrap:wrap;gap:8px;margin-top:12px';
  const run=mode=>{
    try {
      if(!revalidate())throw Error('Model or controls changed. Close and reopen this dialog.');
      const values=read();if(!Object.keys(values).length||Object.values(input).some(w=>!w.checkValidity()))throw Error('Enter at least one valid setting.');
      if(mode!=='save' && blocked)throw Error(blocked);
      validate(values);
      if(mode!=='apply')setSaved(record?.hash,values);
      if(mode!=='save')apply(values);
      if(mode==='save')status.textContent='Preset saved. The workflow was not changed.';
      else modal.close();
    } catch(e){status.textContent=e.message;}
  };
  const save=button('Save preset',()=>run('save'));save.disabled=!record||!!blocked;
  const use=button('Apply settings',()=>run('apply'));use.disabled=!!blocked;
  const both=button('Save & apply',()=>run('both'));both.disabled=!record||!!blocked;
  end.append(button('Close',()=>modal.close()),save,use,both);modal.append(end);
  modal.addEventListener('close',()=>modal.remove(),{once:true});document.body.append(modal);modal.showModal();return modal;
}
