import {api} from '../../scripts/api.js';

const uuid=()=>crypto.randomUUID?.()??Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,'0')).join('');
const generate=()=>String(crypto.getRandomValues(new Uint32Array(1))[0]);
function el(parent,tag,text='',cls=''){
  const n=document.createElement(tag);if(cls)n.className=cls;if(text)n.textContent=text;parent.append(n);return n;
}
function button(parent,text,fn,tip='',style=''){
  const n=el(parent,'button',text,style);n.type='button';n.onclick=fn;if(tip)n.title=tip;return n;
}
function field(parent,value,onchange,type='text'){
  const n=el(parent,'input');n.type=type;if(type==='checkbox')n.checked=!!value;else n.value=value??'';
  n.onchange=()=>onchange(type==='checkbox'?n.checked:type==='number'?n.valueAsNumber:n.value,n);return n;
}
function check(parent,text,value,cb){const l=el(parent,'label');const n=field(l,value,cb,'checkbox');el(l,'span',text);return n;}
function numeric(parent,text,value,cb,min,max,step=1){const l=el(parent,'label',text);const n=field(l,value,(v,f)=>{if(!Number.isFinite(v)){f.value=value;return;}v=Math.max(min,Math.min(max,v));if(step===1)v=Math.round(v);f.value=v;cb(v);},'number');Object.assign(n,{min,max,step});return n;}
function choices(parent,options,val,fn){const n=el(parent,'select');for(const [v,label] of options){const option=el(n,'option',label);option.value=v;}n.value=val;n.onchange=()=>fn(n.value);return n;}
const row=p=>el(p,'div','','oneRow');
function panel(parent,title,ui){const d=el(parent,'details');const state=ui._oneOpen??=new Set();d.open=state.has(title);el(d,'summary',title);d.ontoggle=()=>{if(!d.isConnected)return;if(d.open)state.add(title);else state.delete(title);ui.scheduleNodeHeightSync?.()};return d;}
const styles=`.oneTools{display:grid;grid-template-columns:minmax(0,1fr);gap:6px;min-width:0;font:12px/1.45 'Segoe UI',sans-serif;color:#deebf8;--oneEdge:#33424f;--oneMint:#75e4d0}.oneTools *{box-sizing:border-box}.oneTools .oneRow,.oneTools label{display:flex;gap:6px;align-items:center;flex-wrap:wrap;min-width:0}.oneTools .oneRow{margin:4px 0}.oneTools input,.oneTools select,.oneTools button{min-width:0;max-width:100%;border:1px solid var(--oneEdge);background:#192430;color:#e3edf8;font:inherit;padding:5px 7px;border-radius:5px}.oneTools input[type=number]{width:70px}.oneTools input[type=checkbox]{accent-color:#58d4bd}.oneTools button,.oneTools summary{cursor:pointer;font-weight:600}.oneTools button:hover{border-color:var(--oneMint)}.oneTools button:disabled,.oneTools input:disabled{opacity:.5;cursor:default}.oneTools .hot{background:#c2aaff;color:#1c1530}.oneTools .fill{flex:1 1 105px}.oneTools .hot:hover{filter:brightness(1.09)}.oneTools .on{background:#173737;border-color:#339687;color:var(--oneMint)}.oneTools details{padding:7px;background:#0d141b;border:1px solid var(--oneEdge);border-radius:7px;min-width:0}.oneTools summary{color:#d4e4f1}.oneTools small{color:#a7bacd;display:block;font-size:11px;overflow-wrap:anywhere}.oneTools .oneNotice{color:#f9c485;white-space:normal}.oneTools .oneNotice:empty{display:none}.oneTools .name{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:55px}.oneTools .endframe{max-height:85px;max-width:100px;object-fit:contain}.oneTools .oneShot{width:18%;cursor:zoom-in}.oneTools .oneShot:hover{outline:2px solid var(--oneMint)}`;
function style(){if(document.getElementById('mmone-tools'))return;const s=el(document.head,'style',styles);s.id='mmone-tools'}
export function installSegmentControls(ui,mount){
  const segs=ui.state.segmentConfig?.segments??[],idx=ui.activeSegment||0,seg=segs[idx];if(!seg)return;
  style();const g=ui.state.one??={},state=seg.one??={};const controller=new AbortController();let disposed=false;
  const root=el(mount,'div','','oneTools'),extra=el(ui.oneAdvancedMount||mount,'div','','oneTools');
  const note=el(root,'div','','oneNotice');function info(msg){note.textContent=msg;ui.setStatus?.(msg);ui.scheduleNodeHeightSync?.()}
  function sync(){ui.sync();ui.node.graph?.change?.();ui.node.setDirtyCanvas?.(true,true)}
  function redraw(){sync();ui.renderSegments();ui.scheduleNodeHeightSync?.()}
  const seedrow=row(root);el(seedrow,'b',`Seg ${idx+1} seed`);
  const seed=field(seedrow,state.seed||'',(value,input)=>{
    const v=value.trim();if(v&&(!/^\d{1,20}$/.test(v)||BigInt(v)>=2n**64n)){input.value=state.seed||'';info('Use an unsigned 64-bit seed, or leave blank to inherit.');return}
    state.seed=v;input.value=v;sync();});seed.className='fill';seed.inputMode='numeric';seed.placeholder='Inherit sampler';seed.disabled=!!state.locked;
  button(seedrow,'Random',()=>{seed.value=state.seed=generate();sync()}).disabled=!!state.locked;
  button(seedrow,'Inherit',()=>{seed.value=state.seed='';sync()}).disabled=!!state.locked;
  button(seedrow,'Explore seeds →',()=>window.dispatchEvent(new CustomEvent('mmone:explore',{detail:{node:ui.node,index:idx}})),'Open the connected Super Sampler’s seed explorer','hot');
  const cache=()=>{g.cacheEnabled=true;g.cacheId||=uuid();g.cacheGB||=2;};
  const regen=row(root);button(regen,state.locked?'Unlock':'Lock',()=>{if(!state.locked){if(!g.cacheEnabled){info('Enable segment RAM and run all segments once before locking.');return}if(!confirm('Lock this segment to its existing RAM take? If there is no compatible take, generation will stop rather than resample.'))return}state.locked=!state.locked;redraw()},'Use a compatible RAM take, not a new sample',state.locked?'on':'');
  const active=g.regen||'all';for(const [key,label] of [['all','All unlocked'],['selected','Only this'],['from','From here']]){
    const selected=key===active&&(key==='all'||g.regenIndex===idx);const b=button(regen,label,()=>{if(key!=='all'&&!g.cacheEnabled){info('Enable segment RAM and run All unlocked before a partial render.');return}g.regen=key;g.regenIndex=idx;g.revision=uuid();redraw()},'Sets scope for the next ComfyUI queue. No render is started.',selected?'on':'');b.disabled=!!state.locked&&key==='selected';
  }
  if(active!=='all')el(root,'small',`Queue scope: ${active==='selected'?'only':'from'} Seg ${Number(g.regenIndex)+1}. Other segments require compatible RAM takes.`);
  if(state.locked)el(root,'small','Locked: unlock to regenerate. Changes to reference content or timing can invalidate this take.');
  const fl=panel(extra,'FL2VA Advanced',ui);const fr=row(fl);el(fr,'b',`Seg ${idx+1} · Fit`);choices(fr,[['native','Native'],['crop','Centre crop'],['pad','Fit & pad']],state.fit||'native',v=>{state.fit=v;sync()}).disabled=!!state.locked;
  el(fl,'small','These local uploads are FL2VA-only. For First Frame + Reference, leave both slots empty and use the connected FL2VA node with a Ref2VA checkpoint. Ordinary Image Bin references can stay. Use zero overlap before a new local first image.');
  for(const key of ['first','last']){
    const r=row(fl);el(r,'span',key==='first'?'First frame':'Last frame');const path=state[key];
    if(path){const names=path.split('/'),filename=names.pop();const im=el(r,'img','','endframe');im.src=api.apiURL('/view?'+new URLSearchParams({filename,subfolder:names.join('/'),type:'input'}));im.title=path;el(r,'span',filename,'name')}
    const picker=el(r,'input');picker.type='file';picker.hidden=true;picker.style.display='none';picker.accept='image/png,image/jpeg,image/webp';
    picker.onchange=async()=>{const file=picker.files[0];if(!file)return;const body=new FormData();body.append('image',file);body.append('type','input');body.append('subfolder','MiniMaxOne/Endpoints');try{const response=await api.fetchApi('/upload/image',{method:'POST',body,signal:controller.signal});if(!response.ok)throw Error(`Upload failed (${response.status})`);const out=await response.json();if(!disposed&&out.name){state[key]=[out.subfolder,out.name].filter(Boolean).join('/').replaceAll('\\','/');redraw()}}catch(e){if(!disposed)info(e.message)}};
    button(r,path?'Replace':'Choose image',()=>picker.click(),'Import an image into ComfyUI input').disabled=!!state.locked;
    if(path)button(r,'Remove',()=>{delete state[key];redraw()},'Unassign; original file stays in input').disabled=!!state.locked;
  }
  if(segs.some(v=>v.one?.first||v.one?.last))el(root,'small','Local FL2VA endpoints set · Ref Inventory and external references are bypassed in FL2VA mode.','oneNotice');
  else if(ui.node.inputs?.some(x=>x.name==='fl2va'&&x.link!=null))el(root,'small','FL2VA linked · see Image Use on the connected node.','oneNotice');
  const ram=panel(extra,'RAM cache & regeneration',ui);el(ram,'small','Off by default. Segment reuse requires a complete initial render. Supported: Single Pass and SelfLift without legacy SeedSeek or segment export. Cache is temporary; reloads, eviction or incompatible inputs may require a new full render.');
  const cr=row(ram);numeric(cr,'Reference MiB',g.cacheMB||0,v=>{g.cacheMB=v;sync()},0,4096);check(cr,'Segment RAM',g.cacheEnabled,on=>{if(on)cache();else{if(segs.some(s=>s.one?.locked)){info('Unlock segments before disabling segment RAM.');redraw();return}g.cacheEnabled=false;g.regen='all'}redraw()});numeric(cr,'Segment GiB',g.cacheGB||2,n=>{g.cacheGB=n;sync()},1,16);
  button(cr,'Clear segment takes',async()=>{if(!g.cacheId)return info('No segment cache ID in this planner.');if(!confirm('Discard cached takes for this planner and unlock all segments?'))return;try{const res=await api.fetchApi('/minimax-one/clear-segments',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:g.cacheId})});if(!res.ok)throw Error('Could not clear segment takes');for(const s of segs)if(s.one)s.one.locked=false;g.regen='all';g.revision=uuid();redraw()}catch(e){info(e.message)}});
  check(row(fl),'Show opening frames after sampling',g.diagnostics,on=>{g.diagnostics=on;g.cacheId||=uuid();sync()});
  const images=row(fl);function showStrip(){images.replaceChildren();for(const f of ui._oneFrames||[]){const img=el(images,'img','','oneShot');img.src='data:image/jpeg;base64,'+f.jpeg;img.title=`Frame ${f.number} · click to enlarge`;img.onclick=()=>{const dlg=el(document.body,'dialog');const pic=el(dlg,'img');pic.src=img.src;pic.style.maxWidth='85vw';dlg.onclick=()=>dlg.close();dlg.onclose=()=>dlg.remove();dlg.showModal()}}}
  const receive=e=>{if(e.detail?.id===g.cacheId&&g.diagnostics){ui._oneFrames=e.detail.frames;showStrip();ui.scheduleNodeHeightSync?.()}};api.addEventListener('mmone-opening',receive);if(g.diagnostics)showStrip();
  for(const panel of [root,extra]){for(const t of ['pointerdown','keydown','keyup'])panel.addEventListener(t,e=>{if(e.target.closest('input,button,select')&&!(e.key==='Enter'&&e.ctrlKey))e.stopPropagation()});}
  return ()=>{disposed=true;controller.abort();api.removeEventListener('mmone-opening',receive);root.remove();extra.remove()};
}
