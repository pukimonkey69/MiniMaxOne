import {app} from '../../../scripts/app.js';

function evenRound(x) { const floor = Math.floor(x), fraction = x - floor; return fraction < .5 ? floor : fraction > .5 ? floor + 1 : floor % 2 === 0 ? floor : floor + 1; }
function resolveDimensions(values) {
    const multiple = Number(values.multiple), mp = Number(values.megapixels);
    if (!Number.isInteger(multiple) || multiple < 8 || multiple > 128 || (multiple - 8) % 4) throw Error("Round multiple must be 8..128 in increments of 4.");
    if (!Number.isFinite(mp) || mp < .1 || mp > 16) throw Error("Megapixels must be from 0.1 to 16.");
    if (!["1:1", "4:3", "3:2", "16:9", "21:9"].includes(values.aspect_ratio)) throw Error("Unsupported aspect_ratio.");
    if (!["landscape", "portrait"].includes(values.orientation)) throw Error("Unsupported orientation.");
    if (typeof values.custom_resolution !== "string") throw Error("custom_resolution must be a string.");
    const custom = values.custom_resolution.trim();
    let width, height;
    if (custom) {
        const match = /^([0-9]{1,5})\s*[xX]\s*([0-9]{1,5})$/.exec(custom);
        if (!match) throw Error("Custom resolution must be positive integer W x H (1..32768 each).");
        width = Number(match[1]); height = Number(match[2]);
        if (width < 1 || height < 1 || width > 32768 || height > 32768) throw Error("Custom dimensions must each be 1..32768.");
    } else {
        let [x, y] = values.aspect_ratio.split(":").map(Number);
        if (values.orientation === "portrait") [x, y] = [y, x];
        // Preserve native ResolutionSelector operation order, including binary64 rounding.
        const scale = Math.sqrt(mp * 1024 * 1024 / (x * y));
        width = x * scale; height = y * scale;
    }
    const dimensions = [evenRound(width / multiple) * multiple, evenRound(height / multiple) * multiple];
    if (Math.min(...dimensions) <= 0) throw Error("Dimensions round to zero; increase size or reduce multiple.");
    return dimensions;
}

const SIZE_FIELDS=["resolution_source","aspect_ratio","orientation","megapixels","multiple","custom_resolution"];
const WIDGETS=['max_resolution','jpeg_quality','suppress_default_preview','preview_frames','preview_fps','tiny_vae'];
const STYLE=`
.m3one{color-scheme:dark;--bg:#000!important;--line:#27343b!important;--text:#dce4e8!important;--muted:#94a5af!important;--cyan:#63c4b6!important;background:#000!important;border-color:#2b373f!important}
.m3one :is(.m3td-head,.m3td-settings,.m3td-inspector,.m3td-foot,.m3td-labels,.m3td-ruler,.m3td-viewport,.m3td-track,.m3td-preview,.m3td-assets,.m3td-bin,.m3td-segments,.m3td-segment,.m3td-bin-title,.m3td-segment-title,.m3td-segment-bin){background:#080c0f;border-color:var(--line)}
.m3one :is(.m3td-segment-prompt,.m3td-preview-screen){background:#000;border-color:var(--line)}
.m3one .m3td-head{background:#090e11}.m3one .m3td-btn{background:#0c1418;border-color:#2b373f}.m3one [aria-pressed=true],.mm1sampler .m3one-controls [aria-pressed=true]{background:#143831!important;border-color:#63c4b6!important;color:#bbebe4!important}
.m3one .m3td-timeline-shell{width:100%}.m3one-grid{border-top:1px solid var(--line);grid-template-columns:minmax(0,2fr) minmax(0,3fr)}
.m3one .m3td-segments{border-top:0}.m3one .m3td-assets{height:106px}.m3one .m3one-left>details,.m3one .m3one-preview-panel{border:1px solid var(--line);border-radius:6px;background:#080c0f}.m3one .m3one-left>details{margin:5px}.m3one .m3one-preview-panel{margin:5px 0 0}.m3one .m3one-left>details>summary,.m3one .m3one-preview-panel>summary{padding:6px 8px;font-weight:650;color:#cfdee2}
.m3one .m3one-source-monitor .m3td-preview{border:0;border-top:1px solid var(--line);border-radius:0 0 5px 5px}
.m3one .m3one-source-monitor:not([open]) .m3td-preview{display:none}
.m3one-controls{padding:3px 7px 7px;display:grid;gap:6px}.m3one-controls .m3one-controlrow{display:flex;flex-wrap:wrap;gap:5px;align-items:end}.m3one-controls label{display:grid;gap:3px;min-width:0;flex:1 1 88px;color:#a9bac4}.m3one-controls :is(input,select,button){font:inherit;min-width:0;color:#dce4e8;background:#0c1418;border:1px solid #2b373f;border-radius:5px;min-height:32px;padding:4px 7px}.m3one-controls button{cursor:pointer;flex:none;white-space:nowrap}.m3one-controls button:disabled{opacity:.45;cursor:default}.m3one-controls :focus-visible{outline:2px solid #63c4b6;outline-offset:1px}.m3one-controls small{color:#a0b7bc}.m3one-controls output{font-weight:750;color:#a0ded5}.m3one-controls .m3one-readout{padding:4px 7px;background:#0b1719;border-radius:5px}
.m3one .m3one-pages{display:flex;gap:4px;padding:5px;border-block:1px solid var(--line);background:#101820}
.m3one .m3one-pages button{flex:1;justify-content:center;height:32px;font-size:13px;font-weight:650}
.m3one:not(.m3one-advanced) :is(.m3one-tools,.m3one-advanced-controls),.m3one.m3one-advanced :is(.m3one-left>:not(.m3one-tools),.m3td-segment-bins,.m3one-inventory,.m3one-clipbin){display:none!important}
.m3one-tools{max-height:510px;overflow:auto;overscroll-behavior:contain;padding:6px;scrollbar-width:thin}
.m3one-tools details,.m3one .m3one-generation{background:#0b1218;border:1px solid var(--line);border-radius:6px;margin:5px}
.m3one .m3one-generation summary,.m3one .m3one-tools summary{font-weight:650;color:#dce4e8;padding:6px 8px}
.m3one .m3one-left>.m3one-live{margin:5px}.m3one .m3one-legacy-fields .m3td-field{flex-wrap:wrap;white-space:normal;max-width:100%}
.m3one .m3one-legacy-fields .m3td-upscaler-select{max-width:100%}.m3one .m3one-tools .m3td-global-prompt-head{flex-wrap:wrap;gap:4px}.m3one .m3one-tools .m3td-global-prompt-head span{text-align:left}
.m3one .m3one-controls .m3one-resolution{align-items:center}.m3one .m3one-resolution output{margin-left:auto}
.m3one .m3one-advanced-controls:empty{display:none}.m3one .m3one-buttons{display:flex;gap:4px;flex-wrap:wrap}
.m3one .m3one-generation{position:relative;padding:4px 7px;min-width:0}
.m3one .m3one-generation>summary{padding:4px 0;line-height:20px;cursor:pointer;width:100%;display:list-item}
.m3one .m3one-generation[open]>summary{width:max-content;max-width:100%}
.m3one .m3one-generation>summary output{float:right;color:#9be0d5;font-weight:700;margin-left:12px}
.m3one .m3one-generation[open]>summary output{display:none}
.m3one .m3one-generation>.m3one-controls{padding:0;gap:4px;min-width:0}
.m3one .m3one-generation[open]>.m3one-controls{margin-top:-28px}
.m3one .m3one-generation .m3one-resolution{padding-left:7.5em;min-height:28px;gap:6px;flex-wrap:wrap}
.m3one .m3one-generation :is(button,input){height:26px;min-height:26px;box-sizing:border-box;font-size:12px;padding:2px 6px}
.m3one .m3one-generation button{display:inline-flex;align-items:center;justify-content:center;gap:5px}
.m3one .m3one-generation button:hover:not(:disabled){border-color:var(--cyan)}
.m3one .m3one-generation .m3one-readout{white-space:nowrap;padding:3px 6px}
.m3one .m3one-generation .sizeLine{border-top:1px solid var(--line);align-items:center;padding-top:4px;gap:7px}
.m3one .m3one-generation .sizeLine label{display:flex;align-items:center;gap:5px;flex:0 0 auto;font-size:12px}
.m3one .m3one-generation .sizeLine input{width:72px}
.m3one .m3one-generation .sizeLine small{font-size:11px}
.m3one .m3one-generation .savedStrip{flex:1 1 98px;min-width:0;display:flex;align-items:center;gap:4px;overflow-x:auto;scrollbar-width:thin;white-space:nowrap}
.m3one .m3one-generation .savedStrip:empty{display:none}
.m3one .m3one-generation .saveSize{margin-left:auto}
.m3one .aspectSymbol{width:20px;height:20px;display:grid;place-items:center;flex:none}
.m3one .aspectSymbol i{display:block;box-sizing:border-box;border:1px solid currentColor;border-radius:2px;background:#a5d9ed1c}
.m3one .m3one-generation .m3one-controlrow[hidden],.m3one .m3one-generation small[hidden]{display:none!important}
@container (max-width:650px){.m3one-grid{grid-template-columns:1fr}}
.m3one-preview-settings{border-top:1px solid var(--line);padding-top:6px}
.m3one .m3one-generation{display:flow-root}
.m3one-generation>.m3one-segment-controls{float:right;box-sizing:border-box;width:min(530px,46%);margin:0 0 0 12px;padding-left:12px;border-left:1px solid var(--line)}
.m3one .m3td-bin-title>span:first-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.m3one .m3one-left>.m3td-assets{height:auto;grid-template-columns:minmax(0,2fr) minmax(0,1fr);align-items:start}
.m3one .m3td-bin-list{height:auto;min-height:66px;max-height:250px;box-sizing:border-box}
.m3one-left>.m3td-segment-bins{grid-template-columns:minmax(0,2fr) minmax(0,1fr);align-items:start;padding:0 5px 5px;gap:4px}
.m3one-left .m3td-asset:not(.audio){width:82px;height:56px}
.m3one-left .m3td-asset.audio{box-sizing:border-box;width:100%;max-width:150px}
.m3td-prompt-wrap{position:relative;margin-top:5px;background:#000;border-radius:6px}
.m3one .m3td-prompt-wrap>.m3td-segment-prompt{position:relative;z-index:1;margin:0;background:transparent}
.m3td-prompt-ink{position:absolute;inset:0 auto auto 0;box-sizing:border-box;overflow:hidden;white-space:pre-wrap;overflow-wrap:break-word;color:transparent;border:1px solid transparent;pointer-events:none}
.m3td-prompt-ink mark{color:transparent;border-radius:3px;background:#1f6f62;box-shadow:0 0 0 1px #63c4b6}
.m3td-prompt-ink mark.missing{background:#6b2630;box-shadow:0 0 0 1px #e07a86}
.m3one-ref-preview{position:fixed;z-index:100000;box-sizing:border-box;padding:6px;border:1px solid #63c4b6;border-radius:8px;background:#0b1218;color:#dce4e8;font:12px/1.4 'Segoe UI',sans-serif;box-shadow:0 8px 28px #000b;pointer-events:none}
.m3one-ref-preview img{display:block;max-width:380px;max-height:380px;border-radius:4px;margin-bottom:4px}
@container (max-width:1150px){
.m3one-generation>.m3one-segment-controls{float:none;width:auto;margin:4px 0 0;padding:0;border:0}
.m3one .m3one-generation[open]>.m3one-segment-controls+.m3one-controls{margin-top:4px}
.m3one .m3one-generation .m3one-segment-controls+.m3one-controls .m3one-resolution{padding-left:0}}
`;
const el=(tag,text,cls)=>Object.assign(document.createElement(tag),{...(text==null?{}:{textContent:text}),...(cls?{className:cls}:{})});
const widget=(n,k)=>n?.widgets?.find(w=>w.name===k);
const linked=(n,k)=>n?.inputs?.some(i=>(i.name===k||i.widget?.name===k)&&i.link!=null);
const link=(n,id)=>id==null?null:n.graph?.getLink?.(id)??n.graph?.links?.[id]??n.graph?._links?.get?.(id);
const origin=(n,name)=>{const l=link(n,n.inputs?.find(i=>i.name===name)?.link);return l&&n.graph?.getNodeById?.(l.origin_id);};
function sampler(n){for(const o of n.outputs||[])for(const id of o.links||[]){const l=link(n,id),s=l&&n.graph?.getNodeById?.(l.target_id);if(s?.type==='MiniMaxOneSuperSampler')return s;}return null;}
function choices(w){let opts=w?.options?.values;if(typeof opts==='function')opts=opts();return Array.isArray(opts)?opts:[];}
function commit(n,k,value){const w=widget(n,k);if(!w||linked(n,k))return false;w.value=value;w.callback?.call(w,value,app.canvas,n);n.setDirtyCanvas?.(true,true);n.graph?.change?.();return true;}
function installStyle(){if(document.getElementById('minimax-one-planner-style'))return;const s=el('style',STYLE);s.id='minimax-one-planner-style';document.head.append(s);}
function disclosure(title,notify){const d=el('details');d.append(el('summary',title));d.addEventListener('toggle',notify);return d;}
function rememberDisclosure(node,key,details,defaultOpen=false){
 const restore=()=>{const open=node.properties?.minimaxOneDisclosures?.[key]??defaultOpen;if(details.open!==open)details.open=open;};
 details.querySelector('summary').addEventListener('click',event=>{
  if(event.defaultPrevented)return;
  event.preventDefault();
  const open=!details.open,canvas=app.canvas;
  const track=canvas?.graph===node.graph&&canvas.emitBeforeChange&&canvas.emitAfterChange;
  if(track)canvas.emitBeforeChange();
  try{
   node.properties||={};node.properties.minimaxOneDisclosures={...node.properties.minimaxOneDisclosures,[key]:open};
   details.open=open;
   if(!track)node.graph?.change?.();
  }finally{if(track)canvas.emitAfterChange();}
 });
 restore();return restore;
}
function hideNative(n){for(const k of [...WIDGETS,...SIZE_FIELDS,'width','height']){const w=widget(n,k);if(!w)continue;
 if(w.visibility?.surfaces){Object.assign(w.visibility.surfaces,{canvas:'never',vueNode:'never',panel:'never'});continue;}
 if(linked(n,k))continue;
 if(!w.__oneHidden){w.__oneHidden=true;w.type='hidden';w.computeSize=()=>[0,-4];w.draw=()=>{};}for(const e of [w.element,w.inputEl])e?.style?.setProperty('display','none','important');}}

export function mountPlannerOne(d){
 if(d.oneRefresh){d.oneRefresh();return;}
 installStyle();const n=d.node,r=d.root,q=s=>r.querySelector(s),notify=()=>d.scheduleNodeHeightSync();
 const left=q('.m3one-left'),grid=q('.m3one-grid'),timeline=q('.m3td-timeline-shell');if(!left||!timeline||!grid)return;
 grid.before(timeline,q('.m3td-inspector'));
 const live=q('.m3td-live-preview-host'),sourcePreview=q('.m3td-preview'),previews=live?.closest('details');
 if(!previews||!sourcePreview)return;
 const generation=disclosure('Resolution',notify),advanced=el('div',null,'m3one-preview-settings');
 generation.className='m3one-generation';
 const tools=el('div',null,'m3one-tools'),pages=el('div',null,'m3one-pages');
 const sizing=disclosure('Custom sizing',notify),extraSize=el('div',null,'m3one-controls');
 sizing.append(extraSize); tools.append(sizing); left.append(tools);
 pages.setAttribute('role','group'); pages.setAttribute('aria-label','Planner settings');
 grid.before(pages);
 // Switch the left pane only; keep the same timeline and prompt DOM nodes,
 // preserving their scroll, native undo and active segment even during typing.
 d.showOnePage=page=>{
   const secondary=page==='advanced';
   r.classList.toggle('m3one-advanced',secondary);
   for(const tab of pages.children)tab.setAttribute('aria-pressed',String(tab.dataset.page===page));
   if(secondary){d.previewVideo.pause();d.refInventoryUI?.dismiss?.(false);}
   notify();
 };
 for(const name of ['Main','Advanced']){
   const b=el('button',name,'m3td-btn');b.type='button';b.dataset.page=name.toLowerCase();
   b.addEventListener('pointerdown',e=>e.stopPropagation());
   b.onclick=()=>d.showOnePage(b.dataset.page);pages.append(b);
 }
 d.showOnePage('main');
 const monitor=disclosure('Low-resolution monitor',notify);
 monitor.className='m3one-preview-panel m3one-source-monitor';
 generation.dataset.oneGenerationControls='';
 q('.m3td-settings').before(generation);
 previews.querySelector('summary').textContent='Preview Override';
 left.prepend(previews);live.after(advanced,monitor);monitor.append(sourcePreview);
 const pauseIfHidden=()=>{if(!previews.open||!monitor.open)d.previewVideo.pause();};
 for(const panel of [previews,monitor])panel.addEventListener('toggle',pauseIfHidden);
 const gen=el('div',null,'m3one-controls'),pv=el('div',null,'m3one-controls');generation.append(gen);advanced.append(pv);
 for(const panel of [gen,pv,extraSize])for(const ev of ['pointerdown','keydown','keyup'])panel.addEventListener(ev,e=>e.stopPropagation());
 const updates=[rememberDisclosure(n,'generation',generation,true),rememberDisclosure(n,'previews',previews,true),rememberDisclosure(n,'sourceMonitor',monitor),rememberDisclosure(n,'sizing',sizing,true)];
 const global=q('.m3td-global-prompt');
 if(global)tools.append(global);
 const legacy=q('.m3one-legacy-fields')?.closest('details');
 if(legacy){tools.append(legacy);updates.push(rememberDisclosure(n,'legacy',legacy));}
 const row=parent=>{const x=el('div',null,'m3one-controlrow');parent.append(x);return x;};
 const button=(parent,name,run)=>{const b=el('button',name);b.type='button';b.onclick=run;parent.append(b);return b;};
 let currentSize=null;
 // The size strip belongs to the planner, even when a Super Sampler is wired.
 // External Astra controls retain ownership of linked dimensions.
 const manual=()=>widget(n,'resolution_source')?.value!=='Planner';
 const source=()=>{
   if(!manual())return n;
   const w=origin(n,'width'),h=origin(n,'height');
   if(w===h && w?.type==='AstraGenerationControls')return w;
   return linked(n,'width')||linked(n,'height') ? null : n;
 };
 const usePlanner=src=>!!src && (src!==n || !manual() || commit(n,'resolution_source','Planner'));
 const refresh=()=>{hideNative(n);for(const update of updates)update();};
 function input(host, label,key,owner,{number=false,min,max,step,select=false,check=false,blocked=()=>false}={}){
  const l=el('label',label), e=el(select?'select':'input'); e.dataset.oneField=key;
  if(!select)e.type=check?'checkbox':number?'number':'text';if(min!=null)e.min=min;if(max!=null)e.max=max;if(step!=null)e.step=step;
  l.append(e);host.append(l);
  e.onchange=()=>{
     const value=check?e.checked:number?Number(e.value):e.value.trim().replace(/×/g,'x');
     const src=owner();
     if(number && (e.value===''||!e.checkValidity())){e.value=widget(src,key)?.value??'';return;}
     if(key==='custom_resolution' && value && !/^[0-9]{1,5}\s*[xX]\s*[0-9]{1,5}$/.test(value)){
       d.setStatus('Enter width x height, for example 1344 x 768');e.value=widget(src,key)?.value??'';return;
     }
     if(SIZE_FIELDS.includes(key) && !usePlanner(src))return;
     if(key==='megapixels')commit(src,'custom_resolution','');
     commit(src,key,value);refresh();
   };
   updates.push(()=>{const node=owner(),w=widget(node,key);e.disabled=!w||linked(node,key)||blocked();if(!w)return;
   if(select){const opts=[...new Set([...(choices(w)),String(w.value)])];const sig=opts.join('\0');if(e.__oneOptions!==sig){e.replaceChildren(...opts.map(x=>Object.assign(el('option',x),{value:x})));e.__oneOptions=sig;}}
   if(check)e.checked=!!w.value;else if(document.activeElement!==e)e.value=String(w.value??'');});return e;
 }
   const quick=row(gen),aspect=['1:1','4:3','3:2','16:9','21:9'];
  quick.classList.add('m3one-resolution');
  const line=row(gen),aux=row(extraSize);line.classList.add('sizeLine');
  const ratioButtons=el('div',null,'m3one-buttons'),directionButtons=el('div',null,'m3one-buttons');
  const out=el('output',null,'m3one-readout'),collapsed=el('output');
  generation.querySelector('summary').append(collapsed);quick.append(ratioButtons,directionButtons,out);
  const mpOf=([w,h])=>+(w*h/1048576).toFixed(3);
  const orient=()=>currentSize&&currentSize[0]!==currentSize[1]?(currentSize[0]>currentSize[1]?'landscape':'portrait'):(widget(source(),'orientation')?.value||'landscape');
  const ratioOf=()=>{
    const src=source();if(src&&(src!==n||!manual())&&!widget(src,'custom_resolution')?.value)return widget(src,'aspect_ratio')?.value;
    if(!currentSize)return null;
    const r=Math.max(...currentSize)/Math.min(...currentSize),diff=a=>{const [w,h]=a.split(':');return Math.abs(Math.log(r/(w/h)))};
    return [...aspect].sort((a,b)=>diff(a)-diff(b))[0];
  };
  const switchable=src=>src && !(src===n && linked(n,'resolution_source') && manual());
  const fixed=src=>!switchable(src)||SIZE_FIELDS.slice(1).some(k=>linked(src,k)||!widget(src,k));
  const directAllowed=()=>source()===n&&!linked(n,'width')&&!linked(n,'height')&&(manual()||!linked(n,'resolution_source'));
  const setDimensions=(w,h)=>{
    const src=source();if(!src)return;
    if(directAllowed()&&Math.min(w,h)>=32&&Math.max(w,h)<=16384){
      commit(n,'width',w);commit(n,'height',h);
      if(!manual())commit(n,'resolution_source','Width / Height');
      if(!linked(n,'custom_resolution'))commit(n,'custom_resolution','');
      const area=mpOf([w,h]);if(area>=.1&&area<=16)commit(n,'megapixels',area);
      if(w!==h)commit(n,'orientation',w>h?'landscape':'portrait');
    }else if(!fixed(src)&&usePlanner(src))commit(src,'custom_resolution',`${w}x${h}`);
    refresh();
  };
  const applyRatio=(ratio,area)=>{
    const src=source(),direction=orient();if(fixed(src)||!ratio)return;
    if(!Number.isFinite(area)||area<.1||area>16){d.setStatus('Choose 0.1–16 MP before applying an aspect ratio.');return;}
    if(!usePlanner(src))return;
    commit(src,'aspect_ratio',ratio);commit(src,'orientation',direction);commit(src,'megapixels',area);commit(src,'custom_resolution','');refresh();
  };
  const targetMP=()=>{const src=source();return currentSize&&((src===n&&manual())||widget(src,'custom_resolution')?.value)?mpOf(currentSize):Number(widget(src,'megapixels')?.value)};
  const ratios=aspect.map(value=>{
    const b=button(ratioButtons,'',()=>applyRatio(value,targetMP()));const holder=el('span',null,'aspectSymbol'),icon=el('i'),label=el('span');holder.setAttribute('aria-hidden','true');holder.append(icon);b.append(holder,label);return {value,b,icon,label};
  });
  const dirs=['landscape','portrait'].map(value=>{
    const b=button(directionButtons,value==='landscape'?'Landscape':'Portrait',()=>{
      const src=source();if(!currentSize||orient()===value)return;
      if(src===n&&manual()||widget(src,'custom_resolution')?.value){
        if(currentSize[0]===currentSize[1]){commit(src,'orientation',value);refresh();}
        else setDimensions(currentSize[1],currentSize[0]);
      }else if(!fixed(src)){commit(src,'orientation',value);refresh();}
    });return {value,b};
  });
  const dims=['width','height'].map((key,i)=>{
    const label=el('label',i?'H':'W'),e=el('input');e.type='number';e.dataset.oneField=key;e.setAttribute('aria-label',i?'Height':'Width');e.min=32;e.max=16384;e.step=1;line.append(label);label.append(e);
    e.onchange=()=>{if(currentSize&&e.value&&e.checkValidity()){const wh=[...currentSize];wh[i]=Number(e.value);setDimensions(...wh)}e.value=currentSize?.[i]??''};return e;
  });
  const mpLabel=el('label','MP'),mp=el('input');line.append(mpLabel);mpLabel.append(mp);mp.type='number';mp.dataset.oneField='megapixels';mp.setAttribute('aria-label','Megapixels');mp.min=.1;mp.max=16;mp.step='any';mp.title='H3 target MP = width × height / 1024². Output dimensions snap to the configured multiple.';
  mp.onchange=()=>{if(mp.value&&mp.checkValidity())applyRatio(ratioOf(),Number(mp.value));else d.setStatus('Megapixels must be between 0.1 and 16.');mp.value=targetMP()};
  input(aux,'Round multiple','multiple',source,{number:true,min:8,max:128,step:4,blocked:()=>!switchable(source())});
  input(aux,'Custom W × H','custom_resolution',source,{blocked:()=>!switchable(source())}).placeholder='Auto or W x H';
  const hint=el('small'),savedSizes=el('div',null,'savedStrip'),presets=()=>Array.isArray(source()?.properties?.astraGenerationSizes)?source().properties.astraGenerationSizes:[];
  line.append(hint,savedSizes);
  const save=button(line,'+ Save size',()=>{
    const src=source();if(!src||!currentSize)return;
    const size=currentSize.join('x'),sizes=presets();if(sizes.includes(size))return d.setStatus('Size already saved');if(sizes.length>=32)return d.setStatus('Right-click a saved size to remove it first.');
    src.properties||={};src.properties.astraGenerationSizes=[...sizes,size];src._astraGenerationPanel?.sync();src.graph?.change?.();refresh();notify();
  });save.className='saveSize';
  updates.push(()=>{
    const src=source(),keys=SIZE_FIELDS.slice(1),direct=src===n&&manual();currentSize=null;let message='Linked resolution';
    if(direct)currentSize=['width','height'].map(k=>Number(widget(n,k)?.value));
    else if(src&&!keys.some(k=>linked(src,k))){try{currentSize=resolveDimensions(Object.fromEntries(keys.map(k=>[k,widget(src,k)?.value])));}catch(error){message=error.message;}}
    const portrait=orient()==='portrait',ratio=ratioOf(),disabled=fixed(src),custom=widget(src,'custom_resolution')?.value;
    for(const {value,b,icon,label} of ratios){
      const pair=value.split(':').map(Number);if(portrait)pair.reverse();const [x,y]=pair,scale=18/Math.max(x,y);
      icon.style.width=Math.round(x*scale)+'px';icon.style.height=Math.round(y*scale)+'px';
      const text=pair.join(':');if(label.textContent!==text)label.textContent=text;
      const close=currentSize&&Math.abs(currentSize[0]-currentSize[1]*x/y)<=Math.max(1,Number(widget(src,'multiple')?.value||32)/2)*(1+x/y);
      b.setAttribute('aria-pressed',String(value===ratio&&!!close));b.disabled=disabled;
    }
    for(const {value,b} of dirs){b.setAttribute('aria-pressed',String(!!currentSize&&value===orient()));b.disabled=!currentSize||disabled;}
    dims.forEach((e,i)=>{e.disabled=!currentSize||(!directAllowed()&&disabled);e.placeholder='Linked';if(document.activeElement!==e)e.value=currentSize?.[i]??''});
    mp.disabled=disabled;if(document.activeElement!==mp)mp.value=Number.isFinite(targetMP())?targetMP():'';
    hint.textContent=!src?'Linked':direct?'Manual':`Round ${widget(src,'multiple')?.value} px`;
    out.textContent=collapsed.textContent=currentSize?currentSize.join(' × '):message;save.disabled=!currentSize;
    const items=presets(),key=JSON.stringify([items,disabled,src?.id]);if(savedSizes.__onePresetKey===key)return;
    savedSizes.__onePresetKey=key;savedSizes.replaceChildren();
    for(const item of items){if(typeof item!=='string'||!/^\d{1,5}x\d{1,5}$/i.test(item))continue;
      const load=button(savedSizes,item.replace(/x/i,' × '),()=>setDimensions(...item.split(/x/i).map(Number)));load.disabled=disabled&&!directAllowed();load.title='Click to apply · Right-click to remove';
      load.oncontextmenu=event=>{event.preventDefault();event.stopPropagation();src.properties.astraGenerationSizes=presets().filter(size=>size!==item);src._astraGenerationPanel?.sync();src.graph?.change?.();refresh();notify();};
    }
  });

const sampling=row(gen),modeNote=el('small');gen.append(modeNote);
 input(sampling,'Scheduler','scheduler',source,{select:true});input(sampling,'Steps','steps',source,{number:true,min:1,max:10000,step:1});input(sampling,'Denoise','denoise',source,{number:true,min:0,max:1,step:.01});
 updates.push(()=>{const s=sampler(n),mode=widget(s,'sampling_mode')?.value,lift=mode==='SelfLift'||mode==='Euler/SelfLift',eros=mode==='Eros Two-Pass',src=source(),ownsSigmas=!!src&&origin(s??{inputs:[]},'sigmas')===src;const show=!!src&&src!==n&&ownsSigmas&&!eros;sampling.hidden=!show;sampling.style.display=show?'':'none';modeNote.hidden=src===n;modeNote.style.display=src===n?'none':'';modeNote.textContent=eros?'Eros Two-Pass builds both schedules in the Super Sampler.':mode?`${lift?'SelfLift':mode} uses the SIGMAS input on the Super Sampler.`:'Connect SIGMAS to the Super Sampler for Single Pass or SelfLift. The Planner does not use SIGMAS.';});
 const pr=row(pv);input(pr,'Max resolution','max_resolution',()=>n,{number:true,min:0,max:8192,step:1});input(pr,'JPEG quality','jpeg_quality',()=>n,{number:true,min:30,max:100,step:1});input(pr,'Preview frames','preview_frames',()=>n,{number:true,min:1,max:1024,step:1});input(pr,'Preview FPS','preview_fps',()=>n,{number:true,min:1,max:60,step:1});input(pr,'Tiny VAE','tiny_vae',()=>n,{select:true});
 const suppress=button(pv,'',()=>{commit(n,'suppress_default_preview',!widget(n,'suppress_default_preview')?.value);refresh();});
 updates.push(()=>{const value=!!widget(n,'suppress_default_preview')?.value;suppress.textContent=value?'Default sampler preview hidden':'Default sampler preview visible';suppress.setAttribute('aria-pressed',String(value));suppress.disabled=linked(n,'suppress_default_preview');});
 const events=new AbortController();window.addEventListener('minimax-one-mode-change',refresh,{signal:events.signal});d.previewVideo.addEventListener('play',pauseIfHidden,{signal:events.signal});d.oneCleanup=()=>{events.abort();generation.remove();};
 generation.addEventListener('toggle',refresh);
 d.oneRefresh=refresh;refresh();d.placeSegmentExtras();
}
