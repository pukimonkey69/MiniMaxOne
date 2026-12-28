import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';

// Auditions are separate, explicitly submitted API prompts. No capture nodes,
// global queue patches, workflow saves, preview files, or browser storage.
const TYPE = 'MiniMaxOneSeedPreview';
const EVENT = 'mmone:filmstrip';
const skip = ['segment_save','rtx_vsr','grain_strength','seedseek_capture','seedseek_replay','seedseek_selflift'];
const root = () => app.rootGraph ?? app.graph;
const linked = v => Array.isArray(v) && v.length === 2 && typeof v[0] === 'string' && Number.isInteger(v[1]);
const random = () => crypto.getRandomValues(new Uint32Array(1))[0];
const ticket = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), x => x.toString(16).padStart(2, '0')).join('');

function plannerFor(node) {
    const graph = node.graph;
    const link = node.inputs?.find(i => i.name === 'finite_plan')?.link;
    if (link == null || !graph) return null;
    const wire = graph.getLink?.(link) ?? graph.links?.[link] ?? graph._links?.get?.(link);
    const planner = wire && graph.getNodeById(wire.origin_id);
    return planner?.type === 'MiniMaxH3TimelinePlanner' && wire.origin_slot === 2 ? planner : null;
}
function pathFor(target, graph, prefix = '', ancestors = new Set()) {
    if (!graph || ancestors.has(graph)) return [];
    const result = [];
    const lineage = new Set([...ancestors, graph]);
    for (const n of graph.nodes ?? graph._nodes ?? []) {
        if (n === target) result.push(prefix + n.id);
        if (n.subgraph) result.push(...pathFor(target, n.subgraph, prefix + n.id + ':', lineage));
    }
    return result;
}

function isolate(output, id, plannerId, index) {
    const entry = output[id], p = output[plannerId]?.inputs;
    if (entry?.class_type !== 'MiniMaxOneSuperSampler' || output[plannerId]?.class_type !== 'MiniMaxH3TimelinePlanner' ||
        entry.inputs.finite_plan?.[0] !== plannerId || entry.inputs.finite_plan?.[1] !== 2) {
        throw Error('Use an enabled Material Planner → Super Sampler connection.');
    }
    if (p.import_preset != null || p.prompt_index != null || typeof p.timeline_data !== 'string') {
        throw Error('Auditions require local Planner windows. Disconnect Import Preset, Prompt Index and any timeline data wire.');
    }
    const timeline = JSON.parse(p.timeline_data);
    const segs = timeline.segmentConfig?.segments;
    if (timeline.segmentConfig?.mode !== 'timeline' || !segs?.[index] || segs[index].one?.locked) {
        throw Error('Choose an unlocked timeline segment first.');
    }
    // Never submit the workflow or any descendants. Remove export/finish inputs
    // before walking ancestors so their settings nodes are not included either.
    const prompt = Object.create(null);
    const pending = [id];
    while (pending.length) {
        const key = pending.pop();
        if (Object.hasOwn(prompt, key)) continue;
        if (!Object.hasOwn(output, key)) throw Error('Broken upstream link: '+key);
        const original = output[key];
        const inputs = structuredClone(original.inputs);
        if (key === id) for (const name of skip) delete inputs[name];
        prompt[key] = {class_type: key === id ? TYPE : original.class_type, inputs};
        for (const value of Object.values(inputs)) if (linked(value)) pending.push(value[0]);
    }
    // The backend independently enforces this on the actual plan as well.
    timeline.one = {...timeline.one, cacheEnabled:false, regen:'all'};
    for (const segment of segs) segment.one = {...segment.one, locked:false};
    prompt[plannerId].inputs.timeline_data = JSON.stringify(timeline);
    return prompt;
}

async function snapshot(node, planner, index) {
    const graph = root(), ids = pathFor(node, graph), planners = pathFor(planner, graph);
    if (ids.length !== 1 || planners.length !== 1) throw Error('Shared subgraph instances cannot be auditioned.');
    const {output} = await app.graphToPrompt(graph);
    if (root() !== graph || plannerFor(node) !== planner) throw Error('Workflow changed during export.');
    const id = ids[0], plannerId = planners[0];
    const prompt = isolate(output, id, plannerId, index);
    return {prompt, id, plannerId, graph, planner, index, signature:JSON.stringify(prompt)};
}

async function verify(prompt) {
    // Partial execution alone is not enough: a chained Save/Preview node could
    // itself be an input. Fail closed when we cannot verify an ancestor.
    const types = [...new Set(Object.values(prompt).map(n => n.class_type))];
    for (let i=0; i<types.length; i+=6) await Promise.all(types.slice(i,i+6).map(async type => {
        const reply = await api.fetchApi('/object_info/'+encodeURIComponent(type), {cache:'no-store', signal:AbortSignal.timeout(15000)});
        const info = reply.ok && (await reply.json())?.[type];
        if (!info || info.output_node !== (type === TYPE) || info.api_node || /^(Save|Preview)|(?:Save|Export)Video/i.test(type)) {
            throw Error(`Cannot safely audition upstream node ${type}. Check the installation or remove output nodes from the input path.`);
        }
    }));
}

// Return only the WebSocket filmstrip. History is consulted for interrupted or
// failed jobs, never used to store images. Do not retry an uncertain POST.
async function audition(batch, seed, signal) {
    const client = api.clientId;
    if (!client) throw Error('Reconnect to ComfyUI before exploring seeds.');
    const token = ticket(), prompt = structuredClone(batch.prompt);
    Object.assign(prompt[batch.id].inputs, {segment_index:batch.index, ticket:token, seed_text:seed});
    const p = prompt[batch.plannerId].inputs;
    const timeline = JSON.parse(p.timeline_data);
    timeline.segmentConfig.segments[batch.index].one.seed = seed;
    p.timeline_data = JSON.stringify(timeline);
    let receive;
    const film = new Promise(resolve => { receive = resolve; });
    const onFrames = ({detail}) => {
        if (detail?.ticket !== token || detail.seed !== seed || !Array.isArray(detail.frames) ||
            !detail.frames.length || detail.frames.length > 24 || !detail.frames.every(v => typeof v === 'string' && v.length < 500000)) return;
        receive(detail);
    };
    api.addEventListener(EVENT,onFrames);
    try {
        const body = JSON.stringify({prompt, client_id:client, partial_execution_targets:[batch.id],
            extra_data:{comfy_usage_source:'comfyui-frontend'}});
        let reply;
        try {
            reply = await api.fetchApi('/prompt',{method:'POST',headers:{'Content-Type':'application/json'},
                body, skipStatusRetry:true, signal:AbortSignal.timeout(30000)});
        } catch { throw Error('Submission uncertain. Check the ComfyUI queue before retrying.'); }
        const data = await reply.json().catch(()=>null);
        if (!reply.ok || !data?.prompt_id) throw Error(data?.error?.message || `Queue error (${reply.status}). Check the queue before retrying.`);
        const id = data.prompt_id, end = Date.now()+2*60*60*1000;
        while (Date.now() < end && !signal.aborted) {
            const result = await Promise.race([film,new Promise(done=>setTimeout(done,2800))]);
            if (result) return result;
            if (api.clientId !== client) throw Error('Connection changed. Check the current job in ComfyUI.');
            const response = await api.fetchApi('/history/'+encodeURIComponent(id),{cache:'no-store',signal:AbortSignal.timeout(12000)});
            if (!response.ok) throw Error('Could not check the audition. Check the ComfyUI queue.');
            const entry = (await response.json())?.[id];
            if (entry) {
                const error = entry.status?.messages?.find(([key])=>key==='execution_error'||key==='execution_interrupted');
                if (error || entry.status?.status_str==='error') throw Error(error?.[1]?.exception_message || 'Audition interrupted.');
                const late = await Promise.race([film,new Promise(done=>setTimeout(done,2500))]);
                if (late) return late;
                throw Error('Job finished without a filmstrip. Check the WebSocket connection.');
            }
        }
        throw Error('Preview wait ended. Check ComfyUI for the current job.');
    } finally { api.removeEventListener(EVENT,onFrames); }
}

export function mountSeedExplorer(node, element, showMain) {
    element.innerHTML = `<section class="mm-block"><div class="mm-line"><strong>Seed Explorer</strong><button type="button" data-x="clear">Clear</button></div>
      <div class="mm-group mm-rule" data-x="tabs" aria-label="Seed Explorer segments"></div>
      <small class="mm-hint" data-x="target"></small>
      <div class="mm-group mm-rule"><button type="button" data-x="one">Queue 1 preview</button><button type="button" data-x="four">Queue 4 previews</button><button type="button" data-x="stop" hidden>Stop after current</button></div>
      <small class="mm-hint">Full sampling · Silent filmstrips before finishing. Earlier segments may run for continuity, even if locked. No segment files saved.</small>
      <small class="mm-readout" data-x="note" role="status" style="overflow-wrap:anywhere"></small>
      <div data-x="cards" style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px;margin-top:6px"></div>
      <button type="button" data-x="apply" hidden style="width:100%;margin-top:7px"></button></section>`;
    const part = name => element.querySelector(`[data-x="${name}"]`);
    const note = text => { if (!disposed) part('note').textContent = text; };
    let disposed=false, running=false, stopping=false, batch=null, picked=null, last='', lastPlanner=null;
    const jobs = new AbortController();
    function clear() {
        for (const item of batch?.items ?? []) { clearInterval(item.timer); item.img?.removeAttribute('src'); }
        batch=picked=null;
        part('cards').replaceChildren(); part('apply').hidden=true;
    }
    function target() {
        const planner=plannerFor(node), ui=planner?.__m3td, index=ui?.activeSegment ?? 0;
        const rows=ui?.state?.segmentConfig?.segments ?? [];
        return {planner,ui,index,rows,segment:rows[index]};
    }
    function refresh(force=false) {
        if (disposed) return;
        const {planner,ui,index,rows,segment}=target();
        const key=[index,rows.length,segment?.one?.seed,!!segment?.one?.locked,running,stopping,!!picked].join('/');
        if (!force && last===key && planner===lastPlanner) return;
        last=key; lastPlanner=planner;
        part('tabs').replaceChildren(...rows.map((_,i)=>{
            const b=document.createElement('button'); b.type='button'; b.textContent=`Seg ${i+1}`;
            b.setAttribute('aria-pressed',String(i===index)); b.disabled=running;
            b.onclick=()=>{if (plannerFor(node)!==planner || !rows[i]) return;
                ui.activeSegment=i;ui.selectWindowGeometry();ui.sync();ui.render();refresh(true);};
            return b;
        }));
        const locked=!!segment?.one?.locked;
        part('target').textContent=segment ? `Seg ${index+1} · ${locked?'Locked · ':''}Seed ${segment.one?.seed || 'inherited'}` : 'Connect the Material Planner Segment Plan directly.';
        const disabled=running || !segment || locked;
        part('one').disabled=part('four').disabled=disabled;
        part('clear').disabled=running || !batch;
        part('stop').hidden=!running; part('stop').disabled=stopping;
        part('apply').hidden=!picked;
        part('apply').disabled=disabled || planner!==batch?.planner || index!==batch?.index;
        if (picked) part('apply').textContent=`Use ${picked.seed} for Seg ${batch.index+1}`;
    }
    function card(item) {
        const button=document.createElement('button'); button.type='button'; button.disabled=true;
        button.style.cssText='display:grid;gap:4px;padding:5px;width:100%;min-width:0;white-space:normal;overflow-wrap:anywhere';
        const caption=document.createElement('small'); caption.textContent=`Seg ${batch.index+1} · ${item.seed}`;
        const status=document.createElement('small'); status.textContent='Awaiting preview…';
        button.append(caption,status);part('cards').append(button);item.button=button;item.status=status;
        button.onclick=()=>{
            const pause=picked===item && item.timer;
            for(const it of batch.items){clearInterval(it.timer);it.timer=null;it.button.setAttribute('aria-pressed',String(it===item));if(it.frames)it.status.textContent='▶ Play & select';}
            picked=item;
            if (!pause) item.timer=setInterval(()=>{
                item.frame=(item.frame+1)%item.frames.length;
                item.img.src='data:image/jpeg;base64,'+item.frames[item.frame];
            },166);
            status.textContent=pause?'▶ Resume':'Ⅱ Pause';refresh(true);
        };
    }
    async function queue(count) {
        if (running || disposed) return;
        const {planner,index,segment}=target();
        if (!segment || segment.one?.locked) return;
        running=true;stopping=false;refresh(true);note('Checking the upstream graph…');
        try {
            const current=await snapshot(node,planner,index);
            await verify(current.prompt);
            if (disposed || stopping) { note('Stopped before submission.'); return; }
            clear(); batch={...current,items:[]};
            const seeds=new Set();while(seeds.size<count)seeds.add(String(random()));
            for(const seed of seeds){
                const live=target();
                if (disposed || stopping) break;
                if (live.planner!==planner || live.index!==index || live.segment?.one?.locked || !live.segment || root()!==current.graph) throw Error('Selection changed. Remaining previews were not submitted.');
                const item={seed};batch.items.push(item);card(item);
                note(`Seg ${index+1} · audition ${batch.items.length}/${count} · ${seed}`);
                const result=await audition(current,seed,jobs.signal);
                if(disposed)return;
                item.frames=result.frames;item.frame=0;item.img=document.createElement('img');
                item.img.alt=`Seg ${index+1}, seed ${seed}`;item.img.style.cssText='display:block;width:100%;height:auto;max-height:160px;object-fit:contain';
                item.img.src='data:image/jpeg;base64,'+item.frames[0];item.button.prepend(item.img);
                item.status.textContent='▶ Play & select';item.button.disabled=false;
            }
            note(stopping?'Stopped. No further previews submitted.':'Click a filmstrip to select it. Applying a seed never queues a render.');
        } catch(error) {
            const lastItem=batch?.items.at(-1);
            if(lastItem&&!lastItem.frames)lastItem.status.textContent='Unavailable';
            note(error?.message||String(error));
        } finally { running=stopping=false;refresh(true); }
    }
    async function apply() {
        if(!picked||running||disposed)return;
        running=true;refresh(true);
        try {
            const {planner,index}=target();
            if(planner!==batch.planner || index!==batch.index)throw Error('Return to the auditioned segment.');
            const check=await snapshot(node,planner,index);
            if(disposed)return;
            const live=target();
            if(live.planner!==planner || live.index!==index || !live.segment || live.segment.one?.locked ||
                batch.graph!==root() || batch.signature!==check.signature) throw Error('Inputs changed or the segment was locked. Audition again before applying.');
            const canvas=app.canvas, track=canvas?.graph===node.graph && canvas.emitBeforeChange && canvas.emitAfterChange;
            if(track)canvas.emitBeforeChange();
            try {
                (live.segment.one ??= {}).seed=picked.seed;
                live.ui.sync();live.ui.render();node.graph?.change?.();planner.setDirtyCanvas?.(true,true);
            } finally {if(track)canvas.emitAfterChange();}
            const seed=picked.seed;clear();note(`Seg ${index+1} · seed ${seed} applied. No render queued.`);
        }catch(error){note(error?.message||String(error));}
        finally {running=false;refresh(true);}
    }
    part('one').onclick=()=>queue(1);part('four').onclick=()=>queue(4);part('apply').onclick=apply;
    part('stop').onclick=()=>{stopping=true;note('Waiting for current audition. No further jobs will be submitted.');refresh(true);};
    part('clear').onclick=()=>{clear();note('Filmstrips cleared from memory.');refresh(true);};
    function open({detail}) {
        const {planner,ui,rows}=target();
        if(!planner || detail?.node!==planner || !rows[detail.index])return;
        if (ui.activeSegment!==detail.index){ui.activeSegment=detail.index;ui.selectWindowGeometry();ui.sync();ui.render();}
        showMain?.(); refresh(true);part('one').focus({preventScroll:true});
        element.animate?.([{opacity:0.45},{opacity:1}],{duration:500});
    }
    window.addEventListener('mmone:explore',open);
    const watcher=setInterval(refresh,450);
    note('Choose a segment. Only the Queue buttons start auditions.');refresh(true);
    return ()=>{disposed=true;jobs.abort();clearInterval(watcher);window.removeEventListener('mmone:explore',open);clear();element.replaceChildren();};
}
