// Pure inspection only. No presets are applied by mount, polling, file selection or workflow restore.
import { connectedModel, recommendedPreset } from './model_preset.mjs';

export const SAVED_KEY = 'minimaxOneScheduleV1';
const regular = ['sampler_name', 'scheduler', 'steps', 'denoise'];
const eros = ['eros_preview_only', 'eros_pass1_steps', 'eros_pass2_steps', 'eros_final_mp'];
const names = {draft:4, balanced:6, quality:8};
const widget = (node,key) => node.widgets?.find(w => w.name === key);
const linked = (node,key) => node.inputs?.some(i => (i.name === key || i.widget?.name === key) && i.link != null);
function writable(node,key) {
    const w=widget(node,key);
    return !!w && !linked(node,key) && !w.disabled && !w.options?.disabled;
}
function valid(node,key,value) {
    const options = widget(node,key)?.options;
    if (key === 'eros_preview_only') return typeof value === 'boolean';
    if (key === 'scheduler' || key === 'sampler_name') {
        const list = typeof options?.values === 'function' ? options.values() : options?.values;
        return typeof value === 'string' && Array.isArray(list) && list.includes(value);
    }
    const [min,max] = key === 'denoise' ? [0,1] : key === 'eros_final_mp' ? [0.1,16] : [1,key === 'steps' ? 10000 : 100];
    return Number.isFinite(value) && (key === 'denoise' || key === 'eros_final_mp' || Number.isInteger(value)) &&
        value >= min && value <= max && value >= (options?.min ?? min) && value <= (options?.max ?? max);
}
function origin(node, key, type) {
    const g = node?.graph;
    const wireId = node?.inputs?.find(i => i.name === key && i.type === type)?.link;
    if (wireId == null) return null;
    const wire = g?.getLink?.(wireId) ?? g?.links?.[wireId] ?? g?._links?.get?.(wireId);
    const n = wire && g?.getNodeById?.(wire.origin_id);
    return n && (n.mode == null || n.mode === 0) && n.outputs?.[wire.origin_slot]?.type === type ? n : null;
}
const cls = node => node?.comfyClass ?? node?.type;
function adaptedPlan(node) {
    if (!linked(node,'finite_plan')) return false;
    const planner=origin(node,'finite_plan','MINIMAX_H3_FINITE_SEGMENT_PLAN');
    const state=planner?.__m3td?.state;
    if (cls(planner)!=='MiniMaxH3TimelinePlanner' || !state || linked(planner,'import_preset') || linked(planner,'timeline_data')) return true;
    const rows=state.segmentConfig?.segments;
    const enabled=owner=>owner?.one?.loras?.some?.(row=>row?.enabled!==false && row?.strength!==0);
    return !!enabled(state) || !Array.isArray(rows) || rows.some(enabled);
}
function turboBase(node) {
    if (cls(origin(node,'sampler','SAMPLER')) !== 'MiniMaxH3TurboSampler') return null;
    let source=origin(node,'model','MODEL');
    if (cls(source) === 'MiniMaxH3TimelinePlanner') source=origin(source,'model','MODEL');
    if (cls(source) !== 'MiniMaxH3TurboLoRA' || linked(source,'lora_name') || linked(source,'strength')) return null;
    const file=widget(source,'lora_name')?.value;
    if (typeof file !== 'string' || file.split(/[/\\]/).at(-1).toLowerCase() !== 'minimax_h3_turbo_v4_step600_ema.safetensors' || widget(source,'strength')?.value !== 1) return null;
    const model=connectedModel(source);
    return recommendedPreset(model) ? model : null;
}

// A saved record is a schedule, never a set of arbitrary widget mutations. Match exact
// loader path and mode; reject missing, extra, linked, malformed or unsupported fields.
export function inspectControls(node) {
    const read=k=>widget(node,k)?.value;
    const mode=read('sampling_mode');
    const single=mode==='Single Pass', isEros=mode==='Eros Two-Pass';
    const unverifiedPlan=adaptedPlan(node);
    const turbo=single && !unverifiedPlan && turboBase(node);
    const model=turbo || connectedModel(node);
    const keys=isEros?eros:regular;
    const values=Object.fromEntries(keys.map(k=>[k,read(k)]));
    const ready=!!node.graph && writable(node,'sampling_mode') && (single || isEros || mode==='SelfLift');
    const command=['seedseek_capture','seedseek_selflift','seedseek_replay'].some(k=>linked(node,k));
    const overrides=linked(node,'sampler') || linked(node,'sigmas');
    const disabled=!keys.every(k=>writable(node,k));
    const blocked=!ready ? 'Use an editable sampling mode for presets.' : command ? 'SeedSeek connected · edit its schedule manually.' :
        unverifiedPlan ? 'Planner LoRAs or unverified plan · no base preset overrides.' :
        !model ? 'Unresolved checkpoint · manual controls only.' : model.adapted ? 'LoRA stack detected · no base preset overrides.' :
        overrides || disabled ? 'External or unavailable controls · schedule presets disabled.' : '';
    const validValues=v=>v && typeof v==='object' && !Array.isArray(v) && Object.keys(v).length===keys.length && keys.every(k=>Object.hasOwn(v,k)&&valid(node,k,v[k]));
    const canSave=!blocked && validValues(values);
    const record = node.properties?.[SAVED_KEY];
    const actions={};
    if (!blocked && record?.file===model.file && record.mode===mode && validValues(record.values)) actions.saved={...record.values};
    const native=single && !blocked && recommendedPreset(model);
    if (native) {
        const schedule=Object.fromEntries(regular.map(k=>[k,native[k]]));
        if (validValues(schedule)) actions.auto=schedule;
    }
    // Do not infer Turbo compatibility from step count, node title or file substring.
    // Only change steps. Never load a LoRA or replace an external sampler/sigma wire.
    if (ready && !command && turbo && !linked(node,'sigmas') && ['steps','scheduler','denoise'].every(k=>writable(node,k)) && read('scheduler')==='simple' && read('denoise')===1) {
        for (const [name,steps] of Object.entries(names)) if(valid(node,'steps',steps)) actions[name]={steps};
    }
    if (ready && !command && isEros && writable(node,'eros_preview_only')) {
        actions.preview={eros_preview_only:true};
        actions.full={eros_preview_only:false};
    }
    const note=actions.balanced ? 'Turbo v4 · shortcuts change steps only.' : blocked || (actions.auto ? 'Auto applies res_multistep / simple · 20 steps · denoise 1.' : 'No Auto recipe for this checkpoint and mode. Use Custom or Saved.');
    return {model,mode,values,actions,note,canSave};
}
