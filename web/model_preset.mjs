// Resolve only explicit, known MODEL provenance. Never infer from display titles.
const LOADERS = {UNETLoader:'unet_name', UnetLoaderGGUF:'unet_name', UnetLoaderGGUFAdvanced:'unet_name', DiffusionModelLoaderKJ:'model_name', CheckpointLoaderSimple:'ckpt_name'};
const PASS = new Set(['MiniMaxH3TimelinePlanner','MiniMaxH3SigmaShift','ModelSamplingMiniMaxH3','ModelAttentionBackend','BlockSparseAttention','PathchSageAttentionKJ','LoraLoader','LoraLoaderModelOnly','Lora Loader (LoraManager)','Power Lora Loader (rgthree)']);
const NATIVE = new Set(['minimax_h3_ref2va_pruned_int8_convrot.safetensors','minimaxh3int8int4_ref2vaint8pruned.safetensors','minimax_h3_fl2va_pruned_int8_convrot.safetensors']);
const getWidget = (node,key) => node.widgets?.find(w => w.name === key);
const linked = (node,key) => node.inputs?.some(i => (i.name === key || i.widget?.name === key) && i.link != null);
export function connectedModel(start) {
  const graph = start.graph, seen = new Set([start.id]);
  let node = start, adapted = false;
  while (node) {
    const inputs = (node.inputs ?? []).filter(i => i.name === 'model' && i.type === 'MODEL');
    if (inputs.length !== 1 || inputs[0].link == null) return null;
    const id = inputs[0].link;
    const wire = graph?.getLink?.(id) ?? graph?.links?.[id] ?? graph?._links?.get?.(id);
    node = wire && graph.getNodeById?.(wire.origin_id);
    if (!node || seen.has(node.id) || node.mode === 2 || node.outputs?.[wire.origin_slot]?.type !== 'MODEL') return null;
    seen.add(node.id);
    const cls = node.comfyClass ?? node.type;
    if (node.mode !== 4 && LOADERS[cls]) {
      const field = LOADERS[cls];
      const file = !linked(node,field) && getWidget(node,field)?.value;
      return typeof file === 'string' && file ? {file, adapted} : null;
    }
    if (!PASS.has(cls)) return null;
    if (node.mode !== 4 && /lora/i.test(cls)) {
      const rows = getWidget(node, 'loras')?.value;
      const managerOff = cls === 'Lora Loader (LoraManager)' && Array.isArray(rows) &&
        rows.every(row => row?.active === false) &&
        !(node.inputs ?? []).some(i => i.name !== 'model' && i.name !== 'clip' && i.link != null);
      if (!managerOff) adapted = true;
    }
  }
  return null;
}
export function recommendedPreset(model) {
  if (!model || model.adapted) return null;
  const name = model.file.split(/[/\\]/).at(-1).toLowerCase();
  if (!NATIVE.has(name)) return null;
  return {sampling_mode:'Single Pass', sampler_name:'res_multistep', scheduler:'simple', steps:20, denoise:1};
}
