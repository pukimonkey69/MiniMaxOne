// Clip Bin inside the Material Planner. The existing Tree Picker UI runs against a small
// stand-in node whose "widgets" read and write the planner's own timeline data.
import { app } from '/scripts/app.js';
import { api } from '/scripts/api.js';
import { setupClipBinPickerWidget } from './prefixstream/clip_bin_picker.js';

const AUTO = 'Auto (首段全新 / 后续自动接力)';
const DEFAULTS = {
  project_name: 'Default_Project', mode: AUTO, filter_rating: 'All (1-5 ⭐)', clip_selection: 'latest',
  custom_clip_path: '', export_start_clip_id: '', branch_cut_frames: 0, scene_cut_after_id: '', view_mode: 'Tree (关系树)',
};
const LATEST = { mode: AUTO, filter_rating: DEFAULTS.filter_rating, clip_selection: 'latest', branch_cut_frames: 0, scene_cut_after_id: '' };
const JOIN = 'mm1_join';

const style = document.createElement('style');
style.textContent = `
.m3one-clipbin{margin:5px;border:1px solid #33424f;border-radius:7px;background:#0d141b;color:#deebf8;font:12px/1.45 'Segoe UI',sans-serif}
.m3one-clipbin .bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:7px 9px}
.m3one-clipbin .bar :is(button,input){font:inherit;color:#e3edf8;background:#192430;border:1px solid #33424f;border-radius:5px;padding:4px 9px}
.m3one-clipbin .bar button{cursor:pointer;font-weight:600}.m3one-clipbin .bar [aria-checked=true]{background:#143831;border-color:#63c4b6;color:#bbebe4}
.m3one-clipbin .bar .danger{color:#fecaca;background:#7f1d1d;border-color:#dc2626}.m3one-clipbin .bar .danger:disabled{opacity:.45;cursor:default}
.m3one-clipbin .bar input{width:54px}.m3one-clipbin .note{flex:1 1 200px;color:#a7bacd}
.m3one-clipbin .tree{height:600px;padding:0 6px 6px}.m3one-clipbin video{display:block;width:calc(100% - 12px);max-height:420px;margin:0 6px 6px;background:#000}
.m3one-clipbin [hidden]{display:none!important}`;
document.head.append(style);

function make(tag, text, props = {}) {
  return Object.assign(document.createElement(tag), { textContent: text ?? '' }, props);
}

// The audio VAE comes from the connected Super Sampler: its socket when wired, else its own file choice.
export function audioVaeNodes(output, samplerId) {
  const inputs = output[samplerId]?.inputs ?? {};
  if (!Array.isArray(inputs.audio_vae)) {
    return { nodes: { mm1_audio_vae: { class_type: 'VAELoader', inputs: { vae_name: inputs.audio_vae_file } } }, link: ['mm1_audio_vae', 0] };
  }
  const nodes = {}, todo = [inputs.audio_vae[0]];
  while (todo.length) {
    const id = String(todo.pop());
    if (nodes[id] || !output[id]) continue;
    nodes[id] = output[id];
    for (const value of Object.values(output[id].inputs)) if (Array.isArray(value) && value.length === 2) todo.push(value[0]);
  }
  return { nodes, link: inputs.audio_vae };
}

export function mountClipBin(host, ui) {
  const bar = make('div', '', { className: 'bar' }), tree = make('div', '', { className: 'tree' });
  const toggle = make('button', '', { type: 'button' }), note = make('span', '', { className: 'note' });
  const count = make('input', '', { type: 'number', min: 1, max: 50, value: 1, title: 'How many clips to queue' });
  const queue = make('button', 'Queue clips', { type: 'button', title: 'Queue this many clips. Each one continues from the clip before it.' });
  const join = make('button', 'Join clips', { type: 'button', title: 'Join the saved clips up to the selected one into a single MP4. Nothing is rendered.' });
  const video = make('video', '', { controls: true, hidden: true, preload: 'metadata' });
  toggle.setAttribute('role', 'switch');
  toggle.setAttribute('aria-label', 'Clip Bin');
  count.setAttribute('aria-label', 'Number of clips to queue');
  note.setAttribute('role', 'status');
  bar.append(make('strong', 'Clip Bin'), toggle, count, queue, join, note);
  host.append(bar, tree, video);
  for (const type of ['pointerdown', 'keydown', 'keyup']) bar.addEventListener(type, event => event.stopPropagation());

  const read = key => ui.state.clipBin?.[key] ?? DEFAULTS[key];
  const write = values => {
    ui.state.clipBin = { ...DEFAULTS, ...ui.state.clipBin, ...values };
    ui.sync();
    ui.node.graph?.change?.();
  };
  let picker = null;

  const joinClips = () => queueJoin().catch(error => { note.textContent = error.message; throw error; });
  async function queueJoin() {
    const end = read('clip_selection'), project = read('project_name');
    let target = end;
    if (['latest', 'auto', '', '0', 'default'].includes(String(end).toLowerCase())) {
      const response = await api.fetchApi(`/minimax/clip_bin/list?project=${encodeURIComponent(project)}`);
      target = (await response.json()).clips?.[0]?.clip_id;
    }
    if (!target || target === 'initial') throw Error('Select a saved clip first.');
    const { output, workflow } = await app.graphToPrompt();
    const link = (ui.node.outputs ?? []).flatMap(slot => slot.links ?? []).map(id => ui.node.graph.getLink?.(id) ?? ui.node.graph.links[id]);
    const sampler = link.map(item => item && ui.node.graph.getNodeById(item.target_id)).find(item => item?.type === 'MiniMaxOneSuperSampler');
    const key = sampler && Object.keys(output).find(id => id === String(sampler.id) || id.endsWith(`:${sampler.id}`));
    if (!key) throw Error('Connect Segment Plan to Super Sampler; its audio VAE is used for the sound.');
    const { nodes, link: vae } = audioVaeNodes(output, key);
    nodes[JOIN] = { class_type: 'MiniMaxOneClipBinJoin', inputs: {
      lineage: JSON.stringify({ project, start_clip_id: read('export_start_clip_id'), end_clip_id: target }),
      filename_prefix: 'MMH/Chain', audio_vae: vae } };
    await api.queuePrompt(0, { output: nodes, workflow });
    note.textContent = 'Joining clips…';
    return { ok: true };
  }

  function refresh() {
    const on = ui.state.clipBin?.enabled === true;
    toggle.textContent = on ? 'On' : 'Off';
    toggle.setAttribute('aria-checked', String(on));
    count.hidden = queue.hidden = join.hidden = tree.hidden = !on;
    if (!on) { note.textContent = 'Turn on to save every clip, continue from any of them, and join them into one video.'; video.hidden = true; }
    else if (!note.textContent || note.textContent.startsWith('Turn on')) note.textContent = 'New clips are saved here automatically.';
    if (on && !picker) {
      ui.node.properties ??= {};
      picker = {
        id: `${ui.node.id}:clipbin`, type: 'MiniMaxClipBinTreePicker', graph: ui.node.graph, size: [1060, 620], setSize() {},
        properties: ui.node.properties, joinClips, notify: text => { note.textContent = text; },
        widgets: Object.keys(DEFAULTS).map(name => ({ name, options: {}, get value() { return read(name); }, set value(value) { if (value !== read(name)) write({ [name]: value }); } })),
        addDOMWidget(name, type, element) { tree.append(element); return {}; },
      };
      setupClipBinPickerWidget(picker);
      picker._minimaxClearAllBtn.className = 'danger';
      note.before(picker._minimaxClearAllBtn);
    } else if (on) picker._minimaxReloadClips();
    if (picker) picker._minimaxClearAllBtn.hidden = !on;
    ui.scheduleNodeHeightSync();
  }

  toggle.onclick = () => { write({ enabled: !(ui.state.clipBin?.enabled === true) }); refresh(); };
  join.onclick = () => joinClips().catch(() => {}); // the message is already shown
  queue.onclick = async () => {
    const total = Math.max(1, Math.min(50, Math.round(count.valueAsNumber) || 1));
    count.value = total;
    queue.disabled = true;
    let done = 0;
    try {
      while (done < total) {
        if (await app.queuePrompt(0, 1) === false) break;
        done++;
        // Everything after the first clip follows the newest one, whatever was selected.
        if (done === 1 && total > 1) write(LATEST);
      }
      note.textContent = done === total ? `Queued ${done} clip${done === 1 ? '' : 's'}.` : `Queued ${done} of ${total}. See the ComfyUI error.`;
    } catch (error) { note.textContent = `Queued ${done} of ${total}: ${error.message}`; }
    finally { queue.disabled = false; picker?._minimaxReloadClips(); }
  };

  const saved = () => { if (picker) setTimeout(() => picker._minimaxReloadClips(), 300); };
  const executed = event => {
    const output = event.detail?.output;
    if (event.detail?.node !== JOIN || !output?.mm1_joined || !picker) return;
    const { filename, subfolder, type } = output.mm1_joined[0];
    note.textContent = `${output.mm1_report[0]} Saved to output/${subfolder ? subfolder.replaceAll('\\', '/') + '/' : ''}${filename}`;
    video.src = api.apiURL('/view?' + new URLSearchParams({ filename, subfolder, type }));
    video.hidden = false;
    ui.scheduleNodeHeightSync();
  };
  const failed = event => { if (event.detail?.node_id === JOIN) note.textContent = event.detail.exception_message; };
  api.addEventListener('minimax-one-clip-saved', saved);
  api.addEventListener('executed', executed);
  api.addEventListener('execution_error', failed);
  video.onloadedmetadata = () => ui.scheduleNodeHeightSync();
  refresh();
  return {
    refresh,
    destroy() {
      api.removeEventListener('minimax-one-clip-saved', saved);
      api.removeEventListener('executed', executed);
      api.removeEventListener('execution_error', failed);
      video.pause();
      picker?.onRemoved?.();
    },
  };
}
