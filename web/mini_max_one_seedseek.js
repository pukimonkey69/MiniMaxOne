import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';

const PLANNER = 'MiniMaxH3TimelinePlanner';
const SAMPLER = 'MiniMaxOneSuperSampler';
const SINK = 'MiniMaxOneSeedSeekPreview';
const SINK_ID = 'seedseek_preview';
const EROS = 'Eros Two-Pass';
const SELFLIFT = 'SelfLift';
const normalizeMode = mode => mode === 'Euler/SelfLift' ? SELFLIFT : mode;
const FINISHED_SLOT = 5;
const MAX_CANDIDATES = 8;
const SELFLIFT_COMMAND_LIMIT = 4096;
const POLL_MS = 2500;
const HISTORY_MS = 30 * 60 * 1000;
const panels = new WeakMap();
const armed = new Set();
const taggedPrompts = new WeakMap();
const rootGraph = () => app.rootGraph ?? app.graph;
const widget = (node, name) => node?.widgets?.find(w => w.name === name);
const linked = (node, name) => node?.inputs?.find(i => i.name === name || i.widget?.name === name)?.link != null;
const isLink = v => Array.isArray(v) && v.length === 2 && typeof v[0] === 'string' && typeof v[1] === 'number';
const has = (o, k) => Object.hasOwn(o, k);
const msg = error => error?.message || String(error);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

function* graphNodes(graph, prefix = '', ancestors = new Set()) {
    if (!graph || ancestors.has(graph)) return;
    const lineage = new Set([...ancestors, graph]);
    for (const node of graph.nodes ?? graph._nodes ?? []) {
        const id = prefix + node.id;
        yield [id, node];
        if (node.subgraph) yield* graphNodes(node.subgraph, id + ':', lineage);
    }
}

function samplerFor(planner) {
    const graph = planner.graph;
    const slot = planner.outputs?.findIndex(o => o.type === 'MINIMAX_H3_FINITE_SEGMENT_PLAN');
    if (slot == null || slot < 0 || !graph) return null;
    const targets = new Set();
    for (const id of planner.outputs[slot].links ?? []) {
        const wire = graph.getLink?.(id) ?? graph.links?.[id] ?? graph._links?.get?.(id);
        const node = wire && graph.getNodeById?.(wire.target_id);
        if (wire?.origin_id === planner.id && wire.origin_slot === slot && node?.type === SAMPLER &&
            node.inputs?.[wire.target_slot]?.name === 'finite_plan') targets.add(node);
    }
    return targets.size === 1 ? { node: [...targets][0], slot } : null;
}

function armedPanel(graph = rootGraph()) {
    if (!armed.size) return null;
    for (const [, node] of graphNodes(graph)) if (armed.has(node)) return panels.get(node);
    return null;
}

function blocked(panel) {
    panel.note(panel.queueHint || 'SeedSeek is on. Use Generate Previews or Render Selected, or turn SeedSeek off to use the normal queue.');
}

function installQueueGuard() {
    const nativeQueue = app.queuePrompt;
    const nativeSerialize = app.graphToPrompt;
    const nativeSubmit = api.queuePrompt;
    // Stop normal runs before promptQueueing, batch/seed callbacks, or native job tracking.
    app.queuePrompt = function (...args) {
        const panel = armedPanel();
        if (!panel) return nativeQueue.apply(this, args);
        blocked(panel);
        return Promise.resolve(false);
    };
    app.graphToPrompt = function (graph, ...args) {
        const panel = armedPanel(graph ?? rootGraph());
        const result = nativeSerialize.apply(this, arguments);
        if (!panel) return result;
        return Promise.resolve(result).then(prompt => {
            if (prompt?.output) taggedPrompts.set(prompt.output, panel);
            return prompt;
        });
    };
    // Direct api.queuePrompt callers must not bypass the app guard. Explicit SeedSeek
    // jobs use their own POST and never pass through the native seed/queue lifecycle.
    api.queuePrompt = function (number, prompt, ...args) {
        const tagged = taggedPrompts.get(prompt?.output);
        const panel = armedPanel() ?? (tagged && armed.has(tagged.planner) ? tagged : null);
        if (!panel) return nativeSubmit.apply(this, arguments);
        blocked(panel);
        return Promise.reject(new Error(panel.queueHint || 'SeedSeek is on; use Render Selected or turn SeedSeek off.'));
    };
}

function stable(value) {
    if (Array.isArray(value)) return value.map(stable);
    if (value && typeof value === 'object') return Object.fromEntries(Object.keys(value).sort().map(k => [k, stable(value[k])]));
    return value;
}

function signature(prompt) {
    // Execution inputs are authoritative. Node titles / UI layout / workflow metadata aren't.
    const clean = Object.fromEntries(Object.entries(prompt).map(([id, { class_type, inputs }]) => [id, {
        class_type, inputs: Object.fromEntries(Object.entries(inputs).filter(([name]) => name !== '__lm_autocomplete_meta_text')),
    }]));
    return JSON.stringify(stable(clean));
}

function dependencies(prompt, targets) {
    const keep = new Set();
    const pending = [...targets];
    while (pending.length) {
        const id = pending.pop();
        if (keep.has(id)) continue;
        if (!has(prompt, id)) throw new Error(`Execution graph has a missing dependency (${id}).`);
        keep.add(id);
        for (const value of Object.values(prompt[id].inputs)) if (isLink(value)) pending.push(value[0]);
    }
    return Object.fromEntries(Object.entries(prompt).filter(([id]) => keep.has(id)));
}

function descendants(prompt, sampler) {
    const edges = new Map();
    for (const [id, node] of Object.entries(prompt)) for (const v of Object.values(node.inputs)) {
        if (isLink(v)) {
            if (!edges.has(v[0])) edges.set(v[0], []);
            edges.get(v[0]).push(id);
        }
    }
    const seen = new Set([sampler]);
    const pending = [sampler];
    while (pending.length) for (const id of edges.get(pending.pop()) ?? []) {
        if (!seen.has(id)) { seen.add(id); pending.push(id); }
    }
    seen.delete(sampler);
    return [...seen];
}

function captureGraph(prompt, sampler, { seed, token }) {
    const graph = dependencies(prompt, [sampler]);
    if (Object.values(graph).filter(n => n.class_type === SAMPLER).length !== 1) {
        throw new Error('A SeedSeek preview cannot depend on another Super Sampler.');
    }
    const inputs = { ...graph[sampler].inputs, seed, seedseek_capture: token,
        eros_preview_only: true, rtx_vsr: false, grain_strength: 0 };
    delete inputs.seedseek_replay;
    delete inputs.segment_save;
    graph[sampler] = { ...graph[sampler], inputs };
    // Drop orphaned finisher/settings dependencies, and target only the preview sink.
    return { ...dependencies(graph, [sampler]),
        [SINK_ID]: { class_type: SINK, inputs: { video: [sampler, FINISHED_SLOT] } } };
}

function replayGraph(prompt, sampler, targets, { seed, token }) {
    const graph = dependencies(prompt, targets);
    if (!has(graph, sampler) || Object.values(graph).filter(n => n.class_type === SAMPLER).length !== 1) {
        throw new Error('The selected outputs require another Super Sampler. Disconnect it before using SeedSeek.');
    }
    const inputs = { ...graph[sampler].inputs, seed, seedseek_replay: token, eros_preview_only: false };
    delete inputs.seedseek_capture;
    graph[sampler] = { ...graph[sampler], inputs };
    return graph;
}

function selfliftGraph(prompt, sampler, targets, operation) {
    const exporting = operation.action === 'export';
    const graph = dependencies(prompt, exporting ? targets : [sampler]);
    if (!has(graph, sampler) || Object.values(graph).filter(n => n.class_type === SAMPLER).length !== 1) {
        throw new Error('SelfLift SeedSeek cannot execute another Super Sampler in the same job.');
    }
    if (!exporting && has(graph, SINK_ID)) throw new Error('SeedSeek preview sink ID conflicts with a workflow dependency.');
    const command = JSON.stringify(operation);
    if (command.length > SELFLIFT_COMMAND_LIMIT) throw new Error('SelfLift receipt chain exceeds the backend command size limit.');
    // Only the receipt operation changes; all existing sampler inputs stay intact.
    graph[sampler] = { ...graph[sampler], inputs: { ...graph[sampler].inputs, seedseek_selflift: command } };
    if (!exporting) graph[SINK_ID] = { class_type: SINK, inputs: { video: [sampler, FINISHED_SLOT] } };
    return graph;
}

function windowCount(config) {
    const n = config?.count;
    return config?.mode === 'timeline' && Number.isSafeInteger(n) && n >= 1 && n <= 64 &&
        Array.isArray(config.segments) && config.segments.length === n ? n : 0;
}

async function request(path, options = {}) {
    const response = await api.fetchApi(path, { ...options, skipStatusRetry: true, cache: 'no-store',
        signal: AbortSignal.timeout(options.method === 'POST' ? 20000 : 8000) });
    return { response, data: await response.json().catch(() => null) };
}

async function nodeInfo(id) {
    const { response, data } = await request(`/object_info/${encodeURIComponent(id)}`);
    if (!response.ok) throw new Error(`Could not verify ${id} (HTTP ${response.status}).`);
    return data?.[id];
}

async function verifyBackend(mode = EROS) {
    const [sampler, sink] = await Promise.all([nodeInfo(SAMPLER), nodeInfo(SINK)]);
    const optional = sampler?.input?.optional;
    const selflift = optional?.seedseek_selflift;
    const controlsOK = mode === SELFLIFT ? selflift?.[0] === 'STRING' && selflift[1]?.forceInput === true :
        optional?.seedseek_capture?.[0] === 'STRING' && optional?.seedseek_replay?.[0] === 'STRING';
    if (!controlsOK ||
        sampler?.output?.[FINISHED_SLOT] !== 'VIDEO' || sampler?.output_name?.[FINISHED_SLOT] !== 'Finished Video' ||
        !sink?.output_node || sink.input?.required?.video?.[0] !== 'VIDEO') {
        throw new Error(`${mode === SELFLIFT ? 'SelfLift ' : ''}SeedSeek backend is missing or incompatible. Nothing was queued.`);
    }
}

async function outputTargets(prompt, sampler) {
    const candidates = descendants(prompt, sampler).filter(id => {
        const type = prompt[id]?.class_type;
        return typeof type === 'string' && type.length > 0 && type !== SINK;
    });
    const classes = [...new Set(candidates.map(id => prompt[id].class_type))];
    const outputs = new Set();
    for (let i = 0; i < classes.length; i += 6) await Promise.all(classes.slice(i, i + 6).map(async id => {
        const info = await nodeInfo(id);
        if (!info) throw new Error(`Could not verify downstream node ${id}.`);
        if (info.output_node) outputs.add(id);
    }));
    const targets = candidates.filter(id => outputs.has(prompt[id].class_type));
    if (!targets.length) throw new Error('Connect an enabled Save Video or another output to this Super Sampler.');
    return targets;
}

async function submit(prompt, targets, workflow) {
    const id = crypto.randomUUID();
    // Allocate an ID before POST so history can recover an accepted job if the
    // response is lost. Never retry a POST or interrupt the shared queue.
    const body = { prompt_id: id, prompt, partial_execution_targets: targets, extra_data: {
        comfy_usage_source: 'comfyui-frontend', ...(workflow ? { extra_pnginfo: { workflow } } : {})
    } };
    let reply;
    try {
        reply = await request('/prompt', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    } catch {
        return { id, uncertain: true };
    }
    const { response, data } = reply;
    if (!response.ok && response.status < 500) throw new Error(data?.error?.message || `Queue rejected the job (HTTP ${response.status}).`);
    if (!response.ok || !data?.prompt_id) return { id, uncertain: true };
    if (data.prompt_id !== id) return { id: data.prompt_id, uncertain: false };
    return { id, uncertain: false, skipped: Object.keys(data.node_errors ?? {}).length > 0 };
}

async function history(id) {
    const { response, data } = await request(`/history/${encodeURIComponent(id)}`);
    return response.ok ? data?.[id] : null;
}

function historyError(entry) {
    const status = entry.status;
    if (status?.status_str === 'error' || status?.completed === false) {
        const event = status.messages?.find(([name]) => name === 'execution_error' || name === 'execution_interrupted');
        return event?.[1]?.exception_message || 'Execution failed or was interrupted.';
    }
    return null;
}

async function follow(jobs, onResult, { wait = sleep, now = Date.now, limit = HISTORY_MS, load = history } = {}) {
    const remaining = new Set(jobs);
    const end = now() + limit;
    while (remaining.size && now() < end) {
        await Promise.all([...remaining].map(async job => {
            const entry = await load(job.id).catch(() => null);
            if (entry) { remaining.delete(job); onResult(job, entry, historyError(entry)); }
        }));
        if (remaining.size && now() < end) await wait(POLL_MS);
    }
    for (const job of remaining) onResult(job, null,
        `${job.uncertain ? 'Submission unconfirmed' : 'Timed out waiting for history'}; check the ComfyUI queue (${job.id}).`);
}

function previewUrl(entry, requireMP4 = false) {
    const file = entry.outputs?.[SINK_ID]?.images?.find(f => f.type === 'temp' && typeof f.filename === 'string' &&
        f.filename && (!requireMP4 || /\.mp4$/i.test(f.filename)));
    if (!file) throw new Error('Preview sink returned no playable temp video.');
    const query = new URLSearchParams({ filename: file.filename, subfolder: file.subfolder ?? '', type: 'temp' });
    return api.apiURL(`/view?${query}`);
}

function completedSelfLift(job, entry, error) {
    if (error) throw new Error(error);
    if (job.skipped) throw new Error('ComfyUI rejected part of this job. Check its history.');
    if (entry?.status?.status_str !== 'success' || entry.status.completed !== true) {
        throw new Error('ComfyUI history did not confirm a successful job.');
    }
    return entry;
}

function randomSeed() {
    const [a, b] = crypto.getRandomValues(new Uint32Array(2));
    return a * 0x100000 + (b & 0xfffff); // Exact in JS, inside ComfyUI's supported seed range.
}

function element(tag, props = {}) { return Object.assign(document.createElement(tag), props); }
function button(text) { return element('button', { type: 'button', textContent: text }); }

function installStyle() {
    if (document.getElementById('mm1-seedseek-css')) return;
    const css = element('style', { id: 'mm1-seedseek-css', textContent: `
.mm1-seedseek{margin:6px 0;padding:8px;border:1px solid var(--line,#27343b);border-radius:8px;min-width:0;background:#080c0f;color-scheme:dark}
.mm1-seedseek [hidden]{display:none!important}
.mm1-seedseek .ss-row{display:flex;flex-wrap:wrap;align-items:end;gap:6px;margin:6px 0}
.mm1-seedseek label{display:inline-flex;align-items:center;gap:4px}
.mm1-seedseek .ss-count{display:grid;gap:3px;color:var(--muted,#94a5af)}
.mm1-seedseek :is(button,input[type=number]){box-sizing:border-box;min-height:32px;min-width:0;border:1px solid #2b373f;border-radius:5px;background:#0c1418;color:#dce4e8;font:inherit;padding:4px 7px}
.mm1-seedseek input[type=number]{width:100%}
.mm1-seedseek input[type=checkbox]{accent-color:var(--cyan,#63c4b6)}
.mm1-seedseek button{cursor:pointer;font-weight:600}
.mm1-seedseek button:not(:disabled):hover{border-color:var(--cyan,#63c4b6)}
.mm1-seedseek button.ss-render:not(:disabled),.mm1-seedseek button[aria-pressed=true]{background:#143831;color:#bbebe4;border-color:var(--cyan,#63c4b6)}
.mm1-seedseek :is(button,input):focus-visible{outline:2px solid var(--cyan,#63c4b6);outline-offset:1px}
.mm1-seedseek :disabled{opacity:.5;cursor:default}
.mm1-seedseek .ss-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,145px),1fr));gap:6px;margin-top:6px}
.mm1-seedseek .ss-card{min-width:0;padding:5px;background:#000;border:1px solid var(--line,#27343b);border-radius:6px;display:grid;gap:4px;align-content:start}
.mm1-seedseek .ss-card.is-picked{border-color:var(--cyan,#63c4b6)}
.mm1-seedseek video{width:100%;max-height:190px;object-fit:contain;background:#000;display:block}
.mm1-seedseek small{overflow-wrap:anywhere}
` });
    document.head.append(css);
}

function mount(planner) {
    const director = planner.__m3td;
    const root = director?.root;
    const previews = root?.querySelector('.m3one-left .m3td-live-preview-host')?.closest('details');
    if (!root?.classList.contains('m3one') || !previews || !samplerFor(planner)) return;
    installStyle();
    const section = element('section', { className: 'mm1-seedseek' });
    const heading = element('label');
    const toggle = element('input', { type: 'checkbox' });
    const title = element('span');
    heading.append(toggle, title);
    const controls = element('div', { className: 'ss-row' });
    const countLabel = element('label', { textContent: 'Candidates', className: 'ss-count' });
    const count = element('input', { type: 'number', min: '1', max: String(MAX_CANDIDATES), step: '1', value: '4' });
    countLabel.append(count);
    const generate = button('Generate Previews'), newSeeds = button('New Seeds'), render = button('Render Selected');
    render.classList.add('ss-render');
    const finish = button('Finish & Lock'), exportVideo = button('Stitch & Export');
    finish.classList.add('ss-render');
    exportVideo.classList.add('ss-render');
    controls.append(countLabel, generate, newSeeds, render, finish, exportVideo);
    const status = element('small');
    status.setAttribute('role', 'status');
    const progress = element('div', { className: 'ss-row' });
    const lockList = element('div', { className: 'ss-grid' });
    const grid = element('div', { className: 'ss-grid' });
    section.append(heading, progress, controls, status, lockList, grid);
    for (const name of ['pointerdown', 'keydown', 'keyup']) section.addEventListener(name, e => e.stopPropagation());
    previews.after(section);

    let busy = false, batch = null, selection = null, armedMode = null, locks = [], chain = null;
    const panel = { planner, refresh, note };
    panels.set(planner, panel);
    const modeOf = connection => connection && !linked(connection.node, 'sampling_mode') && normalizeMode(widget(connection.node, 'sampling_mode')?.value);
    const enabled = () => armed.has(planner);
    const active = () => [...graphNodes(rootGraph())].some(([, n]) => n === planner);
    const liveCount = () => windowCount(director.state?.segmentConfig);
    const timelineWidget = widget(planner, 'timeline_data');
    if (timelineWidget) {
        const callback = timelineWidget.callback;
        timelineWidget.callback = function (...args) {
            try { return callback?.apply(this, args); }
            finally { if (armedMode === SELFLIFT || modeOf(samplerFor(planner)) === SELFLIFT) syncPanels(); }
        };
    }

    function note(text) { status.textContent = text; director.scheduleNodeHeightSync?.(); }
    function refresh() {
        const mode = modeOf(samplerFor(planner));
        const on = enabled();
        const selflift = (on ? armedMode : mode) === SELFLIFT;
        const total = selflift ? liveCount() : 0;
        const usable = (!on || mode === armedMode) && (mode === EROS || (mode === SELFLIFT && total > 0));
        const allLocked = total > 0 && locks.length === total;
        const countChanged = !!chain && total !== chain.total;
        const canPreview = usable && !countChanged && !allLocked;
        title.textContent = selflift ? 'SeedSeek · SelfLift segments' : 'SeedSeek · Eros opening';
        toggle.checked = on;
        toggle.disabled = busy || (!on && !usable);
        controls.hidden = grid.hidden = !on;
        progress.hidden = lockList.hidden = !on || !selflift;
        if (selflift) progress.textContent = allLocked ? `${total}/${total} segments locked · ready to export` :
            total ? `Segment ${Math.min(locks.length + 1, total)} of ${total} · ${locks.length} locked` : 'Timeline windows unavailable';
        count.disabled = busy;
        countLabel.hidden = generate.hidden = selflift && allLocked;
        generate.disabled = newSeeds.disabled = busy || !canPreview;
        newSeeds.hidden = !batch || (selflift && allLocked);
        render.hidden = selflift;
        render.disabled = busy || !usable || !selection;
        finish.hidden = !selflift || allLocked;
        finish.disabled = busy || !canPreview || !selection;
        exportVideo.hidden = !selflift || !allLocked;
        exportVideo.disabled = busy || !usable || countChanged || !allLocked;
        for (const lock of locks) lock.redo.disabled = busy || mode !== SELFLIFT;
        for (const c of batch?.candidates ?? []) {
            c.pick.disabled = busy || !c.ready || c.used || (selflift && !canPreview);
            c.pick.setAttribute('aria-pressed', String(c === selection));
            c.card.classList.toggle('is-picked', c === selection);
        }
        if (!on) note(usable ? 'Off · normal queue is unchanged.' : selflift ? 'Set up timeline segment windows with Update segments.' :
            'Connect one Super Sampler in Eros Two-Pass or SelftLift mode.');
        else if (!usable && !busy) note(selflift ? 'Restore the SelfLift connection and timeline windows, or turn SeedSeek off.' :
            'SeedSeek is on, but the Eros connection changed. Reconnect it or turn SeedSeek off.');
        else if (countChanged && !busy) note('Timeline segment count changed. Redo from segment 1 or turn SeedSeek off to discard the stale chain.');
        director.scheduleNodeHeightSync?.();
    }
    function clear() {
        selection = batch = null;
        for (const video of grid.querySelectorAll('video')) { video.removeAttribute('src'); video.load(); }
        grid.replaceChildren();
    }
    toggle.onchange = () => {
        const mode = modeOf(samplerFor(planner));
        const usable = mode === EROS || (mode === SELFLIFT && liveCount() > 0);
        if (busy || !active() || (toggle.checked && (!usable || app.processingQueue))) {
            refresh();
            note(mode === SELFLIFT ? 'Wait for the current native submission or restore the SelfLift timeline connection.' :
                'Wait for the current native submission or restore the Eros connection.');
            return;
        }
        if (toggle.checked) {
            armedMode = mode;
            armed.add(planner);
            panel.queueHint = mode === SELFLIFT ?
                'SeedSeek is on. Preview and lock each segment here, then use Stitch & Export, or turn SeedSeek off for normal Queue.' : null;
            note(mode === SELFLIFT ? 'Generate Stage 1 previews for segment 1, then finish and lock your pick.' :
                'Generate opening previews, then pick one to render.');
        } else { armed.delete(planner); armedMode = null; clear(); discardLocks(0); }
        refresh();
    };

    async function snapshot(mode = EROS) {
        const graph = rootGraph();
        const connection = samplerFor(planner);
        if (!enabled() || mode !== armedMode || modeOf(connection) !== mode || !active()) {
            throw new Error(`SeedSeek no longer has an enabled ${mode === SELFLIFT ? 'SelfLift' : 'Eros'} connection in this workflow.`);
        }
        const nodes = [...graphNodes(graph)];
        const ids = node => nodes.filter(([, n]) => n === node).map(([id]) => id);
        const planned = ids(planner), sampled = ids(connection.node);
        if (planned.length !== 1 || sampled.length !== 1) throw new Error('Shared subgraph instances are not supported by SeedSeek.');
        const { output, workflow } = await app.graphToPrompt(graph);
        if (graph !== rootGraph() || !active() || !enabled() || samplerFor(planner)?.node !== connection.node) {
            throw new Error('Workflow changed during prompt export. Try again.');
        }
        const id = sampled[0], plan = planned[0], s = output[id];
        const direct = s?.class_type === SAMPLER && output[plan]?.class_type === PLANNER &&
            s.inputs.finite_plan?.[0] === plan && s.inputs.finite_plan?.[1] === connection.slot && normalizeMode(s.inputs.sampling_mode) === mode;
        if (mode === SELFLIFT) {
            const p = output[plan]?.inputs;
            if (!direct || modeOf(samplerFor(planner)) !== mode || linked(connection.node, 'seedseek_selflift') ||
                s.inputs.seedseek_selflift || s.inputs.seedseek_capture || s.inputs.seedseek_replay) {
                throw new Error('SelfLift SeedSeek needs an active direct Planner → SelfLift link and no existing SeedSeek input.');
            }
            if (p.import_preset != null || p.prompt_index != null || typeof p.timeline_data !== 'string') {
                throw new Error('SelfLift SeedSeek needs local Planner windows. Disconnect Import Preset, Prompt Index and any timeline data wire.');
            }
            let config;
            try { config = JSON.parse(p.timeline_data)?.segmentConfig; } catch { /* report below */ }
            const total = windowCount(config);
            if (!total || total !== liveCount()) throw new Error('Planner export and visible timeline windows disagree. Apply Update segments and try again.');
            const prompt = JSON.parse(JSON.stringify(output));
            return { id, graph, sampler: connection.node, total, signature: signature(dependencies(prompt, [id])), prompt, workflow };
        }
        if (s?.class_type !== SAMPLER || output[plan]?.class_type !== PLANNER ||
            s.inputs.finite_plan?.[0] !== plan || s.inputs.finite_plan?.[1] !== connection.slot ||
            s.inputs.sampling_mode !== EROS || !Number.isSafeInteger(s.inputs.seed) || s.inputs.seed < 0 ||
            linked(connection.node, 'seed') || linked(connection.node, 'eros_preview_only') ||
            s.inputs.seedseek_capture || s.inputs.seedseek_replay) {
            throw new Error('SeedSeek needs an active direct Planner → Eros link, a local seed and render stage, and no existing SeedSeek token.');
        }
        // Clone once: queued trials must not share mutable serializer objects.
        const prompt = JSON.parse(JSON.stringify(output));
        return { id, signature: signature(prompt), prompt, workflow };
    }

    function makeCard(seed, index, segment) {
        const card = element('div', { className: 'ss-card' });
        const state = element('small', { textContent: 'Preparing…' });
        const pick = button('Pick this preview');
        const c = { seed, token: crypto.randomUUID().replaceAll('-', ''), card, state, pick, ready: false, used: false };
        card.append(element('small', { textContent: `${index + 1} · Seed ${seed}` }), state, pick);
        pick.onclick = () => {
            if (busy || !enabled() || !c.ready || c.used || !batch?.candidates.includes(c)) return;
            selection = c;
            note(segment ? `Segment ${segment} · seed ${c.seed} picked. Finish & Lock runs Stage 2 only.` :
                `Selected seed ${c.seed}. Only Render Selected queues a final.`);
            refresh();
        };
        grid.append(card);
        return c;
    }

    function showClip(c, entry, segment) {
        const video = element('video', { controls: true, playsInline: true, preload: 'metadata', src: previewUrl(entry, !!segment) });
        video.setAttribute('aria-label', segment ? `Segment ${segment} Stage 1 preview for seed ${c.seed}` : `Opening preview for seed ${c.seed}`);
        video.addEventListener('error', () => {
            if (!batch?.candidates.includes(c)) return;
            c.ready = false;
            if (selection === c) selection = null;
            c.state.textContent = 'Preview video could not be loaded. Try New Seeds.';
            refresh();
        }, { once: true });
        c.state.before(video);
        c.ready = true;
        c.state.textContent = 'Preview ready';
    }

    async function previewsRun(fresh) {
        if (busy || !enabled()) return;
        busy = true;
        note('Checking SeedSeek readiness…');
        refresh();
        try {
            await verifyBackend();
            const snap = await snapshot();
            const n = Math.max(1, Math.min(MAX_CANDIDATES, Math.trunc(count.valueAsNumber) || 4));
            count.value = String(n);
            const seeds = new Set(fresh ? [] : [snap.prompt[snap.id].inputs.seed]);
            const previous = new Set(batch?.candidates.map(c => c.seed));
            while (seeds.size < n) { const s = randomSeed(); if (!previous.has(s)) seeds.add(s); }
            clear();
            batch = { ...snap, candidates: [...seeds].map((seed, i) => makeCard(seed, i)) };
            const jobs = [];
            for (const c of batch.candidates) {
                if (!active() || !enabled()) { c.state.textContent = 'Not queued: workflow changed.'; continue; }
                try {
                    const receipt = await submit(captureGraph(snap.prompt, snap.id, c), [SINK_ID]);
                    jobs.push({ ...receipt, candidate: c });
                    c.state.textContent = receipt.uncertain ? 'Checking submission…' : 'Queued · waiting for preview';
                } catch (error) { c.state.textContent = msg(error); }
            }
            await follow(jobs, (job, entry, error) => {
                const c = job.candidate;
                try { if (error) throw new Error(error); showClip(c, entry); }
                catch (failure) { c.state.textContent = msg(failure); }
                director.scheduleNodeHeightSync?.();
            });
            const ready = batch.candidates.filter(c => c.ready).length;
            note(`${ready}/${n} previews ready. ${ready ? 'Pick a preview, then Render Selected.' : 'Check the cards or try New Seeds.'}`);
        } catch (error) { note(msg(error)); }
        finally { busy = false; refresh(); }
    }

    async function renderRun() {
        if (busy || !enabled() || !batch || !selection?.ready || selection.used) return;
        const chosen = selection;
        busy = true;
        note('Checking the selected preview against the current workflow…');
        refresh();
        try {
            let snap = await snapshot();
            const checkFresh = () => {
                if (snap.id !== batch.id || snap.signature !== batch.signature) {
                    selection = null;
                    throw new Error('Workflow inputs changed since capture. Generate new previews before rendering.');
                }
                if (chosen !== selection || !chosen.ready) throw new Error('The selected preview is no longer available.');
            };
            checkFresh();
            const targets = await outputTargets(snap.prompt, snap.id);
            snap = await snapshot(); // Recheck after asynchronous output discovery, before posting.
            checkFresh();
            const prompt = replayGraph(snap.prompt, snap.id, targets, chosen);
            chosen.used = true;
            selection = null;
            const receipt = await submit(prompt, targets, snap.workflow);
            note(receipt.uncertain ? 'Checking final submission…' : `Final queued for seed ${chosen.seed}.`);
            await follow([receipt], (job, entry, error) => note(error || (job.skipped
                ? `Selected render finished for seed ${chosen.seed}, but some outputs were rejected. Check ComfyUI history.`
                : `Selected render complete · seed ${chosen.seed}. Check ComfyUI history for outputs.`)));
        } catch (error) { note(msg(error)); }
        finally { busy = false; refresh(); }
    }
    function discardLocks(keep) {
        for (const lock of locks.splice(keep)) {
            lock.video.removeAttribute('src');
            lock.video.load();
            lock.card.remove();
        }
        if (!locks.length) chain = null;
    }

    function addLock(segment, { seed, token }, url) {
        const card = element('div', { className: 'ss-card' });
        const details = element('details');
        const video = element('video', { controls: true, playsInline: true, preload: 'none', src: url });
        video.setAttribute('aria-label', `Locked segment ${segment}, seed ${seed}`);
        details.append(element('summary', { textContent: `Segment ${segment} locked · seed ${seed}` }), video);
        const redo = button(`Redo segment ${segment}…`);
        const lock = { seed, token, card, redo, video };
        redo.onclick = () => {
            if (busy || !enabled() || !active() || armedMode !== SELFLIFT || locks[segment - 1] !== lock) return;
            if (!window.confirm(`Redo segment ${segment}? This discards its lock, all later locks, and current previews. Earlier locks stay.`)) return;
            clear();
            discardLocks(segment - 1);
            note(`Reopened segment ${segment}. Its lock, later locks, and current previews were discarded.`);
            refresh();
        };
        card.append(details, redo);
        lockList.append(card);
        locks.push(lock);
    }

    function assertSame(a, b, error) {
        if (a.graph !== b.graph || a.sampler !== b.sampler || a.id !== b.id || a.total !== b.total || a.signature !== b.signature) {
            throw new Error(error);
        }
    }

    async function selfliftRun(action, fresh = false) {
        if (busy || !enabled() || armedMode !== SELFLIFT) return;
        const chosen = selection;
        if (action === 'lock' && (!batch || !chosen?.ready)) return;
        busy = true;
        const prefix = locks.map(({ seed, token }) => ({ seed, token }));
        const segment = prefix.length + 1;
        const changed = 'SelfLift execution inputs changed. Restore the inputs or redo from segment 1 before continuing.';
        try {
            note('Checking SelfLift SeedSeek readiness…');
            refresh();
            await verifyBackend(SELFLIFT);
            let snap = await snapshot(SELFLIFT);
            if (chain) assertSame(snap, chain, changed);
            if (action === 'export' ? prefix.length !== snap.total : segment > snap.total) {
                throw new Error('Preview and lock each timeline segment in order before exporting.');
            }
            if (action === 'preview') {
                const n = Math.max(1, Math.min(MAX_CANDIDATES, Math.trunc(count.valueAsNumber) || 4));
                count.value = String(n);
                const baseSeed = snap.prompt[snap.id].inputs.seed;
                // Budget for the largest lock command before issuing the first receipt.
                // Long timelines use shorter seeds so every predecessor still fits.
                const maxSeed = snap.total >= 59 ? 999_999_999 : Number.MAX_SAFE_INTEGER;
                const seeds = new Set(!fresh && Number.isSafeInteger(baseSeed) && baseSeed >= 0 && baseSeed <= maxSeed ? [baseSeed] : []);
                const previous = new Set(batch?.candidates.map(c => c.seed));
                while (seeds.size < n) {
                    const seed = maxSeed === Number.MAX_SAFE_INTEGER ? randomSeed() : randomSeed() % (maxSeed + 1);
                    if (!previous.has(seed)) seeds.add(seed);
                }
                clear();
                const current = batch = { ...snap, segment, candidates: [...seeds].map((seed, i) => makeCard(seed, i, segment)) };
                note(`Segment ${segment} of ${snap.total} · generating Stage 1 previews…`);
                const jobs = [];
                for (const [i, c] of current.candidates.entries()) {
                    try {
                        // A prior POST awaits the network. Don't submit further trials if the editor changed meanwhile.
                        if (i) assertSame(await snapshot(SELFLIFT), snap, 'Inputs changed while queuing this batch. Generate new previews.');
                        const { seed, token } = c;
                        const operation = { action, segment, seed, token, locks: prefix };
                        jobs.push({ ...await submit(selfliftGraph(snap.prompt, snap.id, [SINK_ID], operation), [SINK_ID]), candidate: c });
                        c.state.textContent = 'Queued · waiting for Stage 1';
                    } catch (error) { c.state.textContent = msg(error); }
                }
                await follow(jobs, (job, entry, error) => {
                    const c = job.candidate;
                    try { showClip(c, completedSelfLift(job, entry, error), segment); }
                    catch (failure) { c.state.textContent = msg(failure); }
                    director.scheduleNodeHeightSync?.();
                });
                const ready = current.candidates.filter(c => c.ready).length;
                note(`Segment ${segment} · ${ready}/${n} Stage 1 previews ready. ${ready ? 'Pick one, then Finish & Lock.' : 'Check the cards or try New Seeds.'}`);
                return;
            }

            let operation, targets;
            if (action === 'lock') {
                assertSame(snap, batch, 'Inputs changed since Stage 1. Generate new previews before locking.');
                if (batch.segment !== segment || !batch.candidates.includes(chosen) || !chosen.ready || chosen !== selection) {
                    throw new Error('That Stage 1 preview is no longer available for this segment.');
                }
                targets = [SINK_ID];
                operation = { action, segment, seed: chosen.seed, token: crypto.randomUUID().replaceAll('-', ''), draft: chosen.token, locks: prefix };
            } else {
                targets = await outputTargets(snap.prompt, snap.id);
                const latest = await snapshot(SELFLIFT);
                assertSame(latest, snap, changed);
                if (signature(latest.prompt) !== signature(snap.prompt)) throw new Error('Workflow outputs changed during preflight. Try exporting again.');
                snap = latest;
                operation = { action, locks: prefix };
            }
            const receipt = await submit(selfliftGraph(snap.prompt, snap.id, targets, operation), targets, action === 'export' ? snap.workflow : undefined);
            note(action === 'lock' ? `Segment ${segment} of ${snap.total} · waiting for Stage 2…` : 'Waiting for stitch and export from locked segments…');
            let entry, failure;
            await follow([receipt], (job, result, error) => {
                try { entry = completedSelfLift(job, result, error); }
                catch (err) { failure = err; }
            });
            if (failure) throw failure;
            if (action === 'lock') {
                const url = previewUrl(entry, true);
                assertSame(await snapshot(SELFLIFT), snap, 'Inputs changed while Stage 2 was running. This result was not added to your locks.');
                chain ??= { graph: snap.graph, sampler: snap.sampler, id: snap.id, total: snap.total, signature: snap.signature };
                addLock(segment, operation, url);
                clear();
                note(segment === snap.total ? 'All segments locked. Use Stitch & Export when ready; nothing exports automatically.' :
                    `Segment ${segment} locked. Generate Stage 1 previews for segment ${segment + 1}.`);
            } else note('SelfLift export complete. Check ComfyUI history for outputs.');
        } catch (error) { note(msg(error)); }
        finally { busy = false; refresh(); }
    }

    generate.onclick = () => armedMode === SELFLIFT ? selfliftRun('preview') : previewsRun(false);
    newSeeds.onclick = () => armedMode === SELFLIFT ? selfliftRun('preview', true) : previewsRun(true);
    render.onclick = renderRun;
    finish.onclick = () => selfliftRun('lock');
    exportVideo.onclick = () => selfliftRun('export');
    refresh();
}

let syncFrame = 0, guardReady = false;
function syncPanels() {
    if (!guardReady || syncFrame) return;
    syncFrame = requestAnimationFrame(() => {
        syncFrame = 0;
        for (const [, node] of graphNodes(rootGraph())) if (node.type === PLANNER) {
            if (panels.has(node)) panels.get(node).refresh();
            else mount(node);
        }
    });
}
function scheduleMount() {
    if (!guardReady) return;
    syncPanels();
    // The compact Planner mounts its own layout on a separate RAF.
    setTimeout(syncPanels, 160);
}

app.registerExtension({
    name: 'MiniMaxOne.SeedSeek',
    setup() {
        if (guardReady || typeof app.processingQueue !== 'boolean' || [app.queuePrompt, app.graphToPrompt, api.queuePrompt, api.fetchApi, api.apiURL,
            globalThis.crypto?.randomUUID, globalThis.AbortSignal?.timeout].some(fn => typeof fn !== 'function')) return;
        installQueueGuard();
        guardReady = true;
        window.addEventListener('minimax-one-mode-change', syncPanels);
        scheduleMount();
    },
    nodeCreated(node) { if (node.type === PLANNER || node.type === SAMPLER) scheduleMount(); },
    loadedGraphNode(node) { if (node.type === PLANNER || node.type === SAMPLER) scheduleMount(); },
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== PLANNER && nodeData.name !== SAMPLER) return;
        const proto = nodeType.prototype;
        const connections = proto.onConnectionsChange;
        proto.onConnectionsChange = function (...args) {
            try { return connections?.apply(this, args); }
            finally { scheduleMount(); }
        };
        if (nodeData.name === PLANNER) {
            const removed = proto.onRemoved;
            proto.onRemoved = function (...args) {
                armed.delete(this);
                return removed?.apply(this, args);
            };
        }
    }
});
