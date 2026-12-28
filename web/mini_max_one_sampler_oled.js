import { app } from '../../scripts/app.js';
import { api } from '../../scripts/api.js';

const ID = 'MiniMaxOneSuperSampler';
const ADVANCED_OPEN = 'minimaxOneSamplerAdvancedOpen';
const FIELDS = ['sampling_mode', 'eros_preview_only', 'eros_final_mp', 'rtx_vsr', 'grain_strength',
    'continue_audio_latent', 'include_saved_instructions', 'ref_image_size', 'max_reference_tokens'];
import { inspectControls, SAVED_KEY } from './sampler_controls.mjs';
import { mountSeedExplorer } from './one-explorer.js';
const SCHEDULE_FIELDS = ['sampler_name', 'scheduler', 'steps', 'denoise'];
const EROS_STEP_FIELDS = ['eros_pass1_steps', 'eros_pass2_steps'];
const LEGACY_LIFT = 'Euler/SelfLift';
const MODE = ['Single Pass', 'SelfLift', 'Eros Two-Pass'];
const MODE_LABEL = MODE;
const MODE_NOTE = ['Custom sampler and schedule controls are under Advanced.', 'Uses your sampler in both passes, with an Euler handoff. Non-Euler is experimental.',
    'Two LCM passes with a video latent upscale between them.'];
const panels = new WeakMap();
const TIMER_ID = 'minimaxOneRenderTimerId';
const TIMER_STORAGE = 'minimaxOne.renderTime.v1.';
const timedJobs = new Map(), earlyEvents = new Map();
let submissions = 0;
function boundedSet(map, id, value) {
    map.set(id, value);
    if (map.size > 256) map.delete(map.keys().next().value);
}
function formatTime(ms) {
    if (!Number.isFinite(ms)) return '—';
    const tenths = Math.floor(Math.max(0, ms) / 100), seconds = Math.floor(tenths / 10);
    return [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, seconds % 60]
        .map(n => String(n).padStart(2, '0')).join(':') + '.' + tenths % 10;
}
function applyTimingEvent(job, type, detail, now) {
    for (const [node, , key] of job) {
        const timer = panels.get(node)?.timer;
        if (timer?.key !== key) continue;
        if (type === 'execution_start') timer.start(detail, now);
        else timer.finish(detail, now, type === 'execution_success');
    }
}
for (const type of ['execution_start', 'execution_success', 'execution_error', 'execution_interrupted']) {
    api.addEventListener(type, ({ detail }) => {
        const id = detail?.prompt_id;
        if (!id) return;
        const now = performance.now(), job = timedJobs.get(id);
        if (job) {
            applyTimingEvent(job, type, detail, now);
            if (type !== 'execution_start') timedJobs.delete(id);
        } else if (submissions) {
            // A fast or cached workflow can send events before its POST response arrives.
            const events = earlyEvents.get(id) ?? [];
            if (events.length < 2) events.push([type, detail, now]);
            boundedSet(earlyEvents, id, events);
        }
    });
}
api.addEventListener('reconnecting', () => {
    for (const [id, job] of timedJobs) applyTimingEvent(job, 'disconnect', {prompt_id:id}, performance.now());
    timedJobs.clear();
    earlyEvents.clear();
});

function makeTimer(node, current, previous) {
    let key, last, elapsed, run, ticker;
    function paint() {
        const live = run ? Math.max(0, performance.now() - run.now) : elapsed;
        const time = formatTime(live), lastTime = formatTime(last);
        if (current.textContent !== time) current.textContent = time;
        if (previous.textContent !== lastTime) previous.textContent = lastTime;
    }
    function stop() {
        clearInterval(ticker);
        ticker = run = undefined;
    }
    function restore() {
        const props = node.properties ??= {};
        const next = props[TIMER_ID] ||= globalThis.crypto?.randomUUID?.()
            ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
        if (next === key) return;
        stop();
        key = next;
        elapsed = last = undefined;
        try {
            const stored = JSON.parse(localStorage.getItem(TIMER_STORAGE + key));
            if (Number.isFinite(stored) && stored >= 0) last = stored;
        } catch { /* Storage is optional; the live clock still works. */ }
        paint();
    }
    restore();
    return {
        get key() { return key; }, restore, stop,
        start(detail, now) {
            if (run?.id === detail.prompt_id) return;
            stop();
            run = {id:detail.prompt_id, timestamp:detail.timestamp, now};
            ticker = setInterval(paint, 100);
            paint();
        },
        finish(detail, now, success) {
            if (run?.id !== detail.prompt_id) return;
            elapsed = Math.max(0, Number.isFinite(run.timestamp) && Number.isFinite(detail.timestamp)
                ? detail.timestamp - run.timestamp : now - run.now);
            stop();
            if (success) {
                last = elapsed;
                try { localStorage.setItem(TIMER_STORAGE + key, JSON.stringify(last)); } catch {}
            }
            paint();
        },
    };
}
const files = [['clip_file','clip','Text encoder'], ['video_vae_file','vae','Video VAE'], ['audio_vae_file','audio_vae','Audio VAE']];
// Snapshot the submitted prompt, not the editor value after native seed advancement.
const queuePrompt = api.queuePrompt;
api.queuePrompt = async function(position, prompt, options) {
    const captured = [];
    if (!options?.partialExecutionTargets?.length) for (const [id, entry] of Object.entries(prompt?.output ?? {})) {
        if (entry?.class_type !== ID) continue;
        const path = id.split(':');
        let graph = app.rootGraph ?? app.graph, n;
        for (const key of path) { n = graph?.getNodeById(key) ?? graph?.getNodeById(Number(key)); graph = n?.subgraph; }
        const panel = n && panels.get(n);
        if (panel) captured.push([n, entry.inputs?.seed, panel.timer.key]);
    }
    if (!captured.length) return queuePrompt.apply(this, arguments);
    submissions++;
    try {
        const result = await queuePrompt.apply(this, arguments);
        const id = result?.prompt_id;
        if (!id) return result;
        for (const [node, seed] of captured) if (Number.isSafeInteger(seed)) panels.get(node)?.remember(seed);
        const events = earlyEvents.get(id) ?? [];
        earlyEvents.delete(id);
        for (const event of events) applyTimingEvent(captured, ...event);
        if (!events.some(([type]) => type !== 'execution_start')) boundedSet(timedJobs, id, captured);
        return result;
    } finally {
        if (!--submissions) earlyEvents.clear();
    }
};

const css = `
.mm1sampler{container-type:inline-size;user-select:none;width:100%;box-sizing:border-box;
 --line:#2b373f;--muted:#99aab4;--accent:#63c4b6;color-scheme:dark;color:#dce4e8;font:13px/1.4 system-ui,'Segoe UI',sans-serif}
.mm1sampler *{box-sizing:border-box}
.mm1sampler [hidden]{display:none!important}
.mm1sampler .mm-card{background:#000;border:1px solid var(--line);border-radius:10px}
.mm1sampler header,.mm1sampler footer{padding:8px 10px}
.mm1sampler header{background:#090e11;border-bottom:1px solid var(--line);border-radius:9px 9px 0 0}
.mm1sampler footer{border-top:1px solid var(--line);overflow-wrap:anywhere}
.mm1sampler small{color:var(--muted)}
.mm1sampler .mm-times{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 12px;margin:0;padding:7px 10px;background:#080e11;border-bottom:1px solid var(--line)}
.mm1sampler .mm-times dt{font-size:11px;color:var(--muted)}
.mm1sampler .mm-times dd{margin:0;color:var(--muted);font:600 14px/1.35 ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;white-space:nowrap}
.mm1sampler .mm-times [data-part=render-time]{color:var(--accent)}
@container (max-width:205px){.mm1sampler .mm-times{grid-template-columns:minmax(0,1fr)}}
.mm1sampler .mm-page{display:grid;grid-template-columns:minmax(0,1fr);gap:8px;padding:8px}
.mm1sampler .mm-tabs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:5px;margin:8px 8px 0}
.mm1sampler .mm-page details{margin:0}
.mm1sampler .mm-page [data-part=explorer-slot]:empty{display:none}
.mm1sampler .mm-page .mm-rule select{max-width:100%}
.mm1sampler .mm-page [data-part=preset-note],.mm1sampler .mm-page [data-part=recipe]{overflow-wrap:anywhere}
.mm1sampler .mm-page .mm-profile{margin-top:6px}
.mm1sampler .mm-page .mm-line input{max-width:100%}
.mm1sampler .mm-block,.mm1sampler details{background:#080c0f;border:1px solid var(--line);border-radius:7px;min-width:0}
.mm1sampler .mm-block{padding:9px 10px}
.mm1sampler h3{font:650 13px/1.4 system-ui;margin:0 0 6px;color:#cfdee2}
.mm1sampler button,.mm1sampler input,.mm1sampler select{font:inherit;color:inherit;background:#0c1418;border:1px solid var(--line);border-radius:6px;min-width:32px;min-height:32px;padding:4px 8px}
.mm1sampler button{flex:0 0 auto;cursor:pointer;font-size:12px;font-weight:600}
.mm1sampler button[aria-pressed=true]{background:#143831;color:#bbebe4;border-color:var(--accent)}
.mm1sampler :disabled{opacity:.55;cursor:default}
.mm1sampler :is(button,input,summary):focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.mm1sampler .mm-group,.mm1sampler .mm-line{display:flex;align-items:center;gap:5px;flex-wrap:wrap}
.mm1sampler .mm-line{justify-content:space-between;gap:6px}
.mm1sampler .mm-line input{width:94px}
.mm1sampler .mm-rule{border-top:1px solid var(--line);padding-top:8px;margin-top:8px}
.mm1sampler .mm-hint,.mm1sampler .mm-readout{display:block;margin-top:6px}
.mm1sampler .mm-readout{color:#a0ded5;background:#0b1719;border:1px solid var(--line);border-radius:5px;padding:5px 7px}
.mm1sampler details{margin:0 8px 8px;padding:0 8px}
.mm1sampler summary{min-height:32px;line-height:1.4;padding:7px 0;cursor:pointer;font-weight:650}
.mm1sampler .mm-advanced{display:grid;gap:7px;padding:2px 0 8px}
.mm1sampler .mm-models{margin-top:8px}.mm1sampler .mm-models label{display:grid;gap:3px}.mm1sampler .mm-models select{width:100%;background:#143831;color:#bbebe4;border-color:var(--accent);font-size:12px;font-weight:600;text-overflow:ellipsis;cursor:pointer}.mm1sampler .mm-models select:disabled{background:#0c1418;border-color:var(--line);cursor:default}.mm1sampler input[data-field=seed]{width:19ch;max-width:100%}
`;

function mount(node) {
    if (panels.has(node) || !node.addDOMWidget || FIELDS.some(name => !node.widgets?.some(w => w.name === name))) return;
    if (!document.getElementById('mm1sampler-css')) {
        const style = document.createElement('style');
        style.id = 'mm1sampler-css';
        style.textContent = css;
        document.head.append(style);
    }
    const root = document.createElement('div');
    root.className = 'mm1sampler';
    root.innerHTML = `<div class="mm-card"><header><strong>MiniMax One · Super Sampler</strong></header>
        <dl class="mm-times"><div><dt>Render time</dt><dd data-part="render-time">—</dd></div>
        <div><dt>Last render time</dt><dd data-part="last-render-time">—</dd></div></dl>
        <div class="mm-tabs" role="group" aria-label="Sampler pages"><button type="button" data-part="main-tab">Main</button><button type="button" data-part="advanced-tab">Advanced</button></div>
        <div class="mm-page" data-part="main-page">
        <section class="mm-block"><h3>Sampling mode</h3><div data-field="sampling_mode"></div>
        <small class="mm-hint" data-part="mode-note"></small>
        <div class="mm-rule"><h3>Settings</h3><div class="mm-group">
        <button type="button" data-action="auto">Auto</button><button type="button" data-action="custom">Custom</button>
        <button type="button" data-action="saved">Saved</button><button type="button" data-action="save">Save current</button></div>
        <div class="mm-group mm-profile" data-part="profiles">${[['draft','Draft · 4'],['balanced','Balanced · 6'],['quality','Quality · 8'],['preview','Draft · Pass 1'],['full','Full · Both passes']].map(([key,label])=>`<button type="button" data-action="${key}">${label}</button>`).join('')}</div>
        <small class="mm-readout" data-part="recipe"></small><small class="mm-hint" data-part="connected-model"></small>
        <small class="mm-hint" data-part="preset-note"></small><small class="mm-hint" data-part="preset-result" role="status" hidden></small></div></section>
        <section class="mm-block" data-part="seed-section"><label class="mm-line"><strong>Global seed</strong><input data-field="seed" type="number" min="0" max="9007199254740991" step="1"></label><small>After each run</small><div data-field="control_after_generate"></div><button type="button" data-part="restore">Use last seed</button></section>
        <div data-part="explorer-slot"></div></div>
        <div class="mm-page" data-part="advanced-page" hidden>
        <details class="mm-models"><summary>Model files</summary><div class="mm-advanced">${files.map(([key,,label]) => `<label>${label}<select data-field="${key}"></select></label>`).join('')}</div></details>
        <section class="mm-block" data-part="manual">
        <div class="mm-rule" data-part="schedule" hidden><h3>Sampling settings</h3>
        <label class="mm-line" data-part="algorithm">Sampler <select data-field="sampler_name"></select></label>
        <small data-part="sampler-override" hidden>Using the connected SAMPLER override.</small>
        <div data-part="internal-schedule"><label class="mm-line">Scheduler <select data-field="scheduler"></select></label>
        <label class="mm-line">Steps <input data-field="steps" type="number" min="1" max="10000" step="1"></label>
        <label class="mm-line">Denoise <input data-field="denoise" type="number" min="0" max="1" step="0.01"></label></div>
        <small data-part="sigma-override" hidden>Using the connected SIGMAS override.</small></div>
        <div class="mm-rule" data-part="eros"><h3>Eros render stage</h3><div data-field="eros_preview_only"></div>
        <div data-part="eros-steps" class="mm-rule" hidden>
        <label class="mm-line">Pass 1 steps <input data-field="eros_pass1_steps" type="number" min="1" max="100" step="1"></label>
        <label class="mm-line" data-part="refine-steps">Refinement steps <input data-field="eros_pass2_steps" type="number" min="1" max="100" step="1"></label></div>
        <label class="mm-line mm-rule" data-part="mp">Refinement target <span><input data-field="eros_final_mp" aria-label="Refinement megapixels" type="number" min="0.1" max="16" step="0.1"> MP</span></label>
        <small class="mm-readout" data-part="eros-note"></small></div></section>
        <section class="mm-block" data-part="ps"><h3>PrefixStream · Single Pass</h3>
        <div data-field="prefixstream_preset"></div>
        <div class="mm-rule" data-field="prefixstream_decode"></div>
        <label class="mm-line mm-rule" data-part="ps-overlap">Parent overlap · frames <input data-field="prefixstream_overlap" type="number" min="5" max="192" step="17"></label>
        <small class="mm-hint" data-part="ps-note"></small></section>
        <section class="mm-block"><h3>Finishing</h3><div data-field="rtx_vsr"></div>
        <small class="mm-hint">Applies after decoding. Independent of sampling mode.</small>
        <label class="mm-line mm-rule">Film grain <input data-field="grain_strength" type="number" min="0" max="1" step="0.001"></label><small>Set to 0 to disable grain.</small></section>
        <details class="mm-refs"><summary>References &amp; continuity</summary><div class="mm-advanced">
        <div class="mm-line"><span>Audio across segments</span><div data-field="continue_audio_latent"></div></div>
        <div class="mm-line"><span>RefMod instructions</span><div data-field="include_saved_instructions"></div></div>
        <div class="mm-line"><span>Reference image size</span><div data-field="ref_image_size"></div></div>
        <label class="mm-line">Max reference tokens <input data-field="max_reference_tokens" type="number" min="0" max="1048576" step="1"></label>
        <div data-part="packs" class="mm-advanced"></div>
        </div></details></div><footer><small data-part="summary" aria-live="polite"></small></footer></div>`;
    const card = root.firstElementChild;
    const part = key => root.querySelector(`[data-part="${key}"]`);
    const timer = makeTimer(node, part('render-time'), part('last-render-time'));
    const widget = name => node.widgets?.find(w => w.name === name);
    const connected = name => node.inputs?.some(input => (input.name === name || input.widget?.name === name) && input.link != null);
    const hasSchedule = SCHEDULE_FIELDS.every(name => widget(name));
    const hasErosSteps = EROS_STEP_FIELDS.every(name => widget(name));
    const proxies = [];
    const read = name => widget(name)?.value;
    // A view change is not a graph edit. Keep the planner's controls in the planner.
    function showPage(page) {
        for (const id of ['main','advanced']) {
            part(`${id}-page`).hidden = id !== page;
            part(`${id}-tab`).setAttribute('aria-pressed',String(id === page));
        }
        schedule();
    }
    const showMain = () => showPage('main');
    part('main-tab').onclick = showMain;
    part('advanced-tab').onclick = () => showPage('advanced');
    let frame = 0;
    let lastHeight = 0;
    function resize() {
        const height = root.isConnected ? Math.ceil(card.offsetHeight) : 0;
        if (!height || !node.graph || node.flags?.collapsed) return;
        lastHeight = height;
        // Fit the current content, not a delta on top of a possibly stale saved height.
        const [width, oldHeight] = node.size;
        const fitHeight = Math.ceil(node.computeSize()[1]);
        if (Math.abs(oldHeight - fitHeight) < 1) return;
        node.setSize([width, fitHeight]);
        node.setDirtyCanvas?.(true, true);
    }
    function render() {
        for (const update of proxies) update();
        const legacyLift = read('sampling_mode') === LEGACY_LIFT;
        const mode = legacyLift ? 1 : MODE.indexOf(read('sampling_mode'));
        const modeLinked = connected('sampling_mode');
        const stageLinked = connected('eros_preview_only');
        const draft = read('eros_preview_only') === true;
        const eros = mode === 2 && !modeLinked;
        part('ps-note').textContent = mode !== 0 || modeLinked ? 'Use Single Pass for PrefixStream. For other modes choose Original and Per segment.' : connected('prefixstream_context') ? 'Storyboard: use one window and select a preset for a parent clip.' : 'Set overlap in the planner (5, 22 or 39 frames). Zero starts a new shot.';
        part('ps-overlap').hidden = !connected('prefixstream_context') || !widget('prefixstream_overlap');
        part('mode-note').textContent = modeLinked ? 'Sampling mode is controlled by its input.' : (MODE_NOTE[mode] ?? 'Unrecognized saved mode.');
        const showSchedule = hasSchedule && (modeLinked || mode === 0 || mode === 1);
        part('manual').hidden = !showSchedule && !eros;
        part('schedule').hidden = !showSchedule;
        part('algorithm').hidden = !showSchedule || (connected('sampler') && !legacyLift);
        part('sampler-override').hidden = !showSchedule || !connected('sampler');
        part('sampler-override').textContent = legacyLift ? 'Legacy Euler mode. Click SelfLift to use the connected sampler.' : 'Using the connected SAMPLER override.';
        part('internal-schedule').hidden = connected('sigmas');
        part('sigma-override').hidden = !connected('sigmas');
        if (!hasSchedule && !modeLinked && mode < 2) part('mode-note').textContent = 'Uses the connected sigma schedule.';
        part('eros').hidden = !eros;
        const skipRefine = draft && !stageLinked;
        part('eros-steps').hidden = !hasErosSteps;
        part('refine-steps').hidden = skipRefine;
        part('mp').hidden = skipRefine;
        const stageSteps = (name, fallback) => connected(name) ? 'linked steps' : `${read(name) ?? fallback} steps`;
        const pass1 = stageSteps('eros_pass1_steps', 8);
        const pass2 = stageSteps('eros_pass2_steps', 3);
        part('eros-note').textContent = stageLinked ? 'Render stage is controlled by its input.' : draft
            ? `LCM / Simple · ${pass1} · no refinement`
            : `LCM / Simple · ${pass1} → LBH upscale → LCM refinement · ${pass2}`;
        renderPresets();
        const rtx = connected('rtx_vsr') ? 'RTX linked' : read('rtx_vsr') ? 'RTX Ultra' : 'RTX Off';
        const grain = connected('grain_strength') ? 'Grain linked' : read('grain_strength') > 0 ? `Grain ${read('grain_strength')}` : 'Grain Off';
        part('summary').textContent = [modeLinked ? 'Mode linked' : (MODE_LABEL[mode] ?? String(read('sampling_mode'))),
            eros ? (stageLinked ? 'Stage linked' : draft ? 'Draft · Pass 1' : 'Full render') : null, rtx, grain].filter(Boolean).join(' · ');
    }
    function schedule() {
        if (!frame) frame = requestAnimationFrame(() => { frame = 0; render(); resize(); });
    }
    function commit(name, value) {
        const w = widget(name);
        if (!w || connected(name) || w.options?.disabled || Object.is(w.value, value)) return;
        const previous = w.value;
        w.value = value;
        w.callback?.(w.value, app.canvas, node, app.canvas?.graph_mouse);
        node.onWidgetChanged?.(name, w.value, previous, w);
        node.graph?.incrementVersion?.();
        node.setDirtyCanvas?.(true, true);
        render();
        schedule();
        if (name === 'sampling_mode') window.dispatchEvent(new Event('minimax-one-mode-change'));
    }
    const buttons = [...root.querySelectorAll('button[data-action]')];
    let lastInfo, lastAction = 'custom';
    function renderPresets() {
        const info = inspectControls(node);
        const signature = JSON.stringify(info);
        if (signature !== lastInfo) {
            lastAction = 'custom';
            part('preset-result').hidden = true;
            lastInfo = signature;
        }
        const {model, values, actions, note} = info;
        part('connected-model').textContent = model ? `Connected: ${model.file}` : 'Connected checkpoint not resolved';
        part('preset-note').textContent = note;
        const label = (name, fallback = 'linked') => connected(name) ? fallback : values[name] ?? '—';
        const recipe = info.mode === MODE[2] ? part('eros-note').textContent : [
            info.mode === LEGACY_LIFT ? 'Legacy Euler' : connected('sampler') ? 'Sampler linked' : label('sampler_name'),
            ...(connected('sigmas') ? ['Sigmas linked'] : [label('scheduler'), `${label('steps')} steps`, `denoise ${label('denoise')}`])
        ].join(' · ');
        part('recipe').textContent = connected('sampling_mode') ? 'Mode linked' : recipe;
        for (const button of buttons) {
            const key = button.dataset.action;
            const profile = button.parentElement === part('profiles');
            button.disabled = key === 'save' ? !info.canSave : key !== 'custom' && !actions[key];
            if (profile) button.hidden = button.disabled;
            if (key !== 'save') {
                const selected = profile ? !!actions[key] && Object.entries(actions[key]).every(([k,v])=>v === values[k]) : lastAction === key;
                button.setAttribute('aria-pressed',String(selected));
            }
            button.title = key === 'custom' ? 'Open manual controls in Advanced without changing settings.'
                : key === 'save' ? 'Store one schedule in this node, replacing its previous save. No seed, model or finishing changes.'
                : key === 'saved' && !actions.saved ? 'No compatible saved schedule for this checkpoint and mode.'
                : actions[key] ? Object.entries(actions[key]).map(([k,v])=>`${k}: ${v}`).join(' · ') : note;
        }
        part('profiles').hidden = !part('profiles').querySelector('button:not([hidden])');
    }
    function runAction(key) {
        if (key === 'custom') {
            lastAction = 'custom';
            showPage('advanced');
            return;
        }
        // Recheck the live graph before applying anything; the model or a link may
        // have changed since the last paint. Nothing writes on workflow load.
        const info = inspectControls(node);
        if (lastInfo !== JSON.stringify(info) || (key === 'save' ? !info.canSave : !info.actions[key])) {
            render();
            part('preset-result').hidden = false;
            part('preset-result').textContent = 'Settings changed. Review the current selection and try again.';
            return;
        }
        const canvas = app.canvas;
        const track = canvas?.graph === node.graph && canvas?.emitBeforeChange && canvas?.emitAfterChange;
        if (track) canvas.emitBeforeChange();
        try {
            if (key === 'save') {
                (node.properties ??= {})[SAVED_KEY] = {file:info.model.file,mode:info.mode,values:info.values};
                node.graph?.incrementVersion?.();
                node.setDirtyCanvas?.(true,true);
            } else {
                for (const [k,v] of Object.entries(info.actions[key])) commit(k,v);
            }
        } finally {
            if (track) canvas.emitAfterChange();
            else node.graph?.change?.();
        }
        render();
        lastAction = key === 'auto' ? 'auto' : ['saved','save'].includes(key) ? 'saved' : 'custom';
        renderPresets();
        part('preset-result').textContent = key === 'save' ? 'Schedule stored in this node. Save the workflow to keep it.' : 'Schedule updated.';
        part('preset-result').hidden = false;
        schedule();
    }
    for (const button of buttons) button.onclick = () => runAction(button.dataset.action);
    function group(name, label, choices) {
        const container = root.querySelector(`[data-field="${name}"]`);
        container.className = 'mm-group';
        container.setAttribute('role', 'group');
        container.setAttribute('aria-label', label);
        const buttons = choices.map(([value, text]) => {
            const button = document.createElement('button');
            button.type = 'button';
            button.textContent = text;
            button.addEventListener('click', () => {
                if (name === 'sampling_mode' && value === MODE[1] && read(name) === LEGACY_LIFT) commit('sampler_name', 'euler');
                commit(name, value);
            });
            container.append(button);
            return [button, value];
        });
        const badge = document.createElement('small');
        badge.textContent = 'Connected';
        container.append(badge);
        proxies.push(() => {
            const linked = connected(name);
            badge.hidden = !linked;
            for (const [button, value] of buttons) {
                button.disabled = linked || !!widget(name)?.options?.disabled;
                const current = name === 'sampling_mode' && read(name) === LEGACY_LIFT ? MODE[1] : read(name);
                button.setAttribute('aria-pressed', String(!linked && Object.is(current, value)));
            }
        });
    }
    function number(name) {
        const input = root.querySelector(`[data-field="${name}"]`);
        function update(force = false) {
            const linked = connected(name);
            input.disabled = linked || !!widget(name)?.options?.disabled;
            input.placeholder = linked ? 'Connected' : '';
            if (force || !input.matches(':focus') || linked) {
                const value = linked ? '' : String(read(name) ?? '');
                if (input.value !== value) input.value = value;
            }
        }
        input.addEventListener('change', () => {
            if (input.validity.valid && Number.isFinite(input.valueAsNumber)) commit(name, input.valueAsNumber);
            update(true);
        });
        input.addEventListener('keydown', event => {
            event.stopPropagation();
            if (event.key === 'Enter') input.blur();
            if (event.key === 'Escape') { update(true); input.blur(); }
        });
        proxies.push(() => update());
    }
    group('sampling_mode', 'Sampling mode', MODE.map((value, i) => [value, MODE_LABEL[i]]));
    group('eros_preview_only', 'Eros render stage', [[true, 'Draft · Pass 1'], [false, 'Full · Both Passes']]);
    group('rtx_vsr', 'RTX finishing', [[false, 'RTX Off'], [true, 'RTX Ultra · 1.3×']]);
    group('continue_audio_latent', 'Audio continuity', [[false, 'Do not carry'], [true, 'Carry audio']]);
    group('include_saved_instructions', 'RefMod instructions', [[false, 'Prompt only'], [true, 'Include saved']]);
    group('ref_image_size', 'Reference image size', [['match', 'Match'], ['max', 'Max']]);
    for (const name of ['eros_final_mp', 'grain_strength', 'max_reference_tokens']) number(name);
    if (hasErosSteps) for (const name of EROS_STEP_FIELDS) number(name);
    if (hasSchedule) {
        for (const name of ['sampler_name', 'scheduler']) {
            const select = root.querySelector(`[data-field="${name}"]`);
            select.addEventListener('change', () => {
                const value = select.value;
                if (name === 'sampler_name' && read('sampling_mode') === LEGACY_LIFT) commit('sampling_mode', MODE[1]);
                commit(name, value);
            });
            select.addEventListener('keydown', event => event.stopPropagation());
            proxies.push(() => {
                const values = widget(name).options?.values;
                const options = typeof values === 'function' ? values() : values;
                const list = Array.isArray(options) ? [...new Set([...options, read(name)])] : [read(name)];
                const key = JSON.stringify(list);
                if (select.__mmOptions !== key) {
                    select.replaceChildren(...list.map(value => new Option(value, value)));
                    select.__mmOptions = key;
                }
                const legacySampler = name === 'sampler_name' && read('sampling_mode') === LEGACY_LIFT;
                select.value = legacySampler ? 'euler' : read(name);
                select.disabled = connected(name) || (legacySampler && (connected('sampler') || connected('sampling_mode')));
            });
        }
        for (const name of ['steps', 'denoise']) number(name);
    }
    const extra = [];
    if (widget('prefixstream_decode') && widget('prefixstream_preset')) {
        extra.push('prefixstream_decode', 'prefixstream_preset');
        if (widget('prefixstream_overlap')) { extra.push('prefixstream_overlap'); number('prefixstream_overlap'); }
        group('prefixstream_preset', 'Continuation preset', [['Off','Original'],['Native','Native'],['Fixed Shot','Fixed shot'],['Dynamic Camera','Moving camera']]);
        group('prefixstream_decode', 'Final decode', [[false,'Per segment'],[true,'Continuous AV']]);
    } else part('ps').hidden = true;
    const models = root.querySelector('.mm-models');
    models.hidden = !files.every(([key]) => widget(key));
    models.addEventListener('toggle', schedule);
    if (!models.hidden) for (const [key, socket] of files) {
        extra.push(key);
        const select = root.querySelector(`[data-field="${key}"]`);
        select.onchange = () => { if (!connected(socket)) commit(key, select.value); };
        select.onkeydown = event => event.stopPropagation();
        proxies.push(() => {
            const linked = connected(socket) || connected(key);
            const values = widget(key).options?.values;
            const choices = typeof values === 'function' ? values() : values;
            const list = linked ? ['Using connected input'] : [...new Set([...(Array.isArray(choices) ? choices : []), read(key)])];
            const signature = JSON.stringify(list);
            if (signature !== select.__mmOptions) { select.replaceChildren(...list.map(v => new Option(v,v))); select.__mmOptions = signature; }
            select.disabled = linked; select.value = linked ? list[0] : read(key); select.title = select.value;
        });
    }
    let lastSeed;
    const seedControl = 'control_after_generate';
    if (widget('seed') && widget(seedControl)) {
        extra.push('seed', seedControl);
        number('seed');
        group(seedControl,'After each run',[['fixed','Fixed'],['randomize','Randomize'],['increment','+1'],['decrement','−1']]);
        const restore = part('restore');
        root.querySelector(`[data-field="${seedControl}"]`).append(restore);
        restore.onclick = () => { if (lastSeed != null && !connected('seed')) { commit(seedControl,'fixed'); commit('seed', lastSeed); } };
        proxies.push(() => { restore.disabled = lastSeed == null || connected('seed'); restore.title = lastSeed == null ? 'Available after a queued run' : `Use ${lastSeed} and switch to Fixed`; });
        // Native afterQueued may update the seed without a node widget-change event.
        const seed = widget('seed'), after = seed.afterQueued;
        seed.afterQueued = function() { try { return after?.apply(this, arguments); } finally { schedule(); } };
    } else part('seed-section').hidden = true;
    for (const [name,label] of [['refpacks_auto_outfit','RefPacks auto outfit'],['refpacks_allow_raw_prompt','Allow raw prompt'],['refpacks_compress_motion','Compress motion']]) {
        if (!widget(name)) continue;
        const row = document.createElement('div'), target = document.createElement('div');
        row.className = 'mm-line';
        row.textContent = label;
        target.dataset.field = name;
        row.append(target);
        part('packs').append(row);
        extra.push(name);
        group(name,label,[[false,'Off'],[true,'On']]);
    }
    const advanced = root.querySelector('.mm-refs');
    function restoreAdvanced() {
        advanced.open = node.properties?.[ADVANCED_OPEN] === true;
    }
    advanced.querySelector('summary').addEventListener('click', event => {
        if (event.defaultPrevented) return;
        event.preventDefault();
        const open = !advanced.open;
        const canvas = app.canvas;
        const track = canvas?.graph === node.graph && canvas?.emitBeforeChange && canvas?.emitAfterChange;
        if (track) canvas.emitBeforeChange();
        try {
            (node.properties ??= {})[ADVANCED_OPEN] = open;
            advanced.open = open;
            if (!track) node.graph?.change?.();
        } finally {
            if (track) canvas.emitAfterChange();
        }
    });
    restoreAdvanced();
    advanced.addEventListener('toggle', schedule);
    const observer = new ResizeObserver(schedule);
    observer.observe(card);
    const getHeight = () => lastHeight || card.offsetHeight || 220;
    const panel = node.addDOMWidget('minimax_one_oled', 'div', root, {
        serialize: false, getMinHeight: getHeight, getMaxHeight: getHeight,
    });
    panel.serialize = false;
    showMain();
    const disposeExplorer = mountSeedExplorer(node, part('explorer-slot'), showMain);
    const modelWatch = setInterval(() => {
        if (!root.isConnected || document.hidden || node.flags?.collapsed) return;
        if (JSON.stringify(inspectControls(node)) !== lastInfo) schedule();
    }, 1000);
    const remove = panel.onRemove;
    panel.onRemove = function () {
        clearInterval(modelWatch);
        disposeExplorer?.();
        timer.stop();
        observer.disconnect();
        cancelAnimationFrame(frame);
        panels.delete(node);
        return remove?.apply(this, arguments);
    };
    // A connected widget still needs its native socket row. Suppressing the
    // widget outright would remove that row; hide only the value editors.
    for (const name of [...FIELDS, ...extra, ...(hasSchedule ? SCHEDULE_FIELDS : []), ...(hasErosSteps ? EROS_STEP_FIELDS : [])]) {
        const w = widget(name);
        if (w.visibility?.surfaces) Object.assign(w.visibility.surfaces, { canvas: 'never', vueNode: 'never', panel: 'never' });
        else {
            w.hidden = !connected(name);
            proxies.push(() => { w.hidden = !connected(name); });
        }
    }
    panels.set(node, { schedule, restoreAdvanced, timer, remember(seed) { lastSeed = seed; schedule(); } });
    render();
    schedule();
}

app.registerExtension({
    name: 'H3.RefModSegments.MiniMaxOneSamplerOLED',
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== ID) return;
        const proto = nodeType.prototype;
        const created = proto.onNodeCreated;
        proto.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            mount(this);
            return result;
        };
        for (const hook of ['onConfigure', 'onConnectionsChange', 'onWidgetChanged', 'onAdded']) {
            const previous = proto[hook];
            proto[hook] = function () {
                const result = previous?.apply(this, arguments);
                const panel = panels.get(this);
                if (hook === 'onConfigure') {
                    panel?.restoreAdvanced();
                    panel?.timer.restore();
                }
                panel?.schedule();
                return result;
            };
        }
    },
});
