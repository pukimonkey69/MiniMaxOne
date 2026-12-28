import { app } from '/scripts/app.js';
import { api } from '/scripts/api.js';

const PATH = '/minimax_one/prompt_presets';
const TYPED = '(Typed prompt)';
const EDITOR_HEIGHT = 200;
let nextDatalist = 0;

const style = document.createElement('style');
style.textContent = `
.mm1-injector{box-sizing:border-box;height:100%;display:grid;gap:5px;grid-template-rows:auto max-content auto minmax(${EDITOR_HEIGHT}px,1fr) auto;padding:8px;color-scheme:dark;color:#dce4e8;background:#080c0f;border:1px solid #2b373f;border-radius:6px;font:12px system-ui}
.mm1-injector :is(button,input,textarea,summary){box-sizing:border-box;color:#dce4e8;font:inherit;background:#0c1418;border:1px solid #2b373f;border-radius:5px;padding:4px 7px;min-width:0}
.mm1-injector textarea{width:100%;height:100%;resize:none;background:#000;padding:8px}
.mm1-injector :is(button,summary){cursor:pointer;white-space:nowrap}.mm1-injector button:hover,.mm1-injector :focus-visible{outline:1px solid #63c4b6;outline-offset:-1px}
.mm1-injector :is([aria-pressed=true],[aria-checked=true]){color:#bbebe4;background:#143831;border-color:#63c4b6}
.mm1-injector .mm1-head,.mm1-injector .preset-row{display:flex;align-items:center;justify-content:space-between;gap:5px}.mm1-injector .mm1-head{color:#a9bac4}
.mm1-injector .categories{display:grid;grid-auto-rows:max-content;gap:5px;max-height:320px;overflow:auto;scrollbar-width:thin;min-height:0}.mm1-injector .categories.fit-all{max-height:none;overflow:visible}
.mm1-injector .category{border:1px solid #2b373f;border-radius:5px;overflow:hidden}.mm1-injector h3{margin:0;padding:5px 8px;background:#0c1b1c;font-size:15px;font-weight:750;color:#8ce1d4}
.mm1-injector .preset-row{padding:3px 7px;border-top:1px solid #2b373f}.mm1-injector .preset-row span{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mm1-injector .preset-row:hover,.mm1-injector .preset-row:focus-within{background:#0d171b}.mm1-injector .preset-row[data-drop]{box-shadow:inset 0 2px #63c4b6}.mm1-injector .preset-row[data-drop=after]{box-shadow:inset 0 -2px #63c4b6}
.mm1-injector .grip{border-color:transparent;opacity:0;cursor:grab;padding-inline:3px;color:#63c4b6}.mm1-injector .preset-row:hover .grip,.mm1-injector .preset-row:focus-within .grip{opacity:1}
@media(hover:none){.mm1-injector .grip{opacity:1}}
.mm1-injector .toggle{display:flex;align-items:center;justify-content:space-between;gap:4px;min-width:61px}.mm1-injector .toggle::before{content:'';width:19px;height:11px;border-radius:8px;background:radial-gradient(circle at 5px 50%,#a9bac4 3px,transparent 3.5px),#26343c}.mm1-injector .toggle[aria-checked=true]::before{background:radial-gradient(circle at 14px 50%,#63c4b6 3px,transparent 3.5px),#26343c}
.mm1-injector .target,.mm1-injector .segments,.mm1-injector .actions{display:flex;align-items:center;gap:5px;min-width:0}.mm1-injector .target{color:#a9bac4}.mm1-injector .segments{overflow-x:auto;scrollbar-width:thin}.mm1-injector .segments button{min-width:27px}.mm1-injector .actions{flex-wrap:wrap}
.mm1-injector details{min-width:0;max-width:100%}.mm1-injector form{margin-top:4px}.mm1-injector form input{flex:1 1 100px}.mm1-injector summary{display:inline-block;list-style:none}.mm1-injector summary::-webkit-details-marker{display:none}.mm1-injector .notice{display:block;color:#e4c393;margin-top:4px}.mm1-injector [hidden]{display:none!important}
`;
document.head.append(style);

async function request(query = '', input) {
    const response = await api.fetchApi(PATH + query, input === undefined ? { cache: 'no-store' } : {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(input),
    });
    const result = await response.json();
    if (!response.ok) throw Error(result.error || `Request failed (${response.status})`);
    return result;
}
const fetchPrompt = async id => (await request(`?id=${encodeURIComponent(id)}`)).prompt;

app.registerExtension({
    name: 'MiniMaxOne.PromptInjector',
    nodeCreated(node) {
        if (node.comfyClass !== 'MiniMaxOnePromptInjector') return;
        const preset = node.widgets.find(w => w.name === 'preset');
        const segment = node.widgets.find(w => w.name === 'segment');
        const prompt = node.widgets.find(w => w.name === 'prompt');
        node.color = '#143831';
        node.bgcolor = '#080c0f';
        node.boxcolor = '#63c4b6';

        const root = document.createElement('div');
        root.className = 'mm1-injector';
        root.innerHTML = `
            <div class="mm1-head">Saved presets <button type="button" data-fit aria-pressed="false" title="Grow the node to show all presets">Fit all</button></div>
            <div class="categories" role="group" aria-label="Preset categories"></div>
            <div class="target" role="group" aria-label="Target segment">Segment <div class="segments"></div><small data-segment-status hidden></small></div>
            <textarea aria-label="Typed prompt" placeholder="Type a prompt to inject or save…"></textarea>
            <div><div class="actions"><details><summary>Save as preset</summary>
                <form class="actions"><input name="presetName" aria-label="Preset name" placeholder="Preset name" maxlength="80" required>
                <input name="category" aria-label="Choose or type a category" placeholder="Choose or type category" maxlength="80">
                <datalist></datalist><button type="submit">Save</button><button type="button" data-cancel>Cancel</button></form></details>
                <button type="button" data-refresh aria-label="Refresh presets" title="Refresh presets">↻</button></div>
                <small class="notice" role="status" hidden></small></div>`;
        const find = selector => root.querySelector(selector);
        const editor = find('textarea'), strip = find('.segments'), list = find('.categories');
        const status = find('[data-segment-status]'), notice = find('.notice');
        const fit = find('[data-fit]'), details = find('details'), form = find('form');
        const nameField = form.elements.presetName, categoryField = form.elements.category;
        const datalist = find('datalist');
        datalist.id = `mm1-categories-${++nextDatalist}`;
        categoryField.setAttribute('list', datalist.id);
        const commit = (widget, value) => {
            widget.value = value;
            widget.callback?.call(widget, value, app.canvas, node);
            node.graph?.change?.();
        };
        const planners = () => (node.getOutputNodes(0) ?? [])
            .filter(target => target.comfyClass === 'MiniMaxH3TimelinePlanner' && target.__m3td);
        const syncSegments = () => {
            const counts = planners().map(target => target.__m3td.state.segmentConfig.count);
            const count = counts.length ? Math.min(...counts) : 0;
            while (strip.children.length > count) strip.lastElementChild.remove();
            for (let i = strip.children.length + 1; i <= count; i++) {
                const item = button(i, () => { commit(segment, i); syncSegments(); });
                item.setAttribute('aria-label', `Segment ${i}`);
                strip.append(item);
            }
            Array.from(strip.children).forEach((item, i) =>
                item.setAttribute('aria-pressed', String(i + 1 === segment.value)));
            const message = !count ? 'Connect to Material Planner'
                : segment.value > count ? `Segment ${segment.value} is unavailable. Pick another.` : '';
            if (status.textContent !== message) status.textContent = message;
            status.hidden = !message;
        };
        const onSegmentCount = ({ detail }) => { if (planners().includes(detail)) syncSegments(); };
        function button(text, fn, label) {
            const item = document.createElement('button');
            item.type = 'button';
            item.textContent = text;
            if (label) item.setAttribute('aria-label', label);
            item.onclick = fn;
            return item;
        }
        let entries = [], savedText = '', editing = null, pending = false, drag = null;
        const setNotice = text => { notice.textContent = text; notice.hidden = !text; };
        const run = async work => {
            if (pending) return;
            pending = true;
            setNotice('');
            try { await work(); }
            catch (error) { setNotice(error.message); }
            finally { pending = false; }
        };
        const activeID = () => preset.value ?? TYPED;
        const showEditor = () => {
            const saved = activeID() !== TYPED;
            editor.readOnly = saved;
            editor.value = saved ? savedText : (prompt.value ?? '');
            editor.setAttribute('aria-label', saved ? 'Active saved prompt' : 'Typed prompt');
        };
        const closeForm = () => {
            editing = null;
            form.reset();
            details.open = false;
            find('summary').textContent = 'Save as preset';
            form.querySelector('[type=submit]').textContent = 'Save';
            showEditor();
        };
        editor.oninput = () => { if (!editing && activeID() === TYPED) commit(prompt, editor.value); };
        function applyLibrary(result) {
            entries = result.entries;
            preset.options.values = [...new Set([TYPED, ...result.presets, activeID()])];
            renderLibrary();
        }
        const refresh = () => run(async () => {
            applyLibrary(await request());
            if (!editing) {
                savedText = '';
                showEditor();
                if (activeID() !== TYPED) savedText = await fetchPrompt(activeID());
                showEditor();
            }
        });
        const move = (id, target, after) => run(async () => {
            if (id === target) return;
            applyLibrary(await request('', { action: 'move', id, target, after }));
            [...list.querySelectorAll('.grip')].find(item => item.dataset.id === id)?.focus({ preventScroll: true });
        });
        function renderLibrary() {
            const groups = new Map();
            for (const entry of entries) {
                if (!groups.has(entry.category)) groups.set(entry.category, []);
                groups.get(entry.category).push(entry);
            }
            datalist.replaceChildren(...[...groups.keys()].map(category => new Option(category)));
            const scroll = list.scrollTop;
            list.replaceChildren(...[...groups].map(([category, presets]) => {
                const box = document.createElement('section');
                box.className = 'category';
                const heading = document.createElement('h3');
                heading.textContent = category;
                box.append(heading);
                for (const [index, entry] of presets.entries()) {
                    const { id, name } = entry;
                    const row = document.createElement('div');
                    row.className = 'preset-row';
                    const grip = button('⠿', null, `Reorder ${name}`);
                    grip.className = 'grip';
                    grip.dataset.id = id;
                    grip.title = 'Drag to reorder, or use Up and Down';
                    grip.draggable = true;
                    grip.ondragstart = event => {
                        if (pending) return event.preventDefault();
                        drag = { id, category };
                        event.dataTransfer.effectAllowed = 'move';
                        event.dataTransfer.setData('text/plain', id);
                    };
                    grip.ondragend = () => { drag = null; delete row.dataset.drop; };
                    grip.onkeydown = event => {
                        if (!['ArrowUp', 'ArrowDown'].includes(event.key)) return;
                        event.preventDefault();
                        const after = event.key === 'ArrowDown';
                        const target = presets[index + (after ? 1 : -1)];
                        if (target) void move(id, target.id, after);
                    };
                    const isAfter = event => event.clientY > row.getBoundingClientRect().top + row.getBoundingClientRect().height / 2;
                    row.ondragover = event => {
                        if (!drag || drag.category !== category || drag.id === id) return;
                        event.preventDefault();
                        event.dataTransfer.dropEffect = 'move';
                        row.dataset.drop = isAfter(event) ? 'after' : 'before';
                    };
                    row.ondragleave = event => { if (!row.contains(event.relatedTarget)) delete row.dataset.drop; };
                    row.ondrop = event => {
                        delete row.dataset.drop;
                        if (drag?.category !== category) return;
                        event.preventDefault();
                        void move(drag.id, id, isAfter(event));
                        drag = null;
                    };
                    const label = document.createElement('span');
                    label.textContent = label.title = name;
                    const edit = button('Edit', () => run(async () => {
                        const text = await fetchPrompt(id);
                        editing = entry;
                        nameField.value = name;
                        categoryField.value = category;
                        find('summary').textContent = `Editing: ${name}`;
                        form.querySelector('[type=submit]').textContent = 'Save changes';
                        details.open = true;
                        editor.readOnly = false;
                        editor.value = text;
                        editor.setAttribute('aria-label', 'Edit saved prompt text');
                        editor.focus({ preventScroll: true });
                    }), `Edit ${name}`);
                    const remove = button('×', () => {
                        if (!confirm(`Delete preset "${name}"? This cannot be undone.`)) return;
                        void run(async () => {
                            const result = await request('', { action: 'delete', id });
                            if (activeID() === id) { savedText = ''; commit(preset, TYPED); }
                            if (editing?.id === id) closeForm();
                            applyLibrary(result);
                            if (!editing) showEditor();
                        });
                    }, `Delete ${name}`);
                    const on = activeID() === id;
                    const toggle = button(on ? 'On' : 'Off', () => run(async () => {
                        const next = activeID() === id ? TYPED : id;
                        savedText = next === TYPED ? '' : await fetchPrompt(next);
                        commit(preset, next);
                        closeForm();
                        renderLibrary();
                        [...list.querySelectorAll('.toggle')].find(item => item.dataset.id === id)?.focus({ preventScroll: true });
                    }), `${category}: ${name}`);
                    toggle.className = 'toggle';
                    toggle.dataset.id = id;
                    toggle.setAttribute('role', 'switch');
                    toggle.setAttribute('aria-checked', String(on));
                    row.append(grip, label, edit, remove, toggle);
                    box.append(row);
                }
                return box;
            }));
            list.scrollTop = scroll;
            resizePanel();
        }
        form.onsubmit = event => {
            event.preventDefault();
            void run(async () => {
                const text = editor.value;
                const id = editing?.id;
                const result = await request('', {
                    action: id ? 'edit' : 'save', id, name: nameField.value.trim(),
                    category: categoryField.value.trim(), prompt: text,
                });
                applyLibrary(result);
                if (!id || activeID() === id) {
                    savedText = text;
                    commit(preset, result.saved);
                }
                closeForm();
                renderLibrary();
            });
        };
        find('[data-cancel]').onclick = closeForm;
        find('[data-refresh]').onclick = refresh;
        details.ontoggle = () => resizePanel();
        const syncFit = () => {
            const enabled = node.properties.mm1FitAll === true;
            list.classList.toggle('fit-all', enabled);
            fit.setAttribute('aria-pressed', String(enabled));
        };
        fit.onclick = () => {
            node.properties.mm1FitAll = !node.properties.mm1FitAll;
            syncFit();
            resizePanel();
            node.graph?.change?.();
        };

        // Preserve native widget positions and the typed draft in existing workflows.
        for (const widget of [preset, segment, prompt]) {
            if (widget.visibility?.surfaces) {
                Object.assign(widget.visibility.surfaces, { canvas: 'never', vueNode: 'never', panel: 'never' });
            } else {
                widget.type = 'hidden';
                widget.computeSize = () => [0, -4];
                widget.draw = () => {};
                if (widget.element) widget.element.style.display = 'none';
            }
        }
        let minHeight = 290;
        const panel = node.addDOMWidget('prompt_injector_controls', 'div', root, {
            serialize: false, hideOnZoom: false, getMinHeight: () => minHeight,
        });
        panel.serialize = false;
        function resizePanel() {
            if (!root.isConnected || !root.offsetWidth) return;
            const occupied = [...root.children].reduce((height, item) => height + (item === editor ? 0 : item.offsetHeight), 0);
            // Padding, gaps and LiteGraph's DOM-widget inset sit outside the editor.
            const next = Math.max(290, EDITOR_HEIGHT + occupied + 48);
            if (minHeight === next) return;
            const wasAtMinimum = node.size[1] <= node.computeSize()[1] + 2;
            minHeight = next;
            const required = node.computeSize()[1];
            if (wasAtMinimum || node.size[1] < required) node.setSize([node.size[0], required]);
            node.setDirtyCanvas(true, true);
        }
        const layout = new ResizeObserver(resizePanel);
        const attach = () => {
            document.addEventListener('minimax-one:segment-count', onSegmentCount);
            for (const child of root.children) if (child !== editor) layout.observe(child);
            queueMicrotask(() => { syncSegments(); void refresh(); });
        };
        const added = node.onAdded;
        node.onAdded = function (...args) { added?.apply(this, args); attach(); };
        const removed = node.onRemoved;
        node.onRemoved = function (...args) {
            document.removeEventListener('minimax-one:segment-count', onSegmentCount);
            layout.disconnect();
            removed?.apply(this, args);
        };
        const connections = node.onConnectionsChange;
        node.onConnectionsChange = function (...args) {
            connections?.apply(this, args);
            queueMicrotask(syncSegments);
        };
        const configure = node.onConfigure;
        node.onConfigure = function (...args) {
            configure?.apply(this, args);
            syncFit();
            showEditor();
            attach();
        };
        syncFit();
        syncSegments();
        showEditor();
        node.setSize([Math.max(320, node.size[0]), node.computeSize()[1]]);
    },
});
