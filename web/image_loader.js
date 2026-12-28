import { app } from '/scripts/app.js';
import { api } from '/scripts/api.js';

const ROUTE = '/minimax_one/image_loader';
const MATCH = 'Match video';
const REFERENCE = 'First Frame + Reference';

// The browse dialog shares the Ref Inventory dialog's look.
const sheet = document.createElement('link');
sheet.rel = 'stylesheet';
sheet.href = new URL('./ref-inventory.css', import.meta.url).href;
const style = document.createElement('style');
style.textContent = `
.mm1-loader{box-sizing:border-box;height:100%;display:flex;flex-direction:column;gap:6px;padding:8px;color-scheme:dark;color:#dce4e8;background:#080c0f;border:1px solid #2b373f;border-radius:6px;font:12px system-ui}
.mm1-loader *{box-sizing:border-box}.mm1-loader [hidden]{display:none!important}
.mm1-loader :is(button,input){color:#dce4e8;font:inherit;background:#0c1418;border:1px solid #2b373f;border-radius:5px;padding:4px 7px;min-width:0}
.mm1-loader button{cursor:pointer;white-space:nowrap}.mm1-loader button:hover{border-color:#63c4b6}.mm1-loader :focus-visible{outline:2px solid #63c4b6;outline-offset:-1px}
.mm1-loader [aria-pressed=true]{color:#bbebe4;background:#143831;border-color:#63c4b6}
.mm1-loader .row{display:flex;align-items:center;gap:5px;flex-wrap:wrap}.mm1-loader .row>span{flex:0 0 62px;color:#a9bac4}
.mm1-loader .path{flex-wrap:nowrap}.mm1-loader .path input{flex:1}.mm1-loader input[type=number]{width:72px}
.mm1-loader .stage{flex:1 1 200px;min-height:200px;container-type:size;display:grid;place-items:center;overflow:hidden;background:#000;border:1px solid #2b373f;border-radius:5px;color:#a9bac4}
.mm1-loader .box{position:relative;overflow:hidden;width:min(100cqw,calc(100cqh*var(--ratio)));aspect-ratio:var(--ratio);background:#000}
.mm1-loader .box img{display:block;width:100%;height:100%;object-fit:contain}.mm1-loader .box.stretch img{object-fit:fill}
.mm1-loader .box.pad{outline:1px dashed #63c4b6;outline-offset:-1px}
.mm1-loader .frame{position:absolute;border:2px solid #63c4b6;box-shadow:0 0 0 9999px #000a;cursor:grab;touch-action:none}.mm1-loader .frame:active{cursor:grabbing}
.mm1-loader .frame:focus-visible{outline:2px solid #fff;outline-offset:-4px}
.mm1-loader .sizes{font-weight:650;color:#9be0d5}.mm1-loader .notice{color:#e4c393;overflow-wrap:anywhere}
.mm1-loader-folders{max-height:24dvh;overflow:auto;scrollbar-width:thin}
`;
document.head.append(sheet, style);

async function browseRoute(path) {
    const response = await api.fetchApi(`${ROUTE}/browse?path=${encodeURIComponent(path)}`, { cache: 'no-store' });
    const result = await response.json();
    if (!response.ok) throw Error(result.error || `Request failed (${response.status})`);
    return result;
}
const pictureURL = (path, extra = '') => api.apiURL(`${ROUTE}/picture?path=${encodeURIComponent(path)}${extra}`);

function make(tag, className = '', text) {
    const item = document.createElement(tag);
    item.className = className;
    if (text != null) item.textContent = text;
    return item;
}
function button(text, action, label, className) {
    const item = make('button', className, text);
    item.type = 'button';
    if (label) item.title = label, item.setAttribute('aria-label', label);
    item.onclick = action;
    return item;
}

function openBrowser(start, pick) {
    const dialog = make('dialog', 'mm1-ri-dialog');
    dialog.setAttribute('aria-label', 'Browse for an image');
    // Keep typing and clicks in the dialog away from ComfyUI's canvas shortcuts.
    for (const type of ['keydown', 'keyup', 'pointerdown', 'wheel', 'paste', 'contextmenu'])
        dialog.addEventListener(type, event => event.stopPropagation());
    let latest = 0;
    const heading = make('strong', 'mm1-ri-grow'), status = make('div', 'mm1-ri-muted');
    const folders = make('div', 'mm1-ri-row mm1-loader-folders'), gallery = make('div', 'mm1-ri-gallery');
    let parent = '';
    const up = button('↑ Up', () => show(parent), 'Up one folder');
    const row = make('div', 'mm1-ri-row');
    row.append(heading, up, button('Drives', () => show('')), button('×', () => dialog.close(), 'Close'));
    status.setAttribute('role', 'status');
    async function show(path) {
        const request = ++latest;
        status.textContent = 'Loading…';
        let result;
        try { result = await browseRoute(path); }
        catch (error) {
            if (request !== latest) return;
            status.textContent = error.message;
            if (!heading.textContent) await show('').then(() => { status.textContent = error.message; });
            return;
        }
        if (request !== latest) return;
        parent = result.parent;
        heading.textContent = result.folder || 'Drives';
        up.disabled = !result.folder;
        folders.replaceChildren(...result.folders.map(item => button(`📁 ${item.name}`, () => show(item.path), `Open folder ${item.name}`)));
        folders.hidden = !result.folders.length;
        gallery.replaceChildren(...result.images.map(item => {
            const tile = button('', () => { dialog.close(); pick(item.path); }, item.name, 'mm1-ri-catalogue');
            const image = make('img', 'mm1-ri-thumb');
            image.alt = '';
            image.loading = 'lazy';
            image.onerror = () => image.replaceWith(make('span', 'mm1-ri-missing', 'Cannot preview'));
            image.src = pictureURL(item.path);
            tile.append(image, make('span', 'mm1-ri-caption', item.name));
            return tile;
        }));
        gallery.scrollTop = 0;
        status.textContent = !result.folder ? 'Choose a drive.'
            : result.total > result.images.length ? `Newest ${result.images.length} of ${result.total} images`
            : `${result.total} images, newest first`;
        if (!dialog.contains(document.activeElement) || document.activeElement === dialog || document.activeElement.disabled)
            (up.disabled ? folders.firstElementChild : up)?.focus();
    }
    dialog.append(row, status, folders, gallery);
    dialog.onclose = () => dialog.remove();
    document.body.append(dialog);
    dialog.showModal();
    void show(start);
}

app.registerExtension({
    name: 'MiniMaxOne.ImageLoader',
    nodeCreated(node) {
        if (node.comfyClass !== 'MiniMaxOneImageLoader') return;
        const widgets = Object.fromEntries(node.widgets.map(widget => [widget.name, widget]));
        node.color = '#143831';
        node.bgcolor = '#080c0f';
        node.boxcolor = '#63c4b6';

        const root = make('div', 'mm1-loader');
        const path = make('input'), stage = make('div', 'stage'), sizes = make('div', 'sizes'), notice = make('div', 'notice');
        path.type = 'text';
        path.placeholder = 'Image or folder path';
        path.spellcheck = false;
        path.setAttribute('aria-label', 'Image or folder path');
        notice.setAttribute('role', 'status');
        const box = make('div', 'box'), image = make('img'), frame = make('div', 'frame'), empty = make('span', '', 'No image loaded');
        image.alt = 'Loaded picture';
        image.draggable = false;
        frame.tabIndex = 0;
        frame.setAttribute('role', 'slider');
        frame.setAttribute('aria-label', 'Crop position');
        frame.setAttribute('aria-valuemin', 0);
        frame.setAttribute('aria-valuemax', 100);
        frame.title = 'Drag to choose what is kept, or use the arrow keys';
        box.append(image, frame);
        stage.append(box, empty);

        const commit = (name, value) => {
            const widget = widgets[name];
            app.canvas.emitBeforeChange?.();
            widget.value = value;
            widget.callback?.call(widget, value, app.canvas, node);
            node.graph?.change?.();
            app.canvas.emitAfterChange?.();  // records one undo step per edit
            render();
        };
        const groups = [];
        const choices = (label, name, hints = {}) => {
            const row = make('div', 'row');
            row.setAttribute('role', 'group');
            row.setAttribute('aria-label', label);
            row.append(make('span', '', label), ...widgets[name].options.values.map(value => {
                const item = button(value, () => commit(name, value));
                if (hints[value]) item.title = hints[value];
                groups.push([item, name, value]);
                return item;
            }));
            return row;
        };
        const sizeRow = choices('Size', 'size', { [MATCH]: "Use the connected planner's video size" });
        const numbers = ['width', 'height'].map(name => {
            const input = make('input');
            input.type = 'number';
            input.min = 32; input.max = 8192; input.step = 1;
            input.setAttribute('aria-label', `Custom ${name}`);
            input.onchange = () => {
                if (input.value && input.checkValidity()) commit(name, Number(input.value));
                else render();
            };
            sizeRow.append(input);
            return input;
        });
        const pathRow = make('div', 'row path');
        pathRow.append(path, button('Browse', () => openBrowser(picture?.folder ?? '', choose), 'Browse for an image'));
        root.append(pathRow, stage, sizes, sizeRow, choices('Fit', 'fit', {
            Crop: 'Fill the size and cut the rest', Pad: 'Keep the whole picture and add black bars', Stretch: 'Fill the size and change the proportions',
        }), choices('Image Use', 'image_use', {
            [REFERENCE]: 'Opening frame plus a whole, uncropped reference. Needs a Ref2VA checkpoint.',
            FL2VA: 'Opening frame only. Needs an FL2VA checkpoint.',
        }), notice);

        const planner = () => (node.getOutputNodes(0) ?? []).find(target => target.comfyClass === 'MiniMaxH3TimelinePlanner');
        function videoSize() {
            const target = planner(), panel = target?.__m3td;
            if (!panel || target.inputs?.some(input => input.name === 'import_preset' && input.link != null)) return null;
            // The planner's own readout already resolves its presets and linked size nodes.
            panel.oneRefresh?.();
            const match = /^(\d+) × (\d+)$/.exec(panel.root.querySelector('.m3one-readout')?.textContent ?? '');
            return match && [Number(match[1]), Number(match[2])];
        }

        let picture = null, error = '', video = null, latest = 0, shown = '';
        const slack = { axis: null, share: 1 };
        function render() {
            for (const [item, name, value] of groups) item.setAttribute('aria-pressed', String(widgets[name].value === value));
            const custom = widgets.size.value !== MATCH, fit = widgets.fit.value;
            numbers.forEach((input, i) => {
                input.hidden = !custom;
                if (document.activeElement !== input) input.value = widgets[i ? 'height' : 'width'].value;
            });
            if (document.activeElement !== path) path.value = widgets.path.value;
            box.hidden = !picture;
            empty.hidden = !!picture;
            const notes = [];
            if (error) notes.push(error);
            const target = custom ? [widgets.width.value, widgets.height.value] : video;
            if (!custom && !video) notes.push(planner()
                ? 'The planner size is set when the workflow runs. The opening frame will fit it; the IMAGE output keeps the original size.'
                : 'Connect FL2VA to the Material Planner to use its video size. Until then the IMAGE output keeps the original size.');
            if (custom && video && video.join() !== target.join())
                notes.push(`Custom size applies to the IMAGE output. The opening frame is fitted to the video, ${video.join(' × ')}.`);
            notice.textContent = notes.join(' ');
            notice.hidden = !notes.length;
            sizes.hidden = !picture;
            if (!picture) return;
            sizes.textContent = `${picture.width} × ${picture.height} → ${target ? target.join(' × ') : custom || planner() ? 'video size' : 'original size'}`;
            const source = picture.width / picture.height, wanted = target ? target[0] / target[1] : source;
            box.className = `box ${target ? fit.toLowerCase() : ''}`;
            box.style.setProperty('--ratio', fit === 'Crop' ? source : wanted);
            slack.axis = wanted < source ? 'x' : 'y';
            slack.share = Math.min(wanted / source, source / wanted);
            frame.hidden = fit !== 'Crop' || !target;
            frame.tabIndex = slack.share < 1 ? 0 : -1;
            const position = widgets[`crop_${slack.axis}`].value, start = `${position * (1 - slack.share) * 100}%`, share = `${slack.share * 100}%`;
            Object.assign(frame.style, slack.axis === 'x' ? { left: start, width: share, top: 0, height: '100%' }
                : { top: start, height: share, left: 0, width: '100%' });
            frame.setAttribute('aria-orientation', slack.axis === 'x' ? 'horizontal' : 'vertical');
            frame.setAttribute('aria-valuenow', Math.round(position * 100));
        }

        const place = value => Math.round(Math.min(1, Math.max(0, value)) * 1000) / 1000;
        frame.onpointerdown = event => {
            if (event.button || slack.share >= 1) return;
            event.stopPropagation();
            frame.setPointerCapture(event.pointerId);
            const { axis, share } = slack, widget = widgets[`crop_${axis}`], area = box.getBoundingClientRect();
            const from = widget.value, room = (axis === 'x' ? area.width : area.height) * (1 - share);
            const at = axis === 'x' ? 'clientX' : 'clientY', begin = event[at];
            frame.onpointermove = move => { widget.value = place(from + (move[at] - begin) / room); render(); };
            frame.onlostpointercapture = () => {
                frame.onpointermove = frame.onlostpointercapture = null;
                if (widget.value !== from) commit(widget.name, widget.value);
            };
        };
        frame.onkeydown = event => {
            const name = `crop_${slack.axis}`, value = widgets[name].value, step = event.shiftKey ? .1 : .01;
            const next = { ArrowLeft: value - step, ArrowUp: value - step, ArrowRight: value + step, ArrowDown: value + step, Home: 0, End: 1 }[event.key];
            if (next === undefined) return;
            event.preventDefault();
            event.stopPropagation();
            commit(name, place(next));
        };

        async function load() {
            const request = ++latest, text = widgets.path.value;
            if (!text) { picture = null; error = ''; render(); return null; }
            let result = null, problem = '';
            try { result = await browseRoute(text); }
            catch (failure) { problem = failure.message; }
            if (request !== latest) return null;
            if (result && !result.image) problem = 'That is a folder. Press Browse to choose an image.';
            error = problem;
            picture = result?.image ? { ...result, folder: result.image.replace(/[^\\/]+$/, '') } : null;
            const key = picture && picture.image + picture.stamp;
            if (key && key !== shown) image.src = pictureURL(picture.image, `&view=preview&v=${picture.stamp}`);
            shown = key;
            render();
            return result;
        }
        async function choose(text) {
            const before = widgets.path.value;
            commit('path', text.trim());  // at once, so an immediate Queue uses it
            const result = await load();
            if (result?.image) commit('path', result.image);
            else if (result) {
                commit('path', before);
                void load();
                openBrowser(result.folder, choose);
            }
        }
        path.onchange = () => choose(path.value);
        path.onkeydown = event => { if (event.key === 'Enter') path.blur(); };

        for (const widget of node.widgets) {
            if (widget.visibility?.surfaces) {
                Object.assign(widget.visibility.surfaces, { canvas: 'never', vueNode: 'never', panel: 'never' });
            } else {
                widget.type = 'hidden';
                widget.computeSize = () => [0, -4];
                widget.draw = () => {};
                if (widget.element) widget.element.style.display = 'none';
            }
        }
        // Resolved only when queued: saving it would add undo steps whenever the planner changes size.
        for (const [i, name] of ['match_width', 'match_height'].entries()) {
            widgets[name].serialize = false;
            widgets[name].serializeValue = () => videoSize()?.[i] ?? 0;
        }
        const panel = node.addDOMWidget('image_loader_controls', 'div', root, {
            serialize: false, hideOnZoom: false, getMinHeight: () => 440,
        });
        panel.serialize = false;

        const sync = () => {
            const next = videoSize();
            if (String(next) !== String(video)) { video = next; render(); }
        };
        const onFocus = () => { if (widgets.path.value) void load(); };  // the file may have been edited meanwhile
        let timer;
        const { onAdded, onRemoved, onConfigure, onConnectionsChange } = node;
        node.onAdded = function (...args) {
            onAdded?.apply(this, args);
            clearInterval(timer);
            timer = setInterval(sync, 500);  // the planner has no size-changed event
            window.addEventListener('focus', onFocus);
        };
        node.onRemoved = function (...args) {
            clearInterval(timer);
            window.removeEventListener('focus', onFocus);
            onRemoved?.apply(this, args);
        };
        node.onConfigure = function (...args) {
            onConfigure?.apply(this, args);
            void load();
        };
        node.onConnectionsChange = function (...args) {
            onConnectionsChange?.apply(this, args);
            queueMicrotask(() => { video = videoSize(); render(); });
        };
        render();
        node.setSize([Math.max(360, node.size[0]), node.computeSize()[1]]);
    },
});
