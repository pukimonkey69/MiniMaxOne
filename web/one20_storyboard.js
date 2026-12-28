import { app } from '/scripts/app.js';

// Keep the vendored picker as the sole owner of Clip Bin state, routes and canvas.
const TREE = 'MiniMaxClipBinTreePicker';
const SAVER = 'MiniMaxClipBinSaver';
const kind = n => n?.comfyClass || n?.type;
const input = (n, name) => n.inputs?.find(i => i.name === name);
const widget = (n, name) => n.widgets?.find(w => w.name === name);
function source(n, name) {
    const id = input(n, name)?.link;
    if (id == null) return null;
    const g = n.graph;
    const link = g.getLink?.(id) ?? g.links?.[id] ?? g._links?.get?.(id);
    if (!link) throw Error(`Missing link for ${name}. Reconnect it first.`);
    return g.getNodeById(link.origin_id);
}
function one(nodes, label) {
    if (nodes.length > 1) throw Error(`Multiple ${label}. Connect the desired Clip Bin manually.`);
    return nodes[0];
}
function storyboard(planner) {
    const graph = planner.graph;
    const nodes = graph.nodes ?? graph._nodes;
    const sampler = one(nodes.filter(n => kind(n) === 'MiniMaxOneSuperSampler' && source(n, 'finite_plan') === planner), 'connected Super Samplers');
    if (!sampler) throw Error('Connect Segment Plan directly to Super Sampler → Finite Segment Plan first.');
    const saver = one(nodes.filter(n => [SAVER, 'PrefixStreamClipBinSaver'].includes(kind(n)) && source(n, 'latent') === sampler), 'Clip Bin Savers on this sampler');
    const parent = source(sampler, 'prefixstream_context');
    const archive = saver && source(saver, 'clip_context');
    if (parent && archive && parent !== archive) throw Error('Sampler and Saver use different Clip Bins. Reconcile the context links first.');
    let tree = parent || archive;
    if (tree && ![TREE, 'MiniMaxClipBinPicker', 'PrefixStreamClipBinPicker'].includes(kind(tree))) {
        throw Error('Existing context connection left intact. Connect the picker directly to use this shortcut.');
    }
    if (parent && archive) return tree;
    const config = planner.__m3td.state.segmentConfig;
    if (config.count > 1 || config.segments?.length > 1 || ['timeline_data', 'import_preset', 'prompt_index'].some(k => input(planner, k)?.link != null)) {
        throw Error('Storyboard takes need one local segment. Disconnect external presets, timeline data and Prompt Index.');
    }
    const mode = widget(sampler, 'sampling_mode')?.value;
    const selflift = mode === 'SelfLift' || mode === 'Euler/SelfLift';
    if ((!selflift && mode !== 'Single Pass') || input(sampler, 'sampling_mode')?.link != null) {
        throw Error('Select Single Pass or SelfLift locally in Super Sampler before linking the storyboard.');
    }
    const preset = widget(sampler, 'prefixstream_preset');
    if (!input(sampler, 'prefixstream_context') || !preset || input(sampler, 'prefixstream_preset')?.link != null) {
        throw Error('Use MiniMax One 2.0 Super Sampler with a local continuation preset.');
    }
    // Never adopt a picker already driving a different sampler/project.
    tree ??= one(nodes.filter(n => kind(n) === TREE && !n.outputs.some(o => o.links?.length)), 'unused tree pickers');
    if (selflift && (preset.value !== 'Off' || widget(sampler, 'prefixstream_decode')?.value || input(sampler, 'prefixstream_decode')?.link != null)) {
        throw Error('Set PrefixStream to Original and Per segment before linking a SelfLift storyboard.');
    }
    const native = !selflift && preset.value === 'Off';
    if (!window.confirm(`Link ${tree ? `Clip Bin #${tree.id}` : 'a new Clip Bin tree'} to Super Sampler #${sampler.id}?${native ? ' This enables Native continuation.' : ''}\n\nQueued renders will use the selected parent and save the single take’s latent and thumbnails to disk. Choose the project and parent in the picker before queuing. No render starts now.`)) return null;

    const added = [], wired = [];
    const y = Math.max(...nodes.map(n => n.pos[1] + n.size[1])) + 100;
    function add(type, x) {
        const n = globalThis.LiteGraph.createNode(type);
        if (!n) throw Error(`Missing ${type}. Check the PrefixStream installation.`);
        n.pos = [x, y];
        graph.add(n);
        added.push(n);
        return n;
    }
    function wire(from, type, to, name) {
        const out = from.outputs.findIndex(o => o.type === type);
        const slot = to.inputs.findIndex(i => i.name === name);
        if (out < 0 || slot < 0 || to.inputs[slot].link != null) throw Error(`Cannot safely connect ${name}.`);
        from.connect(out, to, slot);
        if (to.inputs[slot].link == null) throw Error(`Connection to ${name} failed.`);
        wired.push([to, slot]);
    }
    graph.beforeChange?.();
    try {
        tree ??= add(TREE, planner.pos[0]);
        const bin = saver ?? add(SAVER, Math.max(sampler.pos[0], tree.pos[0] + tree.size[0] + 100));
        if (!parent) wire(tree, 'MINIMAX_CLIP_CONTEXT', sampler, 'prefixstream_context');
        if (!archive) wire(tree, 'MINIMAX_CLIP_CONTEXT', bin, 'clip_context');
        if (!saver) wire(sampler, 'LATENT', bin, 'latent');
        if (input(bin, 'images')?.link == null) wire(sampler, 'IMAGE', bin, 'images');
        if (native) {
            preset.value = 'Native';
            preset.callback?.('Native', app.canvas, sampler);
        }
        return tree;
    } catch (e) {
        if (native) preset.value = 'Off';
        for (const [node, slot] of wired.reverse()) node.disconnectInput(slot);
        for (const node of added.reverse()) graph.remove(node);
        throw e;
    } finally {
        graph.afterChange?.();
        graph.setDirtyCanvas?.(true, true);
    }
}

function mount(n, remaining = 20) {
    const ui = n.__m3td;
    const bar = ui?.root?.querySelector('.m3one-pages');
    // Planner creates the page strip during a deferred layout pass, not onNodeCreated.
    if (!bar) {
        if (remaining > 0) requestAnimationFrame(() => mount(n, remaining - 1));
        return;
    }
    if (bar.querySelector('[data-one20-storyboard]')) return;
    const button = document.createElement('button');
    button.dataset.one20Storyboard = '';
    button.type = 'button';
    button.className = 'm3td-btn';
    button.textContent = 'Storyboard ↗';
    button.title = 'Open the Clip Bin tree or link it to a single-segment Single Pass or SelfLift sampler';
    button.addEventListener('pointerdown', e => e.stopPropagation());
    button.onclick = e => {
        e.stopPropagation();
        try {
            const tree = storyboard(n);
            if (!tree) return;
            if (tree.flags?.collapsed) tree.collapse();
            app.canvas.selectNode?.(tree);
            app.canvas.centerOnNode(tree);
        } catch (error) {
            window.alert(`Storyboard: ${error.message}`);
        }
    };
    bar.append(button);
    ui.scheduleNodeHeightSync?.();
}
app.registerExtension({
    name: 'MiniMaxOne.Storyboard',
    nodeCreated(n) {
        if (kind(n) === 'MiniMaxH3TimelinePlanner') requestAnimationFrame(() => mount(n));
    },
    loadedGraphNode(n) {
        if (kind(n) === 'MiniMaxH3TimelinePlanner') requestAnimationFrame(() => mount(n));
    },
});
