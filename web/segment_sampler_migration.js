import { app } from "../../scripts/app.js";

const SAMPLER = "H3RefModSegmentsFiniteSampler";
const SETTINGS_TYPE = "H3_SEGMENT_MP4_SAVE_SETTINGS";
const obsoleteWidgets = new Set([
    "save_segments", "checkpoint_prefix", "resume_checkpoint", "save_directory",
    "save_segment_mp4s", "segment_mp4_prefix",
]);
const isObsolete = (name) => obsoleteWidgets.has(name) ||
    /^segment_(?:[1-9]|1[0-2])_lora_stack$/.test(name ?? "") ||
    /^Segment (?:[1-9]|1[0-2]) LoRA Stack$/.test(name ?? "");

// Never splice input arrays: LiteGraph must disconnect links and reindex target_slot.
export function migrateSampler(node) {
    const size = node.size ? Array.from(node.size) : null;
    for (let i = (node.inputs?.length ?? 0) - 1; i >= 0; --i) {
        if (isObsolete(node.inputs[i].name)) node.removeInput(i);
    }
    if (node.widgets) node.widgets = node.widgets.filter(w => !obsoleteWidgets.has(w.name));
    if (!node.inputs?.some(input => input.name === "segment_save")) {
        node.addInput("segment_save", SETTINGS_TYPE, { optional: true });
    }
    // Do not auto-shrink or reset a user's manually resized node.
    if (size) node.size = size;
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "H3.RefModSegments.SamplerMigration",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== SAMPLER) return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = created?.apply(this, arguments);
            migrateSampler(this);
            return result;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const result = configured?.apply(this, arguments);
            migrateSampler(this);
            return result;
        };
        // All released legacy schemas append removed save widgets after the
        // unchanged seed/control-after-generate/continuity/RefMod widget prefix.
        // Trim only that tail; never filter values by type or shift the seed.
        const configure = nodeType.prototype.configure;
        nodeType.prototype.configure = function (info) {
            const savedSize = info?.size ? Array.from(info.size) : null;
            if (Array.isArray(info?.widgets_values) && Array.isArray(this.widgets)) {
                const kept = this.widgets.filter(w => !obsoleteWidgets.has(w.name));
                info = { ...info, widgets_values: info.widgets_values.slice(0, kept.length) };
            }
            const result = configure.apply(this, [info]);
            migrateSampler(this);
            if (savedSize) this.size = savedSize;
            return result;
        };
    },
});
