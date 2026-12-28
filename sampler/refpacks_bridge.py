"""Late-bound upstream RefPacks assembly; no model loads or global patches."""
import importlib
import re
import sys
from types import FunctionType

from comfy_api.latest import io
import nodes as comfy_nodes

REFERENCES = io.Custom("BEXPLAINS_REFERENCES")
LABEL = re.compile(r"<(Picture|Video|Audio) (\d+)>")
KINDS = {"Picture": "image", "Video": "video", "Audio": "audio"}


def options():
    # Append these after ALL existing inputs, preserving saved widget positions.
    return [REFERENCES.Input("refpacks", optional=True,
                tooltip="Assembled BExplains references, not a single RefPack. Mutually exclusive with refmod. Timeline references come first."),
            io.Boolean.Input("refpacks_auto_outfit", default=True, optional=True),
            io.Boolean.Input("refpacks_allow_raw_prompt", default=True, optional=True,
                tooltip="Structured H3 prompts pass through byte-for-byte. Plain instructions still use upstream assembly."),
            io.Boolean.Input("refpacks_compress_motion", default=False, optional=True,
                tooltip="Off: cap cached motion to each segment's native leading window. On: retain full source motion.")]


def dependencies():
    node = comfy_nodes.NODE_CLASS_MAPPINGS.get("BExplainsH3RefPackConditioning")
    if node is None:
        raise RuntimeError("RefPacks requires enabled BExplains_RefPacks and BExplains_H3_RefPacks (BExplainsH3RefPackConditioning).")
    core = importlib.import_module(node.__module__.rsplit(".", 1)[0] + ".core")
    shared = importlib.import_module("bexplains_refpacks.core")
    return core, shared


def validate(references):
    core, shared = dependencies()
    shared.validate_references(references)
    for group in references["groups"]:
        core.validate_pack({"format": shared.FORMAT, "version": shared.VERSION,
                            "target": group.get("target", group.get("source_target")),
                            "entries": group["entries"]})
    return core


def token_count(blocks):
    total = 0
    for block in blocks:
        kind = block.get("kind", "image")
        if kind not in ("image", "video", "audio", "video_audio"):
            raise ValueError("Unknown H3 reference kind")
        if kind != "audio":
            z = block["latent"]
            total += z.shape[-3] * ((z.shape[-2] + 1) // 2) * ((z.shape[-1] + 1) // 2)
        if kind in ("audio", "video_audio"):
            total += block["audio_latent"].shape[-1] * 2
    return total


def check_budget(blocks, budget):
    total = token_count(blocks)
    if budget and total > budget:
        raise ValueError(f"References require {total:,} DiT tokens; budget is {budget:,}. Nothing was dropped.")
    return total


def assemble(core, references, prompt, timeline_items, auto_outfit, allow_raw):
    """Reuse upstream compiler with per-call ordinal offsets, never globals.

    Upstream has no offset parameter. Give its function a private globals dict
    replacing ONLY reference_layout. Timeline-owned literal tags are temporarily
    protected from its pack-only validation; every pack-owned tag still receives
    upstream validation. Raw structured text is never rewritten, even temporarily.
    """
    offsets = {kind: sum(item["type"] == kind for item in timeline_items)
               for kind in ("image", "video", "audio")}

    def layout(refs):
        for gi, ei, entry, label in core.reference_layout(refs):
            match = LABEL.fullmatch(label)
            name, number = match.groups()
            yield gi, ei, entry, f"<{name} {int(number) + offsets[KINDS[name]]}>"

    namespace = dict(core.assemble.__globals__, reference_layout=layout)
    compiler = FunctionType(core.assemble.__code__, namespace, core.assemble.__name__, core.assemble.__defaults__)
    protected = {}
    text = prompt
    if not core.is_raw_prompt(prompt):
        # Use collision-free placeholders, including against arbitrary user text.
        prefix = "__H3_TIMELINE_TAG_"
        while prefix in prompt:
            prefix = "_" + prefix
        def protect(match):
            name, number = match.groups()
            if 1 <= int(number) <= offsets[KINDS[name]]:
                key = f"{prefix}{len(protected)}__"
                protected[key] = match.group(0)
                return key
            return match.group(0)
        text = LABEL.sub(protect, prompt)
    compiled, blocks, items, mapping = compiler(references, text, "h3_video", auto_outfit,
                                                allow_raw_prompt=allow_raw)
    for key, label in protected.items():
        compiled = compiled.replace(key, label)
    return compiled, blocks, items, mapping


class RefPacksClipBridge:
    def __init__(self, clip, references, length, auto_outfit, allow_raw, compress_motion):
        self.clip = clip
        self.core = validate(references)
        self.references = self.core.reference_window(references, length, compress_motion)
        self.auto_outfit, self.allow_raw = auto_outfit, allow_raw
        self.calls = 0
        self.timeline_items, self.items, self.blocks = [], [], []
        self.final_prompt, self.mapping = None, ""

    def __getattr__(self, name):
        return getattr(self.clip, name)

    def tokenize(self, prompt, **kwargs):
        self.calls += 1
        if self.calls != 1 or "minimax_ref_items" not in kwargs or kwargs.get("images"):
            raise RuntimeError("Unsupported timeline encoder presentation contract")
        self.timeline_items = list(kwargs["minimax_ref_items"])
        self.final_prompt, self.blocks, pack_items, self.mapping = assemble(
            self.core, self.references, prompt, self.timeline_items, self.auto_outfit, self.allow_raw)
        self.items = self.timeline_items + pack_items
        kwargs["minimax_ref_items"] = self.items
        return self.clip.tokenize(self.final_prompt, **kwargs)

    def encode_from_tokens_scheduled(self, tokens, **kwargs):
        conditioning = self.clip.encode_from_tokens_scheduled(tokens, **kwargs)
        if not conditioning or any("minimax_token_tags" not in meta for _, meta in conditioning):
            raise ValueError("RefPacks requires the native H3 Qwen3-VL encoder (CLIPLoader type minimax).")
        if any(meta.get("minimax_refs") for _, meta in conditioning):
            raise ValueError("CLIP returned attached references; refusing duplicate attachment")
        return conditioning
