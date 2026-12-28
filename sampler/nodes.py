"""Thin, late-bound integration of TimelineDirector Plus and RefMods Lab.
No dependency package is imported or patched during custom-node discovery.
"""
import importlib
import sys

from pathlib import Path, PureWindowsPath
from fractions import Fraction
import uuid

import folder_paths

import nodes as comfy_nodes
from comfy_api.latest import io
from comfy_execution.graph_utils import GraphBuilder
from . import refpacks_bridge as refpacks_support

PREVIEW_ID = "H3RefModSegmentsExactPromptMapAggregate"

CATEGORY = "MiniMax H3/RefMod Segments"
ENCODER_ID = "H3RefModSegmentsPlanEncoder"
SAMPLER_ID = "H3RefModSegmentsFiniteSampler"
REFMOD = io.Custom("H3_REFMOD_LAB")
PLAN = io.Custom("MINIMAX_H3_TIMELINE_PLAN")
FINITE = io.Custom("MINIMAX_H3_FINITE_SEGMENT_PLAN")


def dependencies(require_lab=None):
    """Resolve actual registered classes, not a second copy with extra routes."""
    registry = comfy_nodes.NODE_CLASS_MAPPINGS
    needed = ("MiniMaxH3TimelineEncoder", "MiniMaxH3FiniteSegmentSampler")
    if require_lab:
        needed += ("H3RefModLabTextEncode",)
    missing = [name for name in needed if name not in registry]
    if missing:
        raise RuntimeError("RefMod Segments requires these enabled registered nodes: " + ", ".join(missing))
    encoder, sampler = (registry[name] for name in needed[:2])
    text = registry.get("H3RefModLabTextEncode")
    timeline = sys.modules[encoder.__module__]
    finite = sys.modules[sampler.__module__]
    core = importlib.import_module(text.__module__.rsplit(".", 1)[0] + ".core") if text and require_lab is not False else None
    planner_dir = Path(__file__).resolve().parents[1] / 'planner'
    for module in (timeline, finite):
        if Path(module.__file__).resolve().parent != planner_dir:
            raise RuntimeError('Conflicting H3 planners detected. Disable the separate TimelineDirector-Plus package and restart ComfyUI.')
    expected = []
    if core is not None:
        expected.append((core, "ComfyUI-H3-RefMods-Lab"))
    for module, folder in expected:
        if Path(module.__file__).parent.name != folder:
            raise RuntimeError(f"Refusing incompatible registered implementation: {module.__file__}; expected {folder}")
    return encoder, sampler, timeline, finite, core


def options():
    return [REFMOD.Input("refmod", optional=True),
            io.Boolean.Input("include_saved_instructions", default=False, optional=True),
            io.Int.Input("max_reference_tokens", default=8192, min=0, max=1048576, optional=True,
                         tooltip="Combined timeline + Lab or RefPacks DiT reference budget per segment. 0 disables. Excludes guides, target latents and Qwen tokens.")]


def validate_options(core, refmod, budget):
    if type(budget) is not int or not 0 <= budget <= 1048576:
        raise ValueError("max_reference_tokens must be an integer between 0 and 1048576")
    if refmod is None:
        return []
    if not isinstance(refmod, dict):
        raise ValueError("refmod must be an H3 RefMods Lab pack")
    core.validate(refmod, allow_empty=True)
    entries = core.active_entries(refmod)
    core.check_budget(entries, budget)
    return entries


def item_types(blocks, core):
    result = []
    for block in blocks:
        kind = block.get("kind", "image")
        result.extend(["image"] if kind == "image" else ["audio", "video"] if kind == "video_audio" else [kind])
    return result



class ClipBridge:
    """Per-call proxy, never mutates the shared CLIP or dependency globals."""
    def __init__(self, clip, entries, core, include):
        self.clip, self.entries, self.core, self.include = clip, entries, core, include
        self.calls = 0
        self.timeline_items = []
        self.items = []
        self.final_prompt = None

    def __getattr__(self, name):
        return getattr(self.clip, name)

    def tokenize(self, prompt, **kwargs):
        self.calls += 1
        if self.calls != 1 or "minimax_ref_items" not in kwargs or kwargs.get("images"):
            raise RuntimeError("Unsupported timeline encoder presentation contract; refusing ambiguous reference attachment")
        self.timeline_items = list(kwargs["minimax_ref_items"])
        # Empty metadata placeholders advance the per-modality counters without
        # inventing descriptions or renumbering the existing timeline references.
        placeholders = [{"kind": "image" if item["type"] == "image" else item["type"],
                         "name": "Timeline reference"} for item in self.timeline_items]
        self.final_prompt = self.core.build_prompt(placeholders + self.entries, prompt, self.include) if self.core else prompt
        self.items = self.timeline_items + (self.core.text_items(self.entries) if self.core else [])
        kwargs["minimax_ref_items"] = self.items
        return self.clip.tokenize(self.final_prompt, **kwargs)

    def encode_from_tokens_scheduled(self, tokens, **kwargs):
        conditioning = self.clip.encode_from_tokens_scheduled(tokens, **kwargs)
        if any(meta.get("minimax_refs") for _, meta in conditioning):
            raise ValueError("CLIP returned attached references; refusing overwrite or duplicate attachment")
        return conditioning


class H3RefModSegmentsPlanEncoder(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=ENCODER_ID, display_name="H3 RefMod Segments Plan Encoder", category=CATEGORY,
            description="Encode timeline materials and guides unchanged, present active RefMod media to Qwen, then append saved latents exactly once. Timeline labels come first, then RefMod labels per modality.",
            inputs=[io.Clip.Input("clip"), io.Vae.Input("vae"), io.Vae.Input("audio_vae"), PLAN.Input("plan"),
                    io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                    io.Combo.Input("ref_image_size", options=["match", "max"], default="match"), *options(),
                    *refpacks_support.options()],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output(display_name="AV Latent"),
                     io.Audio.Output(display_name="Merged Video Audio"), io.Audio.Output(display_name="Merged Standalone Audio"),
                     io.String.Output(display_name="Reference Map"), io.String.Output(display_name="Final Prompt")])

    @classmethod
    def execute(cls, clip, vae, audio_vae, plan, prompt, ref_image_size="match", refmod=None,
                include_saved_instructions=False, max_reference_tokens=8192, refpacks=None,
                refpacks_auto_outfit=True, refpacks_allow_raw_prompt=True, refpacks_compress_motion=False):
        if "fl2va" in plan:
            encoder, _, _, _, _ = dependencies(require_lab=False)
            original = encoder.execute(clip, vae, audio_vae, plan, prompt, ref_image_size).result
            first, last = plan["fl2va"]
            anchors = ", ".join(label for label, image in (("First Frame", first), ("Last Frame", last)) if image is not None)
            return io.NodeOutput(*original, "FL2VA: " + (anchors or "no endpoint in this segment") + "; no numbered references", prompt)
        if refmod is not None and refpacks is not None:
            raise ValueError("Connect either refmod (Lab) or refpacks, not both; refusing double attachment.")
        encoder, _, _, _, core = dependencies(require_lab=refmod is not None)
        entries = validate_options(core, refmod, max_reference_tokens)
        if refpacks is not None:
            bridge = refpacks_support.RefPacksClipBridge(clip, refpacks, int(plan["length"]),
                refpacks_auto_outfit, refpacks_allow_raw_prompt, refpacks_compress_motion)
        else:
            bridge = ClipBridge(clip, entries, core, include_saved_instructions)
        original = encoder.execute(bridge, vae, audio_vae, plan, prompt, ref_image_size).result
        conditioning, latent, video_audio, standalone_audio = original
        if bridge.calls != 1:
            raise RuntimeError("Timeline encoder did not use the supported single-presentation contract")
        timeline_types = [item["type"] for item in bridge.timeline_items]
        totals = []
        for _, meta in conditioning:
            existing = list(meta.get("minimax_refs", []))
            if item_types(existing, core) != timeline_types:
                raise RuntimeError("Timeline Qwen presentation and latent order disagree; refusing ambiguous references")
            extra = bridge.blocks if refpacks is not None else entries
            totals.append(refpacks_support.check_budget(existing + extra, max_reference_tokens))
        if refpacks is not None:
            conditioning = [[tensor, dict(meta,
                minimax_refs=list(meta.get("minimax_refs", [])) + bridge.blocks,
                bexplains_refpacks={"version": bridge.core.VERSION, "reference_map": bridge.mapping, "prompt": bridge.final_prompt})]
                for tensor, meta in conditioning]
        elif core is not None:
            conditioning = core.append_conditioning(conditioning, entries)
        counts = {"image": 0, "video": 0, "audio": 0}
        labels = {"image": "Picture", "video": "Video", "audio": "Audio"}
        lines = []
        for index, item in enumerate(bridge.items):
            kind = item["type"]
            counts[kind] += 1
            origin = "Timeline" if index < len(bridge.timeline_items) else "RefPacks" if refpacks is not None else "RefMod"
            lines.append(f"<{labels[kind]} {counts[kind]}> = {origin}")
        if "frame_reference" in plan:
            _, opening, last = plan['frame_reference']
            ordinal = sum(item['type'] == 'image' for item in bridge.timeline_items)
            guides = ("; opening guide" if opening else "") + ("; closing guide" if last is not None else "")
            lines.append(f"<Picture {ordinal}> = connected First Frame image (whole-clip reference{guides})")
        import logging
        import re
        used = {(kind.casefold(), int(number)) for kind, number in re.findall(
            r"<(Picture|Video|Audio)\s+([0-9]{1,6})>", bridge.final_prompt, re.IGNORECASE)}
        available = {label.casefold(): counts[kind] for kind, label in labels.items()}
        missing = sorted(f"<{kind.title()} {number}>" for kind, number in used
                         if not 1 <= number <= available[kind])
        if missing:
            warning = "Prompt references missing media: " + ", ".join(missing)
            logging.warning("MiniMax One: %s", warning)
            lines.append("WARNING: " + warning)
        if refpacks is not None:
            lines.append(bridge.mapping)
            lines.append("RefPacks motion policy: " + ("complete source clips" if refpacks_compress_motion else "native leading window capped at segment length"))
        lines.append(f"Combined DiT reference tokens per conditioning entry: {totals}; budget={max_reference_tokens} (0 disables). Guides and Qwen tokens excluded.")
        return io.NodeOutput(conditioning, latent, video_audio, standalone_audio, "\n".join(lines), bridge.final_prompt)


class H3RefModSegmentsExactPromptMapAggregate(io.ComfyNode):
    """Text-only consumer of the existing encoders; no model or global state."""
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=PREVIEW_ID, display_name="H3 RefMod Segments Exact Prompt Map Aggregate",
            category=CATEGORY, description="Internal text-only collector of actual encoder outputs, in segment order.",
            inputs=[io.Int.Input("total_segments", min=1, max=12),
                    io.Int.Input("completed_segments", min=0, max=12),
                    *[io.String.Input(f"segment_{i}_{field}", optional=True, force_input=True)
                      for i in range(1, 13) for field in ("reference_map", "final_prompt")]],
            outputs=[io.String.Output(display_name="Final Prompts / Reference Maps")])

    @classmethod
    def execute(cls, total_segments, completed_segments, **kwargs):
        if not 0 <= completed_segments <= total_segments <= 12:
            raise ValueError("Invalid preview segment boundary")
        sections = []
        if completed_segments:
            sections.append(f"Resume: segments 1-{completed_segments} restored from checkpoint; "
                            "not encoded in this expansion. Their final prompts/reference maps are not available here.")
        for number in range(completed_segments + 1, total_segments + 1):
            reference_map = kwargs.get(f"segment_{number}_reference_map")
            final_prompt = kwargs.get(f"segment_{number}_final_prompt")
            if not isinstance(reference_map, str) or not isinstance(final_prompt, str):
                raise ValueError(f"Missing actual encoder preview outputs for segment {number}")
            # Never strip, normalize, or reconstruct encoder text.
            sections.append(f"=== Segment {number} of {total_segments} (encoded in this expansion) ===\n"
                            f"Final Prompt:\n{final_prompt}\nReference Map:\n{reference_map}")
        if completed_segments == total_segments:
            sections.append("No remaining segments encoded in this expansion.")
        return io.NodeOutput("\n\n".join(sections))


SAVE_ID = "H3RefModSegmentsSaveMP4"
STATUS_ID = "H3RefModSegmentsMP4Status"
SAVE_SETTINGS_ID = "H3RefModSegmentsMP4SaveSettings"
SAVE_SETTINGS = io.Custom("H3_SEGMENT_MP4_SAVE_SETTINGS")


def validate_save_settings(settings):
    if not isinstance(settings, dict) or set(settings) != {"enabled", "prefix"}:
        raise ValueError("segment_save must come from Segment MP4 Save Settings")
    if type(settings["enabled"]) is not bool:
        raise ValueError("segment_save enabled must be a boolean")
    root = segment_export_root(settings["prefix"])
    return root if settings["enabled"] else None


class H3RefModSegmentsMP4SaveSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=SAVE_SETTINGS_ID, display_name="H3 RefMod Segment MP4 Save Settings", category=CATEGORY,
            description="Connect to the sampler's optional segment_save input to save raw segment MP4s. Disconnected means no saving.",
            inputs=[io.Boolean.Input("enabled", default=True),
                    io.String.Input("prefix", default="h3_segments",
                        tooltip="Safe relative directory under ComfyUI output. Each run gets a unique subdirectory.")],
            outputs=[SAVE_SETTINGS.Output(display_name="Segment MP4 Save Settings")])

    @classmethod
    def execute(cls, enabled=True, prefix="h3_segments"):
        settings = {"enabled": enabled, "prefix": prefix}
        validate_save_settings(settings)
        return io.NodeOutput(settings)


def segment_export_root(prefix):
    """Accept portable relative directories only, including on Windows."""
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("segment_mp4_prefix must be a nonempty relative directory")
    windows = PureWindowsPath(prefix)
    parts = prefix.replace("\\", "/").split("/")
    if windows.drive or windows.root or any(
        not p or p in (".", "..") or p.endswith((".", " "))
        or any(c in p for c in '<>:"|?*') or any(ord(c) < 32 for c in p)
        or PureWindowsPath(p).is_reserved() for p in parts
    ):
        raise ValueError("segment_mp4_prefix must be a safe relative directory under ComfyUI output")
    output = Path(folder_paths.get_output_directory()).resolve()
    target = output.joinpath(*parts).resolve()
    if not target.is_relative_to(output):
        raise ValueError("segment_mp4_prefix escapes ComfyUI output")
    return target


class H3RefModSegmentsSaveMP4(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=SAVE_ID, display_name="H3 RefMod Segments Save MP4", category=CATEGORY,
            description="Internal durable raw-segment MP4 writer and next-segment dependency barrier.",
            is_output_node=True,
            inputs=[io.Latent.Input("sampled_latent"), io.Image.Input("images"), io.Audio.Input("audio"),
                    io.Sigmas.Input("sigmas"), io.String.Input("run_directory"),
                    io.Int.Input("number", min=1, max=12), io.Int.Input("fps", default=24, min=1),
                    io.String.Input("previous_report", optional=True, force_input=True)],
            outputs=[io.Latent.Output(), io.Sigmas.Output(), io.String.Output()])

    @classmethod
    def execute(cls, sampled_latent, images, audio, sigmas, run_directory, number, fps=24, previous_report=""):
        from comfy_api.latest import InputImpl, Types
        # Revalidate at execution too; do not trust a manually constructed internal node.
        root = Path(folder_paths.get_output_directory()).resolve()
        directory = Path(run_directory).resolve()
        if directory == root or not directory.is_relative_to(root):
            raise ValueError("Segment MP4 directory must be inside ComfyUI output")
        directory.mkdir(parents=True, exist_ok=True)
        final = directory / f"segment_{number:03d}.mp4"
        if final.exists():
            raise FileExistsError(f"Refusing to overwrite {final}")
        temporary = directory / f".segment_{number:03d}_{uuid.uuid4().hex}.mp4"
        try:
            video = InputImpl.VideoFromComponents(Types.VideoComponents(
                images=images, audio=audio, frame_rate=Fraction(fps)))
            video.save_to(str(temporary), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
            temporary.replace(final)
        finally:
            temporary.unlink(missing_ok=True)
        report = (previous_report + "\n" if previous_report else "") + f"Saved segment {number}: {final.as_posix()}"
        return io.NodeOutput(sampled_latent, sigmas, report)


class H3RefModSegmentsMP4Status(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=STATUS_ID, display_name="H3 RefMod Segments MP4 Status", category=CATEGORY,
            inputs=[io.String.Input("status", force_input=True), io.String.Input("report", force_input=True)],
            outputs=[io.String.Output()])

    @classmethod
    def execute(cls, status, report):
        return io.NodeOutput(status + "\nPermanent segment MP4 exports (raw frames including opening overlap):\n" + report)


class H3RefModSegmentsFiniteSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        # Kept discovery-independent, so alphabetical custom-node loading cannot
        # import another pack twice or register its HTTP routes twice.
        return io.Schema(node_id=SAMPLER_ID, display_name="H3 RefMod Segments Finite Sampler", category=CATEGORY,
            description="Original finite sampling graph with only its encoder replaced. One optional RefMod pack is reused for every segment; prompts remain individual. No standalone RefMod Apply is needed.",
            enable_expand=True,
            inputs=[io.Model.Input("model"), io.Clip.Input("clip"), io.Vae.Input("vae"), io.Vae.Input("audio_vae"),
                    FINITE.Input("finite_plan", display_name="Finite Segment Plan"), io.Sampler.Input("sampler"), io.Sigmas.Input("sigmas"),
                    io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                    io.Boolean.Input("continue_audio_latent", default=True),
                    io.Combo.Input("ref_image_size", options=["match", "max"], default="match"),
                    *options(), SAVE_SETTINGS.Input("segment_save", optional=True,
                        tooltip="Connect Segment MP4 Save Settings to save raw segments. Disconnected means no saving.")],
            outputs=[io.Latent.Output(display_name="Last Sampled Latent"), io.Image.Output(display_name="Merged Frames"),
                     io.Audio.Output(display_name="Merged Audio"), io.String.Output(display_name="Sampling Status"),
                     io.String.Output(display_name="Final Prompts / Reference Maps")])

    @classmethod
    def execute(cls, model, clip, vae, audio_vae, finite_plan, sampler, sigmas, seed, continue_audio_latent,
                ref_image_size="match", refmod=None, include_saved_instructions=False, max_reference_tokens=8192,
                segment_save=None, refpacks=None, refpacks_auto_outfit=True,
                refpacks_allow_raw_prompt=True, refpacks_compress_motion=False, **kwargs):
        if refmod is not None and refpacks is not None:
            raise ValueError("Connect either refmod (Lab) or refpacks, not both; refusing double attachment.")
        # Old serialized inline controls are intentionally inert, even if true.
        export_root = validate_save_settings(segment_save) if segment_save is not None else None
        _, original_sampler, _, finite_module, core = dependencies(require_lab=False)
        total = int(finite_module._require_finite_plan(finite_plan)["segment_count"])
        if total > 12:
            raise ValueError(f"MiniMax One samples at most 12 segments per render; this plan has {total}. "
                             "Reduce the Material Planner segment count, or split the video into two renders.")
        source = finite_plan.get("source_plan") or finite_plan
        if "fl2va" in source:
            refmod, refpacks = None, None
        elif refmod is not None:
            _, _, _, _, core = dependencies(require_lab=True)
        validate_options(core, refmod, max_reference_tokens)
        if refpacks is not None:
            refpacks_support.validate(refpacks)
        # Deliberately do not forward arbitrary kwargs. Legacy stack/checkpoint
        # controls (including checkpoint_context) and framework hidden IO must
        # never enable removed features in the upstream sampler. All supported
        # sampler inputs are explicit above; upstream defaults disable both.
        output = original_sampler.execute(model=model, clip=clip, vae=vae, audio_vae=audio_vae,
            finite_plan=finite_plan, sampler=sampler, sigmas=sigmas, seed=seed,
            continue_audio_latent=continue_audio_latent, ref_image_size=ref_image_size)
        graph = output.expand
        if not isinstance(graph, dict):
            raise RuntimeError("Dependency did not return an expansion graph")
        encoders = [(node_id, node) for node_id, node in graph.items()
                    if node.get("class_type") == "MiniMaxH3TimelineEncoder"]
        completed = 0
        if len(encoders) != total:
            raise RuntimeError("Dependency graph changed: expected exactly one timeline encoder per segment")
        # Labels come from actual segment plans, not dict traversal order or prompt text.
        # The dependency names each local node encode_N; validate that contract too.
        by_segment = {}
        for node_id, node in encoders:
            number = node["inputs"].get("plan", {}).get("prompt_index")
            if type(number) is not int or number in by_segment or not node_id.endswith(f".encode_{number}"):
                raise RuntimeError("Dependency graph changed: ambiguous encoder segment identity")
            by_segment[number] = (node_id, node)
        if set(by_segment) != set(range(completed + 1, total + 1)):
            raise RuntimeError("Dependency graph changed: encoder segment labels disagree with segment plan")
        preview_inputs = {"total_segments": total, "completed_segments": completed}
        # Graph is fresh and local to this invocation. No global monkey-patches.
        for number in sorted(by_segment):
            node_id, node = by_segment[number]
            node["class_type"] = ENCODER_ID
            node["inputs"].update(include_saved_instructions=include_saved_instructions,
                                   max_reference_tokens=max_reference_tokens)
            if refmod is not None:
                node["inputs"]["refmod"] = refmod
            if refpacks is not None:
                node["inputs"].update(refpacks=refpacks, refpacks_auto_outfit=refpacks_auto_outfit,
                    refpacks_allow_raw_prompt=refpacks_allow_raw_prompt,
                    refpacks_compress_motion=refpacks_compress_motion)
            preview_inputs[f"segment_{number}_reference_map"] = [node_id, 4]
            preview_inputs[f"segment_{number}_final_prompt"] = [node_id, 5]
        preview_graph = GraphBuilder()
        preview = preview_graph.node(PREVIEW_ID, id="refmod_exact_prompt_preview", **preview_inputs)
        addition = preview_graph.finalize()
        if set(addition).intersection(graph):
            raise RuntimeError("Preview expansion node ID collision")
        graph.update(addition)
        results = list(output.result)
        results[3] += " RefMod Segments: one combined Qwen presentation and one saved-latent attachment per segment; timeline references precede saved references."
        if export_root is not None:
            run_directory = export_root / ("run_" + uuid.uuid4().hex)
            # Reserve the unique run directory now. No latent/checkpoint writes.
            run_directory.mkdir(parents=True, exist_ok=False)
            exports = GraphBuilder()
            previous_save = None
            for number in range(1, total + 1):
                encoder_id = by_segment[number][0]
                prefix = encoder_id[:-len(f"encode_{number}")]
                def existing(local, expected):
                    key = prefix + local
                    if key not in graph or graph[key].get("class_type") != expected:
                        raise RuntimeError(f"Dependency graph changed: missing {local} ({expected})")
                    return key
                video_id = existing(f"decode_video_{number}", "VAEDecode")
                sample_id = prefix + f"sample_{number}"
                continuation_id = existing(f"continue_{number}", "MiniMaxH3FiniteLatentContinuation")
                audio_id = None
                for local, expected in ((f"locked_audio_slice_{number}", "MiniMaxH3LockedAudioSlice"),
                                        (f"silent_audio_slice_{number}", "MiniMaxH3SilentAudioSlice"),
                                        (f"decode_audio_{number}", "VAEDecodeAudio")):
                    if prefix + local in graph:
                        audio_id = existing(local, expected)
                        break
                if sample_id not in graph or audio_id is None:
                    raise RuntimeError("Dependency graph changed: missing sampled latent or raw audio")
                save_inputs = dict(sampled_latent=[sample_id, 0], images=[video_id, 0], audio=[audio_id, 0],
                                   sigmas=sigmas, run_directory=str(run_directory), number=number,
                                   fps=int(finite_module.H3_FPS))
                if previous_save is not None:
                    # Always gate the next continuation, including zero-overlap seams.
                    # It must finish writing the previous MP4 before sampling can start.
                    graph[continuation_id]["inputs"]["sigmas"] = previous_save.out(1)
                    save_inputs["previous_report"] = previous_save.out(2)
                previous_save = exports.node(SAVE_ID, id=f"refmod_save_mp4_{number}", **save_inputs)
            status = exports.node(STATUS_ID, id="refmod_mp4_status", status=results[3], report=previous_save.out(2))
            export_graph = exports.finalize()
            if set(export_graph).intersection(graph):
                raise RuntimeError("MP4 expansion node ID collision")
            graph.update(export_graph)
            # The passthrough latent forces the final save even for latent-only consumers.
            results[0] = previous_save.out(0)
            results[3] = status.out(0)
        return io.NodeOutput(*results, preview.out(0), expand=graph)


NODE_CLASS_MAPPINGS = {ENCODER_ID: H3RefModSegmentsPlanEncoder, SAMPLER_ID: H3RefModSegmentsFiniteSampler,
                       PREVIEW_ID: H3RefModSegmentsExactPromptMapAggregate,
                       SAVE_ID: H3RefModSegmentsSaveMP4, STATUS_ID: H3RefModSegmentsMP4Status,
                       SAVE_SETTINGS_ID: H3RefModSegmentsMP4SaveSettings}
NODE_DISPLAY_NAME_MAPPINGS = {key: value.define_schema().display_name for key, value in NODE_CLASS_MAPPINGS.items()}
