"""Opt-in sampling modes and finishing for the existing RefMod segment graph."""
import json
import math
from pathlib import PureWindowsPath

import folder_paths
import torch

import nodes as comfy_nodes
import comfy.samplers
from comfy_extras.nodes_custom_sampler import BasicScheduler, BetaSamplingScheduler, KSamplerSelect
from comfy_api.latest import io
from comfy_execution.graph_utils import GraphBuilder
from torch.nn.functional import interpolate

from .nodes import (
    CATEGORY, ENCODER_ID, SAVE_ID, STATUS_ID, H3RefModSegmentsFiniteSampler,
    dependencies,
)

from . import refpacks_bridge as refpacks_support
from . import ref_inventory, seedseek, selflift_seedseek, prefix_bridge
from . import clip_bin

SUPER_ID = "MiniMaxOneSuperSampler"
GUIDES_ID = "MiniMaxOneErosRefinementGuides"
SINGLE = "Single Pass"
SELFLIFT = "SelfLift"
LEGACY_SELFLIFT = "Euler/SelfLift"
EROS = "Eros Two-Pass"
UPSCALE_ID = "MinimaxH3LatentUpscalerNode2D"
UPSCALE_MODEL = "minimax_h3_latent_upscaler_2d_conv_v1_fp16.safetensors"
RTX_ID = "RTXVideoSuperResolution"
GRAIN_ID = "MiniMaxOneTensorGrain"
EROS_PASS1_DEFAULT = 8
EROS_PASS2_DEFAULT = 3
EROS_MAX_STEPS = 100
BETA57 = "beta57"


def schedule_sigmas(model, scheduler, steps, denoise):
    if scheduler != BETA57:
        return BasicScheduler.execute(model, scheduler, steps, denoise).result[0]
    if denoise <= 0.0:
        return torch.empty(0, dtype=torch.float32, device="cpu")
    total_steps = int(steps / denoise) if denoise < 1.0 else steps
    sigmas = BetaSamplingScheduler.execute(model, total_steps, 0.50, 0.70).result[0]
    return sigmas.cpu()[-(steps + 1):]

# Socket, filename widget, native model directory, preferred basename.
LOADERS = (
    ("clip", "clip_file", "text_encoders", "qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors"),
    ("vae", "video_vae_file", "vae", "minimax_h3_video_vae_fp16.safetensors"),
    ("audio_vae", "audio_vae_file", "vae", "minimax_h3_audio_vae_fp32.safetensors"),
)
NO_FILE = "(use connected socket)"


def loader_widgets():
    for socket, widget, directory, preferred in LOADERS:
        files = folder_paths.get_filename_list(directory)
        default = preferred if preferred in files else next(
            (name for name in files if PureWindowsPath(name).name == preferred), NO_FILE)
        yield io.Combo.Input(widget, options=[NO_FILE, *files], default=default, optional=True,
                             tooltip=f"Used only when {socket} is disconnected.")


def loader_source(graph, spec, connected, filename):
    if connected is not None:
        return connected
    socket, widget, directory, _ = spec
    if not filename or filename == NO_FILE or filename not in folder_paths.get_filename_list(directory):
        raise ValueError(f"MiniMax One: connect {socket} or select an installed model in {widget}.")
    if socket == "clip":
        return graph.node("CLIPLoader", id="one_" + widget, clip_name=filename, type="minimax").out(0)
    return graph.node("VAELoader", id="one_" + widget, vae_name=filename).out(0)


def require_nodes(*ids):
    missing = [node_id for node_id in ids if node_id not in comfy_nodes.NODE_CLASS_MAPPINGS]
    if missing:
        raise RuntimeError("MiniMax One requires these enabled ComfyUI nodes for the selected options: " + ", ".join(missing))


def segment_inputs(graph, number):
    encoders = [key for key, node in graph.items()
                if node["class_type"] == ENCODER_ID and key.endswith(f".encode_{number}")]
    if len(encoders) != 1:
        raise RuntimeError(f"MiniMax One: expected one RefMod encoder for segment {number}")
    prefix = encoders[0][:-len(f"encode_{number}")]

    def get(stem, class_id):
        key = prefix + f"{stem}_{number}"
        if graph.get(key, {}).get("class_type") != class_id:
            raise RuntimeError(f"MiniMax One: expected {stem}_{number} ({class_id}) in dependency expansion")
        return [key, 0], graph[key]["inputs"]

    return get


class MiniMaxOneErosRefinementGuides(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=GUIDES_ID, display_name="MiniMax One Eros Refinement Guides (Internal)",
                         category=CATEGORY, is_dev_only=True,
                         inputs=[io.Conditioning.Input("positive"), io.Latent.Input("video_latent")],
                         outputs=[io.Conditioning.Output()])

    @classmethod
    def execute(cls, positive, video_latent):
        # Only timeline keyframes share the target spatial grid. RefMod/timeline
        # reference tokens and audio guides keep their original grids and timing.
        h, w = video_latent["samples"].shape[-2:]
        output = []
        for tensor, metadata in positive:
            keyframes = metadata.get("minimax_keyframes")
            if not keyframes:
                output.append([tensor, metadata])
                continue
            guides = []
            for guide in keyframes:
                src = guide.get("latent")
                if src is not None and src.shape[-2:] != (h, w):
                    batch, channels, frames, sh, sw = src.shape
                    resized = interpolate(src.float().transpose(1, 2).reshape(batch * frames, channels, sh, sw),
                                          size=(h, w), mode="bilinear", align_corners=False)
                    resized = resized.reshape(batch, frames, channels, h, w).transpose(1, 2)
                    guide = dict(guide, latent=resized.to(src))
                guides.append(guide)
            output.append([tensor, dict(metadata, minimax_keyframes=guides)])
        return io.NodeOutput(output)


class MiniMaxOneSuperSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        legacy = H3RefModSegmentsFiniteSampler.define_schema()
        inputs = [item for item in legacy.inputs if item.id not in {"sampler", "sigmas"}]
        for item in inputs:
            if item.id in {"clip", "vae", "audio_vae"}:
                item.optional = True
            if item.id == "segment_save":
                item.lazy = True
        return io.Schema(node_id=SUPER_ID, display_name="MiniMax One · Super Sampler", category=CATEGORY,
            description="RefMod finite sampler with explicit mode selection and optional finishing. Eros uses planner dimensions for the first pass (try 0.3 MP), refines every segment before stitching while keeping first-pass continuation on the planner's grid.",
            enable_expand=True,
            hidden=[io.Hidden.dynprompt, io.Hidden.unique_id],
            inputs=[*inputs[:5], io.Combo.Input("sampling_mode", options=[SINGLE, SELFLIFT, EROS, LEGACY_SELFLIFT], default=SINGLE,
                        tooltip="Overrides the planner's legacy two-stage toggle. SelfLift still uses its model, high-step and sharpness settings when provided."),
                    *inputs[5:],
                    io.Sampler.Input("sampler", optional=True, tooltip="Optional sampler override for Single Pass and SelfLift. Eros selects LCM."),
                    io.Sigmas.Input("sigmas", optional=True, tooltip="Optional override for Single Pass and SelfLift. Eros builds both schedules internally."),
                    io.Boolean.Input("eros_preview_only", default=False, optional=True, tooltip="Skip Eros latent upscale and refinement. Finishing toggles remain independent."),
                    io.Float.Input("eros_final_mp", default=1.0, min=0.1, max=16.0, step=0.1, optional=True,
                        tooltip="Eros refinement megapixels, rounded to 32-pixel alignment by the H3 upscaler. Use a target larger than the planner's first-pass size."),
                    io.Boolean.Input("rtx_vsr", default=False, optional=True, lazy=True, tooltip="Post-merge RTX VSR: 1.3× ULTRA, strength 1, 10-bit RGB."),
                    io.Float.Input("grain_strength", default=0.0, min=0.0, max=1.0, step=0.001, optional=True, lazy=True,
                        tooltip="0 disables grain. Otherwise use 0.001–1.0. Film grain is applied only to the Finished Video output, after RTX if enabled."),
                    io.Combo.Input("sampler_name", options=comfy.samplers.SAMPLER_NAMES, default="euler", optional=True),
                    io.Combo.Input("scheduler", options=list(dict.fromkeys([*comfy.samplers.SCHEDULER_NAMES, BETA57])),
                                   default="simple", optional=True,
                                   tooltip="Used in Single Pass and SelfLift when sigmas is disconnected. Eros Two-Pass uses its own schedules."),
                    io.Int.Input("steps", default=8, min=1, max=10000, optional=True),
                    io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01, optional=True),
                    io.Int.Input("eros_pass1_steps", display_name="Pass 1 Steps", default=EROS_PASS1_DEFAULT,
                        min=1, max=EROS_MAX_STEPS, optional=True, tooltip="LCM / Simple steps before the Eros latent upscale."),
                    io.Int.Input("eros_pass2_steps", display_name="Refinement Steps", default=EROS_PASS2_DEFAULT,
                        min=1, max=EROS_MAX_STEPS, optional=True, tooltip="LCM / Linear Quadratic steps at the upscaled resolution. Draft skips this pass."),
                    *loader_widgets(), *refpacks_support.options(),
                    io.String.Input("seedseek_capture", default="", optional=True, force_input=True),
                    io.String.Input("seedseek_replay", default="", optional=True, force_input=True),
                    io.String.Input("seedseek_selflift", default="", optional=True, force_input=True),
                    *prefix_bridge.inputs()],
            outputs=[*legacy.outputs, io.Video.Output(display_name="Finished Video")])

    @classmethod
    def validate_inputs(cls, clip_file=None, video_vae_file=None, audio_vae_file=None):
        # Validate only the filenames actually used, in loader_source. Otherwise
        # a moved file would invalidate a workflow even with its socket wired.
        return True

    @classmethod
    def check_lazy_status(cls, seedseek_capture="", seedseek_selflift="", **kwargs):
        # An unconnected optional input is absent; a pending lazy link is None.
        if seedseek_selflift != "" and selflift_seedseek.parse(seedseek_selflift).action != "export":
            return []
        names = ("rtx_vsr", "grain_strength") if seedseek_capture else ("rtx_vsr", "grain_strength", "segment_save")
        return [name for name in names if name in kwargs and kwargs[name] is None]

    @classmethod
    def fingerprint_inputs(cls, seedseek_capture="", seedseek_replay="", seedseek_selflift="", **kwargs):
        # Linked tokens aren't resolved by fingerprint_inputs. The internal
        # store/restore nodes also opt out of caching and enforce expiry.
        if seedseek_capture != "" or seedseek_replay != "" or seedseek_selflift != "":
            return float("nan")

    @classmethod
    def execute(cls, model, clip=None, vae=None, audio_vae=None, finite_plan=None, seed=0, continue_audio_latent=True,
                sampling_mode=SINGLE, ref_image_size="match", refmod=None, include_saved_instructions=False,
                max_reference_tokens=8192, segment_save=None, sampler=None, sigmas=None,
                eros_preview_only=False, eros_final_mp=1.0, rtx_vsr=False, grain_strength=0.0,
                sampler_name="euler", scheduler="simple", steps=8, denoise=1.0,
                eros_pass1_steps=EROS_PASS1_DEFAULT, eros_pass2_steps=EROS_PASS2_DEFAULT,
                clip_file=None, video_vae_file=None, audio_vae_file=None,
                refpacks=None, refpacks_auto_outfit=True, refpacks_allow_raw_prompt=True,
                refpacks_compress_motion=False, seedseek_capture="", seedseek_replay="", seedseek_selflift="",
                prefixstream_decode=False, prefixstream_preset='Off', prefixstream_overlap=22, prefixstream_context=None):
        if sampling_mode == LEGACY_SELFLIFT:
            sampling_mode, sampler, sampler_name = SELFLIFT, None, "euler"
        if sampling_mode not in (SINGLE, SELFLIFT, EROS):
            raise ValueError(f"Unknown MiniMax One sampling mode: {sampling_mode!r}")
        command = None
        audition = False
        if seedseek_selflift != "":
            if seedseek_capture != "" or seedseek_replay != "":
                raise ValueError("SelfLift and Eros SeedSeek commands are mutually exclusive.")
            if sampling_mode != SELFLIFT:
                raise ValueError("SelfLift SeedSeek requires SelfLift mode.")
            command = selflift_seedseek.parse(seedseek_selflift)
            audition = command.action != "export"
            if audition:
                rtx_vsr, grain_strength, segment_save = False, 0.0, None
        if seedseek_capture != "" and seedseek_replay != "":
            raise ValueError("SeedSeek capture and replay are mutually exclusive.")
        for token in (seedseek_capture, seedseek_replay):
            if token != "":
                seedseek.validate_token(token)
                if sampling_mode != EROS:
                    raise ValueError("SeedSeek is only available in Eros Two-Pass mode.")
        _, _, planner, finite_module, _ = dependencies(require_lab=False)
        finite = dict(finite_module._require_finite_plan(finite_plan))
        source = finite.get("source_plan") or finite_plan
        timeline_data = source.get("timeline", {})
        manifest = {}
        controls = timeline_data.get('one') or {}
        bin_context = None
        if (timeline_data.get('clipBin') or {}).get('enabled'):
            if prefixstream_context is not None:
                raise ValueError("The Material Planner's Clip Bin is on. Turn it off, or disconnect the Tree Picker from Super Sampler.")
            if sampling_mode not in (SINGLE, SELFLIFT) or command is not None or seedseek_capture or seedseek_replay:
                raise ValueError("Clip Bin works with Single Pass or SelfLift, without SeedSeek. Turn off Clip Bin in the Material Planner to use other modes.")
            if (int(finite['segment_count']) != 1 or finite.get('trim_tail_frames') or controls.get('cacheEnabled')
                    or (segment_save and segment_save.get('enabled'))):
                raise ValueError('Clip Bin saves one clip per run: use one segment with a length the planner does not pad, '
                                 'and turn off Segment RAM and segment MP4 saving. Queue several clips to make a longer video.')
            bin_context = clip_bin.pick(timeline_data['clipBin'])
            # A fresh first clip needs no context, so it may start from connected frames.
            if bin_context['prev_latent'] is not None:
                prefixstream_context = bin_context
        original_inputs = dict(clip=clip, vae=vae, audio_vae=audio_vae, external_sampler=sampler)
        fl2va = "fl2va" in source
        frame_reference = "frame_reference" in source
        selflift_bin = sampling_mode == SELFLIFT and prefixstream_context is not None
        prefix_active = not selflift_bin and (prefixstream_decode or prefixstream_preset != 'Off' or prefixstream_context is not None)
        if frame_reference and sampling_mode not in (SINGLE, SELFLIFT):
            raise ValueError("First Frame + Reference requires Single Pass or SelfLift.")
        if frame_reference and (prefix_active or selflift_bin) and int(finite['segment_count']) != 1:
            raise ValueError("First Frame + Reference works with PrefixStream or Clip Bin only in a single segment. Use one segment, or turn PrefixStream and Clip Bin off.")
        parent = selflift_parent = None
        if selflift_bin:
            if command is not None:
                raise ValueError('SelfLift Clip Bin does not support SeedSeek.')
            selflift_parent = prefix_bridge.selflift_parent(
                finite, prefixstream_preset, prefixstream_decode, prefixstream_context, prefixstream_overlap,
                fl2va=fl2va, save=segment_save and segment_save.get('enabled'), ram=controls.get('cacheEnabled'))
            if selflift_parent is not None and not continue_audio_latent:
                raise ValueError('SelfLift Clip Bin continuation requires Continue audio latent.')
        if prefix_active:
            seams, parent, prefixstream_decode = prefix_bridge.validate(
                finite, prefixstream_preset, prefixstream_decode, prefixstream_context, prefixstream_overlap,
                single=sampling_mode == SINGLE, fl2va=fl2va, save=segment_save and segment_save.get('enabled'),
                ram=controls.get('cacheEnabled'))
            # Decode-only changes can reuse the same samples. Mask changes cannot.
            if prefixstream_preset != 'Off':
                original_inputs['prefixstream_preset'] = prefixstream_preset
        opening_skipped = frame_reference and (parent is not None or selflift_parent is not None)
        if opening_skipped:
            # The parent's prefix owns the opening frames; the picture stays a reference.
            window = finite_module._finite_plan_for_segment(finite, 1)
            picture, _, last_frame = window['frame_reference']
            window['frame_reference'] = (picture, False, last_frame)
            finite['segment_plans'] = [window]
        if fl2va:
            if command is not None or seedseek_capture or seedseek_replay:
                raise ValueError("SeedSeek is not yet supported with connected FL2VA Frames")
            refmod, refpacks = None, None
        if not fl2va and "refInventory" in timeline_data:
            library = getattr(planner, "ref_inventory", None)
            if library is None:
                raise RuntimeError("MiniMax One Ref Inventory requires the matching Material Planner backend.")
            value = library.inventory(timeline_data)
            manifest = ref_inventory.manifests(library, value, finite, controls.get('cacheMB', 0))
            if manifest:
                if refmod is not None or refpacks is not None:
                    raise ValueError("Ref Inventory is populated. Disconnect the external refmod (Lab) and refpacks inputs on Super Sampler, or clear Ref Inventory.")
                if value['version'] == 1:
                    require_nodes(ref_inventory.OUTFIT_ID)
                require_nodes(ref_inventory.CREATE_ID, ref_inventory.COMBINE_ID,
                              "H3RefModLabTextEncode", ref_inventory.BUILD_ID)
                finite['ref_inventory_files'] = {str(n): pack['stamps'] for n, pack in manifest.items()}
        if refmod is not None and refpacks is not None:
            raise ValueError("Connect either refmod (Lab) or refpacks, not both; refusing double attachment.")
        ref_source = "inventory" if manifest else "lab" if refmod is not None else "packs" if refpacks is not None else "timeline"
        total = int(finite["segment_count"])
        eros = sampling_mode == EROS
        refine = eros and not eros_preview_only and not seedseek_capture
        if seedseek_capture:
            seedseek.check_capture(seedseek_capture)
            rtx_vsr, grain_strength, segment_save = False, 0.0, None
        for active, label, count in ((eros, "Pass 1 Steps", eros_pass1_steps),
                                     (refine, "Refinement Steps", eros_pass2_steps)):
            if active and (type(count) is not int or not 1 <= count <= EROS_MAX_STEPS):
                raise ValueError(f"Eros {label} must be an integer from 1 to {EROS_MAX_STEPS}.")
        if sampling_mode == SINGLE and sampler is None:
            sampler = KSamplerSelect.execute(sampler_name).result[0]
        if not eros and sigmas is None:
            sigmas = schedule_sigmas(model, scheduler, steps, denoise)
        if refine and (not math.isfinite(eros_final_mp) or not 0.1 <= eros_final_mp <= 16.0):
            raise ValueError("Eros Final MP must be between 0.1 and 16.")
        if not math.isfinite(grain_strength) or not (grain_strength == 0.0 or 0.001 <= grain_strength <= 1.0):
            raise ValueError("Grain strength must be 0 (disabled) or between 0.001 and 1.")
        required = ["CreateVideo"] + ([GRAIN_ID] if grain_strength else [])
        if rtx_vsr:
            required.append(RTX_ID)
        if sampling_mode != SINGLE and (command is None or audition):
            required.append("KSamplerSelect")
        if audition:
            required.append(selflift_seedseek.ENGINE_ID)
        if eros:
            required.extend(("BasicScheduler", "LTXVSeparateAVLatent"))
        if refine:
            required.extend((UPSCALE_ID, "LTXVConcatAVLatent", "MiniMaxH3LockAudioLatent", GUIDES_ID))

        # Reuse the legacy integration, not just the underlying planner: this
        # keeps its encoder substitution, audio policy, joins, diagnostics and
        # raw export chain. The plan copy makes precedence local to this node.
        finite["second_pass"] = sampling_mode == SELFLIFT
        # Planner's implicit single window has no prompt index. The legacy
        # adapter requires indexed encoders for diagnostics and raw exports.
        if total == 1 and finite.get("mode") == "single_segment":
            window = finite["segment_plans"][0]
            if window.get("prompt_index") is None:
                finite["segment_plans"] = [dict(window, prompt_index=1)]
        receipt = None
        if command is not None:
            lift = finite_module._selflift_settings(finite_module.drift_control_step_count(sigmas),
                finite.get("second_pass_model", ""), finite.get("second_pass_high_steps"),
                finite.get("second_pass_sharpness", 1))
            key = seedseek.compatibility(finite, kind="selflift-v2", sigmas=sigmas.tolist(),
                sampler_name=sampler_name if sampler is None else None,
                sigma_dtype=str(sigmas.dtype), scheduler=scheduler, steps=steps, denoise=denoise, lift=lift,
                continue_audio_latent=continue_audio_latent, ref_image_size=ref_image_size,
                include_saved_instructions=include_saved_instructions, max_reference_tokens=max_reference_tokens,
                ref_source=ref_source,
                refpacks_auto_outfit=refpacks_auto_outfit, refpacks_allow_raw_prompt=refpacks_allow_raw_prompt,
                refpacks_compress_motion=refpacks_compress_motion,
                loader_files=[filename if connected is None else None for filename, connected in
                              zip((clip_file, video_vae_file, audio_vae_file), (clip, vae, audio_vae))],
                upstream=selflift_seedseek.upstream_signature(getattr(cls, "hidden", None), (
                    "model", "clip", "vae", "audio_vae", "finite_plan", "sigmas", "continue_audio_latent",
                    "sampler", "sampler_name",
                    "sampling_mode", "ref_image_size", "refmod", "include_saved_instructions", "max_reference_tokens",
                    "scheduler", "steps", "denoise", "clip_file", "video_vae_file", "audio_vae_file", "refpacks",
                    "refpacks_auto_outfit", "refpacks_allow_raw_prompt", "refpacks_compress_motion")))
            tickets = selflift_seedseek.authorize(command, key, total)
        if seedseek_capture or seedseek_replay:
            key = seedseek.compatibility(finite, seed=int(seed), steps=eros_pass1_steps,
                continue_audio_latent=continue_audio_latent, ref_image_size=ref_image_size,
                include_saved_instructions=include_saved_instructions, max_reference_tokens=max_reference_tokens,
                ref_source=ref_source,
                refpacks_auto_outfit=refpacks_auto_outfit, refpacks_allow_raw_prompt=refpacks_allow_raw_prompt,
                refpacks_compress_motion=refpacks_compress_motion,
                loader_files=[filename if connected is None else None for filename, connected in
                              zip((clip_file, video_vae_file, audio_vae_file), (clip, vae, audio_vae))])
            receipt = dict(token=seedseek_capture or seedseek_replay, key=key, seed=int(seed))
            if seedseek_replay:
                seedseek.check_replay(**receipt)
            else:
                finite = seedseek.opening_plan(finite, finite_module)
                total = 1
        require_nodes(*required)
        # Eros's template needs only the pass-1 step count at expansion time.
        # Every runtime consumer of this stand-in is rebound to BasicScheduler.
        template_sigmas = tuple(range(eros_pass1_steps, -1, -1)) if eros else sigmas
        extra = GraphBuilder()
        clip, vae, audio_vae = (loader_source(extra, spec, connected, filename)
                                for spec, connected, filename in zip(LOADERS, (clip, vae, audio_vae),
                                    (clip_file, video_vae_file, audio_vae_file)))
        finite['_one_super_ram'] = True
        old = H3RefModSegmentsFiniteSampler.execute(
            model=model, clip=clip, vae=vae, audio_vae=audio_vae, finite_plan=finite,
            sampler=sampler if sampling_mode == SINGLE else None, sigmas=template_sigmas,
            seed=seed, continue_audio_latent=continue_audio_latent, ref_image_size=ref_image_size,
            refmod=refmod, include_saved_instructions=include_saved_instructions,
            max_reference_tokens=max_reference_tokens, segment_save=segment_save,
            refpacks=refpacks, refpacks_auto_outfit=refpacks_auto_outfit,
            refpacks_allow_raw_prompt=refpacks_allow_raw_prompt,
            refpacks_compress_motion=refpacks_compress_motion,
        )
        graph = old.expand
        if not isinstance(graph, dict) or old.result is None or len(old.result) != 5:
            raise RuntimeError("MiniMax One: unexpected RefMod finite sampler output")
        if manifest:
            shared = {}
            for number in range(1, total + 1):
                if number not in manifest:
                    continue
                payload = json.dumps(manifest[number], sort_keys=True, ensure_ascii=True)
                if payload not in shared:
                    shared[payload] = extra.node(ref_inventory.BUILD_ID, id=f'one_ref_inventory_{number}',
                                                 vae=vae, manifest=payload).out(0)
                _, encode = segment_inputs(graph, number)('encode', ENCODER_ID)
                encode['refmod'] = shared[payload]
        results = list(old.result)
        if prefix_active:
            prefix_bridge.wire(graph, results, extra, segment_inputs, prefixstream_preset, seams,
                               parent, prefixstream_decode, vae, audio_vae)
        if selflift_parent is not None:
            prefix_bridge.wire_selflift(graph, results, extra, segment_inputs(graph, 1), selflift_parent,
                                        prefixstream_overlap, vae, audio_vae)
        lift_sampler = None
        if sampling_mode == SELFLIFT and (command is None or audition):
            lift_sampler = sampler if sampler is not None else extra.node(
                "KSamplerSelect", id="one_selflift_sampler", sampler_name=sampler_name).out(0)
        if command is not None:
            cls._add_selflift_seedseek(graph, results, extra, finite, command, tickets, total, lift_sampler)
        elif sampling_mode == SELFLIFT:
            for number in range(1, total + 1):
                _, sample = segment_inputs(graph, number)("sample", "MiniMaxH3TimelineSelfLiftSampler")
                sample.update(sampler=lift_sampler, allow_other_samplers=True)
        if eros:
            cls._add_eros(graph, results, extra, model, vae, eros_final_mp, refine, eros_pass1_steps,
                          eros_pass2_steps, total, receipt=receipt, replay=bool(seedseek_replay))

        description = f" MiniMax One mode: {sampling_mode}."
        if selflift_bin:
            description += (f' Clip Bin: {prefixstream_overlap}-frame SelfLift continuation; returned only new AV.'
                            if selflift_parent is not None else ' Clip Bin: fresh SelfLift take.')
        if manifest:
            description += ' Ref Inventory: ' + ', '.join(f'Seg {n}: {len(pack["stamps"])} image(s)' for n, pack in manifest.items() if n <= total) + '.'
        if fl2va:
            description += ' Native FL2VA bypasses Ref Inventory, RefMod and RefPacks.'
        if opening_skipped:
            description += (' First Frame opening skipped because this clip continues from the previous one;'
                            ' the picture stays a whole-clip reference.')
        elif frame_reference:
            description += ' Ref2VA with a connected opening guide and whole-clip image reference.'
        if eros:
            description += (f" LCM/simple {eros_pass1_steps} steps, denoise 1.0; " +
                (f"2D latent upscale to ~{eros_final_mp:g} MP and LCM/linear_quadratic {eros_pass2_steps} steps, denoise 0.3."
                 if refine else "preview only, no latent upscale or refinement.") +
                (" First-pass continuation stays on the planner grid; refined segments are stitched at the final resolution."
                 if refine else " Preview segments are stitched on the planner grid.") +
                " Delivered audio comes from pass 1 (or the planner's locked/silent source).")
        if rtx_vsr:
            description += " Post-merge RTX VSR enabled."
        if grain_strength:
            description += " Grain enabled on Finished Video only."
        if seedseek_capture:
            description += " SeedSeek captured only the opening segment's denoised first pass."
        if seedseek_replay:
            description += " SeedSeek reused the opening segment's exact denoised first pass."
        if isinstance(results[3], str):
            results[3] += description
        else:
            status = graph[results[3][0]]
            if status["class_type"] != STATUS_ID:
                raise RuntimeError("MiniMax One: unexpected raw export status node")
            status["inputs"]["status"] += description

        if rtx_vsr:
            results[1] = extra.node(RTX_ID, id="one_rtx", images=results[1],
                resize_type="scale by multiplier", **{"resize_type.scale": 1.3}, quality="ULTRA",
                strength=1.0, image_encoding="10-bit RGB (RGB10A2)").out(0)
        if controls.get('diagnostics') and controls.get('cacheId'):
            results[1] = extra.node('MiniMaxOneOpeningStrip', id='one_opening', images=results[1],
                                    session=str(controls['cacheId'])).out(0)
        fps = float(finite_module.H3_FPS)
        finished_images = results[1]
        if grain_strength:
            finished_images = extra.node(GRAIN_ID, id="one_grain", images=finished_images,
                strength=grain_strength, seed=int(seed)).out(0)
        video = extra.node("CreateVideo", id="one_video", images=finished_images, audio=results[2], fps=fps).out(0)
        saved = []
        if bin_context is not None:
            require_nodes(clip_bin.SAVE_ID)
            saved = [extra.node(clip_bin.SAVE_ID, id='one_clip_bin_save', latent=results[0], images=finished_images,
                                audio=results[2], prompt=clip_bin.prompt_text(timeline_data),
                                clip_context={k: v for k, v in bin_context.items() if k != 'prev_latent'}).out(0)]
        new_graph = extra.finalize()
        if graph.keys() & new_graph.keys():
            raise RuntimeError("MiniMax One expansion node ID collision")
        graph.update(new_graph)
        finite_module.apply_ram_checkpoints(graph, results, finite, seed=seed, context=dict(
            node_id=str(getattr(getattr(cls, 'hidden', None), 'unique_id', '')), model=model, mode=sampling_mode,
            clip_file=clip_file, video_vae_file=video_vae_file, audio_vae_file=audio_vae_file,
            continue_audio=continue_audio_latent, ref_image_size=ref_image_size, sampler_name=sampler_name,
            scheduler=scheduler, steps=steps, denoise=denoise, sigmas=sigmas, refmod=refmod, refpacks=refpacks,
            instructions=include_saved_instructions, tokens=max_reference_tokens,
            pack_options=(refpacks_auto_outfit, refpacks_allow_raw_prompt, refpacks_compress_motion), **original_inputs),
            supported=not (eros or command or seedseek_capture or seedseek_replay or segment_save))
        if command is not None or prefixstream_decode or selflift_parent is not None:
            graph = selflift_seedseek.reachable(graph, [*results, video, *saved])
        return io.NodeOutput(*results, video, expand=graph)

    @staticmethod
    def _add_selflift_seedseek(graph, results, extra, finite, command, tickets, total, lift_sampler):
        seek = selflift_seedseek
        locks, capture, draft = tickets
        if command.action == "export":
            for number, ticket in enumerate(locks, 1):
                sample, _ = segment_inputs(graph, number)("sample", "MiniMaxH3TimelineSelfLiftSampler")
                # Preserve every output edge (including the chained raw MP4s),
                # but remove the sampler and *all* of its incoming edges.
                graph[sample[0]].update(class_type=seek.RESTORE_ID, inputs={"ticket": ticket})
            status = results[3] if isinstance(results[3], str) else graph[results[3][0]]["inputs"]["status"]
            status = ("SelfLift SeedSeek restored and stitched selected locks; no sampling ran. RefMod Segments:" +
                      status.split(" RefMod Segments:", 1)[-1])
            if isinstance(results[3], str):
                results[3] = status
            else:
                graph[results[3][0]]["inputs"]["status"] = status
            return

        number = command.segment
        get = segment_inputs(graph, number)
        sample, sample_inputs = get("sample", "MiniMaxH3TimelineSelfLiftSampler")
        _, continuation = get("continue", "MiniMaxH3FiniteLatentContinuation")
        if "previous_latent" in continuation:
            previous = extra.node(seek.RESTORE_ID, id="selflift_predecessor", ticket=locks[-1]).out(0)
            continuation["previous_latent"] = previous
            if "previous_images" in continuation:
                _, decode = segment_inputs(graph, number - 1)("decode_video", "VAEDecode")
                decode["samples"] = previous  # One-frame seam needs exact decoded predecessor, not its MP4.
        graph[sample[0]]["class_type"] = seek.ENGINE_ID
        sample_inputs.update(seed=command.seed, seedseek_stage="resume" if draft else "preview",
            sampler=lift_sampler, allow_other_samplers=True)
        if draft:
            sample_inputs["resume_state"] = extra.node(seek.RESTORE_ID, id="selflift_draft", ticket=draft).out(1)
        capture_inputs = {"state": [sample[0], 1]} if not draft else {}
        latent = extra.node(seek.CAPTURE_ID, id="selflift_capture", ticket=capture, latent=sample, **capture_inputs).out(0)
        images, decode_video = get("decode_video", "VAEDecode")
        decode_video["samples"] = latent
        prefix = sample[0][:-len(f"sample_{number}")]
        if prefix + f"locked_audio_slice_{number}" in graph:
            audio, _ = get("locked_audio_slice", "MiniMaxH3LockedAudioSlice")
        elif prefix + f"silent_audio_slice_{number}" in graph:
            audio, _ = get("silent_audio_slice", "MiniMaxH3SilentAudioSlice")
        else:
            audio, decode_audio = get("decode_audio", "VAEDecodeAudio")
            decode_audio["samples"] = latent
        # Audition the selected window including its opening overlap; trim the
        # artificial padded tail when the plan ends inside this window.
        encode, encoder = get("encode", ENCODER_ID)
        frames = int(encoder["plan"]["length"])
        if number == total:
            frames -= int(finite.get("trim_tail_frames") or 0)
        trimmed = extra.node("MiniMaxH3FiniteOutputTrim", id="selflift_audition_trim", images=images,
                             audio=audio, output_frames=frames)
        # Keep the diagnostics connected only to this encoder, without
        # touching the aggregate for unrelated windows.
        result_map = graph[results[4][0]]
        map_inputs = result_map["inputs"]
        map_inputs.clear()
        map_inputs.update(total_segments=1, completed_segments=0,
                          segment_1_reference_map=[encode[0], 4], segment_1_final_prompt=[encode[0], 5])
        results[:4] = [latent, trimmed.out(0), trimmed.out(1),
                       f"SelfLift SeedSeek {command.action}: segment {number}/{total}, seed {command.seed}."]

    @staticmethod
    def _add_eros(graph, results, extra, model, vae, final_mp, refine, pass1_steps, pass2_steps, total,
                  receipt=None, replay=False):
        lcm = extra.node("KSamplerSelect", id="one_eros_lcm", sampler_name="lcm").out(0)
        sigmas = extra.node("BasicScheduler", id="one_eros_sigmas1", model=model, scheduler="simple",
                            steps=pass1_steps, denoise=1.0).out(0)
        sigmas2 = (extra.node("BasicScheduler", id="one_eros_sigmas2", model=model,
                             scheduler="linear_quadratic", steps=pass2_steps, denoise=0.3).out(0)
                   if refine else None)
        saves = {}
        for node in graph.values():
            if node["class_type"] == SAVE_ID:
                number = node["inputs"]["number"]
                if number in saves:
                    raise RuntimeError("MiniMax One: duplicate segment MP4 writer")
                saves[number] = node["inputs"]
        if saves and set(saves) != set(range(1, total + 1)):
            raise RuntimeError("MiniMax One: incomplete segment MP4 export chain")
        previous_av = None
        previous_images = None
        for number in range(1, total + 1):
            get = segment_inputs(graph, number)
            pass1, sample = get("sample", "SamplerCustomAdvanced")
            _, continuation = get("continue", "MiniMaxH3FiniteLatentContinuation")
            _, audio_decode = get("decode_audio", "VAEDecodeAudio")
            low_images, video_decode = get("decode_video", "VAEDecode")
            _, finalize = get("finalize", "MiniMaxH3FiniteSegmentFinalize")
            # Preserve the writer's sigma passthrough dependency: even touching
            # windows must wait for the preceding raw export to finish.
            gate = continuation["sigmas"]
            if not (isinstance(gate, list) and len(gate) == 2
                    and graph.get(gate[0], {}).get("class_type") == SAVE_ID):
                continuation["sigmas"] = sigmas
            sample.update(sigmas=sigmas, sampler=lcm)
            if "previous_latent" in continuation:
                continuation["previous_latent"] = previous_av
            if "previous_images" in continuation:
                # One-frame seams re-encode an image on the planner's grid.
                continuation["previous_images"] = previous_images
            denoised_av = [pass1[0], 1]
            suffix = "" if number == 1 else f"_{number}"

            def node(class_id, stem, **inputs):
                return extra.node(class_id, id="one_eros_" + stem + suffix, **inputs)

            if number == 1 and receipt is not None:
                if replay:
                    denoised_av = node(seedseek.REPLAY_ID, "seedseek_replay", **receipt).out(0)
                    del graph[pass1[0]]
                else:
                    # Put the writer on the decode path so Finished Video alone
                    # commits the original AV latent, not an MP4-derived copy.
                    denoised_av = node(seedseek.CAPTURE_ID, "seedseek_capture", latent=denoised_av, **receipt).out(0)
            split = node("LTXVSeparateAVLatent", "split", av_latent=denoised_av)
            video_decode["samples"] = split.out(0)
            audio_decode["samples"] = split.out(1)
            last = denoised_av
            images = low_images
            if refine:
                video = node(UPSCALE_ID, "upscale", latent=split.out(0),
                    model_name=UPSCALE_MODEL, mode="megapixels", sharpness=1, align=32, temporal_chunking="chunked",
                    force_unload=True, device="cuda", precision="fp16",
                    **{"mode.megapixels": final_mp, "temporal_chunking.chunk_frames": 32}).out(0)
                av = node("LTXVConcatAVLatent", "join", video_latent=video, audio_latent=split.out(1)).out(0)
                # Refinement is video-only. Never denoise the delivered audio a
                # second time, including generated, locked and silent sources.
                av = node("MiniMaxH3LockAudioLatent", "lock_audio2", target_latent=av,
                          audio_latent=split.out(1)).out(0)
                guider_inputs = graph[sample["guider"][0]]["inputs"]
                positive = node(GUIDES_ID, "guides", positive=guider_inputs["conditioning"],
                                video_latent=video).out(0)
                # Continuation's model has a pass-1 schedule/grid Drift-Control
                # wrapper. Do not apply that wrapper to the upscaled pass.
                guider = node("BasicGuider", "guider2", model=continuation['model'], conditioning=positive).out(0)
                refined = node("SamplerCustomAdvanced", "pass2", noise=sample["noise"],
                               guider=guider, sampler=lcm, sigmas=sigmas2, latent_image=av).out(1)
                refined_video = node("LTXVSeparateAVLatent", "split2", av_latent=refined).out(0)
                # The public latent must agree with the delivered video/audio.
                last = node("LTXVConcatAVLatent", "result", video_latent=refined_video,
                            audio_latent=split.out(1)).out(0)
                images = node("VAEDecode", "decode2", samples=refined_video, vae=vae).out(0)
            finalize.update(sampled_latent=last, images=images)
            if saves:
                # Raw exports include the full refined segment (opening overlap
                # intact), before stitch trimming or optional finishers.
                saves[number].update(sampled_latent=last, images=images, sigmas=sigmas)
            previous_av, previous_images = denoised_av, low_images
        if not saves:
            results[0] = last


NODE_CLASS_MAPPINGS = {
    SUPER_ID: MiniMaxOneSuperSampler,
    GUIDES_ID: MiniMaxOneErosRefinementGuides,
    ref_inventory.BUILD_ID: ref_inventory.MiniMaxOneBuildRefInventory,
}
NODE_DISPLAY_NAME_MAPPINGS = {key: value.define_schema().display_name for key, value in NODE_CLASS_MAPPINGS.items()}
