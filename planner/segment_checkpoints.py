"""CPU-only, weights-only durable finite-segment continuation checkpoints.

The .pt file is the commit marker: it is published only after its playable MP4.
No Python objects are unpickled and no GPU-sized clone is made for serialization.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path, PureWindowsPath

import torch
import folder_paths
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io

FORMAT = "h3-segment-checkpoint-v1"


def root(save_directory="", *, writable=False):
    """Resolve one invocation's root, never change process-global folder settings.

    No directory is created here. Saving probes the nearest existing ancestor
    with a temporary file, so an ACL denial fails before graph sampling.
    """
    import tempfile
    text = str(save_directory)
    output = Path(folder_paths.get_output_directory()).resolve()
    if not text:
        target = output / "h3_segment_checkpoints"
    else:
        win = PureWindowsPath(text)
        if (text != text.strip() or win.drive and not win.is_absolute()
                or win.root and not win.drive or text.startswith(("\\\\", "//"))):
            raise ValueError("save_directory must be a local absolute drive path or a relative output subdirectory")
        parts = list(win.parts[1:] if win.is_absolute() else win.parts)
        if (not parts and not win.is_absolute()) or any(p in (".", "..") or p.endswith((" ", "."))
                or re.search(r'[<>:"|?*\x00-\x1f]', p)
                or PureWindowsPath(p).is_reserved() for p in parts):
            raise ValueError("save_directory contains malformed, reserved or traversal path components")
        # PureWindowsPath drops dot/empty components; reject rather than repair.
        tail = text[len(win.anchor):] if win.is_absolute() else text
        if tail and any(p in ("", ".", "..") for p in tail.replace(chr(92), "/").removesuffix("/").split("/")):
            raise ValueError("save_directory contains empty or traversal path components")
        target = Path(text) if win.is_absolute() else output.joinpath(*parts)
    target = target.resolve()
    if text and not PureWindowsPath(text).is_absolute() and not target.is_relative_to(output):
        raise ValueError("save_directory escapes ComfyUI output through a symlink")
    existing = target
    while not existing.exists():
        if existing == existing.parent:
            raise ValueError("save_directory has no existing local parent directory")
        existing = existing.parent
    if not existing.is_dir():
        raise ValueError("save_directory or its parent is an existing file, not a directory")
    if writable:
        try:
            with tempfile.TemporaryFile(dir=existing):
                pass
        except OSError as error:
            raise ValueError(f"save_directory is not writable: {error}") from error
    return target


def safe_path(relative, checkpoint_root=None):
    text = str(relative)
    win = PureWindowsPath(text)
    parts = text.replace("\\", "/").split("/")
    if not text or win.is_absolute() or win.drive or any(p in ("", ".", "..") or ":" in p for p in parts):
        raise ValueError("Checkpoint path must be a relative path under the selected save_directory")
    checkpoint_root = Path(checkpoint_root).resolve() if checkpoint_root is not None else root()
    target = checkpoint_root.joinpath(*parts).resolve()
    if not target.is_relative_to(checkpoint_root):
        raise ValueError("Checkpoint path escapes checkpoint root")
    return target


def new_run(prefix):
    prefix = str(prefix or "timeline").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", prefix):
        raise ValueError("checkpoint_prefix must contain 1-80 letters, digits, underscores or hyphens")
    return prefix + "_" + uuid.uuid4().hex


def encode(value):
    # Encode even native torch nested tensors explicitly: weights_only cannot
    # reliably reconstruct every PyTorch nested layout across releases.
    if isinstance(value, NestedTensor):
        return {"__h3_kind__": "comfy_nested", "items": [encode(t) for t in value.unbind()]}
    if torch.is_tensor(value):
        if value.is_nested:
            if value.layout != torch.strided:
                raise ValueError("Only strided native nested tensors are supported in checkpoints")
            return {"__h3_kind__": "torch_nested", "items": [encode(t) for t in value.unbind()]}
        tensor = value.detach().to(device="cpu").contiguous()
        # A contiguous view can still retain a much larger parent storage.
        # Compact on CPU only, never clone an entire latent on the GPU.
        if tensor.untyped_storage().nbytes() > tensor.numel() * tensor.element_size():
            tensor = tensor.clone()
        return tensor
    if isinstance(value, dict):
        if any(type(k) not in (str, int) for k in value) or "__h3_kind__" in value:
            raise ValueError("Unsupported checkpoint dictionary keys")
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return {"__h3_kind__": "tuple", "items": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError(f"Unsupported checkpoint value: {type(value).__name__}")


def decode(value):
    if isinstance(value, dict):
        kind = value.get("__h3_kind__")
        if kind:
            items = [decode(t) for t in value["items"]]
            if kind == "comfy_nested":
                return NestedTensor(items)
            if kind == "torch_nested":
                return torch.nested.nested_tensor(items, device="cpu")
            if kind == "tuple":
                return tuple(items)
            raise ValueError("Unknown nested checkpoint encoding")
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v) for v in value]
    return value


def compatibility(finite, continue_audio_latent, ref_image_size, context=None):
    # Prompts and seed are deliberately editable, geometry/materials and audio
    # policies are not. Strict whole-plan matching prevents silent seam drift.
    def scrub(value):
        if isinstance(value, dict):
            return {k: scrub(v) for k, v in value.items() if k not in
                    ("prompt", "prompts", "globalPrompt", "seed")}
        if isinstance(value, (list, tuple)):
            return [scrub(v) for v in value]
        return value
    data = {"plan": scrub(finite), "continue_audio_latent": bool(continue_audio_latent),
            "ref_image_size": ref_image_size, "adapter": context}
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load(relative, expected=None, checkpoint_root=None):
    path = safe_path(relative, checkpoint_root)
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError("Unknown checkpoint format")
        if expected is not None and data.get("compatibility") != expected:
            raise ValueError("Checkpoint is incompatible with plan geometry, materials, audio policy or RefMod settings")
        if type(data.get("completed")) is not int or data["completed"] < 1:
            raise ValueError("Invalid completed segment count")
        state = decode(data["state"])
        if not isinstance(state["previous_latent"], dict) or "samples" not in state["previous_latent"]:
            raise ValueError("Checkpoint has no sampled predecessor latent")
        for name in ("previous_images", "merged_images"):
            if not torch.is_tensor(state[name]) or state[name].ndim != 4 or state[name].shape[0] < 1:
                raise ValueError("Invalid checkpoint images")
        audio = state["merged_audio"]
        if not isinstance(audio, dict) or not torch.is_tensor(audio.get("waveform")) or int(audio.get("sample_rate", 0)) < 1:
            raise ValueError("Invalid checkpoint audio")
        data["state"] = state
        return data
    except Exception as error:
        raise ValueError(f"Cannot resume checkpoint {relative}: {error}") from error


def _sync(path):
    # Windows FlushFileBuffers requires a writable descriptor.
    with open(path, "r+b") as stream:
        stream.flush()
        os.fsync(stream.fileno())


def validate_resume(data, finite, plan_for_segment):
    """Reject broken tensor geometry before building any sampling branches."""
    completed = data["completed"]
    if completed > int(finite["segment_count"]):
        raise ValueError("Checkpoint contains more segments than this plan")
    plan = plan_for_segment(finite, completed)
    state = data["state"]
    previous = state["previous_images"]
    merged = state["merged_images"]
    length = int(plan["length"])
    spatial = (int(plan["height"]), int(plan["width"]), 3)
    if tuple(previous.shape) != (length, *spatial) or tuple(merged.shape[1:]) != spatial:
        raise ValueError("Checkpoint decoded dimensions do not match the predecessor plan")
    overlaps = finite.get("segment_overlaps", [finite["overlap_frames"]] * int(finite["segment_count"]))
    expected_frames = sum(int(plan_for_segment(finite, n)["length"]) for n in range(1, completed + 1))
    expected_frames -= sum(int(v) for v in overlaps[1:completed])
    if int(merged.shape[0]) != expected_frames:
        raise ValueError("Checkpoint accumulated frame count does not match the completed prefix")
    samples = state["previous_latent"]["samples"]
    if not getattr(samples, "is_nested", False):
        raise ValueError("Checkpoint predecessor must contain an H3 AV nested latent")
    streams = list(samples.unbind())
    if len(streams) != 2 or streams[0].ndim != 5 or streams[1].ndim != 4:
        raise ValueError("Checkpoint contains invalid H3 AV stream dimensions")
    if tuple(streams[0].shape[-2:]) != (spatial[0] // 16, spatial[1] // 16):
        raise ValueError("Checkpoint video latent grid does not match the plan")


class MiniMaxH3SegmentCheckpointLoad(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MiniMaxH3SegmentCheckpointLoad", category="MiniMax H3/Internal", is_dev_only=True,
            inputs=[io.String.Input("checkpoint"), io.String.Input("compatibility_key"),
                    io.Int.Input("completed", default=0, min=0),
                    io.String.Input("save_directory", default="")],
            outputs=[io.Latent.Output(), io.Image.Output(), io.Image.Output(), io.Audio.Output()])

    @classmethod
    def execute(cls, checkpoint, compatibility_key, completed=0, save_directory=""):
        data = load(checkpoint, compatibility_key, root(save_directory))
        if completed and data["completed"] != completed:
            raise ValueError("Checkpoint changed since graph expansion")
        state = data["state"]
        return io.NodeOutput(*(state[k] for k in ("previous_latent", "previous_images", "merged_images", "merged_audio")))


class MiniMaxH3SegmentCheckpointSave(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MiniMaxH3SegmentCheckpointSave", category="MiniMax H3/Internal", is_dev_only=True,
            inputs=[io.Latent.Input("sampled_latent"), io.Image.Input("images"),
                    io.Image.Input("merged_images"), io.Audio.Input("merged_audio"),
                    io.Custom("MINIMAX_H3_FINITE_SEGMENT_PLAN").Input("finite_plan"),
                    io.Int.Input("completed", force_input=True), io.String.Input("run"),
                    io.String.Input("compatibility_key"), io.String.Input("save_directory", default="")],
            outputs=[io.Latent.Output(), io.Image.Output(), io.Image.Output(), io.Audio.Output()])

    @classmethod
    def execute(cls, sampled_latent, images, merged_images, merged_audio, finite_plan, completed, run, compatibility_key, save_directory=""):
        from fractions import Fraction
        from comfy_api.latest._input_impl.video_types import VideoFromComponents
        from comfy_api.latest._util import VideoComponents
        from .minimax_h3_finite_segments import (_finite_locked_audio_asset, _finite_video_audio_muted,
            _finite_plan_for_segment, _locked_audio_interval, _silent_audio_interval, H3_FPS)
        number = int(completed)
        count = int(finite_plan["segment_count"])
        if not 1 <= number <= count:
            raise ValueError("Invalid checkpoint segment number")
        overlap = int(finite_plan.get("segment_overlaps", [finite_plan["overlap_frames"]] * count)[number - 1]) if number > 1 else 0
        total = int(merged_images.shape[0])
        unique_frames = int(images.shape[0]) - overlap
        start = total - unique_frames
        first = _finite_plan_for_segment(finite_plan, 1)
        if _finite_locked_audio_asset(finite_plan) is not None:
            merged_audio = _locked_audio_interval(first, output_frames=total)
        elif _finite_video_audio_muted(finite_plan):
            merged_audio = _silent_audio_interval(first, output_frames=total)
        # Checkpoint stores the untrimmed accumulation, exactly as continuation
        # expects. The last playable contribution excludes source tail padding.
        end = total
        if number == count and finite_plan.get("target_output_frames"):
            end = min(end, int(finite_plan["target_output_frames"]))
        video_images = merged_images[start:end]
        rate = int(merged_audio["sample_rate"])
        video_audio = dict(merged_audio, waveform=merged_audio["waveform"][..., round(start / H3_FPS * rate):round(end / H3_FPS * rate)])
        checkpoint_root = root(save_directory, writable=True)
        destination = safe_path(f"{run}/segment_{number:03d}.pt", checkpoint_root)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise ValueError("Refusing to overwrite a completed checkpoint")
        video_path = destination.with_suffix(".mp4")
        token = uuid.uuid4().hex
        temp_video = destination.with_name(f".{destination.stem}.{token}.tmp.mp4")
        temp_state = destination.with_name(f".{destination.stem}.{token}.tmp.pt")
        try:
            VideoFromComponents(VideoComponents(images=video_images, audio=video_audio, frame_rate=Fraction(H3_FPS))).save_to(str(temp_video), crf=18)
            _sync(temp_video)
            state = {"previous_latent": sampled_latent, "previous_images": images,
                     "merged_images": merged_images, "merged_audio": merged_audio}
            payload = {"format": FORMAT, "completed": number, "compatibility": compatibility_key,
                       "video": video_path.name, "state": encode(state)}
            with open(temp_state, "wb") as stream:
                torch.save(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_video, video_path)
            os.replace(temp_state, destination)
        finally:
            temp_video.unlink(missing_ok=True)
            temp_state.unlink(missing_ok=True)
        print(f"[H3 checkpoint] committed {destination.as_posix()}")
        return io.NodeOutput(sampled_latent, images, merged_images, merged_audio)
