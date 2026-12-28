"""SeedSeek's process-local latent receipts and ComfyUI temp video output."""
import hashlib
import json
import logging
import re
import tempfile
import time
from pathlib import Path
from threading import RLock
from uuid import uuid4

import folder_paths
import torch
from comfy_api.latest import Types, io, ui

from .nodes import CATEGORY, dependencies

CAPTURE_ID = "MiniMaxOneSeedSeekCaptureLatent"
REPLAY_ID = "MiniMaxOneSeedSeekReplayLatent"
PREVIEW_ID = "MiniMaxOneSeedSeekPreview"
PREVIEW_FOLDER = "minimax_one_seedseek"
TTL_SECONDS = 60 * 60
_TOKEN = re.compile(r"[0-9a-f]{32}")
_COMPATIBILITY = re.compile(r"[0-9a-f]{64}")
_LOG = logging.getLogger(__name__)
_lock = RLock()
_store = None
_candidates = {}


def validate_token(token):
    if not isinstance(token, str) or _TOKEN.fullmatch(token) is None:
        raise ValueError("SeedSeek tokens must be exactly 32 lowercase hexadecimal characters.")


def _tensor_digest(value):
    # First Frame + Reference plans carry their connected images as tensors.
    if not torch.is_tensor(value):
        raise TypeError(f"Unsupported SeedSeek plan value: {type(value).__name__}")
    raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return [str(value.dtype), list(value.shape), hashlib.sha256(raw).hexdigest()]


def compatibility(finite, **settings):
    # Unlike timeline resume checkpoints, a candidate must match the actual
    # prompt and seed. The browser additionally compares upstream API inputs.
    packed = json.dumps([1, finite, settings], sort_keys=True, allow_nan=False,
                        separators=(",", ":"), ensure_ascii=True, default=_tensor_digest)
    return hashlib.sha256(packed.encode("ascii")).hexdigest()


def opening_plan(finite, finite_module):
    first = finite_module._finite_plan_for_segment(finite, 1)
    length = int(first["length"])
    frames = min(length, int(finite.get("target_output_frames") or length))
    opening = dict(finite, segment_count=1, segment_plans=[first],
                   prompts=finite["prompts"][:1], segment_lengths=[length],
                   target_output_frames=frames, trim_tail_frames=length - frames)
    if "segment_overlaps" in finite:
        opening["segment_overlaps"] = finite["segment_overlaps"][:1]
    # Finite sampling chooses its fixed-audio policy globally. Don't audition
    # a different stochastic process if a legacy/custom plan changes policy
    # when shortened (e.g. a muted source only on a later segment).
    for policy in (finite_module._finite_locked_audio_asset, finite_module._finite_video_audio_muted):
        if policy(opening) != policy(finite):
            raise ValueError("SeedSeek cannot isolate the opening without changing the plan's fixed-audio policy.")
    return opening


def _safe_temp_child(name):
    root = Path(folder_paths.get_temp_directory()).resolve()
    child = root / name
    if child.resolve() != child:
        raise ValueError("SeedSeek temp directory must not be a redirected path.")
    child.mkdir(parents=True, exist_ok=True)
    return child


def _unlink(path):
    try:
        path.unlink(missing_ok=True)
    except OSError:
        _LOG.warning("Could not remove an expired or incomplete SeedSeek file", exc_info=True)


def _prune():
    now = time.monotonic()
    for token, (path, expires, _, _) in list(_candidates.items()):
        if now >= expires:
            _unlink(path)
            del _candidates[token]


def check_capture(token):
    validate_token(token)
    with _lock:
        _prune()
        if token in _candidates:
            raise ValueError("SeedSeek capture token already exists; request a new token.")


def _find(token, key, seed):
    validate_token(token)
    _prune()
    entry = _candidates.get(token)
    if entry is None or not entry[0].is_file():
        raise ValueError("SeedSeek candidate is missing or expired; generate previews again.")
    path, _, captured_key, captured_seed = entry
    if captured_seed != seed:
        raise ValueError("SeedSeek candidate seed does not match the selected seed.")
    if captured_key != key:
        raise ValueError("SeedSeek candidate is incompatible with this plan or first-pass settings.")
    if path.resolve() != path or path.parent.resolve() != _store:
        raise ValueError("SeedSeek candidate path is invalid.")
    return path


def check_replay(token, key, seed):
    with _lock:
        _find(token, key, seed)


def _codec():
    # TimelineDirector Plus is already registered. Don't import a second pack
    # instance or forward its output/checkpoint path settings here.
    return dependencies(require_lab=False)[3].checkpoints


def _check_av(latent):
    samples = latent.get("samples") if isinstance(latent, dict) else None
    if not getattr(samples, "is_nested", False):
        raise ValueError("SeedSeek expects a paired H3 audio/video latent.")
    parts = samples.unbind()
    if len(parts) != 2 or not all(torch.is_tensor(part) and part.numel() for part in parts):
        raise ValueError("SeedSeek expects a paired H3 audio/video latent.")


def _save(token, key, seed, latent):
    global _store
    if not isinstance(key, str) or _COMPATIBILITY.fullmatch(key) is None:
        raise ValueError("Invalid SeedSeek compatibility key.")
    _check_av(latent)
    with _lock:
        check_capture(token)
        temp_root = Path(folder_paths.get_temp_directory()).resolve()
        temp_root.mkdir(parents=True, exist_ok=True)
        if _store is None or _store.parent != temp_root or not _store.exists():
            _store = Path(tempfile.mkdtemp(prefix="minimax_seedseek_latents_", dir=temp_root))
        if _store.resolve() != _store:
            raise ValueError("SeedSeek latent store must not be a redirected path.")
        path = _store / f"{uuid4().hex}.pt"
        with path.open("xb") as file:
            try:
                torch.save(_codec().encode(latent), file)
            except BaseException:
                file.close()
                _unlink(path)
                raise
        _candidates[token] = (path, time.monotonic() + TTL_SECONDS, key, seed)


def _load(token, key, seed):
    with _lock:
        path = _find(token, key, seed)
        with path.open("rb") as file:
            latent = _codec().decode(torch.load(file, weights_only=True, map_location="cpu"))
    _check_av(latent)
    return latent


def _receipt_inputs():
    return [io.String.Input("token", force_input=True), io.String.Input("key", force_input=True),
            io.Int.Input("seed", min=0, max=0xFFFFFFFFFFFFFFFF, force_input=True)]


class MiniMaxOneSeedSeekCaptureLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=CAPTURE_ID, category=CATEGORY, is_dev_only=True,
                         inputs=[io.Latent.Input("latent"), *_receipt_inputs()], outputs=[io.Latent.Output()])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, latent, token, key, seed):
        _save(token, key, seed, latent)
        return io.NodeOutput(latent)


class MiniMaxOneSeedSeekReplayLatent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=REPLAY_ID, category=CATEGORY, is_dev_only=True,
                         inputs=_receipt_inputs(), outputs=[io.Latent.Output()])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")  # Never let a cached restore bypass expiry.

    @classmethod
    def execute(cls, token, key, seed):
        return io.NodeOutput(_load(token, key, seed))


class MiniMaxOneSeedSeekPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=PREVIEW_ID, display_name="MiniMax One · SeedSeek Preview", category=CATEGORY,
                         is_output_node=True, inputs=[io.Video.Input("video")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, video):
        folder = _safe_temp_child(PREVIEW_FOLDER)
        cutoff = time.time() - TTL_SECONDS
        for path in folder.glob("seedseek_*.mp4"):
            if _TOKEN.fullmatch(path.stem.removeprefix("seedseek_")) and not path.is_symlink():
                try:
                    if path.stat().st_mtime <= cutoff:
                        _unlink(path)
                except FileNotFoundError:
                    pass
        filename = f"seedseek_{uuid4().hex}.mp4"
        path = folder / filename
        try:
            video.save_to(str(path), format=Types.VideoContainer("mp4"), codec=Types.VideoCodec("h264"), crf=18)
        except BaseException:
            _unlink(path)
            raise
        return io.NodeOutput(ui=ui.PreviewVideo([ui.SavedResult(filename, PREVIEW_FOLDER, io.FolderType.temp)]))


NODE_CLASS_MAPPINGS = {CAPTURE_ID: MiniMaxOneSeedSeekCaptureLatent, REPLAY_ID: MiniMaxOneSeedSeekReplayLatent,
                       PREVIEW_ID: MiniMaxOneSeedSeekPreview}
