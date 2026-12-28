"""Per-window H3 keyframes and an optional in-process reference VAE cache."""
from collections import OrderedDict
import hashlib
from pathlib import PureWindowsPath
from threading import RLock
import weakref

import torch
import torch.nn.functional as F

FRAME_KEYS = ('fl2va', 'frame_reference')
FRAME_ONLY = 'FL2VA'
FRAME_AND_REFERENCE = 'First Frame + Reference'


def cache_budget(timeline):
    value = (timeline.get('one') or {}).get('cacheMB', 0)
    if type(value) not in (int, float) or not 0 <= value <= 4096 or int(value) != value:
        raise ValueError('Reference cacheMB must be an integer between 0 and 4096 (0 disables caching).')
    return int(value) * 1024 * 1024


def endpoints(timeline):
    """Yield validated options from the *original* windows, before finite-plan clipping."""
    windows = (timeline.get('segmentConfig') or {}).get('segments') or []
    for i, window in enumerate(windows):
        opts = (window.get('one') or {}) if isinstance(window, dict) else {}
        if not isinstance(opts, dict) or opts.get('fit', 'native') not in ('native', 'crop', 'pad'):
            raise ValueError(f'Segment {i+1}: FL2VA fit must be native, crop or pad.')
        for name in ('first', 'last'):
            src = opts.get(name)
            if src is None or src == '':
                continue
            if (not isinstance(src, str) or PureWindowsPath(src).anchor or ':' in src
                    or '..' in PureWindowsPath(src).parts or '\x00' in src):
                raise ValueError(f'Segment {i+1}: {name} must be a ComfyUI input-relative image path.')
        if i and opts.get('first') and isinstance(windows[i-1], dict):
            end, start = windows[i-1].get('endFrame'), window.get('startFrame')
            if isinstance(end, int) and isinstance(start, int) and end > start:
                raise ValueError(f'Segment {i+1}: set its incoming overlap to 0 before assigning a first frame. '
                                 'Continuation owns and trims the overlapping frames.')
        yield opts


def scope(result, source, number, count):
    if not any(key in source for key in FRAME_KEYS):
        return
    opts = next((v for i, v in enumerate(endpoints(source['timeline']), 1) if i == number), {})
    if 'frame_reference' in source:
        reference, opening, last = source['frame_reference']
        result['frame_reference'] = (reference, opening if number == 1 else False, last if number == count else None)
    else:
        first, last = source['fl2va']
        # Only the encoder decodes locally uploaded paths.
        result['fl2va'] = (opts.get('first') or (first if number == 1 else None),
                           opts.get('last') or (last if number == count else None))
    if opts.get('fit', 'native') != 'native':
        result['one_fit'] = opts['fit']


def loader_endpoints(payload, width, height):
    """Turn an Image Loader payload into planner endpoints. The reference stays whole."""
    image = payload['image']
    opening = fit_endpoint(image, width, height, payload['fit'], payload['crop_x'], payload['crop_y'])
    if payload['image_use'] == FRAME_AND_REFERENCE:
        # A truthy tuple, because consumers test `if opening` and hash the plan by content.
        return image, (opening,), None
    return opening, None


def fit_endpoint(image, width, height, fit, crop_x=0.5, crop_y=0.5):
    """Preserve native first/last behavior unless explicitly overridden. Input is BHWC."""
    if image is None or fit == 'native':
        return image
    if fit not in ('crop', 'pad', 'stretch'):
        raise ValueError('Unsupported FL2VA fit mode')
    src_h, src_w = image.shape[1:3]
    pixels = image[:1, :, :, :3].movedim(-1, 1)
    if fit == 'crop':
        # Crop first so extreme source ratios never allocate an oversized intermediate.
        w = min(src_w, max(1, round(src_h * width / height)))
        h = min(src_h, max(1, round(src_w * height / width)))
        x, y = int((src_w - w) * crop_x), int((src_h - h) * crop_y)
        pixels = pixels[:, :, y:y+h, x:x+w]
        w, h = width, height
    elif fit == 'stretch':
        w, h = width, height
    else:
        scale = min(width / src_w, height / src_h)
        w, h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
    if pixels.shape[2:] != (h, w):
        pixels = F.interpolate(pixels.float(), size=(h, w), mode='bicubic', align_corners=False,
                               antialias=True).clamp_(0, 1).to(image.dtype)
    if (w, h) != (width, height):
        x, y = (width - w) // 2, (height - h) // 2
        pixels = F.pad(pixels, (x, width - w - x, y, height - h - y))
    return pixels.movedim(1, -1)


def fingerprint(timeline, image_path, media_path):
    paths = {}
    for opts in endpoints(timeline):
        for name in ('first', 'last'):
            src = opts.get(name)
            if src:
                paths[src] = image_path(src)
    if cache_budget(timeline):
        # Comfy's node cache otherwise skips the encoder entirely on an in-place replacement.
        for group in ('images', 'audios', 'videoClips'):
            for row in timeline.get(group) or []:
                if isinstance(row, dict) and row.get('file'):
                    paths[row['file']] = media_path(row['file'])
    stamps = []
    for src, path in sorted(paths.items()):
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        stamps.append((src, digest.hexdigest()))
    return tuple(stamps)


def _content(tensor):
    digest = hashlib.sha256()
    # Avoid a second contiguous copy of an entire decoded movie. The resolved post-fit
    # pixels (or post-resampling waveform), not source names or sampled frames, are hashed.
    for slab in tensor.detach().unbind(0):
        raw = slab.contiguous().cpu().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw))
    return (tuple(tensor.shape), str(tensor.dtype), str(tensor.device), digest.digest())


def _encoder_key(vae):
    patcher = getattr(vae, 'patcher', None)
    return (id(vae), id(getattr(vae, 'first_stage_model', None)), id(patcher),
            str(getattr(patcher, 'patches_uuid', None)), str(getattr(vae, 'vae_dtype', None)),
            str(getattr(vae, 'device', None)), str(getattr(vae, 'output_device', None)),
            str(getattr(vae, 'audio_sample_rate', None)))


class ReferenceCache:
    """Process-wide LRU. Never holds a VAE, a device tensor or a conditioning graph."""
    def __init__(self):
        self._lock = RLock()
        self._entries = OrderedDict()
        self._size = self._limit = self._epoch = 0

    def _evict(self, required=0):
        while self._entries and (self._size + required > self._limit or
                                 (required and len(self._entries) >= 512)):
            _, (_, _, stored) = self._entries.popitem(last=False)
            self._size -= stored.nbytes

    def configure(self, budget):
        with self._lock:
            if self._limit != budget:
                self._epoch += 1
                self._limit = budget
                self._evict()
            return self._epoch

    def encode(self, vae, tensor, epoch):
        try:
            owner = weakref.ref(vae)
        except TypeError:
            return vae.encode(tensor)
        key = (_encoder_key(vae), _content(tensor))
        with self._lock:
            entry = self._entries.get(key) if epoch == self._epoch else None
            if entry is not None and entry[0]() is vae:
                self._entries.move_to_end(key)
                return entry[2].to(device=entry[1], copy=True)
        value = vae.encode(tensor)
        if not isinstance(value, torch.Tensor) or value.requires_grad or not value.numel():
            return value
        with self._lock:
            if epoch != self._epoch or value.nbytes > self._limit or key[0] != _encoder_key(vae):
                return value
            old = self._entries.pop(key, None)
            if old:
                self._size -= old[2].nbytes
            self._evict(value.nbytes)
            stored = value.detach().to(device='cpu', copy=True, memory_format=torch.contiguous_format)
            self._entries[key] = (owner, value.device, stored)
            self._size += stored.nbytes
        return value


REFERENCE_CACHE = ReferenceCache()


class _CachedVAE:
    def __init__(self, vae, epoch):
        self._vae, self._epoch = vae, epoch

    def __getattr__(self, name):
        return getattr(self._vae, name)

    def encode(self, pixels):
        return REFERENCE_CACHE.encode(self._vae, pixels, self._epoch)


def cached_vae(vae, cacheMB=0):
    """Lab Create adapter. Preserve VAE attributes and cache only its encode operation."""
    return reference_encoders({'one': {'cacheMB': cacheMB}}, vae, None)[0]


def reference_encoders(timeline, vae, audio_vae):
    budget = cache_budget(timeline)
    epoch = REFERENCE_CACHE.configure(budget)
    if not budget:
        return vae, audio_vae
    return tuple(_CachedVAE(v, epoch) if v is not None else None for v in (vae, audio_vae))
