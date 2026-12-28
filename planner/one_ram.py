"""Process-local, bounded AV latent checkpoints for the Super Sampler.

This runs after the adapter's graph rewrites. Keep sample_N output 0 as the
public edge, so decoding, continuity, overlap trimming and final output are
identical for fresh and restored segments. Never store decoded video or models.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import logging
import os
import re
from threading import RLock
from uuid import uuid4
import weakref

import folder_paths
import torch
from comfy.nested_tensor import NestedTensor
from comfy_api.latest import io
from comfy_execution.graph_utils import is_link

from . import one_segments
from .minimax_h3_timeline_director import _endpoint_path, _safe_input_path

_CAPTURE = 'MiniMaxOneRAMCapture'
_RESTORE = 'MiniMaxOneRAMRestore'
_GIB = 1024 ** 3
_MAX_BYTES = 16 * _GIB
_MAX_ITEMS = 128
_LOCK = RLock()
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Record:
    token: str
    key: str
    size: int
    latent: dict
    reference_map: str
    final_prompt: str
    seed: int


# (planner cacheId, sampler node ID, 1-based segment) -> most recent take
_records = OrderedDict()


def clear_ram_checkpoints(cache_id=None):
    with _LOCK:
        targets = [k for k in _records if cache_id is None or k[0] == cache_id]
        for k in targets:
            del _records[k]
        return len(targets)


def _size(x):
    if isinstance(x, NestedTensor) or (torch.is_tensor(x) and x.is_nested):
        return 128 + sum(_size(t) for t in x.unbind())
    if torch.is_tensor(x):
        return 128 + x.numel() * x.element_size()
    if isinstance(x, dict):
        return 128 + sum(_size(k) + _size(v) for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return 128 + sum(_size(t) for t in x)
    if isinstance(x, str):
        return 64 + 4 * len(x)
    if x is None or type(x) in (float, int, bool):
        return 64
    raise ValueError(f'Unsupported latent metadata: {type(x).__name__}')


def _copy_cpu(x):
    if isinstance(x, NestedTensor):
        return NestedTensor([_copy_cpu(t) for t in x.unbind()])
    if torch.is_tensor(x):
        if x.is_nested:
            return torch.nested.nested_tensor([_copy_cpu(t) for t in x.unbind()], device='cpu')
        # copy=True isolates later decoder/in-place edits, including CPU views.
        return x.detach().to(device='cpu', copy=True, memory_format=torch.contiguous_format)
    if isinstance(x, dict):
        return {k: _copy_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_copy_cpu(t) for t in x)
    return x


def _make_room(limit, size=0, protected=()):
    total = sum(v.size for v in _records.values())
    for key in list(_records):
        if total + size <= limit and len(_records) + int(bool(size)) <= _MAX_ITEMS:
            return True
        if _records[key].token not in protected:
            total -= _records.pop(key).size
    return total + size <= limit and len(_records) + int(bool(size)) <= _MAX_ITEMS


def _store(ticket, latent, reference_map, final_prompt):
    planner, node, number, key, limit, seed, protected = json.loads(ticket)
    if not (isinstance(planner, str) and isinstance(node, str) and type(number) is int
            and isinstance(key, str) and type(limit) is int and 0 < limit <= _MAX_BYTES
            and isinstance(protected, list) and len(ticket) <= 8192):
        raise ValueError('Invalid RAM checkpoint receipt')
    slot = (planner, node, number)
    with _LOCK:
        # An unsuccessful refresh must not leave the previous version selectable.
        _records.pop(slot, None)
        size = _size((latent, reference_map, final_prompt)) + 1024
        if size > limit or not _make_room(limit, size, protected):
            _LOG.warning('MiniMax One: no room for Seg %s in RAM cache; continuing without saving it', number)
            return
        _records[slot] = _Record(uuid4().hex, key, size, _copy_cpu(latent), reference_map, final_prompt, seed)


def _load(token):
    with _LOCK:
        for slot, entry in _records.items():
            if entry.token == token:
                _records.move_to_end(slot)
                return _copy_cpu(entry.latent), entry.reference_map, entry.final_prompt
    raise ValueError('MiniMax One RAM checkpoint expired or was evicted. Unlock and render all segments again.')


class _Capture(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=_CAPTURE, category='MiniMaxOne/internal', is_dev_only=True,
                         inputs=[io.Latent.Input('latent'), io.String.Input('ticket', force_input=True),
                                 io.String.Input('reference_map', force_input=True),
                                 io.String.Input('final_prompt', force_input=True)], outputs=[io.Latent.Output()])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float('nan')

    @classmethod
    def execute(cls, latent, ticket, reference_map, final_prompt):
        try:
            _store(ticket, latent, reference_map, final_prompt)
        except (ValueError, TypeError, MemoryError, RuntimeError) as exc:
            _LOG.warning('MiniMax One: RAM capture skipped: %s', exc)
        return io.NodeOutput(latent)


class _Restore(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=_RESTORE, category='MiniMaxOne/internal', is_dev_only=True,
                         inputs=[io.String.Input('token', force_input=True)],
                         outputs=[io.Latent.Output(), io.String.Output(), io.String.Output()])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float('nan')

    @classmethod
    def execute(cls, token):
        return io.NodeOutput(*_load(token))


RAM_NODES = {_CAPTURE: _Capture, _RESTORE: _Restore}


_identities = {}


def _identity(obj):
    """Never keep a model alive or accept a recycled Python address."""
    address = id(obj)
    with _LOCK:
        previous = _identities.get(address)
        if previous is not None and previous[0]() is obj:
            return previous[1]
        token = uuid4().hex
        def expire(ref):
            with _LOCK:
                current = _identities.get(address)
                if current is not None and current[0] is ref:
                    del _identities[address]
        try:
            _identities[address] = (weakref.ref(obj, expire), token)
        except TypeError:
            # Untrackable external components must fail closed on reuse.
            pass
        return token


def _signature(x):
    if isinstance(x, dict):
        return {str(k): _signature(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [_signature(v) for v in x]
    if torch.is_tensor(x):
        # Covers schedule values and FL2VA endpoints without retaining them.
        raw = x.detach().to('cpu').contiguous().reshape(-1).view(torch.uint8).numpy()
        return [str(x.dtype), list(x.shape), hashlib.sha256(raw).hexdigest()]
    if x is None or type(x) in (int, str, float, bool):
        return x
    # Preview wrappers clone ModelPatcher but preserve its base and patch UUID.
    if hasattr(x, 'patches_uuid') and hasattr(x, 'model'):
        return [_identity(x.model), str(x.patches_uuid)]
    return [type(x).__qualname__, _identity(x)]


def _hash(obj):
    packed = json.dumps(_signature(obj), sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(packed.encode()).hexdigest()


def _stamp(path):
    stat = os.stat(path)
    return (str(path), stat.st_size, stat.st_mtime_ns)


def _compatibility(finite, i, row, plan, shared, inventory):
    # Exclude mutable timeline selection/other segments and cache instructions.
    # Hash actual resolved per-window materials, geometry and prompt instead.
    timeline = dict(plan['timeline'])
    for key in ('one', 'segmentConfig', 'globalPrompt', 'refInventory'):
        timeline.pop(key, None)
    # The per-window adapter manifest already excludes unrelated characters,
    # disabled images and other segments. Never hash UI-only cache settings.
    if inventory:
        timeline['refInventory'] = {k: v for k, v in inventory.items() if k != 'cacheMB'}
    files = [_stamp(_safe_input_path(v['file'])) for key in ('images', 'audios', 'videoClips')
             for v in timeline.get(key, []) if v.get('file')]
    loras = [(_stamp(folder_paths.get_full_path_or_raise('loras', name)), strength)
             for name, strength in row.loras]
    # For inherited seeds, restoring means keeping the previous take's seed,
    # not silently changing it when Comfy randomises the global seed on queue.
    endpoints = [_stamp(_endpoint_path(x)) if isinstance(x, str) else x for x in plan.get('fl2va', ())]
    if 'frame_reference' in plan:
        endpoints = ['frame_reference', *plan['frame_reference']]
    return _hash([shared, timeline, endpoints, plan.get('one_fit', 'native'), plan['width'], plan['height'], plan['length'],
                  finite['prompts'][i], files, loras, None if row.inherited else row.seed,
                  finite['segment_overlaps'][i] if 'segment_overlaps' in finite else finite['overlap_frames']])


def _rewire(graph, prefix, number, ticket, restored):
    sample = prefix + f'sample_{number}'
    encoder = prefix + f'encode_{number}'
    if restored:
        graph[sample] = {'class_type': _RESTORE, 'inputs': {'token': restored.token}}
        # The adapter's diagnostics must describe the original take, not force
        # an unnecessary CLIP run or show references from the edited plan.
        for node in graph.values():
            for k, edge in node['inputs'].items():
                if is_link(edge) and edge[0] == encoder and edge[1] in (4, 5):
                    node['inputs'][k] = [sample, edge[1] - 3]
    else:
        actual = prefix + f'one_ram_sampled_{number}'
        if actual in graph:
            raise RuntimeError('RAM checkpoint graph node collision')
        graph[actual] = graph[sample]
        graph[sample] = {'class_type': _CAPTURE, 'inputs': {
            'ticket': ticket, 'latent': [actual, 0], 'reference_map': [encoder, 4], 'final_prompt': [encoder, 5]}}


def _prune(graph, results):
    # Super Sampler adds the Finished Video output outside the results list.
    todo = [e[0] for e in results if is_link(e)]
    todo.extend(k for k, n in graph.items() if n['class_type'] == 'CreateVideo')
    keep = set()
    while todo:
        node = todo.pop()
        if node not in graph or node in keep:
            continue
        keep.add(node)
        todo.extend(e[0] for e in graph[node]['inputs'].values() if is_link(e))
    for k in graph.keys() - keep:
        del graph[k]


def apply_ram_checkpoints(graph, results, finite, *, seed, context, supported):
    one, segments = one_segments.controls(finite)
    if not one and not any(isinstance(v, dict) and v.get('one') for v in segments):
        return
    rows = one_segments.settings(finite, seed)
    scope = one.get('regen', 'all')
    selected = one.get('regenIndex', 0)
    if scope not in ('all', 'selected', 'from'):
        raise ValueError('MiniMax One: unknown regeneration scope')
    if scope != 'all' and (type(selected) is not int or not 0 <= selected < len(rows)):
        raise ValueError('MiniMax One: select a valid regeneration segment')
    if scope == 'selected' and rows[selected].locked:
        raise ValueError('Unlock the selected segment before regenerating it')
    reuse = [r.locked or (scope == 'from' and i < selected) or (scope == 'selected' and i != selected)
             for i, r in enumerate(rows)]
    if not supported or one.get('cacheEnabled') is not True:
        if any(reuse) or scope != 'all':
            raise ValueError('Locks and partial regeneration require RAM caching in Single Pass or SelfLift, '
                             'without SeedSeek or raw segment export. Unlock and select all to render without cache.')
        if one.get('cacheEnabled') and isinstance(results[3], str):
            results[3] += ' RAM checkpoints unavailable in this mode.'
        return
    planner = one.get('cacheId')
    node_id = str(context['node_id'])
    if not isinstance(planner, str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,128}', planner):
        raise ValueError('RAM cache needs a stable cacheId. Reopen or refresh the planner.')
    gb = one.get('cacheGB', 4)
    if type(gb) not in (int, float) or not 1 <= gb <= 16:
        raise ValueError('RAM cache budget must be 1–16 GiB')
    limit = min(int(gb * _GIB), _MAX_BYTES)
    shared = _hash([context, finite.get('second_pass'),
                    finite.get('second_pass_model'), finite.get('second_pass_high_steps'),
                    finite.get('second_pass_sharpness')])
    prefixes = [k[:-len('sample_1')] for k in graph if k.endswith('.sample_1') or k == 'sample_1']
    if len(prefixes) != 1:
        raise RuntimeError('RAM checkpoint integration requires an unambiguous sample_1 node')
    prefix = prefixes[0]
    keys = []
    for i, row in enumerate(rows):
        sample = graph[prefix + f'sample_{i+1}']
        if sample['class_type'] not in ('SamplerCustomAdvanced', 'MiniMaxH3TimelineSelfLiftSampler'):
            raise RuntimeError('RAM checkpoint integration found an unsupported sampler graph')
        encoder = graph[prefix + f'encode_{i+1}']['inputs']
        pack = encoder.get('refmod')
        inventory = None
        if is_link(pack) and graph.get(pack[0], {}).get('class_type') == 'MiniMaxOneBuildRefInventory':
            inventory = json.loads(graph[pack[0]]['inputs']['manifest'])
        keys.append(_compatibility(finite, i, row, encoder['plan'], shared, inventory))
    restored = {}
    with _LOCK:
        for i, required in enumerate(reuse):
            if not required:
                continue
            slot = planner, node_id, i + 1
            entry = _records.get(slot)
            if not entry or entry.key != keys[i]:
                reason = 'missing or evicted' if not entry else 'incompatible with current inputs'
                raise ValueError(f'Seg {i+1} RAM checkpoint is {reason}. Unlock it and render all segments first.')
            restored[i] = entry
            _records.move_to_end(slot)
        protected = [v.token for v in restored.values()]
        if not _make_room(limit, protected=protected):
            raise ValueError('Required takes exceed the RAM budget. Raise it or unlock the segments.')
    for i, row in enumerate(rows):
        ticket = json.dumps([planner, node_id, i+1, keys[i], limit, row.seed, protected])
        _rewire(graph, prefix, i+1, ticket, restored.get(i))
    if restored:
        _prune(graph, results)
    summary = ', '.join(f'Seg {i+1} ' + (f'restored seed {restored[i].seed}' if i in restored else f'seed {r.seed}')
                        for i, r in enumerate(rows))
    results[3] = re.sub(r'^Sampled (\d+) timeline windows;', r'Assembled \1 timeline windows;', results[3])
    results[3] += f' RAM latent cache ({gb} GiB): {summary}.'
    if any(reuse[i] and not reuse[i-1] for i in range(1, len(rows))):
        results[3] += ' Check continuity where a newly sampled segment meets a retained take.'
