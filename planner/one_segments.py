"""Parse the optional MiniMax One extension without altering legacy plans."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import folder_paths


@dataclass(frozen=True)
class Settings:
    seed: int
    inherited: bool
    locked: bool
    loras: tuple[tuple[str, float], ...]


def controls(finite):
    timeline = (finite.get('source_plan') or {}).get('timeline') or {}
    one = timeline.get('one', {})
    if not isinstance(one, dict):
        raise ValueError('MiniMax One: timeline.one must be an object')
    segments = (timeline.get('segmentConfig') or {}).get('segments') or []
    return one, segments


def _loras(entries, label, available):
    if not isinstance(entries, list):
        raise ValueError(f'{label}: loras must be a list')
    for entry in entries:
        if not isinstance(entry, dict) or type(entry.get('enabled', True)) is not bool:
            raise ValueError(f'{label}: invalid LoRA entry or enabled flag')
        if not entry.get('enabled', True):
            continue
        name = entry.get('name')
        strength = entry.get('strength', 1.0)
        if type(strength) not in (int, float) or not -100 <= strength <= 100 or not math.isfinite(strength):
            raise ValueError(f'{label}: LoRA strength must be a finite number between -100 and 100')
        if not strength:
            continue
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f'{label}: choose a LoRA file or disable the empty row')
        # Only names from Comfy's catalog. Never forward an arbitrary path.
        if not available:
            available.update({n.replace('\\', '/'): n for n in folder_paths.get_filename_list('loras')})
        canonical = available.get(name.replace('\\', '/'))
        if canonical is None:
            raise ValueError(f'{label}: LoRA {name!r} is missing from the ComfyUI LoRA catalog')
        yield canonical, float(strength)


def settings(finite, seed):
    one, segments = controls(finite)
    available = {}
    shared = tuple(_loras(one.get('loras', []), 'Global', available))
    result = []
    for index in range(int(finite['segment_count'])):
        segment = segments[index] if index < len(segments) else {}
        row = segment.get('one', {}) if isinstance(segment, dict) else {}
        label = f'Seg {index + 1}'
        if not isinstance(row, dict) or type(row.get('locked', False)) is not bool:
            raise ValueError(f'{label}: invalid MiniMax One settings or lock flag')
        raw = row.get('seed', '')
        if not isinstance(raw, str) or (raw and (not re.fullmatch(r'[0-9]{1,20}', raw) or int(raw) >= 2**64)):
            raise ValueError(f'{label}: seed must be blank or an unsigned 64-bit decimal string')
        local = tuple(_loras(row.get('loras', []), label, available))
        result.append(Settings(int(raw or seed), raw == '', row.get('locked', False), shared + local))
    return result
