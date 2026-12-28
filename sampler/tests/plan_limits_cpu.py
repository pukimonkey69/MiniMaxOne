"""CPU check for plan limits. Run with ComfyUI's Python -B and the ComfyUI root as argv[1]."""
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parents[3])]
sys.argv[:] = [sys.argv[0], '--cpu']
import comfy.cli_args
comfy.cli_args.args.cpu = True
import torch
import nodes
from aiohttp import web
from server import PromptServer
PromptServer.instance = SimpleNamespace(routes=web.RouteTableDef())
import MiniMaxOne
from MiniMaxOne.planner import prompt_injector
from MiniMaxOne.sampler import ref_inventory, seedseek


def rejects(call, text):
    try:
        call()
    except ValueError as exc:
        assert text in str(exc), exc
    else:
        raise AssertionError(text)


def frames_plan(value):
    return {'segment_count': 1, 'source_plan': {'frame_reference': (torch.full((1, 2, 2, 3), value), True, None)}}


# Connected images take part in the SeedSeek key.
key = seedseek.compatibility(frames_plan(.25), seed=1)
assert key == seedseek.compatibility(frames_plan(.25), seed=1) != seedseek.compatibility(frames_plan(.5), seed=1)

# The connected picture counts toward the nine-image limit.
library = SimpleNamespace(selected=lambda value, n: [dict(path=str(i), legacy=False) for i in range(value['n'])],
                          file_stamp=lambda item: item['path'])
assert len(ref_inventory.manifests(library, {'version': 2, 'n': 8}, frames_plan(.5))[1]['items']) == 8
rejects(lambda: ref_inventory.manifests(library, {'version': 2, 'n': 9}, frames_plan(.5)), 'exceed 9')
assert len(ref_inventory.manifests(library, {'version': 2, 'n': 9}, {'segment_count': 1})[1]['items']) == 9

# More than 12 windows fail with an actionable message.
windows = [dict(startFrame=56*i, endFrame=56*(i+1), prompt='p') for i in range(13)]
timeline = {'segmentConfig': {'mode': 'timeline', 'count': 13, 'activeIndex': 0, 'segments': windows}}
classes = MiniMaxOne.NODE_CLASS_MAPPINGS
plan = classes['MiniMaxH3TimelinePlanner'].execute(64, 64, 2., json.dumps(timeline)).result[2]
with patch.dict(nodes.NODE_CLASS_MAPPINGS, {**classes, 'CreateVideo': object}):
    rejects(lambda: classes['MiniMaxOneSuperSampler'].execute(
        'model', clip='c', vae='v', audio_vae='a', finite_plan=plan, sigmas=torch.linspace(1, 0, 9)), 'at most 12')

# A damaged preset library is reported, left alone, and keeps the node registered.
with tempfile.TemporaryDirectory() as temp, patch.object(prompt_injector, 'PROMPT_DIR', Path(temp).resolve()):
    path = Path(temp) / 'presets.json'
    for body in ('{"a": {"na', '[]', '{"a": {"prompt": "x"}}'):
        path.write_text(body)
        assert prompt_injector.PromptInjector.INPUT_TYPES()['required']['preset'][0] == [prompt_injector.TYPED]
        rejects(prompt_injector._entries, 'damaged')
        assert path.read_text() == body
# Long clips must not repeat H3's first latent frame around the 3D upscaler's chunks.
from MiniMaxOne.planner.selflift_runtime import h3_upscaler
model = h3_upscaler.LatentResizer3D(in_channels=1, in_blocks=1, out_blocks=1, channels=32, temporal_every=1)
with patch.object(h3_upscaler.F, 'pad', wraps=h3_upscaler.F.pad) as pad, torch.no_grad():
    assert model(torch.randn(1, 1, 33, 2, 2), target_size=(33, 4, 4)).shape == (1, 1, 33, 4, 4)
assert pad.call_args.kwargs['mode'] == 'reflect'
print('PASS: SeedSeek image key, nine-image limit, 12-segment limit, damaged preset library, 3D upscaler padding')
