"""Run as a standalone script using ComfyUI's Python -B and the ComfyUI root as argv[1]."""
import json
import os
import sys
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
from MiniMaxOne.sampler import prefix_bridge as p, super_sampler as s
from MiniMaxOne.planner import minimax_h3_finite_segments as f, one_ram
from MiniMaxOne.prefixstream import nodes as ps
from MiniMaxOne.prefixstream.engine.continuation_state import SELFLIFT_CARRY_KEY, decode_state, encode_state
nodes.NODE_CLASS_MAPPINGS.update(MiniMaxOne.NODE_CLASS_MAPPINGS)
nodes.NODE_CLASS_MAPPINGS.setdefault('CreateVideo', object)
nodes.NODE_CLASS_MAPPINGS.setdefault('KSamplerSelect', s.KSamplerSelect)


class Model:
    def __init__(self):
        self.model_options = {}
        self.wrappers = []

    def clone(self):
        return Model()

    def add_wrapper_with_key(self, typ, key, wrapper):
        self.wrappers.append(key)


class Video:
    def __init__(self):
        self.calls = []

    def decode(self, x):
        self.calls.append(x.shape[2])
        return torch.zeros(1, (x.shape[2] - 2) // 5 * 17 + 5, 16, 16, 3)


class Audio:
    def decode(self, x):
        return torch.zeros(1, x.shape[-1] * 800, 2)


def sample():
    return ps.pack_av_latent(torch.randn(1, 16, 12, 8, 8), torch.randn(1, 8, 4, 65))


def plan(seams=(0, 5, 22)):
    count = len(seams)
    source = dict(type='MINIMAX_H3_TIMELINE_PLAN', width=256, height=256, timeline={}, length=39)
    return dict(type='minimax_h3_finite_segment_plan', source_plan=source, prompts=['a'] * count,
                segment_count=count, overlap_frames=0, segment_overlaps=list(seams), segment_lengths=[39] * count,
                mode='timeline_segments', target_output_frames=39*count-sum(seams),
                segment_plans=[dict(source, prompt_index=n+1) for n in range(count)])


model, clip, sampler, v, a = Model(), Model(), Model(), Video(), Audio()
def expand(finite=None, **kw):
    return s.MiniMaxOneSuperSampler.execute(model, clip, v, a, finite or plan(), sampler=sampler,
                                           sigmas=torch.tensor([1., .5, 0.]), **kw)


def by_type(out, typ):
    return [n['inputs'] for n in out.expand.values() if n['class_type'] == typ]


def reject(**kw):
    try:
        expand(**kw)
    except ValueError as exc:
        assert 'PrefixStream' in str(exc) or 'Clip Bin' in str(exc), exc
    else:
        raise AssertionError('unguarded option')


for cls in (p.PrefixContinue, p.PrefixDecode, s.MiniMaxOneSuperSampler):
    cls.GET_SCHEMA()
assert not torch.cuda.is_initialized()
first, second, third = sample(), sample(), sample()
for mode in ('Native', 'Fixed Shot', 'Dynamic Camera'):
    cond, latent, overlap, patched = p.PrefixContinue.execute(model, [[torch.zeros(1), {}]], second, first,
                                                           5, True, mode).result
    assert overlap == 5 and latent['minimax_prefix_frames'] == 5
    assert latent['minimax_global_origin_frame'] == 34
    if mode != 'Native':
        assert 'minimax_h3_anchor_sink' in patched.wrappers
    if mode == 'Fixed Shot':
        assert 'minimax_h3_keystone_outer' in patched.wrappers
    else:
        assert torch.equal(latent['samples'].unbind()[0][:, :, :2], first['samples'].unbind()[0][:, :, -2:])
ind = p.PrefixContinue.execute(model, [], second, first, 5, False, 'Native').result[1]
assert torch.equal(ind['samples'].unbind()[1], second['samples'].unbind()[1])
assert ind['noise_mask'].unbind()[1].min() == 1
images, sound = p.PrefixDecode.execute(v, a, '[0,5,22]', window_1=first, window_2=second, window_3=third).result
assert v.calls == [27] and len(images) == 90 and sound['waveform'].shape == (1, 2, 120000)
trimmed = f.MiniMaxH3FiniteOutputTrim.execute(images, sound, 85).result
assert len(trimmed[0]) == 85 and trimmed[1]['waveform'].shape[-1] == round(85 * 32000 / 24)
long_images, long_sound = p.PrefixDecode.execute(Video(), a, '[0,5,5,5,5,5]',
    **{f'window_{i}': first for i in range(1, 7)}).result
assert len(long_images) == 209 and long_sound['waveform'].shape[-1] == round(209 * 32000 / 24)
master = {'waveform': torch.ones(1, 2, 100), 'sample_rate': 32000}
images, sound = p.PrefixDecode.execute(v, None, '[0,0,22]', master=master, window_1=first, window_2=second, window_3=third).result
assert v.calls[-2:] == [12, 17] and sound is master and len(images) == 95
images, sound = p.PrefixDecode.execute(v, a, '[22]', parent=first, window_1=second).result
assert len(images) == 17 and sound['waveform'].shape[-1] == round(17 * 32000 / 24)
normal = expand()
assert len(by_type(normal, 'VAEDecode')) == 3 and not by_type(normal, p.APPLY)
opt = dict(prefixstream_decode=True, prefixstream_preset='Native')
full = expand(**opt)
assert not by_type(full, 'VAEDecode') and len(by_type(full, p.APPLY)) == 2
assert by_type(full, 'MiniMaxH3FiniteOutputTrim')[0]['images'][0].endswith('one_prefix_decode')
assert full.result[0][0].endswith('sample_3')
for target, master_type in [('_finite_locked_audio_asset', 'MiniMaxH3LockedAudioMaster'),
                            ('_finite_video_audio_muted', 'MiniMaxH3SilentAudioMaster')]:
    with patch.object(f, target, return_value={'file':'dummy'} if 'locked' in target else True):
        fixed = expand(**opt)
        assert fixed.expand[fixed.result[2][0]]['class_type'] == master_type
        assert by_type(fixed, p.DECODE)[0]['master'] == fixed.result[2]
        assert len(by_type(fixed, 'MiniMaxH3LockAudioLatent')) == 3
ctx = {'prev_latent':first}
branch = expand(plan((0,)), prefixstream_context=ctx, prefixstream_preset='Native')
assert by_type(branch, p.APPLY)[0]['previous_latent'] is first
assert by_type(branch, p.DECODE)[0]['parent'] is first and not by_type(branch, 'MiniMaxH3FiniteOutputTrim')
reject(prefixstream_context=ctx, **opt)
reject(prefixstream_context={'prev_latent': None}, **opt)
reject(finite=plan((0, 1)), **opt)
reject(sampling_mode=s.SELFLIFT, **opt)
reject(segment_save={'enabled':True}, **opt)
selflift = dict(sampling_mode=s.SELFLIFT, prefixstream_overlap=22)
root = expand(plan((0,)), prefixstream_context={'prev_latent':None}, **selflift)
assert by_type(root, 'MiniMaxH3TimelineSelfLiftSampler') and not by_type(root, p.DECODE)
try:
    expand(plan((0,)), prefixstream_context=ctx, **selflift)
except ValueError as exc:
    assert 'saved SelfLift low-resolution state' in str(exc), exc
else:
    raise AssertionError('accepted a legacy parent without a SelfLift carry')
carry = torch.randn(1, 16, 12, 4, 4, dtype=torch.float16)
tensors, meta = encode_state({SELFLIFT_CARRY_KEY: carry})
parent = dict(first, **decode_state(decode_state(tensors, meta), meta))
assert torch.equal(parent[SELFLIFT_CARRY_KEY], carry)
assert parent[SELFLIFT_CARRY_KEY].dtype == carry.dtype
selflift_branch = expand(plan((0,)), prefixstream_context={'prev_latent':parent}, **selflift)
continuation = by_type(selflift_branch, 'MiniMaxH3FiniteLatentContinuation')[0]
assert continuation['previous_latent'] is parent and continuation['clip_bin']
assert continuation['iteration'] == 1 and continuation['overlap_frames'] == 22
assert len(by_type(selflift_branch, 'MiniMaxH3TimelineSelfLiftSampler')) == 1
assert by_type(selflift_branch, p.DECODE)[0]['seams'] == '[22]' and not by_type(selflift_branch, p.APPLY)
reject(finite=plan((0,)), prefixstream_context={'prev_latent':parent, 'parent_end_frames':22}, **selflift)
ram = plan()
controls = ram['source_plan']['timeline']['one'] = dict(cacheEnabled=True, cacheId='prefixCPU')
output = expand(ram, prefixstream_preset='Native')
for entry in by_type(output, one_ram._CAPTURE):
    one_ram._store(entry['ticket'], sample(), 'map', 'prompt')
controls.update(regen='selected', regenIndex=1)
reuse = expand(ram, **opt)
assert len(by_type(reuse, one_ram._RESTORE)) == 2 and len(by_type(reuse, p.APPLY)) == 1
assert len(by_type(reuse, p.DECODE)) == 1
try:
    expand(ram, prefixstream_preset='Dynamic Camera')
except ValueError as exc:
    assert 'incompatible' in str(exc)
else:
    raise AssertionError('preset not hashed')


# First Frame + Reference: a continued clip drops only the opening guide.
class RefClip:
    def tokenize(self, prompt, **media):
        self.items = media['minimax_ref_items']

    def encode_from_tokens_scheduled(self, _):
        return [[torch.zeros(1), {}]]


class RefVae:
    def encode(self, image):
        return torch.full((1, 24, 1, image.shape[1] // 16, image.shape[2] // 16), image.mean().item())


classes = MiniMaxOne.NODE_CLASS_MAPPINGS
director = sys.modules[classes['MiniMaxH3TimelinePlanner'].__module__]
picture, ending = torch.full((1, 64, 64, 3), .25), torch.full((1, 64, 64, 3), .75)
timeline = {'globalPrompt': 'p', 'selection': {'start': 0, 'duration': 39/24}, 'images': [{'id': 'local', 'file': 'local.png'}]}
saved = ps.pack_av_latent(torch.randn(1, 24, 12, 4, 4), torch.randn(1, 32, 2, 65))
saved[SELFLIFT_CARRY_KEY] = torch.randn(1, 24, 12, 2, 2)


def frames_plan(use, last=ending, data=timeline, seconds=39/24):
    connected = classes['MiniMaxH3FL2VAFrames'].execute(picture, last, image_use=use).result[0]
    return classes['MiniMaxH3TimelinePlanner'].execute(64, 64, seconds, json.dumps(data), fl2va=connected).result[2]


def conditioning(out):
    """Run the encoder and the continuation the graph contains; return the final conditioning and the reference map."""
    inputs = dict(by_type(out, 'H3RefModSegmentsPlanEncoder')[0], clip=RefClip(), vae=RefVae(), audio_vae=object())
    encoded = classes['H3RefModSegmentsPlanEncoder'].execute(**inputs).result
    node = next(n for k, n in out.expand.items() if k.endswith('continue_1'))
    args = {**node['inputs'], 'positive': encoded[0], 'target_latent': encoded[1], 'model': model}
    with patch.object(f, 'install_drift_control_av_model', side_effect=lambda model, *a, **kw: model):
        positive, latent, *_ = nodes.NODE_CLASS_MAPPINGS[node['class_type']].execute(**args).result
    return positive[0][1], latent, encoded[4]


both = 'First Frame + Reference'
with patch.object(director, '_safe_input_path', return_value=Path('local.png')), \
        patch.object(director, '_load_image', return_value=torch.ones(1, 64, 64, 3)):
    for options in (dict(prefixstream_preset='Native'), dict(prefixstream_preset='Dynamic Camera'), selflift):
        for last in (ending, None):
            whole = frames_plan(both, last)
            runs = {'fresh': expand(whole, **options),
                    'continued': expand(whole, prefixstream_context={'prev_latent': saved}, **options)}
            assert whole['frame_reference'][1] is True  # the shared plan is not edited
            for name, out in runs.items():
                cond, latent, mapping = conditioning(out)
                fresh = name == 'fresh'
                assert by_type(out, 'H3RefModSegmentsPlanEncoder')[0]['plan']['frame_reference'][1] is fresh
                guides = [(k['resolved_frame_index'], round(k['latent'].mean().item(), 2)) for k in cond['minimax_keyframes']
                          if not k.get('_minimax_sink_anchor')] if cond.get('minimax_keyframes') else []
                assert guides == [(0, .25)] * fresh + [(38, .75)] * (last is not None), (options, name, guides)
                assert [round(r['latent'].mean().item(), 2) for r in cond['minimax_refs']] == [1., .25]
                assert '<Picture 2> = connected First Frame' in mapping and ('opening guide' in mapping) is fresh
                assert ('First Frame opening skipped' in out.result[3]) is not fresh
                assert latent.get('minimax_prefix_frames') == (None if fresh else 22)
                # 12 latent steps are the 39 planned frames, prefix included, so index 38 is the delivered ending.
                assert latent['samples'].unbind()[0].shape[2] == 12
    for options in (dict(prefixstream_preset='Native'), dict(prefixstream_preset='Off'), selflift):
        try:
            expand(frames_plan('FL2VA'), prefixstream_context={'prev_latent': saved}, **options)
        except ValueError as exc:
            assert 'Set Image Use to First Frame + Reference' in str(exc) and 'start a fresh clip' in str(exc), exc
        else:
            raise AssertionError('FL2VA continued a clip')
    two = dict(timeline, segmentConfig={'mode': 'timeline', 'count': 2, 'activeIndex': 0, 'segments': [
        {'startFrame': 0, 'endFrame': 39, 'images': ['local']}, {'startFrame': 34, 'endFrame': 73, 'images': ['local']}]})
    reject(finite=frames_plan(both, data=two, seconds=73/24), prefixstream_preset='Native')
    reject(finite=frames_plan(both), prefixstream_context={'prev_latent': saved})
assert not torch.cuda.is_initialized()
print('PASS: PrefixStream CPU masking, wrappers, combined decode, cuts, tree context, defaults, trim, locked/muted audio, guards, RAM, First Frame + Reference continuation')
