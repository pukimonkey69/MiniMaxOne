"""CPU check for the planner Clip Bin. Run with ComfyUI's Python -B and the ComfyUI root as argv[1]."""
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
import av
import torch
import comfy.ops
import folder_paths
import nodes
from aiohttp import web
from comfy.ldm.minimax.vae import MiniMaxH3VideoVAE
from server import PromptServer
PromptServer.instance = SimpleNamespace(routes=web.RouteTableDef(), send_sync=lambda *args: None)
import MiniMaxOne
from MiniMaxOne.prefixstream import nodes as ps
from MiniMaxOne.prefixstream.engine import clip_bin_manager as manager
from MiniMaxOne.prefixstream.engine.continuation_state import SELFLIFT_CARRY_KEY
from MiniMaxOne.prefixstream.pipeline import latent_stitcher as stitch
from MiniMaxOne.sampler import clip_bin, prefix_bridge, super_sampler as s

nodes.NODE_CLASS_MAPPINGS.update(MiniMaxOne.NODE_CLASS_MAPPINGS)
nodes.NODE_CLASS_MAPPINGS.setdefault('CreateVideo', object)
nodes.NODE_CLASS_MAPPINGS.setdefault('KSamplerSelect', s.KSamplerSelect)
torch.manual_seed(1)

# Decoding one chunk of the parent must give the same pixels as decoding all of it, with the real decoder class.
stage = MiniMaxH3VideoVAE(num_layers=1, encoder=False, operations=comfy.ops.disable_weight_init).eval()
for value in stage.parameters():
    torch.nn.init.normal_(value, std=.02)


class Vae:
    calls = []

    def decode(self, z):
        self.calls.append(z.shape[2])
        with torch.no_grad():
            return stage.decode(z).movedim(1, -1)


def latent(steps):
    return ps.pack_av_latent(torch.randn(1, 24, steps, 2, 2), torch.randn(1, 8, 4, round(((steps - 2) // 5 * 17 + 5) * 40 / 24)))


vae, parent, child = Vae(), latent(22), latent(17)
child['minimax_prefix_frames'] = 22
full, _, info = stitch.decode_single_clip_with_context(vae, child, prev_latent=parent)
full_steps = vae.calls[-1]
vae.first_stage_model = stage
short, _, trimmed = stitch.decode_single_clip_with_context(vae, child, prev_latent=parent)
assert info['used_prev_context'] and full_steps == 32 and vae.calls[-1] == 17, vae.calls
assert full.shape == short.shape and torch.allclose(full, short, atol=1e-5), (full - short).abs().max()


class Audio:
    def decode(self, x):
        return torch.sin(torch.arange(x.shape[-1] * 800) / 20)[None, :, None].expand(1, -1, 2)


def frames(path):
    with av.open(str(path)) as file:
        stream = file.streams.video[0]
        pictures = [frame.to_ndarray(format='rgb24') for frame in file.decode(stream)]
        return pictures, bool(file.streams.audio), int(stream.codec_context.colorspace)


with tempfile.TemporaryDirectory() as temp, patch.object(folder_paths, 'get_output_directory', return_value=temp), \
        patch.object(manager, 'get_base_bin_dir', return_value=os.path.join(temp, "it's a bin")):
    clip = latent(12)
    clip[SELFLIFT_CARRY_KEY] = torch.randn(1, 24, 12, 1, 1)
    saver = clip_bin.AutoSave()

    def save(settings, count, color, prefix=0):
        clip.pop('minimax_prefix_frames', None)
        if prefix:
            clip['minimax_prefix_frames'] = prefix
        context = clip_bin.pick(settings)
        pictures = torch.tensor(color).expand(count, 64, 96, 3)
        saver.save(clip, pictures, {'waveform': torch.zeros(1, 2, round(count / 24 * 32000) - 500), 'sample_rate': 32000},
                   'a prompt', {k: v for k, v in context.items() if k != 'prev_latent'})
        return manager.load_project_index('P')['clips'][0]

    settings = {'enabled': True, 'project_name': 'P', 'clip_selection': 'latest'}
    assert clip_bin.pick(settings)['prev_latent'] is None
    one = save(settings, 39, (.8, .1, .1))
    two = save(settings, 34, (.1, .8, .1), prefix=5)
    three = save(settings, 34, (.1, .1, .8), prefix=5)
    assert two['parent_clip_id'] == one['clip_id'] and three['parent_clip_id'] == two['clip_id'] and three['prompt'] == 'a prompt'
    pictures, sound, matrix = frames(Path(manager.get_clip_dir('P', one['clip_id'])) / 'video.mp4')
    assert len(pictures) == 39 and sound and matrix == 1  # short sound must not drop frames

    def join(end, start=''):
        out = clip_bin.JoinClips().join(json.dumps(dict(project='P', end_clip_id=end, start_clip_id=start)), 'MMH/Chain', Audio())
        return frames(out['result'][0]), out['result'][1]

    def near(picture, color):
        return abs(picture[32, 48].astype(float) / 255 - color).max() < .03

    (pictures, sound, _), report = join(three['clip_id'])
    assert len(pictures) == 107 and sound and 'copied' in report, report
    assert near(pictures[38], (.8, .1, .1)) and near(pictures[39], (.1, .8, .1)) and near(pictures[-1], (.1, .1, .8))
    assert len(join(three['clip_id'], two['clip_id'])[0][0]) == 68

    # A clip saved by an older version (BT.601, untagged) joins with correct colors, alone or mixed.
    import shutil, subprocess
    old = Path(manager.get_clip_dir('P', two['clip_id'])) / 'video.mp4'
    subprocess.run([shutil.which('ffmpeg'), '-y', '-v', 'error', '-f', 'rawvideo', '-s', '96x64', '-pix_fmt', 'rgb24', '-r', '24', '-i', '-',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(old)], check=True,
                   input=torch.tensor((.1, .8, .1)).mul(255).to(torch.uint8).expand(34, 64, 96, 3).contiguous().numpy().tobytes())
    (pictures, _, _), report = join(three['clip_id'])
    assert len(pictures) == 107 and 're-encoded' in report and near(pictures[50], (.1, .8, .1)), report
    (pictures, _, matrix), report = join(two['clip_id'], two['clip_id'])
    assert 'copied' in report and matrix in (5, 6) and near(pictures[5], (.1, .8, .1)), (report, matrix, pictures[5][32, 48])

    # A branch from the middle of a clip keeps only the part before the branch.
    index = manager.load_project_index('P')
    index['clips'][0]['parent_end_frames'] = 22
    manager.save_project_index('P', index)
    assert [keep for _, keep in clip_bin.saved_chain('P', three['clip_id'])] == [39, 17, 34]

    # Super Sampler takes the parent from the planner and stores the finished take.
    def expand(clip_settings, count=1, **kw):
        timeline = {'clipBin': clip_settings, 'segmentConfig': {'segments': [{'prompt': 'local'}]}}
        source = dict(type='MINIMAX_H3_TIMELINE_PLAN', width=256, height=256, timeline=timeline, length=39)
        plan = dict(type='minimax_h3_finite_segment_plan', source_plan=source, prompts=['a'] * count, segment_count=count,
                    overlap_frames=0, segment_overlaps=[0] * count, segment_lengths=[39] * count, mode='timeline_segments',
                    target_output_frames=39 * count, segment_plans=[dict(source, prompt_index=n + 1) for n in range(count)])
        return s.MiniMaxOneSuperSampler.execute('m', 'c', 'v', 'a', plan, sampler='s', sigmas=torch.tensor([1., .5, 0.]),
                                                **{'sampling_mode': s.SELFLIFT, 'prefixstream_overlap': 22, **kw})

    def saves(out):
        return [node['inputs'] for node in out.expand.values() if node['class_type'] == clip_bin.SAVE_ID]

    out = expand(settings)
    stored = saves(out)[0]
    assert stored['prompt'] == 'local' and stored['clip_context']['clip_id'] == three['clip_id'] and 'prev_latent' not in stored['clip_context']
    assert stored['latent'] == out.result[0] and stored['audio'] == out.result[2]
    assert any(node['class_type'] == prefix_bridge.DECODE for node in out.expand.values())
    fresh = expand({**settings, 'clip_selection': 'initial'})
    assert saves(fresh)[0]['clip_context']['clip_id'] == '[INITIAL_GENERATION]'
    assert not any(node['class_type'] == prefix_bridge.DECODE for node in fresh.expand.values())
    assert not saves(expand({**settings, 'enabled': False}))
    for bad in (dict(count=2), dict(sampling_mode=s.EROS), dict(prefixstream_context={'prev_latent': None})):
        try:
            expand(settings, **bad)
        except ValueError as exc:
            assert 'Clip Bin' in str(exc), exc
        else:
            raise AssertionError(bad)
assert not torch.cuda.is_initialized()
print('PASS: short parent decode, auto-save, joins (copy, mixed colors, branch, range), Super Sampler wiring')
