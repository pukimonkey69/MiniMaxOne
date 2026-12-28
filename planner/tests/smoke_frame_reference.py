"""CPU smoke test: real MiniMax One planner/graph/conditioning with recording CLIP and VAE."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import nodes
from aiohttp import web
from server import PromptServer

ROOT = Path(__file__).resolve().parents[2]
if not hasattr(PromptServer, 'instance'):
    PromptServer.instance = SimpleNamespace(routes=web.RouteTableDef())
spec = importlib.util.spec_from_file_location('MiniMaxOne', ROOT / '__init__.py')
pack = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pack
spec.loader.exec_module(pack)


class RecordingCLIP:
    def tokenize(self, prompt, **media):
        self.media = media
        return None

    def encode_from_tokens_scheduled(self, _):
        return [[torch.zeros(1), {}]]


class RecordingVAE:
    def encode(self, image):
        return torch.full((1, 24, 1, image.shape[1] // 16, image.shape[2] // 16), image.mean().item())


def main():
    classes = pack.NODE_CLASS_MAPPINGS
    upstream = classes['MiniMaxH3FL2VAFrames']
    planner = classes['MiniMaxH3TimelinePlanner']
    sampler = classes['MiniMaxOneSuperSampler']
    director = sys.modules[planner.__module__]
    shell = sys.modules[sampler.__module__]
    first = torch.full((1, 32, 64, 3), .25)
    replacement = torch.full_like(first, .5)
    last = torch.full_like(first, .75)
    local = torch.ones_like(first)
    # The native Lanczos resize goes through 8-bit pixel values.
    pixel_precision = dict(atol=1/255, rtol=0)
    timeline = {'globalPrompt': 'A fixed shot of <Picture 2>', 'images': [{'id': 'local', 'file': 'local.png'}],
                'segmentConfig': {'mode': 'timeline', 'count': 2, 'activeIndex': 0, 'segments': [
                    {'startFrame': 0, 'endFrame': 39, 'images': ['local']},
                    {'startFrame': 34, 'endFrame': 73, 'images': ['local']}]}}

    def plan(image, mode=None):
        inputs = {} if mode is None else {'image_use': mode}
        connected = upstream.execute(image, last, **inputs).result[0]
        return planner.execute(64, 64, 73/24, json.dumps(timeline), fl2va=connected, unique_id='probe').result

    with patch.object(director, '_safe_input_path', return_value=Path('local.png')), \
            patch.object(director, '_load_image', return_value=local), \
            patch.dict(nodes.NODE_CLASS_MAPPINGS, classes), patch.object(shell, 'require_nodes'):
        selected, media, complete, _ = plan(first, 'First Frame + Reference')
        assert 'fl2va' not in complete and complete['timeline']['images'] == timeline['images']
        assert [x['label'] for x in media['items']] == ['<Picture 1>', '<Picture 2>']
        assert torch.equal(media['items'][1]['value'], first)
        assert selected['frame_reference'][1] and selected['frame_reference'][2] is None
        clip = RecordingCLIP()
        result = sampler.execute('model', clip=clip, vae=RecordingVAE(), audio_vae=object(),
                                 finite_plan=complete, sampler='sampler', sigmas=torch.tensor([1., .5, 0.]), seed=8)
        encoders = sorted((n for n in result.expand.values() if n['class_type'] == 'H3RefModSegmentsPlanEncoder'),
                          key=lambda n: n['inputs']['plan']['prompt_index'])
        assert len(encoders) == 2
        for index, node in enumerate(encoders):
            inputs = node['inputs']
            assert inputs['plan']['frame_reference'][0] is complete['frame_reference'][0]
            encoded = classes[node['class_type']].execute(**inputs).result
            cond = encoded[0][0][1]
            assert len(clip.media['minimax_ref_items']) == 2
            torch.testing.assert_close(torch.stack([block['latent'].mean() for block in cond['minimax_refs']]),
                                       torch.tensor([1., .25]), **pixel_precision)
            keyframes = cond['minimax_keyframes']
            assert [x['resolved_frame_index'] for x in keyframes] == [0 if index == 0 else 38]
            torch.testing.assert_close(keyframes[0]['latent'].mean(), torch.tensor(.25 if index == 0 else .75), **pixel_precision)
            assert '<Picture 2> = connected First Frame' in encoded[4]
        new_selected, new_media, _, _ = plan(replacement, 'First Frame + Reference')
        updated = director._encode_timeline_plan(new_selected, clip, RecordingVAE(), object(), 'test', 'match')[0][0][1]
        assert torch.equal(new_media['items'][1]['value'], replacement)
        torch.testing.assert_close(updated['minimax_keyframes'][0]['latent'].mean(), torch.tensor(.5), **pixel_precision)
        torch.testing.assert_close(updated['minimax_refs'][1]['latent'].mean(), torch.tensor(.5), **pixel_precision)
        old_selected, old_media, old_plan, _ = plan(first)
        assert 'fl2va' in old_plan and 'frame_reference' not in old_plan and not old_media['items']
        native = director._encode_timeline_plan(old_selected, clip, RecordingVAE(), object(), 'test', 'match')[0][0][1]
        assert 'minimax_refs' not in native and native['minimax_keyframes'][0]['resolved_frame_index'] == 0
        lift = sampler.execute('model', clip=clip, vae=RecordingVAE(), audio_vae=object(),
                               finite_plan=complete, sampling_mode='SelfLift', sampler='sampler',
                               sigmas=torch.tensor([1., .5, 0.]), seed=8)
        assert sum(n['class_type'] == 'MiniMaxH3TimelineSelfLiftSampler' for n in lift.expand.values()) == 2
        assert all(n['inputs']['plan']['frame_reference'][0] is complete['frame_reference'][0]
                   for n in lift.expand.values() if n['class_type'] == 'H3RefModSegmentsPlanEncoder')
        for mode, extra in (('Eros Two-Pass', {}), ('SelfLift', {'prefixstream_context': object()})):
            try:
                sampler.execute('model', clip=clip, vae=RecordingVAE(), audio_vae=object(),
                                finite_plan=complete, sampling_mode=mode, sampler='sampler',
                                sigmas=torch.tensor([1., .5, 0.]), seed=8, **extra)
            except ValueError as exc:
                assert 'First Frame + Reference' in str(exc)
            else:
                raise AssertionError(mode)
        print('PASS: Single Pass graph, ordered Ref2VA references, opening/closing guides, upstream image swap, unchanged FL2VA default, and SelfLift without PrefixStream or Eros')


if __name__ == '__main__':
    main()
