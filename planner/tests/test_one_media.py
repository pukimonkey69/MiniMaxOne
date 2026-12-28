"""CPU-only regression tests; no Comfy server, models, file writes or GPU required."""
import importlib
import io
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from PIL import Image


def load_director():
    pkg = ModuleType('_one_test_planner')
    pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
    mocks = {pkg.__name__: pkg, 'folder_paths': NS(), 'node_helpers': NS(),
             pkg.__name__+'.minimax_one_resolution': NS(RATIOS=[], ORIENTATIONS=[], resolution_dimensions=None),
             'comfy_api.input_impl': NS(VideoFromFile=object), 'comfy_api.input': NS(VideoInput=object),
             'comfy_api.latest': NS(io=NS(ComfyNode=object, Custom=str, NodeOutput=lambda *a: a)),
             'comfy_extras': NS(nodes_minimax_h3=NS()),
             'server': NS(PromptServer=NS(instance=NS(routes=NS(post=lambda _: lambda f: f))))}
    pkg.ref_inventory = NS(inventory=lambda t: t.get('refInventory'), snapshot=lambda v: ('inventory', v))
    with patch.dict(sys.modules, mocks):
        return importlib.import_module(pkg.__name__+'.minimax_h3_timeline_director')


director = load_director()
media = director.one_media


class FakeVAE:
    def __init__(self):
        self.calls = 0
        self.first_stage_model = object()
        self.patcher = NS(patches_uuid='first')

    def encode(self, pixels):
        self.calls += 1
        return pixels * 2


class MediaTests(unittest.TestCase):
    def tearDown(self):
        media.REFERENCE_CACHE.configure(0)

    def test_geometry(self):
        pix = torch.ones((1, 4, 8, 3))
        pix[:, :, 2:6] = .25
        self.assertIs(media.fit_endpoint(pix, 4, 4, 'native'), pix)
        self.assertTrue(torch.all(media.fit_endpoint(pix, 4, 4, 'crop') == .25))
        fit = media.fit_endpoint(pix, 8, 9, 'pad')
        self.assertTrue(torch.equal(fit[:, 2:6], pix))
        self.assertEqual(fit[:, :2].sum()+fit[:, 6:].sum(), 0)
        for mode in ('crop', 'pad'):
            self.assertEqual(media.fit_endpoint(pix.transpose(1,2), 9, 3, mode).shape, (1,3,9,3))
            self.assertIsNone(media.fit_endpoint(None, 4, 4, mode))

    def test_planner_and_encoder(self):
        first = {'startFrame': 0, 'endFrame':22, 'one':{'last':'in.png','fit':'crop'}}
        last = {'startFrame':22, 'endFrame':44, 'one':{'first':'in.png','fit':'pad'}}
        timeline = {'segmentConfig':{'mode':'timeline','count':2,'segments':[first,last]}, 'one':{'cacheMB':1}}
        image = io.BytesIO()
        Image.new('RGB',(16,8),'white').save(image,format='PNG')
        body = image.getvalue()
        path = NS(open=lambda mode:io.BytesIO(body),suffix='.png')
        planner = director.MiniMaxH3TimelinePlanner
        called = []
        def native(clip, vae, prompt, width, height, length, first_frame, last_frame):
            called.append((prompt, first_frame, last_frame))
            return NS(result=(vae.encode(first_frame), None))
        with patch.object(director, '_safe_input_path',return_value=path), \
             patch.object(director,'_load_image',side_effect=lambda p:torch.ones((1,8,16,3))), \
             patch.object(director.h3_nodes,'MiniMaxH3ImageToVideo',NS(execute=native),create=True):
            stamp = planner.fingerprint_inputs(json.dumps(timeline))
            self.assertEqual(stamp[0], ('inventory', None))
            body = body[:-1]+bytes([body[-1]^1])
            self.assertNotEqual(stamp,planner.fingerprint_inputs(json.dumps(timeline)))
            self.assertEqual(planner.fingerprint_inputs('{}'), ('inventory', None))
            selected, _, source, _ = planner.execute(32,32,1,json.dumps(timeline),unique_id='test',prompt_index=2)
            self.assertEqual(source['fl2va'],(None,None))
            self.assertEqual(selected['fl2va'],('in.png',None))
            scoped = {}
            source['fl2va'] = ('global-first','global-last')
            director._scope_fl2va(scoped,source,1,2)
            self.assertEqual(scoped['fl2va'],('global-first','in.png'))
            self.assertEqual(scoped['one_fit'],'crop')
            director._scope_fl2va(scoped,source,2,2)
            self.assertEqual(scoped['fl2va'],('in.png','global-last'))
            vae = FakeVAE()
            for prompt in ('before', 'after'):
                director._encode_timeline_plan(selected,None,vae,None,prompt,'match')
            self.assertEqual(vae.calls,1)
            self.assertEqual([x[0] for x in called],['before','after'])
            self.assertEqual(called[0][1].shape,(1,32,32,3))
            self.assertEqual(called[0][1][:,:8].sum(),0)
            last['startFrame']=17
            with self.assertRaisesRegex(ValueError,'overlap'):
                planner.execute(32,32,1,json.dumps(timeline),unique_id='test')
            del last['one']['first']
            self.assertIn('fl2va',planner.execute(32,32,1,json.dumps(timeline),unique_id='test')[2])
            del first['one']['last']
            self.assertNotIn('fl2va',planner.execute(32,32,1,json.dumps(timeline),unique_id='test')[2])

    def test_path_rejection(self):
        for name in ('../escape.png', 'C:/image.png', '/x.png', 'dir\\..\\x.png', 1):
            with self.assertRaises(ValueError):
                list(media.endpoints({'segmentConfig':{'segments':[{'one':{'first':name}}]}}))

    def test_cache_integrity(self):
        v = FakeVAE()
        self.assertIs(media.cached_vae(v,0),v)
        for bad in (4097, -1, True, 1.5, '2'):
            with self.assertRaises(ValueError):
                media.cached_vae(v,bad)
        proxy = media.cached_vae(v,1)
        self.assertIs(proxy.first_stage_model,v.first_stage_model)
        x = torch.ones(5,2,4,3).transpose(1,2)
        proxy.encode(x).zero_()
        proxy.encode(x.contiguous()).zero_()
        self.assertTrue(torch.equal(proxy.encode(x),x*2))
        self.assertEqual(v.calls,1)
        x[3,1,1,1] = .375
        proxy.encode(x)
        proxy.encode(x.reshape(1,-1))
        proxy.encode(x.double())
        v.patcher.patches_uuid='changed'
        proxy.encode(x)
        self.assertEqual(v.calls,5)
        other = FakeVAE()
        media.cached_vae(other,1).encode(x)
        self.assertEqual(other.calls,1)
        media.cached_vae(v,0)
        self.assertEqual(media.REFERENCE_CACHE._size,0)
        proxy.encode(x)  # old proxy cannot repopulate cache after explicit disable
        self.assertEqual(media.REFERENCE_CACHE._size,0)

    def test_independent_media_not_prompt_conditioning(self):
        image = torch.ones(1,32,32,3)
        movie = torch.ones(5,32,32,3)
        audio = {'waveform':torch.ones(1,2,64)}
        video_vae, audio_vae = FakeVAE(), FakeVAE()
        plan = director._create_timeline_plan('{"one":{"cacheMB":1}}',32,32,1)
        clip = NS(tokenize=lambda prompt, **kw:prompt, encode_from_tokens_scheduled=lambda p:p)
        def encode_audio(v, a):
            return v.encode(a['waveform'].movedim(1,-1)), 4
        helpers = NS(_empty_av_latent=lambda *a:({},22), CANVAS_MULTIPLE=32,
                     adapt_canvas=lambda w,h:(w,h), FPS=24, _encode_ref_audio=encode_audio,
                     _resize=lambda pixels,*args:pixels)
        refs = ({'i':image},{'ref_video_0':movie},{},{'a':audio},[])
        with patch.object(director,'h3_nodes',helpers), \
             patch.object(director.node_helpers,'conditioning_set_values',lambda cond,kw:cond,create=True), \
             patch.object(director,'_build_references',return_value=refs):
            for prompt in ('before','after'):
                c, *_ = director._encode_timeline_plan(plan,clip,video_vae,audio_vae,prompt,'match')
                self.assertEqual(c,prompt)
            self.assertEqual((video_vae.calls,audio_vae.calls),(2,1))
            movie[3,12,12,0]=.5
            director._encode_timeline_plan(plan,clip,video_vae,audio_vae,'after','match')
            self.assertEqual((video_vae.calls,audio_vae.calls),(3,1))

    def test_lru_and_oversize(self):
        v = FakeVAE()
        cache = media.ReferenceCache()
        epoch = cache.configure(8)
        for a in (1,2,1,3,1,2):
            cache.encode(v,torch.tensor([float(a)]),epoch)
            self.assertLessEqual(cache._size,8)
        self.assertEqual(v.calls,4)
        cache.encode(v,torch.ones(3),epoch)
        self.assertEqual(cache._size,8)
        cache.configure(4)
        self.assertEqual(cache._size,4)


if __name__ == '__main__':
    unittest.main()
