"""CPU tests for the Image Loader. Run with ComfyUI importable (no server, models or GPU)."""
import asyncio
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
from server import PromptServer

ROOT = Path(__file__).resolve().parents[2]
if not hasattr(PromptServer, 'instance'):
    PromptServer.instance = SimpleNamespace(routes=web.RouteTableDef())
spec = importlib.util.spec_from_file_location('MiniMaxOne', ROOT / '__init__.py')
pack = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pack
spec.loader.exec_module(pack)

loader = pack.image_loader
media = loader.one_media
director = sys.modules[media.__name__.replace('one_media', 'minimax_h3_timeline_director')]
one_ram = sys.modules[media.__name__.replace('one_media', 'one_ram')]
finite = sys.modules[media.__name__.replace('one_media', 'minimax_h3_finite_segments')]
RED, GREEN, BLUE = (255, 0, 0), (0, 255, 0), (0, 0, 255)


class RecordingCLIP:
    def tokenize(self, prompt, **kwargs):
        self.media = kwargs

    def encode_from_tokens_scheduled(self, _):
        return [[torch.zeros(1), {}]]


class RecordingVAE:
    def __init__(self):
        self.seen = []

    def encode(self, image):
        self.seen.append(image)
        return torch.zeros(1, 24, 1, image.shape[1] // 16, image.shape[2] // 16)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name).resolve()

    def save(self, image, name='in.png', **kwargs):
        path = self.dir / name
        image.save(path, **kwargs)
        return str(path)

    def stripes(self, name='tall.png'):
        """Portrait: red, green and blue bands from top to bottom."""
        image = Image.new('RGB', (64, 192), GREEN)
        image.paste(RED, (0, 0, 64, 64))
        image.paste(BLUE, (0, 128, 64, 192))
        return self.save(image, name)

    def load(self, path, **options):
        values = dict(size='Custom', width=64, height=64, fit='Crop', crop_x=.5, crop_y=.5,
                      image_use=media.FRAME_AND_REFERENCE)
        return loader.ImageLoader().load(path, **{**values, **options})

    def assertColour(self, pixels, colour):
        torch.testing.assert_close(pixels.reshape(-1, 3).mean(0), torch.tensor(colour) / 255., atol=.02, rtol=0)

    def test_fits(self):
        path = self.stripes()
        for y, colour in ((0., RED), (.5, GREEN), (1., BLUE)):
            image = self.load(path, crop_y=y)[1]
            self.assertEqual(image.shape, (1, 64, 64, 3))
            self.assertColour(image, colour)
        wide = self.save(Image.open(path).rotate(90, expand=True), 'wide.png')
        self.assertColour(self.load(wide, crop_x=0.)[1], RED)
        self.assertColour(self.load(wide, crop_x=1.)[1], BLUE)
        padded = self.load(path, width=192, height=192, fit='Pad')[1]
        self.assertEqual(padded[:, :, :64].sum() + padded[:, :, 128:].sum(), 0)
        self.assertColour(padded[:, 72:120, 64:128], GREEN)
        stretched = self.load(path, width=96, height=96, fit='Stretch')[1]
        self.assertEqual(stretched.shape, (1, 96, 96, 3))
        self.assertColour(stretched[:, :24], RED)
        self.assertColour(stretched[:, 72:], BLUE)

    def test_exif_transparency_and_16_bit(self):
        image = Image.new('RGB', (40, 20), RED)
        exif = image.getexif()
        exif[0x0112] = 6
        path = self.save(image, 'turned.jpg', exif=exif)
        self.assertEqual(self.load(path, size=loader.MATCH)[1].shape, (1, 40, 20, 3))
        info = loader._browse(path)
        self.assertEqual((info['width'], info['height']), (20, 40))
        self.assertEqual(Image.open(io.BytesIO(loader._picture(path, 256))).size, (20, 40))
        clear = Image.new('RGBA', (8, 8), (0, 0, 0, 0))
        clear.paste((255, 0, 0, 255), (0, 0, 4, 8))
        pixels = self.load(self.save(clear), size=loader.MATCH)[1]
        self.assertColour(pixels[:, :, :4], RED)
        self.assertColour(pixels[:, :, 4:], (255, 255, 255))
        grey = self.save(Image.new('I;16', (8, 8), 32768), 'depth.png')
        self.assertColour(self.load(grey, size=loader.MATCH)[1], (128, 128, 128))

    def test_match_size(self):
        path = self.stripes()
        payload, image = self.load(path, size=loader.MATCH)
        self.assertEqual(image.shape, (1, 192, 64, 3))
        payload, image = self.load(path, size=loader.MATCH, match_width=128, match_height=64)
        self.assertEqual(image.shape, (1, 64, 128, 3))
        self.assertEqual(payload['image'].shape, (1, 192, 64, 3))

    def plan(self, payload, count=0):
        timeline = {'globalPrompt': 'test'}
        if count:
            timeline['segmentConfig'] = {'mode': 'timeline', 'count': count, 'activeIndex': 0, 'segments': [
                {'startFrame': 39 * i, 'endFrame': 39 * (i + 1), 'prompt': 'x'} for i in range(count)]}
        return director.MiniMaxH3TimelinePlanner.execute(
            128, 64, 39 * max(count, 1) / 24, json.dumps(timeline), fl2va=payload, unique_id='x').result

    def test_planner_opening_and_whole_reference(self):
        payload = self.load(self.stripes(), crop_y=0.)[0]
        selected, bundle, complete, _ = self.plan(payload, 2)
        reference, opening, last = complete['frame_reference']
        self.assertIs(reference, payload['image'])
        self.assertIsNone(last)
        self.assertEqual(opening[0].shape, (1, 64, 128, 3))
        self.assertColour(opening[0], RED)
        self.assertIs(bundle['items'][0]['value'], reference)
        first, second = (finite._plan_for_segment(complete, n) for n in (1, 2))
        self.assertIs(first['frame_reference'][1], opening)
        self.assertIs(second['frame_reference'][1], False)
        self.assertIs(second['frame_reference'][0], reference)
        for plan, guides in ((first, 1), (second, 0)):
            clip, vae = RecordingCLIP(), RecordingVAE()
            conditioning = director._encode_timeline_plan(plan, clip, vae, object(), 'x', 'match')[0]
            shown = clip.media['minimax_ref_items'][0]['data']
            self.assertLess(shown.shape[2], shown.shape[1])  # the reference is still portrait
            self.assertColour(shown[:, -16:], BLUE)
            self.assertEqual(len(conditioning[0][1].get('minimax_keyframes', [])), guides)
            if guides:
                self.assertEqual(vae.seen[-1].shape, (1, 64, 128, 3))
                self.assertColour(vae.seen[-1], RED)

    def test_planner_fl2va(self):
        payload = self.load(self.stripes(), crop_y=1., image_use=media.FRAME_ONLY)[0]
        complete = self.plan(payload)[2]
        self.assertNotIn('frame_reference', complete)
        self.assertEqual(complete['fl2va'][0].shape, (1, 64, 128, 3))
        self.assertColour(complete['fl2va'][0], BLUE)
        self.assertIsNone(complete['fl2va'][1])

    def test_existing_node_payload_is_untouched(self):
        image = torch.rand(1, 192, 64, 3)
        node = director.MiniMaxH3FL2VAFrames
        both = self.plan(node.execute(image, image, media.FRAME_AND_REFERENCE).result[0], 2)[2]
        self.assertIs(both['frame_reference'][1], True)
        self.assertIs(finite._plan_for_segment(both, 1)['frame_reference'][1], True)
        self.assertIs(finite._plan_for_segment(both, 2)['frame_reference'][1], False)
        self.assertEqual(self.plan(node.execute(image).result[0])[2]['fl2va'][0].shape, image.shape)

    def test_segment_ram_key_follows_the_crop(self):
        path, keys = self.stripes(), []
        for y in (0., 0., 1.):
            plan = finite._plan_for_segment(self.plan(self.load(path, crop_y=y)[0], 1)[2], 1)
            row = SimpleNamespace(loras=[], inherited=True, seed=0)
            keys.append(one_ram._compatibility({'prompts': ['x'], 'overlap_frames': 0}, 0, row, plan, 'x', None))
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[0], keys[2])

    def test_file_edit_changes_cache_key(self):
        path = self.stripes()
        before = loader.ImageLoader.IS_CHANGED(path)
        self.assertEqual(before, loader.ImageLoader.IS_CHANGED(path))
        os.utime(path, ns=(1, 1))
        self.assertNotEqual(before, loader.ImageLoader.IS_CHANGED(path))
        for bad in (None, '', str(self.dir / 'gone.png')):
            self.assertTrue(math.isnan(loader.ImageLoader.IS_CHANGED(bad)))

    def test_bad_paths(self):
        text = self.dir / 'notes.txt'
        text.write_text('private')
        fake = self.dir / 'fake.png'
        fake.write_text('private')
        broken = Path(self.stripes('broken.png'))
        broken.write_bytes(broken.read_bytes()[:90])
        for path, message in (('', 'Choose an image'), ('photo.png', 'full path'), (str(self.dir / 'gone.png'), 'Not found'),
                              (str(self.dir), 'not a folder'), (str(text), 'Not a supported image'),
                              (str(fake), 'Cannot read'), (str(broken), 'Cannot read'), ('a\0b', 'not valid'),
                              ('//server/share/a.png', 'Network'), (r'\\server\share\a.png', 'Network'),
                              (r'\\?\C:\a.png', 'Network')):
            with self.subTest(path), self.assertRaisesRegex(ValueError, message):
                self.load(path)
        self.assertEqual(self.load(f'"{self.stripes()}" ')[1].shape, (1, 64, 64, 3))
        huge = self.save(Image.new('1', (director.MAX_HTTP_MEDIA_DIMENSION + 1, 1)), 'huge.png')
        with self.assertRaisesRegex(ValueError, 'too large'):
            self.load(huge)

    def test_routes(self):
        image = self.stripes()
        (self.dir / 'notes.txt').write_text('private')
        (self.dir / 'sub').mkdir()
        routes = web.RouteTableDef()
        loader.register_routes(routes, pack.local_only)
        app = web.Application()
        app.add_routes(routes)

        async def run():
            async with TestClient(TestServer(app)) as client:
                async def get(view, path, headers=None):
                    response = await client.get(f'/minimax_one/image_loader/{view}', params={'path': str(path)}, headers=headers)
                    return response, await response.read()
                for view in ('browse', 'picture'):
                    for headers in ({'Sec-Fetch-Site': 'cross-site'}, {'Origin': 'http://evil.example'}, {'Host': 'evil.example'}):
                        self.assertEqual((await get(view, image, headers))[0].status, 403)
                    self.assertEqual((await get(view, '//server/share/a.png'))[0].status, 400)
                    self.assertEqual((await get(view, self.dir / 'notes.txt'))[0].status, 400)
                listing = json.loads((await get('browse', self.dir))[1])
                self.assertEqual([x['name'] for x in listing['images']], ['tall.png'])
                self.assertEqual([x['name'] for x in listing['folders']], ['sub'])
                self.assertEqual(listing['parent'], str(self.dir.parent))
                self.assertTrue(json.loads((await get('browse', ''))[1])['folders'])
                response, body = await get('picture', image)
                self.assertEqual(response.content_type, 'image/webp')
                self.assertNotIn(Path(image).read_bytes()[:64], body)
                self.assertEqual(Image.open(io.BytesIO(body)).format, 'WEBP')
        asyncio.run(run())

    def test_listing_is_capped(self):
        for i in range(3):
            os.utime(self.save(Image.new('RGB', (1, 1)), f'{i}.png'), (i + 1, i + 1))
        limit, loader.MAX_LISTED = loader.MAX_LISTED, 2
        try:
            listing = loader._browse(str(self.dir))
        finally:
            loader.MAX_LISTED = limit
        self.assertEqual([x['name'] for x in listing['images']], ['2.png', '1.png'])
        self.assertEqual(listing['total'], 3)


if __name__ == '__main__':
    unittest.main()
