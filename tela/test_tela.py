"""Offline wire-contract and node tests; no ComfyUI startup required."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('offline_one.tela', HERE / '__init__.py')
tela = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tela
spec.loader.exec_module(tela)
client = tela.client


def response(data, status=200):
    video = isinstance(data, bytes)
    body = data if video else json.dumps(data).encode()
    result = io.BytesIO(body)
    result.status = status
    result.getheader = {'Content-Type': 'video/mp4', 'Content-Length': str(len(body))}.get
    return result


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plan = dict(width=736, height=1024, length=73, timeline={'images': [{'file': 'a.png'}]})
        for name in ['a.png', 'b.jpg', 'c.mp4']:
            (self.root / name).touch()
        p = patch.object(client.http.client, 'HTTPConnection')
        self.http = p.start()
        self.addCleanup(p.stop)
        self.conn = self.http.return_value

    def test_nodes(self):
        self.assertEqual(set(tela.NODE_CLASS_MAPPINGS), set(tela.NODE_DISPLAY_NAME_MAPPINGS))
        self.assertEqual(tela.Plan.RETURN_TYPES[0], tela.Render.INPUT_TYPES()['required']['request'][0])
        plans = Mock()
        finite = dict(source_plan=self.plan, segment_count=2, prompts=['unused', '<Picture 2> <Video 1>'])
        plans._require_finite_plan.return_value = finite
        plans._finite_plan_for_segment.return_value = self.plan
        library = Mock()
        library.inventory.return_value = {'version': 2}
        library.selected.return_value = [{'legacy': False, 'path': 'b.jpg'}]
        mods = {'folder_paths': Mock(get_input_directory=lambda: self.root),
                'offline_one.planner': Mock(minimax_h3_finite_segments=plans, ref_inventory=library)}
        planner = importlib.util.spec_from_file_location('offline_one.planner.one_segments', HERE.parent/'planner'/'one_segments.py')
        mods[planner.name] = importlib.util.module_from_spec(planner)
        with patch.dict(sys.modules, mods):
            planner.loader.exec_module(mods[planner.name])
            body, preview = tela.Plan().build(finite, 2, 33, 'c.mp4')
        self.assertEqual(body, json.loads(preview))
        self.assertEqual(body['prompt'], finite['prompts'][1])
        self.assertEqual(body['frames'], 73)
        self.assertEqual(body['size'], '736x1024')
        self.assertEqual([Path(f).name for f in body['refs']], ['a.png','b.jpg','c.mp4'])
        self.http.assert_not_called()

    def test_stack(self):
        f = self.root/'turbo.safetensors'; f.touch()
        folders = Mock(get_folder_paths=lambda _: [self.root],get_full_path_or_raise=lambda _,name:self.root/name)
        stack = [('turbo.safetensors',.75,1.), ('disabled',0,0)]
        self.assertEqual(tela.local.resolve_stack(stack,folders),[(f.resolve(),.75)])
        with self.assertRaises(ValueError):
            tela.local.resolve_stack(stack+stack,folders)

    def test_reject(self):
        for name in ['../a.png', 'C:/x.png', 'https://x.png', '/x.png', 'a.png:0.23mp']:
            with self.assertRaises(ValueError):
                client.local_file(self.root, name)
        with self.assertRaises(ValueError):
            client.prepare(self.plan, '<Picture 3>', 4, [], self.root)
        with self.assertRaises(ValueError):
            client.prepare(dict(self.plan, fl2va=(None,None)), 'x', 4, [], self.root)

    def run_job(self, *answers):
        self.conn.getresponse.side_effect = [response({'id': 'vid_1'}), *answers, response({})]
        with patch.object(client.time, 'sleep'):
            return client.render({'prompt': 'test'}, self.root, 20, Mock(), Mock())

    def test_render(self):
        content = b'\x00\x00\x00\x10ftypisom0000'
        path, status = self.run_job(response({'status': 'queued'}), response({'status':'completed'}), response(content))
        self.assertEqual(Path(path).read_bytes(), content)
        self.assertIn('vid_1', status)
        self.assertEqual([c.args[:2] for c in self.conn.request.call_args_list], [
            ('POST','/v1/videos'), ('GET','/v1/videos/vid_1'), ('GET','/v1/videos/vid_1'),
            ('GET','/v1/videos/vid_1/content'), ('DELETE','/v1/videos/vid_1')])
        self.assertEqual(self.http.call_args.args, ('127.0.0.1',8765))

    def test_failed_or_invalid_content(self):
        for answers in [[response({'status': 'failed'})], [response({'status':'completed'}), response(b'oops')], [response({}, 401)]]:
            with self.assertRaises(RuntimeError):
                self.run_job(*answers)
            self.assertEqual(self.conn.request.call_args.args[0], 'DELETE')
            self.assertFalse(list(self.root.glob('MiniMaxOne*')))

    def test_interrupted(self):
        self.conn.getresponse.side_effect = [response({'id':'vid_2'}), response({})]
        with self.assertRaises(KeyboardInterrupt):
            client.render({}, self.root, 20, Mock(side_effect=[None, KeyboardInterrupt]), Mock())
        self.assertEqual(self.conn.request.call_args.args[:2], ('DELETE','/v1/videos/vid_2'))


if __name__ == '__main__':
    unittest.main()
