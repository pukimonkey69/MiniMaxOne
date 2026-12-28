"""CPU-only MiniMax One registration and local HTTP boundary tests."""
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import prefixstream as pack


class BundledTests(unittest.IsolatedAsyncioTestCase):
    def register(self, classes):
        routes = web.RouteTableDef()
        server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(instance=types.SimpleNamespace(routes=routes)))
        with patch.dict(sys.modules, {'server': server, 'nodes': None, 'folder_paths': None}):
            pack.install(routes, classes, {})
            pack.install(routes, classes, {})
        app = web.Application()
        app.add_routes(routes)
        return TestClient(TestServer(app)), len(routes)

    async def test_conflict(self):
        classes = {'MiniMaxClipBinSaver': object()}
        client, count = self.register(classes)
        self.assertEqual((len(classes), count), (1, 1))
        async with client:
            self.assertFalse((await (await client.get('/minimax_one/prefixstream/status')).json())['enabled'])

    async def test_boundary(self):
        classes = {}
        client, count = self.register(classes)
        self.assertEqual((len(classes), len(set(classes.values())), count), (20, 17, 13))
        async with client:
            url = '/minimax/clip_bin/delete'
            payload = {'project': 'Test', 'clip_id': 'clip_A'}
            with patch('prefixstream.engine.clip_bin_api.delete_clip_api', return_value=True) as delete:
                for headers in ({'Origin': 'https://other.invalid'}, {'Host': 'other.invalid'}, {'Sec-Fetch-Site': 'cross-site'}):
                    self.assertEqual((await client.post(url, json=payload, headers=headers)).status, 403)
                self.assertEqual((await client.post(url, data='{}')).status, 415)
                for key in ('project', 'clip_id'):
                    self.assertEqual((await client.post(url, json={**payload, key: '../Test'})).status, 400)
                delete.assert_not_called()
                self.assertEqual((await client.post(url, json=payload)).status, 200)
                delete.assert_called_once_with('Test', 'clip_A')
