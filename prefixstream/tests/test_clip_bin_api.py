"""Unit and integration tests for Clip Bin API and Web endpoints."""

import os
import sys
import json
import shutil
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from engine import clip_bin_manager as bins
from engine.clip_bin_manager import save_clip_asset, get_project_dir
from engine.clip_bin_api import (
    get_project_clips_api,
    update_clip_rating_api,
    delete_clip_api,
    reparent_clip_api,
    rescan_project_api,
    register_clip_bin_routes,
)


class TestClipBinAPI(unittest.TestCase):
    def setUp(self):
        self.project_name = "Test_API_Project"
        self.p_dir = get_project_dir(self.project_name)
        if os.path.exists(self.p_dir):
            shutil.rmtree(self.p_dir, ignore_errors=True)

    def tearDown(self):
        if os.path.exists(self.p_dir):
            shutil.rmtree(self.p_dir, ignore_errors=True)

    def test_get_project_clips_api_empty(self):
        data = get_project_clips_api(self.project_name)
        self.assertEqual(data["project_name"], self.project_name)
        self.assertEqual(data["total_clips"], 0)
        self.assertEqual(len(data["clips"]), 0)

    def test_get_project_clips_api_with_assets_and_ratings(self):
        video = torch.randn(1, 16, 7, 32, 32)
        audio = torch.randn(1, 8, 2, 16)
        images = torch.rand(4, 64, 64, 3)

        # 1. Save clip 1
        meta1, clip_dir1, _ = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio,
            images=images,
            project_name=self.project_name,
            shot_tag="Shot 1_雨夜登场",
            prompt="cyberpunk rain",
            rating=4
        )

        # 2. Save clip 2
        meta2, clip_dir2, _ = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio,
            images=images,
            project_name=self.project_name,
            shot_tag="Shot 2B_拔刀",
            prompt="samurai sword neon",
            rating=5,
            parent_clip_id=meta1.clip_id
        )

        # Test API list
        data = get_project_clips_api(self.project_name)
        self.assertEqual(data["total_clips"], 2)
        clips = data["clips"]
        self.assertEqual(clips[0]["clip_id"], meta2.clip_id)
        self.assertEqual(clips[0]["rating"], 5)
        self.assertEqual(clips[0]["shot_tag"], "Shot 2B_拔刀")
        self.assertEqual(clips[0]["parent_clip_id"], meta1.clip_id)
        self.assertTrue(clips[0]["thumbnail_url"].startswith("/view?filename="))

        # Test rating update API
        success = update_clip_rating_api(self.project_name, meta1.clip_id, 5)
        self.assertTrue(success)

        # Re-fetch and verify rating updated
        data_after = get_project_clips_api(self.project_name)
        clip1_after = next(c for c in data_after["clips"] if c["clip_id"] == meta1.clip_id)
        self.assertEqual(clip1_after["rating"], 5)

        # Test rescan API
        rescan_data = rescan_project_api(self.project_name)
        self.assertEqual(rescan_data["total_clips"], 2)

        # Test delete clip API
        del_success = delete_clip_api(self.project_name, meta2.clip_id)
        self.assertTrue(del_success)
        data_after_del = get_project_clips_api(self.project_name)
        self.assertEqual(data_after_del["total_clips"], 1)
        self.assertEqual(data_after_del["clips"][0]["clip_id"], meta1.clip_id)

    def test_concurrent_multi_project_list_does_not_deadlock(self):
        import threading
        # Ensure two distinct projects exist on disk
        get_project_clips_api("Concurrent_Proj_A")
        get_project_clips_api("Concurrent_Proj_B")

        errors = []
        def worker(proj_name):
            try:
                for _ in range(25):
                    res = get_project_clips_api(proj_name)
                    assert "project_summaries" in res
            except Exception as exc:
                errors.append(exc)

        t1 = threading.Thread(target=worker, args=("Concurrent_Proj_A",))
        t2 = threading.Thread(target=worker, args=("Concurrent_Proj_B",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        self.assertFalse(t1.is_alive() or t2.is_alive(), "Deadlock detected in concurrent get_project_clips_api")
        self.assertEqual(errors, [])

    def test_register_routes_safe_without_server(self):
        # Should execute cleanly without raising exception even when server is absent
        register_clip_bin_routes()

    def test_reparent_clip_api_attach_cycle_guard_and_detach(self):
        video = torch.randn(1, 16, 7, 32, 32)
        audio = torch.randn(1, 8, 2, 16)
        images = torch.rand(4, 64, 64, 3)

        meta1, *_ = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio,
            images=images,
            project_name=self.project_name,
            shot_tag="Scene1",
            save_video=False,
        )
        meta2, *_ = save_clip_asset(
            video_tensor=video,
            audio_tensor=audio,
            images=images,
            project_name=self.project_name,
            shot_tag="Scene2",
            save_video=False,
        )

        # Attach Scene2 after Scene1 via scene_cut
        self.assertTrue(reparent_clip_api(self.project_name, meta2.clip_id, meta1.clip_id, link_type="scene_cut"))
        clips_after = {c["clip_id"]: c for c in get_project_clips_api(self.project_name)["clips"]}
        self.assertEqual(clips_after[meta2.clip_id]["parent_clip_id"], meta1.clip_id)
        self.assertEqual(clips_after[meta2.clip_id]["link_type"], "scene_cut")

        # Cycle guard: attaching Scene1 under its own descendant Scene2 must raise ValueError
        with self.assertRaises(ValueError):
            reparent_clip_api(self.project_name, meta1.clip_id, meta2.clip_id, link_type="scene_cut")

        # Detach Scene2 -> resets parent_clip_id=None and link_type="continue"
        self.assertTrue(reparent_clip_api(self.project_name, meta2.clip_id, "", link_type="continue"))
        clips_detached = {c["clip_id"]: c for c in get_project_clips_api(self.project_name)["clips"]}
        self.assertIsNone(clips_detached[meta2.clip_id]["parent_clip_id"])
        self.assertEqual(clips_detached[meta2.clip_id]["link_type"], "continue")



class TestClearAll(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name).resolve()
        self.root = self.output / "minimax_h3_bins"
        base = patch.object(bins, "get_base_bin_dir", return_value=str(self.root))
        base.start()
        self.addCleanup(base.stop)
        for project in ("A", "B"):
            for clip_id in ("clip_1", "clip_2"):
                self.add_clip(project, clip_id)
        self.jobs = 0
        routes = web.RouteTableDef()
        queue = types.SimpleNamespace(get_tasks_remaining=lambda: self.jobs)
        server = types.SimpleNamespace(PromptServer=types.SimpleNamespace(
            instance=types.SimpleNamespace(routes=routes, prompt_queue=queue)))
        with patch.dict(sys.modules, {"server": server}):
            register_clip_bin_routes()
        app = web.Application()
        app.add_routes(routes)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    def add_clip(self, project, clip_id):
        folder = self.root / project / clip_id
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps({"clip_id": clip_id}), encoding="utf-8")
        (folder / "latent.safetensors").write_bytes(b"x" * 100)
        bins.rebuild_project_index(project)

    async def clear(self, project, clip_ids, **kwargs):
        response = await self.client.post("/minimax/clip_bin/clear", json={"project": project, "clip_ids": clip_ids}, **kwargs)
        return response.status, await response.json()

    async def listed(self, project):
        data = await (await self.client.get("/minimax/clip_bin/list", params={"project": project})).json()
        return {c["clip_id"]: c for c in data["clips"]}

    def files(self):
        return {p.relative_to(self.output): p.read_bytes() for p in self.output.rglob("*") if p.is_file()}

    async def test_clears_only_confirmed_clips_of_one_project(self):
        confirmed = await self.listed("A")
        self.assertGreater(confirmed["clip_1"]["size_bytes"], 100)
        self.add_clip("A", "clip_newer")
        joined = self.output / "MMH" / "Chain_00001.mp4"
        notes = self.root / "A" / "notes" / "keep.txt"
        for path in (joined, notes, self.root / "A" / "loose.mp4"):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"user file")
        before = self.files()

        status, body = await self.clear("A", [*confirmed, "notes"])
        self.assertEqual(status, 200)
        self.assertTrue(body["success"])
        self.assertCountEqual(body["deleted"], ["clip_1", "clip_2"])
        gone = {path for path in before if path.parts[1:3] in (("A", "clip_1"), ("A", "clip_2"))}
        after = self.files()
        self.assertEqual(before.keys() - after.keys(), gone)
        index = Path("minimax_h3_bins", "A", ".bin_index.json")
        self.assertEqual({p: v for p, v in after.items() if p != index},
                         {p: v for p, v in before.items() if p != index and p not in gone})
        self.assertEqual(list(await self.listed("A")), ["clip_newer"])
        self.assertEqual(set(await self.listed("B")), {"clip_1", "clip_2"})

        self.assertEqual((await self.clear("A", ["clip_newer"]))[0], 200)
        self.assertEqual(await self.listed("A"), {})
        self.assertIn("A", bins.list_projects())

    async def test_rejects_unsafe_or_foreign_requests(self):
        before = self.files()
        for project in ("../A", "A/../B", "", None):
            self.assertEqual((await self.clear(project, ["clip_1"]))[0], 400, project)
        for clip_ids in (["clip_1", "../B/clip_1"], ["clip_1", ".."], ["clip_1", ""], ["clip_1", 5], ["C:\\x"], [], "clip_1", None):
            self.assertEqual((await self.clear("A", clip_ids))[0], 400, clip_ids)
        response = await self.client.post("/minimax/clip_bin/clear", json={"clip_ids": ["clip_1"]})
        self.assertEqual(response.status, 400)
        self.assertEqual((await self.clear("A", ["clip_1"], headers={"Origin": "https://other.invalid"}))[0], 403)
        self.assertEqual(self.files(), before)

    async def test_refused_while_queue_is_busy(self):
        before = self.files()
        self.jobs = 1
        status, body = await self.clear("A", ["clip_1", "clip_2"])
        self.assertEqual(status, 409)
        self.assertIn("rendering or has queued jobs", body["error"])
        self.assertEqual(self.files(), before)

    async def test_partial_failure_is_reported_and_stays_listed(self):
        real = shutil.rmtree

        def rmtree(path, *args, **kwargs):
            if Path(path).name == "clip_1":
                raise PermissionError("locked")
            return real(path, *args, **kwargs)

        with patch.object(bins.shutil, "rmtree", rmtree):
            status, body = await self.clear("A", ["clip_1", "clip_2"])
        self.assertEqual((status, body), (200, {"success": False, "deleted": ["clip_2"], "failed": ["clip_1"]}))
        self.assertEqual(list(await self.listed("A")), ["clip_1"])


if __name__ == "__main__":
    unittest.main()
