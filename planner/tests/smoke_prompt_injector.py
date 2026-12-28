"""Model-free integration check against an isolated MiniMax One ComfyUI instance.

Run with `python smoke_prompt_injector.py http://127.0.0.1:8197`.
"""
import json
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

BASE = sys.argv[1].rstrip("/")
ROUTE = "/minimax_one/prompt_presets"
TYPED = "(Typed prompt)"


def request(path, body=None, status=200, headers=None):
    req = Request(BASE + path, headers=headers or {})
    if body is not None:
        req.add_header("Content-Type", "application/json")
        req.data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    try:
        response = urlopen(req, timeout=10)
    except HTTPError as error:
        response = error
    with response:
        raw = response.read()
        assert response.code == status, (status, response.code, raw)
        return json.loads(raw) if response.headers.get_content_type() == "application/json" else raw


def plan(preset=None, segment=2, timeline=None, *, expect_error=False):
    inputs = {"width": 640, "height": 352, "generation_seconds": 3.75,
              "timeline_data": json.dumps(timeline if timeline is not None else TIMELINE)}
    graph = {"2": {"class_type": "MiniMaxH3TimelinePlanner", "inputs": inputs},
             "3": {"class_type": "PreviewAny", "inputs": {"source": ["2", 2]}},
             "4": {"class_type": "PreviewAny", "inputs": {"source": ["2", 0]}}}
    if preset is not None:
        graph["1"] = {"class_type": "MiniMaxOnePromptInjector", "inputs": {
            "preset": preset, "segment": segment, "prompt": "Typed test override"}}
        inputs["prompt_injection"] = ["1", 0]
    prompt_id = request("/prompt", {"prompt": graph})["prompt_id"]
    for _ in range(100):
        history = request(f"/history/{prompt_id}").get(prompt_id)
        if history is not None:
            if expect_error:
                messages = history["status"]["messages"]
                assert any(kind == "execution_error" and "targets segment" in details["exception_message"]
                           for kind, details in messages), messages
                return
            assert history["status"]["status_str"] == "success", history["status"]
            plans = [json.loads(history["outputs"][key]["text"][0]) for key in ("3", "4")]
            assert plans[0]["timeline"]["segmentConfig"] == plans[1]["timeline"]["segmentConfig"], plans
            return plans[0]["timeline"]["segmentConfig"]["segments"]
        time.sleep(.1)
    raise AssertionError("Queue timed out")


TIMELINE = {"globalPrompt": "Original global", "segmentConfig": {"mode": "timeline", "count": 2,
    "activeIndex": 0, "segments": [{"startFrame": 0, "endFrame": 56, "prompt": "Local one"},
                                     {"startFrame": 34, "endFrame": 90, "prompt": ""}]}}


def catalog_check():
    """Run with --catalog on a disposable copy; created presets remain for UI checks."""
    category = "Walking test " + uuid4().hex
    def save(name, text, group=category):
        return request(ROUTE, {"action": "save", "name": name, "category": group, "prompt": text}, status=201)["saved"]

    first = save("Casual stroll", "A slow walk.")
    other = save("Soft evening light", "Golden light.", category + " Lighting")
    second = save("Brisk walk", "A brisk walk.")
    request(ROUTE, {"action": "move", "id": first, "target": other, "after": True}, status=400)
    request(ROUTE, {"action": "move", "id": second, "target": first, "after": False})
    edited = "A quick walk near the park."
    assert request(ROUTE, {"action": "edit", "id": first, "name": "Park walk", "category": category,
                           "prompt": edited})["saved"] == first
    catalog = request(ROUTE)["entries"]
    assert [(item["id"], item["name"]) for item in catalog if item["category"] == category] == [
        (second, "Brisk walk"), (first, "Park walk")]
    assert request(ROUTE + "?" + urlencode({"id": first}))["prompt"] == edited
    assert plan(first)[1]["prompt"] == edited
    print("PASS: categories, stable preset IDs, editing, persisted order and queued saved text")


def main():
    name = "Injector test " + uuid4().hex
    path = Path(__file__).resolve().parents[2] / "custom_prompts" / f"{name}.txt"
    prompt = "A saved café prompt.\nSound: room tone."
    assert not path.exists()
    try:
        info = request("/object_info/MiniMaxH3TimelinePlanner")["MiniMaxH3TimelinePlanner"]
        assert info["input"]["optional"]["prompt_injection"][0] == "MINIMAX_ONE_PROMPT_INJECTION"
        request(ROUTE, {"name": name, "prompt": prompt}, status=403, headers={"Origin": "https://other.invalid"})
        request(ROUTE, {"name": "../escape", "prompt": prompt}, status=400)
        assert request(ROUTE, {"name": name, "prompt": prompt}, status=201)["saved"] == name
        request(ROUTE, {"name": name, "prompt": "Do not overwrite"}, status=409)
        assert path.read_bytes().decode("utf-8") == prompt and name in request(ROUTE)["presets"]
        original = plan()
        assert [s["prompt"] for s in original] == ["Local one", ""]
        assert plan(name) == [original[0], {**original[1], "prompt": prompt}]
        path.write_bytes(b"Edited preset on disk")
        assert plan(name)[1]["prompt"] == "Edited preset on disk"
        assert [s["prompt"] for s in plan(TYPED, 1)] == ["Typed test override", "Original global"]
        assert plan(TYPED, 1, {})[0]["prompt"] == "Typed test override"
        plan(TYPED, 3, expect_error=True)
    finally:
        path.unlink(missing_ok=True)
    print("PASS: live graph, target/legacy slots, preset save/load/cache, fallback, invalid target and safe storage")
    if "--catalog" in sys.argv[2:]:
        catalog_check()


if __name__ == "__main__":
    main()
