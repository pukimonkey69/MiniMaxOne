"""Reusable local text presets and a render-time segment prompt override."""
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from aiohttp import web

PROMPT_INJECTION = "MINIMAX_ONE_PROMPT_INJECTION"
PROMPT_DIR = Path(__file__).resolve().parents[1] / "custom_prompts"
TYPED = "(Typed prompt)"
UNCATEGORIZED = "Uncategorized"
MAX_PROMPT_BYTES = 48_000
CATALOG_ERROR = "custom_prompts/presets.json is damaged. Repair or restore it, then refresh; it has not been changed."


def _label(name, field):
    if (not isinstance(name, str) or name != name.strip()
            or not re.fullmatch(r"[\w -]{1,80}", name)
            or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9¹²³]", name, re.IGNORECASE)):
        raise ValueError(f"Use 1–80 letters, numbers, spaces, hyphens, or underscores for the {field}.")
    return name


def _preset_path(name):
    _label(name, "preset name")
    path = PROMPT_DIR / f"{name}.txt"
    if path.resolve() != path:
        raise ValueError("Linked preset files or folders are not supported.")
    return path


def _legacy_names():
    names = []
    for path in PROMPT_DIR.glob("*.txt"):
        try:
            if _preset_path(path.stem).is_file():
                names.append(path.stem)
        except ValueError:
            continue
    return sorted(names, key=str.casefold)


def _catalog_path():
    path = PROMPT_DIR / "presets.json"
    if path.resolve() != path:
        raise ValueError("Linked preset files or folders are not supported.")
    return path


def _read_catalog():
    try:
        catalog = json.loads(_catalog_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        raise ValueError(f"{CATALOG_ERROR} ({exc})") from exc
    if not isinstance(catalog, dict) or not all(
            isinstance(entry, dict) and isinstance(entry.get("name"), str) and isinstance(entry.get("category"), str)
            for entry in catalog.values()):
        raise ValueError(CATALOG_ERROR)
    return catalog


def _entries():
    legacy = _legacy_names()
    entries = {key: entry for key, entry in _read_catalog().items() if "prompt" in entry or key in legacy}
    for key in legacy:
        entries.setdefault(key, {"name": key, "category": UNCATEGORIZED})
    return entries


def _result(entries):
    return {"presets": list(entries), "entries": [
        {"id": key, "name": entry["name"], "category": entry["category"]}
        for key, entry in entries.items()
    ]}


def _write_catalog(entries):
    path = _catalog_path()
    PROMPT_DIR.mkdir(exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=PROMPT_DIR, delete=False) as file:
        temp = Path(file.name)
        try:
            json.dump(entries, file, ensure_ascii=False, indent=2)
            file.close()
            temp.replace(path)
        finally:
            file.close()
            temp.unlink(missing_ok=True)


def _prompt_text(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a non-empty prompt.")
    if len(text.encode("utf-8")) > MAX_PROMPT_BYTES:
        raise ValueError("The prompt must be at most 48 KB in UTF-8.")
    return text


def _read_preset(preset):
    _label(preset, "preset ID")
    entry = _read_catalog().get(preset, {})
    if "prompt" in entry:
        return _prompt_text(entry["prompt"])
    try:
        with _preset_path(preset).open("rb") as file:
            return _prompt_text(file.read(MAX_PROMPT_BYTES + 1).decode("utf-8-sig"))
    except FileNotFoundError as exc:
        raise ValueError(f"Prompt preset {preset!r} no longer exists. Refresh presets and pick another.") from exc


class PromptInjector:
    CATEGORY = "MiniMax One"
    FUNCTION = "inject"
    RETURN_TYPES = (PROMPT_INJECTION,)
    RETURN_NAMES = ("Prompt Injection",)
    DESCRIPTION = "Replace one Material Planner segment's prompt at queue time, without editing the planner."

    @classmethod
    def INPUT_TYPES(cls):
        try:
            presets = list(_entries())
        except ValueError:
            presets = []  # A damaged library must not unregister the node; the list route reports it.
        return {"required": {
            "preset": ([TYPED, *presets], {"tooltip": "Choose a saved prompt, or use Typed prompt to inject the text below."}),
            "segment": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "Segment number, starting at 1."}),
            "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "Text to inject in Typed prompt mode, or to save as a new preset."}),
        }}

    @classmethod
    def IS_CHANGED(cls, preset, **kwargs):
        # Re-read on queue so editing a preset on disk invalidates Comfy's cache.
        return _read_preset(preset) if preset != TYPED else None

    def inject(self, preset, segment, prompt):
        text = _prompt_text(prompt) if preset == TYPED else _read_preset(preset)
        return ((segment, text),)


def apply_injection(timeline, injection):
    segment, text = injection
    config = timeline["segmentConfig"]
    windows = config.get("segments") or []
    count = int(config.get("count", 0))
    if type(segment) is not int or not 1 <= segment <= min(count, len(windows)):
        raise ValueError(f"Prompt Injector targets segment {segment}, but the Material Planner has {count} segments.")
    # Once a local prompt exists the sampler requires all local prompts. Keep
    # the global prompt effective in untouched windows that have no local text.
    fallback = str(timeline.get("globalPrompt") or "").strip()
    updated = [
        {**window, "prompt": text if index == segment else window.get("prompt")
         if str(window.get("prompt") or "").strip() else fallback}
        for index, window in enumerate(windows, 1)
    ]
    return {**timeline, "segmentConfig": {**config, "segments": updated}}


def register_routes(routes, local_only):
    @routes.get("/minimax_one/prompt_presets")
    @local_only
    async def list_presets(request):
        try:
            preset = request.query.get("id")
            result = _result(_entries()) if preset is None else {"prompt": _read_preset(preset)}
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    @routes.post("/minimax_one/prompt_presets")
    @local_only
    async def save_preset(request):
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise ValueError("Expected a preset object.")
            entries = _entries()
            action = data.get("action")
            if action is None:
                # Keep the original endpoint contract for callers that write plain-text presets.
                path = _preset_path(data.get("name"))
                text = _prompt_text(data.get("prompt"))
                if any(key.casefold() == path.stem.casefold() for key in entries):
                    raise FileExistsError
                PROMPT_DIR.mkdir(exist_ok=True)
                with path.open("xb") as file:
                    file.write(text.encode("utf-8"))
                return web.json_response({**_result(_entries()), "saved": path.stem}, status=201)
            if action not in ("save", "edit", "move", "delete"):
                raise ValueError("Unknown preset action.")
            key = None if action == "save" else _label(data.get("id"), "preset ID")
            if key is not None and key not in entries:
                raise ValueError("That preset no longer exists. Refresh presets.")
            if action == "delete":
                del entries[key]
                _write_catalog(entries)
                if key in _legacy_names():  # otherwise the plain-text copy would bring it back
                    _preset_path(key).unlink()
                return web.json_response(_result(entries))
            if action == "move":
                target = _label(data.get("target"), "target preset ID")
                after = data.get("after")
                if target not in entries or entries[target]["category"] != entries[key]["category"] or type(after) is not bool:
                    raise ValueError("Move the preset within its category.")
                if target != key:
                    category = entries[key]["category"]
                    group = [item for item, entry in entries.items() if entry["category"] == category]
                    group.remove(key)
                    group.insert(group.index(target) + int(after), key)
                    ordered = iter(group)
                    entries = {item: entries[item] for old, entry in entries.items()
                               for item in (next(ordered) if entry["category"] == category else old,)}
            else:
                name = _label(data.get("name"), "preset name")
                category = _label(data.get("category", "") or UNCATEGORIZED, "category name")
                category = next((entry["category"] for entry in entries.values()
                                 if entry["category"].casefold() == category.casefold()), category)
                if any(other != key and entry["category"] == category and entry["name"].casefold() == name.casefold()
                       for other, entry in entries.items()):
                    raise FileExistsError
                if key is None:
                    key = name if all(other.casefold() != name.casefold() for other in entries) else uuid4().hex
                entries[key] = {"name": name, "category": category, "prompt": _prompt_text(data.get("prompt"))}
            _write_catalog(entries)
        except FileExistsError:
            return web.json_response({"error": "That preset name already exists in this category."}, status=409)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except OSError:
            return web.json_response({"error": "Could not write the preset library."}, status=500)
        return web.json_response({**_result(entries), "saved": key}, status=201 if action == "save" else 200)
