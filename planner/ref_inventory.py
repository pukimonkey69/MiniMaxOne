"""MiniMax One's v1 reference inventory and local catalogue."""
import asyncio
import hashlib
import os
from pathlib import Path, PureWindowsPath
import stat
from urllib.parse import urlencode

from aiohttp import web
from PIL import Image
import folder_paths
from server import PromptServer

ROUTE = "/minimax-one/ref-inventory/catalogue"
SLOTS = ("head", "hand", "body", "foot")
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
FORMATS = {"PNG", "JPEG", "WEBP", "BMP", "TIFF", "GIF"}
MAX_SIDECAR_BYTES = 64 * 1024


def _parts(value):
    if not isinstance(value, str) or not value or len(value) > 1024:
        raise ValueError("Ref Inventory paths must be nonempty Characters-relative image paths.")
    parts = value.split("/")
    if any(not p or p in (".", "..") or p != p.strip() or p.endswith(".") or
           any(ord(c) < 32 or c in '\\:<>"|?*' for c in p) or PureWindowsPath(p).is_reserved()
           for p in parts) or ".." in parts[-1] or Path(parts[-1]).suffix.lower() not in EXTENSIONS:
        raise ValueError("Ref Inventory paths must be safe Characters-relative image paths (use /).")
    return parts


def inventory(timeline):
    if "refInventory" not in timeline:
        return {"version": 1, "loadouts": [{}, {}, {}]}
    value = timeline["refInventory"]
    if isinstance(value, dict) and value.get('version') == 2:
        return _validate_v2(value)
    if not isinstance(value, dict) or not {"version", "loadouts"} <= set(value) <= {"version", "loadouts", "enabled"} or type(value["version"]) is not int or value["version"] != 1:
        raise ValueError("Ref Inventory requires refInventory version 1 and loadouts.")
    enabled = value.get("enabled", True)
    if type(enabled) is not bool:
        raise ValueError("Ref Inventory enabled must be a boolean.")
    loadouts = value["loadouts"]
    if not isinstance(loadouts, list) or len(loadouts) != 3:
        raise ValueError("Ref Inventory requires exactly three loadouts.")
    normalized, seen = [], set()
    for row in loadouts:
        if not isinstance(row, dict) or set(row).difference(SLOTS):
            raise ValueError("Ref Inventory loadouts may contain only head, hand, body and foot slots.")
        result = {}
        for slot in SLOTS:
            if slot not in row:
                continue
            path = row[slot]
            _parts(path)
            if path.casefold() in seen:
                raise ValueError(f"Ref Inventory: duplicate image {path!r}; select it in only one slot.")
            seen.add(path.casefold())
            result[slot] = path
        normalized.append(result)
    return {"version": 1, "loadouts": normalized, "enabled": enabled}


def _checked(path, allowed):
    info = path.lstat()
    if not allowed(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError("Ref Inventory does not allow links, reparse points or nonregular files.")
    return info


def _root():
    base = Path(folder_paths.get_input_directory()).resolve(strict=True)
    root = base / "Characters"
    _checked(root, stat.S_ISDIR)
    return root


def _pair(root, value):
    parts = _parts(value)
    parent = root
    for part in parts[:-1]:
        parent /= part
        _checked(parent, stat.S_ISDIR)
    image = parent / parts[-1]
    sidecar = image.with_suffix(".txt")
    for file in (image, sidecar):
        _checked(file, stat.S_ISREG)
        if file.resolve(strict=True) != file:
            raise ValueError("Ref Inventory files must be inside Characters without redirects.")
    return image, sidecar


def _read(file, limit=None):
    info = _checked(file, stat.S_ISREG)
    with file.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino):
            raise ValueError("Ref Inventory file changed while opening; queue again.")
        if limit is None:
            result = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            result = stream.read(limit + 1)
            if len(result) > limit:
                raise ValueError("Ref Inventory sidecar exceeds 64 KiB.")
        end = os.fstat(stream.fileno())
        if (end.st_size, end.st_mtime_ns) != (opened.st_size, opened.st_mtime_ns):
            raise ValueError("Ref Inventory file changed while reading; queue again.")
    return result


def _validate_v2(value):
    def objects(row, key):
        items = row.get(key)
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise ValueError(f'Invalid Ref Inventory {key}')
        return items

    def validate(row):
        if type(row.get('enabled', True)) is not bool:
            raise ValueError('Inventory enabled must be boolean')
        segments = row.get('segments')
        if segments is not None and (not isinstance(segments, list) or any(type(n) is not int or not 1 <= n <= 64 for n in segments)):
            raise ValueError('Ref Inventory segment assignments must be 1-based segment numbers')
        for field in ('name', 'description'):
            if not isinstance(row.get(field, ''), str):
                raise ValueError(f'Invalid inventory {field}')

    validate(value)
    for char in objects(value, 'characters'):
        validate(char)
        for group in objects(char, 'categories'):
            validate(group)
            for item in objects(group, 'images'):
                validate(item)
                _parts(item.get('path'))
    return value


def selected(value, number):
    def active(row):
        return row.get('enabled', True) and (row.get('segments') is None or number in row['segments'])
    if not value.get('enabled', True):
        return []
    result = []
    for i, char in enumerate(value['characters'], 1):
        if not active(char):
            continue
        for group in char['categories']:
            if not active(group):
                continue
            for item in group['images']:
                if active(item):
                    result.append(dict(path=item['path'], subject=char.get('name', '').strip() or f'Subject {i}',
                                       category=group.get('name', '').strip(), legacy=item.get('legacy') is True,
                                       description=' '.join(s.strip() for s in (char.get('description', ''), item.get('description', '')) if s.strip())))
    return result


def input_image(path):
    root = Path(folder_paths.get_input_directory()).resolve(strict=True)
    image = root
    for part in _parts(path)[:-1]:
        image /= part
        _checked(image, stat.S_ISDIR)
    image /= _parts(path)[-1]
    _checked(image, stat.S_ISREG)
    if image.resolve(strict=True) != image:
        raise ValueError('Ref Inventory image must be inside input without redirects')
    return image


def file_stamp(row):
    path = row['path']
    try:
        image = input_image(path)
        info = dict(path=path, image_sha256=_read(image))
        if row.get('legacy') and image.with_suffix('.txt').exists():
            info['sidecar_sha256'] = hashlib.sha256(_read(image.with_suffix('.txt'), MAX_SIDECAR_BYTES)).hexdigest()
        return info
    except (OSError, ValueError) as exc:
        raise ValueError(f'Ref Inventory image unavailable: {path!r}. Replace it or turn off this reference.') from exc


def snapshot(value):
    """Resolve and hash the selected pairs; don't record absolute paths in plans."""
    if value.get('version') == 2:
        records = {}
        for n in range(1, 65):
            for item in selected(value, n):
                records[(item['path'], item['legacy'])] = item
        return [file_stamp(item) for item in records.values()]
    rows = value["loadouts"]
    if not value.get("enabled", True) or not any(rows):
        return []
    result, seen_files = [], set()
    for row in rows:
        for path in row.values():
            try:
                image, sidecar = _pair(_root(), path)
                info = image.stat()
                identity = (info.st_dev, info.st_ino) if info.st_ino else image
                if identity in seen_files:
                    raise ValueError("duplicate image (including file aliases)")
                seen_files.add(identity)
                text = _read(sidecar, MAX_SIDECAR_BYTES)
                result.append(dict(path=path, image_sha256=_read(image),
                                   sidecar_sha256=hashlib.sha256(text).hexdigest()))
            except (OSError, ValueError, RuntimeError) as exc:
                raise ValueError(f"Ref Inventory: unavailable or invalid image/sidecar pair {path!r} ({type(exc).__name__ if isinstance(exc, OSError) else exc}).") from exc
    return result


def load_pair(path, stamp):
    """Check a planned pair before handing it to the installed Outfit RefMod."""
    image, sidecar = _pair(_root(), path)
    text = _read(sidecar, MAX_SIDECAR_BYTES)
    if (stamp["path"] != path or stamp["sidecar_sha256"] != hashlib.sha256(text).hexdigest()
            or stamp["image_sha256"] != _read(image)):
        raise ValueError("Image or sidecar changed after planning; queue again.")
    return image, text


def catalogue():
    try:
        root = _root()
    except (OSError, ValueError):
        return []
    items = []
    for directory, subdirs, files in os.walk(root, followlinks=False):
        parent = Path(directory)
        for name in subdirs[:]:
            try:
                _checked(parent / name, stat.S_ISDIR)
            except (OSError, ValueError):
                subdirs.remove(name)
        for name in files:
            if Path(name).suffix.lower() not in EXTENSIONS:
                continue
            path = (parent / name).relative_to(root).as_posix()
            try:
                image = input_image('Characters/' + path)
                with Image.open(image) as preview:
                    if preview.format not in FORMATS:
                        continue
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
                continue
            query = urlencode({"filename": name, "subfolder": image.parent.relative_to(root.parent).as_posix(),
                               "type": "input", "preview": "webp;80"})
            items.append({"path": path, "thumbnail": "/view?" + query})
    return sorted(items, key=lambda item: (item["path"].casefold(), item["path"]))


@PromptServer.instance.routes.get(ROUTE)
async def catalogue_route(request):
    return web.json_response({"items": await asyncio.to_thread(catalogue)}, headers={"Cache-Control": "no-store"})
