"""Load one picture from anywhere on this PC and fit it for the Material Planner."""
import asyncio
from contextlib import contextmanager
import io
import os
from pathlib import Path

from aiohttp import web
import numpy as np
from PIL import Image, ImageOps
import torch

from . import one_media
from .minimax_h3_timeline_director import MAX_HTTP_MEDIA_DIMENSION, MAX_HTTP_MEDIA_PIXELS, MEDIA_EXTENSIONS

EXTENSIONS = MEDIA_EXTENSIONS["image"]
FORMATS = ("PNG", "JPEG", "WEBP", "BMP", "GIF", "TIFF")
MATCH = "Match video"
FITS = {"Crop": "crop", "Pad": "pad", "Stretch": "stretch"}
MAX_LISTED = 1000
THUMB_EDGE, PREVIEW_EDGE = 256, 1280


def _local_path(text):
    text = text.strip().strip('"').strip() if isinstance(text, str) else ""
    if not text:
        raise ValueError("Choose an image: enter its path or press Browse.")
    if "\0" in text:
        raise ValueError("That path is not valid.")
    if text.replace("\\", "/").startswith("//") or (os.name == "nt" and ":" in os.path.splitdrive(text)[1]):
        raise ValueError("Network paths are not supported. Use a path on this PC.")
    path = Path(text)
    if not path.is_absolute():
        raise ValueError("Enter the full path, for example C:\\Pictures\\photo.png")
    path = path.resolve()
    # Mapped drives and links only show their network target once resolved.
    if str(path).startswith("\\\\"):
        raise ValueError("Network paths are not supported. Use a path on this PC.")
    if not path.exists():
        raise ValueError(f"Not found: {path}")
    return path


@contextmanager
def _opened(path):
    if not path.is_file():
        raise ValueError(f"Choose an image file, not a folder: {path}")
    if path.suffix.lower() not in EXTENSIONS:
        raise ValueError(f"Not a supported image: {path.name}. Use PNG, JPG, WEBP, BMP, GIF or TIFF.")
    try:
        with Image.open(path, formats=FORMATS) as raw:
            if max(raw.size) > MAX_HTTP_MEDIA_DIMENSION or raw.width * raw.height > MAX_HTTP_MEDIA_PIXELS:
                raise ValueError(f"{path.name} is too large ({raw.width} x {raw.height}). "
                                 f"The limit is {MAX_HTTP_MEDIA_PIXELS / 1e6:.0f} megapixels.")
            yield raw
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot read {path.name} as an image.") from exc


def _rgb(raw):
    """Upright RGB. Transparent areas become white."""
    image = ImageOps.exif_transpose(raw)
    if image.mode.startswith("I"):  # 16-bit greyscale: convert() would clip it to white
        image = Image.fromarray((np.asarray(image) / 257).clip(0, 255).astype(np.uint8))
    if image.has_transparency_data:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    return image.convert("RGB")


class ImageLoader:
    CATEGORY = "MiniMax One"
    FUNCTION = "load"
    RETURN_TYPES = ("MINIMAX_H3_FL2VA_FRAMES", "IMAGE")
    RETURN_NAMES = ("FL2VA", "IMAGE")
    DESCRIPTION = ("Load a picture from anywhere on this PC as the planner's opening frame. "
                   "The opening frame is fitted to the video size; the reference always uses the whole picture.")

    @classmethod
    def INPUT_TYPES(cls):
        def number(kind, default, low, high, **extra):
            return (kind, {"default": default, "min": low, "max": high, "socketless": True, **extra})
        return {"required": {
            "path": ("STRING", {"default": "", "socketless": True, "tooltip": "Full path of an image on this PC."}),
            "size": ([MATCH, "Custom"], {"default": MATCH, "socketless": True,
                     "tooltip": "Size of the IMAGE output. The opening frame always takes the planner's video size."}),
            "width": number("INT", 1344, 32, 8192),
            "height": number("INT", 768, 32, 8192),
            "fit": (list(FITS), {"default": "Crop", "socketless": True}),
            "crop_x": number("FLOAT", 0.5, 0.0, 1.0, step=0.001, tooltip="0 keeps the left edge, 1 the right edge."),
            "crop_y": number("FLOAT", 0.5, 0.0, 1.0, step=0.001, tooltip="0 keeps the top edge, 1 the bottom edge."),
            "image_use": ([one_media.FRAME_AND_REFERENCE, one_media.FRAME_ONLY],
                          {"default": one_media.FRAME_AND_REFERENCE, "socketless": True,
                           "tooltip": "FL2VA uses an FL2VA checkpoint. First Frame + Reference uses a Ref2VA checkpoint."}),
        }, "optional": {
            # Filled by the page from the connected planner when queued. 0 means unknown.
            "match_width": number("INT", 0, 0, 16384),
            "match_height": number("INT", 0, 0, 16384),
        }}

    @classmethod
    def IS_CHANGED(cls, path, **kwargs):
        # Comfy already keys on every input value; only the file itself is invisible to it.
        try:
            path = _local_path(path)
            stat = path.stat()
            return f"{path}|{stat.st_mtime_ns}|{stat.st_size}"
        except (ValueError, OSError):
            return float("nan")  # execution reports the specific error

    def load(self, path, size, width, height, fit, crop_x, crop_y, image_use, match_width=0, match_height=0):
        with _opened(_local_path(path)) as raw:
            pixels = np.asarray(_rgb(raw), dtype=np.float32) / 255.0
        image = torch.from_numpy(pixels).unsqueeze(0)
        payload = {"image": image, "fit": FITS[fit], "crop_x": crop_x, "crop_y": crop_y, "image_use": image_use}
        if size == MATCH:
            width, height = match_width, match_height
        fitted = image
        if width and height:
            fitted = one_media.fit_endpoint(image, width, height, FITS[fit], crop_x, crop_y)
        return payload, fitted


def _row(path):
    return {"name": path.name or str(path), "path": str(path)}


def _browse(text):
    """An image's details, a folder's subfolders and images, or the drives for an empty path."""
    if not text.strip():
        drives = os.listdrives() if os.name == "nt" else ["/"]
        return {"folder": "", "parent": "", "folders": [_row(Path(drive)) for drive in drives], "images": [], "total": 0}
    path = _local_path(text)
    if not path.is_dir():
        with _opened(path) as raw:
            width, height = raw.size
            if raw.getexif().get(0x0112, 1) >= 5:  # these EXIF orientations swap the sides
                width, height = height, width
        return {"image": str(path), "width": width, "height": height, "stamp": str(path.stat().st_mtime_ns)}
    folders, images = [], []
    with os.scandir(path) as entries:
        for entry in entries:
            if entry.name.startswith((".", "$")):
                continue
            try:
                if entry.is_dir():
                    folders.append(entry.path)
                elif Path(entry.name).suffix.lower() in EXTENSIONS:
                    images.append((entry.stat().st_mtime, entry.path))
            except OSError:
                continue
    return {
        "folder": str(path), "parent": "" if path.parent == path else str(path.parent),
        "folders": [_row(Path(item)) for item in sorted(folders, key=str.casefold)[:MAX_LISTED]],
        "images": [_row(Path(item)) for _, item in sorted(images, reverse=True)[:MAX_LISTED]],
        "total": len(images),
    }


def _picture(text, edge):
    with _opened(_local_path(text)) as raw:
        raw.draft("RGB", (edge, edge))
        image = _rgb(raw)
    image.thumbnail((edge, edge))
    body = io.BytesIO()
    image.save(body, format="WEBP", quality=85)
    return body.getvalue()


def register_routes(routes, local_only):
    async def reply(work, *args):
        try:
            result = await asyncio.to_thread(work, *args)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except OSError:
            return web.json_response({"error": "Windows did not allow access to that folder or file."}, status=400)
        headers = {"Cache-Control": "no-store"}
        if isinstance(result, bytes):
            return web.Response(body=result, content_type="image/webp", headers=headers)
        return web.json_response(result, headers=headers)

    @routes.get("/minimax_one/image_loader/browse")
    @local_only
    async def browse(request):
        return await reply(_browse, request.query.get("path", ""))

    @routes.get("/minimax_one/image_loader/picture")
    @local_only
    async def picture(request):
        edge = PREVIEW_EDGE if request.query.get("view") == "preview" else THUMB_EDGE
        return await reply(_picture, request.query.get("path", ""), edge)
