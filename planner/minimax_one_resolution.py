"""Size calculation shared by the MiniMax One planner controls."""
import math
import re
from numbers import Real

from comfy_extras.nodes_resolution import ASPECT_RATIOS, ResolutionSelector

RATIOS = ["1:1", "4:3", "3:2", "16:9", "21:9"]
ORIENTATIONS = ["landscape", "portrait"]
def _number(name, value, minimum, maximum, integer=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite {'integer' if integer else 'number'}")
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError):
        finite = False
    if not finite or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be finite and between {minimum} and {maximum}")
    if integer and not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    return value


def resolution_dimensions(aspect_ratio, orientation, megapixels, multiple, custom_resolution):
    """Validated dimensions; explicit WxH preserves its own orientation and rounds."""
    if not isinstance(aspect_ratio, str) or aspect_ratio not in RATIOS:
        raise ValueError("Unsupported aspect_ratio")
    if not isinstance(orientation, str) or orientation not in ORIENTATIONS:
        raise ValueError("Unsupported orientation")
    _number("megapixels", megapixels, 0.1, 16)
    _number("multiple", multiple, 8, 128, integer=True)
    if (multiple - 8) % 4:
        raise ValueError("multiple must be 8..128 in increments of 4")
    if not isinstance(custom_resolution, str):
        raise ValueError("custom_resolution must be a string")
    custom = custom_resolution.strip()
    if custom:
        match = re.fullmatch(r"([0-9]{1,5})\s*[xX]\s*([0-9]{1,5})", custom)
        if match is None:
            raise ValueError("custom_resolution must be positive integer W x H (1..32768 each)")
        w, h = map(int, match.groups())
        if not (1 <= w <= 32768 and 1 <= h <= 32768):
            raise ValueError("Custom dimensions must each be 1..32768")
        dimensions = (round(w / multiple) * multiple, round(h / multiple) * multiple)
    else:
        w, h = map(int, aspect_ratio.split(":"))
        if orientation == "portrait":
            w, h = h, w
        native_label = next((label for label, ratio in ASPECT_RATIOS.items() if ratio == (w, h)), None)
        if native_label is not None:
            dimensions = tuple(ResolutionSelector.execute(native_label, megapixels, multiple).result)
        else:
            # Core has no 9:21 label. Use precisely its formula and rounding order.
            scale = math.sqrt(megapixels * 1024 * 1024 / (w * h))
            dimensions = (round(w * scale / multiple) * multiple, round(h * scale / multiple) * multiple)
    if min(dimensions) <= 0:
        raise ValueError("Dimensions round to zero; increase size or reduce multiple")
    return dimensions


