"""Bundled knoic PrefixStream. See LICENSE. No side effects on package import."""
import logging
import sys
from pathlib import Path

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .engine.clip_bin_api import register_clip_bin_routes


def _conflict(routes, current):
    loaded = getattr(sys.modules.get('nodes'), 'NODE_CLASS_MAPPINGS', {})
    duplicate = NODE_CLASS_MAPPINGS.keys() & (current.keys() | loaded.keys())
    if duplicate:
        return ', '.join(sorted(duplicate))
    for route in routes:
        if getattr(route, 'path', '').startswith(('/minimax/clip_bin/', '/minimax/timeline/')):
            return route.path
    # ComfyUI registers the route table after loading every pack. Detect a
    # sibling even when its loader hasn't run yet, irrespective of load order.
    package = Path(__file__).resolve().parents[1]
    roots = {package.parent} if package.parent.name == 'custom_nodes' else set()
    paths = sys.modules.get('folder_paths')
    if hasattr(paths, 'get_folder_paths'):
        roots.update(map(Path, paths.get_folder_paths('custom_nodes')))
    for root in roots:
        if not root.is_dir():
            continue
        for other in root.iterdir():
            if other.name.lower().endswith('.disabled') or other.resolve() == package:
                continue
            if (other / '__init__.py').is_file() and (other / 'engine/clip_bin_api.py').is_file() and (other / 'web/clip_bin_picker.js').is_file():
                return str(other)
    return None


def install(routes, classes, labels):
    from aiohttp import web
    endpoint = '/minimax_one/prefixstream/status'
    if any(getattr(r, 'path', '') == endpoint for r in routes):
        return
    conflict = _conflict(routes, classes)
    if conflict:
        logging.warning('MiniMax One: bundled PrefixStream disabled (conflict: %s). Disable standalone PrefixStream and restart to use bundled nodes and guarded routes.', conflict)
    else:
        register_clip_bin_routes()
        classes.update(NODE_CLASS_MAPPINGS)
        labels.update(NODE_DISPLAY_NAME_MAPPINGS)

    @routes.get(endpoint)
    async def prefixstream_status(request):
        return web.json_response({'enabled': not conflict}, headers={'Cache-Control': 'no-store'})
