"""Local-only boundary for the bundled Clip Bin / timeline API."""
from functools import wraps
from ipaddress import ip_address
from urllib.parse import urlsplit


def _loopback(host):
    if host == 'localhost':
        return True
    addr = ip_address(host)
    return addr.is_loopback or getattr(addr, 'ipv4_mapped', None) and addr.ipv4_mapped.is_loopback


def local_only(handler):
    from aiohttp import web

    @wraps(handler)
    async def guarded(request):
        try:
            host = request.host.lower()
            origin = request.headers.get('Origin')
            site = request.headers.get('Sec-Fetch-Site', 'same-origin')
            if not (_loopback(request.remote) and _loopback(urlsplit('//' + host).hostname)):
                raise ValueError
            if site not in ('same-origin', 'none') or (origin and origin.lower() != f'{request.scheme}://{host}'):
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            return web.json_response({'success': False, 'error': 'Local same-origin access only'}, status=403)
        try:
            data = request.query
            if request.method == 'POST':
                if request.content_type != 'application/json':
                    return web.json_response({'success': False, 'error': 'Expected JSON'}, status=415)
                if request.content_length is None or request.content_length > 65536 or 'Content-Encoding' in request.headers:
                    return web.json_response({'success': False, 'error': 'Invalid payload size'}, status=413)
                data = await request.json()
                if not isinstance(data, dict):
                    raise ValueError
            # Upstream silently strips unsafe characters; never redirect an
            # invalid destructive request to a different or default project.
            if 'project' in data:
                project = data['project']
                if not isinstance(project, str) or not project.strip() or len(project) > 160 or not all(c.isalnum() or c in ' _-' for c in project):
                    raise ValueError
            for key in ('clip_id', 'parent_clip_id'):
                value = data.get(key, '')
                if not isinstance(value, str) or len(value) > 200 or not all(c.isalnum() or c in '_-' for c in value):
                    raise ValueError
            if handler.__name__ in ('handle_delete_clip', 'handle_reset_timeline_project', 'handle_reset_timeline_chunk') and 'project' not in data:
                raise ValueError
            return await handler(request)
        except (ValueError, TypeError, OverflowError, OSError):
            return web.json_response({'success': False, 'error': 'Invalid request or unavailable project'}, status=400)
    return guarded
