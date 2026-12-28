"""Local-only client for Tela's documented /v1/videos API."""
from contextlib import contextmanager
import http.client
import json
import logging
import os
import re
import time
import uuid
from pathlib import PureWindowsPath


def local_file(root, name):
    if not isinstance(name, str) or not name or ':' in name or PureWindowsPath(name).anchor:
        raise ValueError('Tela references must be input-relative files.')
    parts = name.replace('\\', '/').split('/')
    if any(p in ('', '.', '..') or p.endswith((' ', '.')) or any(ord(c) < 32 for c in p) for p in parts):
        raise ValueError('Invalid Tela reference path.')
    root = root.resolve(strict=True)
    file = root.joinpath(*parts).resolve(strict=True)
    if root not in file.parents or not file.is_file() or file.suffix.lower() not in {'.png', '.jpeg', '.jpg', '.mp4'}:
        raise ValueError('Use a PNG/JPEG or MP4 inside the ComfyUI input folder.')
    return file.as_posix()


def prepare(plan, prompt, seed, extra, root):
    timeline = plan['timeline']
    if 'fl2va' in plan or timeline.get('videoClips') or timeline.get('audios'):
        raise ValueError('Tela subset: no FL2VA or timeline audio/video. Supply whole MP4 references via extra_input_files.')
    width, height, frames = plan['width'], plan['height'], plan['length']
    if not all(type(v) is int and v > 0 for v in (width, height, frames)) or (frames - 5) % 17:
        raise ValueError('Invalid H3 segment dimensions or length.')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('A prompt is required.')
    names = [a['file'] for a in timeline.get('images', []) if a.get('file')] + extra
    refs = [local_file(root, name) for name in names]
    pictures = sum(not r.lower().endswith('.mp4') for r in refs)
    if pictures > 9 or len(refs) - pictures > 2:
        raise ValueError('Tela subset supports up to nine images and two videos.')
    for kind, limit in [('Picture', pictures), ('Video', len(refs) - pictures), ('Audio', 0)]:
        for index in re.findall(r'<' + kind + r'\s+(\d+)>', prompt, re.I):
            if not 1 <= int(index) <= limit:
                raise ValueError(f'Tela: missing {kind} {index} reference.')
    payload = {'prompt': prompt, 'seed': seed, 'frames': frames, 'size': f'{width}x{height}'}
    if refs:
        payload['refs'] = refs
    return payload


@contextmanager
def connect(method, path, body=None, timeout=15):
    conn = http.client.HTTPConnection('127.0.0.1', 8765, timeout=timeout)
    headers = {'Content-Type': 'application/json'}
    if os.getenv('TELA_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['TELA_API_KEY']
    try:
        conn.request(method, path, None if body is None else json.dumps(body).encode(), headers)
        with conn.getresponse() as response:
            if not 200 <= response.status < 300:
                raise RuntimeError(f'Tela {method} {path}: HTTP {response.status}: ' + response.read(512).decode(errors='replace'))
            yield response
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError(f'Tela HTTP or file error (check local server 127.0.0.1:8765 and output folder): {exc}') from exc
    finally:
        conn.close()


def render(payload, directory, seconds, check, progress):
    deadline = time.monotonic() + seconds
    def remaining():
        check()
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError('Tela job timed out; active jobs may still be running.')
        return min(15, left)

    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ('MiniMaxOne_Tela_' + uuid.uuid4().hex + '.mp4')
    partial = target.with_suffix('.part')
    with connect('POST', '/v1/videos', payload, remaining()) as response:
        job = json.load(response).get('id')
    if not isinstance(job, str) or not re.fullmatch('[a-zA-Z0-9_-]{1,160}', job):
        raise RuntimeError('Invalid Tela job identifier.')
    url = '/v1/videos/' + job
    status = f'Tela {job} completed'
    try:
        while True:
            with connect('GET', url, timeout=remaining()) as response:
                data = json.load(response)
            if data.get('status') == 'completed':
                break
            if data.get('status') not in ('queued', 'in_progress', 'running', 'processing', 'pending'):
                raise RuntimeError(f"Tela {job}: {data.get('status')} {data.get('error', '')}")
            progress(max(0, min(99, int(data.get('progress') or 0))))
            time.sleep(min(1, remaining()))
        with connect('GET', url + '/content', timeout=remaining()) as response, partial.open('xb') as out:
            expected = response.getheader('Content-Length')
            if response.getheader('Content-Type', '').split(';')[0].strip().lower() != 'video/mp4':
                raise RuntimeError('Tela content is not video/mp4.')
            while block := response.read(1024 * 1024):
                remaining()
                if not out.tell() and block[4:8] != b'ftyp':
                    raise RuntimeError('Invalid MP4 header.')
                out.write(block)
            if not out.tell() or (expected is not None and int(expected) != out.tell()):
                raise RuntimeError('Incomplete Tela video download.')
        partial.replace(target)
        progress(100)
    finally:
        partial.unlink(missing_ok=True)
        try:
            with connect('DELETE', url, timeout=3):
                pass
        except Exception as exc:
            status += '; server job cleanup unsuccessful'
            logging.warning('Tela cleanup for %s failed: %s', job, exc)
    return str(target), status
