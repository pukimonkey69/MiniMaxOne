"""Unified MiniMax One for ComfyUI. Keep existing workflow identifiers intact."""
from pathlib import Path
from aiohttp import web
from server import PromptServer
from . import planner, sampler

WEB_DIRECTORY = './web'
NODE_CLASS_MAPPINGS = {**planner.NODE_CLASS_MAPPINGS, **sampler.NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {**planner.NODE_DISPLAY_NAME_MAPPINGS, **sampler.NODE_DISPLAY_NAME_MAPPINGS,
                              'MiniMaxH3TimelinePlanner': 'MiniMax One · Material Planner'}

__version__ = '2.0.0'
from .audio_timing import AudioTiming
NODE_CLASS_MAPPINGS['MiniMaxOneAudioTiming'] = AudioTiming
NODE_DISPLAY_NAME_MAPPINGS['MiniMaxOneAudioTiming'] = 'MiniMax One · Audio Timing (24 fps)'
from .planner import prompt_injector
NODE_CLASS_MAPPINGS['MiniMaxOnePromptInjector'] = prompt_injector.PromptInjector
NODE_DISPLAY_NAME_MAPPINGS['MiniMaxOnePromptInjector'] = 'MiniMax One · Prompt Injector'
from .planner import image_loader
NODE_CLASS_MAPPINGS['MiniMaxOneImageLoader'] = image_loader.ImageLoader
NODE_DISPLAY_NAME_MAPPINGS['MiniMaxOneImageLoader'] = 'MiniMax One · Image Loader'
from . import tela
NODE_CLASS_MAPPINGS.update(tela.NODE_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(tela.NODE_DISPLAY_NAME_MAPPINGS)

from . import prefixstream
from .prefixstream.engine.local_routes import local_only
prefixstream.install(PromptServer.instance.routes, NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS)
prompt_injector.register_routes(PromptServer.instance.routes, local_only)
image_loader.register_routes(PromptServer.instance.routes, local_only)

# Astra Prompt Receiver imports the old absolute helper URL. Serve just that file,
# without publishing the old package as another extension.
@PromptServer.instance.routes.get('/extensions/ComfyUI-MiniMaxH3-TimelineDirector-Plus/segment_windows.mjs')
async def legacy_segment_windows(request):
    return web.FileResponse(Path(__file__).parent / 'web' / 'segment_windows.mjs',
                            headers={'Content-Type': 'text/javascript'})

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'WEB_DIRECTORY']
