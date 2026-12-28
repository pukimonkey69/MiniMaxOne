"""Optional first-second inspection. No frame replacement or filesystem I/O."""
import base64
import io as streams
import re
from aiohttp import web
from PIL import Image
from comfy_api.latest import io
from server import PromptServer

OPENING_ID = 'MiniMaxOneOpeningStrip'


class OpeningStrip(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=OPENING_ID, category='MiniMax One/Internal', is_dev_only=True,
                         inputs=[io.Image.Input('images'), io.String.Input('session')],
                         outputs=[io.Image.Output()])

    @classmethod
    def execute(cls, images, session):
        server = PromptServer.instance
        client = getattr(server, 'client_id', None)
        if client:
            frames = []
            for i in [0, 1, 4, 11, 23]:
                if i >= len(images):
                    break
                rgb = images[i, :, :, :3].detach().float().mul(255).clamp_(0, 255).round_().byte().cpu()
                image = Image.fromarray(rgb.numpy())
                image.thumbnail((960, 960), Image.Resampling.LANCZOS)
                with streams.BytesIO() as data:
                    image.save(data, 'JPEG', quality=94)
                    frames.append(dict(number=i+1, jpeg=base64.b64encode(data.getvalue()).decode('ascii')))
            server.send_sync('mmone-opening', {'id':session, 'frames':frames}, client)
        return io.NodeOutput(images)


@PromptServer.instance.routes.post('/minimax-one/clear-segments')
async def clear_segments(request):
    from ..planner.one_ram import clear_ram_checkpoints
    try:
        data = await request.json()
        session = data.get('id') if isinstance(data, dict) else None
    except (ValueError, TypeError):
        session = None
    if not isinstance(session, str) or not re.fullmatch(r'[A-Za-z0-9_-]{8,128}', session):
        raise web.HTTPBadRequest(text='Invalid planner ID')
    clear_ram_checkpoints(session)
    return web.json_response({'cleared':True})
