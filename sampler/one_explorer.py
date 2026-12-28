"""Seed Explorer: isolated sampler expansion and a client-only in-memory filmstrip.

Neither helper publishes image data to Comfy's output history. The seed itself is
not a replay token: using a seed updates the planner, not the sampler's cache.
"""
import base64
import io as streams
import re

from PIL import Image
from comfy_api.latest import io
from comfy_execution.graph_utils import GraphBuilder, is_link
from server import PromptServer

from . import super_sampler as sampler

EXPLORER = 'MiniMaxOneSeedPreview'
RELAY = 'MiniMaxOneSeedFilmstrip'
EVENT = 'mmone:filmstrip'
_EXCLUDE = {'segment_save', 'rtx_vsr', 'grain_strength', 'seedseek_capture',
            'seedseek_replay', 'seedseek_selflift'}


def _audition(plan, index, seed):
    # Copy only the edited branches: FL2VA frames may be large tensor objects.
    if not isinstance(plan, dict) or plan.get('type') != 'MINIMAX_H3_TIMELINE_PLAN':
        raise ValueError('Seed Explorer requires the Material Planner Segment Plan output.')
    timeline = plan['timeline']
    config = timeline['segmentConfig']
    windows = config['segments']
    if config.get('mode') != 'timeline' or not 0 <= index < len(windows):
        raise ValueError('Seed Explorer: select a valid timeline segment.')
    if not re.fullmatch(r'[0-9]{1,20}', seed) or int(seed) > (1 << 64) - 1:
        raise ValueError('Invalid audition seed.')
    clean = []
    for i, window in enumerate(windows):
        one = dict(window.get('one') or {}, locked=False)
        if i == index:
            one['seed'] = seed
        clean.append(dict(window, one=one))
    options = dict(timeline.get('one') or {}, cacheEnabled=False, regen='all')
    return dict(plan, timeline=dict(timeline, one=options, segmentConfig=dict(config, segments=clean)))


def _branch(graph, number, seed):
    # Finalize's images input is the actual sampled segment, including Eros
    # refinement if configured. Its output, in contrast, is the accumulated film.
    get = sampler.segment_inputs(graph, number)
    _, final = get('finalize', 'MiniMaxH3FiniteSegmentFinalize')
    images = final['images']
    if not is_link(images) or images[0] not in graph:
        raise RuntimeError('Seed Explorer lost its segment image source.')
    keep = {}
    todo = [images]
    while todo:
        edge = todo.pop()
        if is_link(edge) and edge[0] in graph and edge[0] not in keep:
            entry = keep[edge[0]] = graph[edge[0]]
            if entry['class_type'] in {sampler.SAVE_ID, 'MiniMaxH3SegmentCheckpointSave'}:
                raise RuntimeError('Seed Explorer refused a branch containing a writer.')
            todo.extend(entry['inputs'].values())
    # Fail closed if a future sampler silently ignores per-segment overrides.
    sources = [v['inputs'].get('noise_seed' if v['class_type'] == 'RandomNoise' else 'seed')
               for key, v in keep.items()
               if (key.endswith(f'.noise_{number}') and v['class_type'] == 'RandomNoise') or
                  (key.endswith(f'.sample_{number}') and v['class_type'] == 'MiniMaxH3TimelineSelfLiftSampler')]
    if sources != [int(seed)]:
        raise RuntimeError('Seed Explorer: the selected sampler did not resolve the requested seed.')
    return keep, images, int(final['overlap_frames'])


def _frames(images, trim):
    count, height, width, channels = images.shape
    if not 0 <= trim < count or min(height, width) < 1 or channels < 3:
        raise ValueError('Seed Explorer received an invalid decoded segment.')
    # Sample the delivered interval, not the duplicate head dropped at the join.
    n = min(count - trim, 24)
    indexes = [trim + round(j * (count - trim - 1) / max(n - 1, 1)) for j in range(n)]
    frames = []
    for i in indexes:
        pixels = images[i, :, :, :3].detach().float().mul(255).round_().clamp_(0, 255).byte().cpu()
        image = Image.fromarray(pixels.numpy())
        image.thumbnail((384, 288), Image.Resampling.LANCZOS)
        with streams.BytesIO() as data:
            image.save(data, format='JPEG', quality=78)
            frames.append(base64.b64encode(data.getvalue()).decode('ascii'))
    return frames, count - trim


class SeedFilmstrip(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=RELAY, category=sampler.CATEGORY, is_dev_only=True,
                         inputs=[io.Image.Input('images'), io.Int.Input('trim'),
                                 io.String.Input('ticket'), io.String.Input('seed_text')],
                         outputs=[io.String.Output()])

    @classmethod
    def execute(cls, images, trim, ticket, seed_text):
        server = PromptServer.instance
        client = server.client_id
        if not client:
            raise RuntimeError('Seed Explorer requires a connected ComfyUI client.')
        frames, length = _frames(images, trim)
        server.send_sync(EVENT, {'ticket': ticket, 'seed': seed_text, 'frames': frames,
                                 'length': length}, client)
        return io.NodeOutput(ticket)


class SeedPreview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        schema = sampler.MiniMaxOneSuperSampler.define_schema()
        inputs = [x for x in schema.inputs if x.id not in _EXCLUDE]
        return io.Schema(node_id=EXPLORER, category=sampler.CATEGORY, is_dev_only=True,
                         enable_expand=True, is_output_node=True,
                         inputs=[*inputs, io.Int.Input('segment_index', min=0, max=63),
                                 io.String.Input('ticket'), io.String.Input('seed_text')],
                         outputs=[io.String.Output()])

    @classmethod
    def validate_inputs(cls, clip_file=None, video_vae_file=None, audio_vae_file=None):
        return sampler.MiniMaxOneSuperSampler.validate_inputs(clip_file, video_vae_file, audio_vae_file)

    @classmethod
    def execute(cls, finite_plan, segment_index, seed_text, ticket, **kwargs):
        if not PromptServer.instance.client_id or not re.fullmatch(r'[a-f0-9]{32}', ticket):
            raise ValueError('Seed Explorer needs a live client and a fresh ticket.')
        plan = _audition(finite_plan, segment_index, seed_text)
        settings = {k: v for k, v in kwargs.items() if k not in _EXCLUDE}
        if settings.get('prefixstream_context') is not None:
            raise ValueError('Seed Explorer cannot audition a Clip Bin branch. Disconnect prefixstream_context first.')
        # Filmstrips require the per-window decode, not the finished scene.
        settings['prefixstream_decode'] = False
        result = sampler.MiniMaxOneSuperSampler.execute(finite_plan=plan, **settings)
        branch, images, trim = _branch(result.expand, segment_index + 1, seed_text)
        builder = GraphBuilder()
        relay = builder.node(RELAY, images=images, trim=trim, ticket=ticket, seed_text=seed_text)
        branch.update(builder.finalize())
        return io.NodeOutput(relay.out(0), expand=branch)


NODE_CLASS_MAPPINGS = {EXPLORER: SeedPreview, RELAY: SeedFilmstrip}
