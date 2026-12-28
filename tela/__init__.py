"""Optional ComfyUI nodes. No connections or third-party imports at registration."""
import json
from pathlib import Path

from .client import prepare, render


class Plan:
    CATEGORY = 'MiniMax One/Tela'
    FUNCTION = 'build'
    RETURN_TYPES = ('MINIMAX_ONE_TELA_REQUEST', 'STRING')
    RETURN_NAMES = ('request', 'request_preview')
    DESCRIPTION = 'One independent raw segment only. Uses its prompt, dimensions, frames and images, not sampler settings or continuation.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'finite_plan': ('MINIMAX_H3_FINITE_SEGMENT_PLAN',),
            'segment': ('INT', {'default': 1, 'min': 1, 'max': 64}),
            'seed': ('INT', {'default': 42, 'min': 0, 'max': 2147483647}),
            'extra_input_files': ('STRING', {'default': '', 'multiline': True,
                'tooltip': 'Optional: one ComfyUI input-relative PNG/JPEG or MP4 per line.'})}}

    def build(self, finite_plan, segment, seed, extra_input_files=''):
        import folder_paths
        from ..planner import minimax_h3_finite_segments as plans, ref_inventory
        finite = plans._require_finite_plan(finite_plan)
        if not 1 <= segment <= finite['segment_count']:
            raise ValueError('Tela: select a segment within the plan.')
        selected = plans._finite_plan_for_segment(finite, segment)
        inventory = ref_inventory.inventory(finite['source_plan']['timeline'])
        extra = [s.strip() for s in extra_input_files.splitlines() if s.strip()]
        if inventory['version'] == 2:
            rows = ref_inventory.selected(inventory, segment)
            if any(row['legacy'] for row in rows):
                raise ValueError('Tela needs image files, not legacy inventory pairs.')
            extra = [row['path'] for row in rows] + extra
        elif inventory.get('enabled', True) and any(inventory['loadouts']):
            raise ValueError('Disable legacy Ref Inventory or use local v2 images.')
        payload = prepare(selected, finite['prompts'][segment - 1], seed, extra,
                          Path(folder_paths.get_input_directory()))
        from ..planner.one_segments import settings
        active = settings(finite, seed)[segment - 1].loras
        if active:
            payload['planner_loras'] = list(active)
        return payload, json.dumps(payload, indent=2, ensure_ascii=False)


class Render:
    CATEGORY = Plan.CATEGORY
    FUNCTION = 'save'
    OUTPUT_NODE = True
    RETURN_TYPES = ('STRING', 'STRING')
    RETURN_NAMES = ('mp4_path', 'status')
    DESCRIPTION = 'Queue an independent job on your local Tela server and save a new MP4 in ComfyUI output.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'request': ('MINIMAX_ONE_TELA_REQUEST',),
                             'timeout_minutes': ('INT', {'default': 60, 'min': 1, 'max': 720})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    def save(self, request, timeout_minutes):
        import folder_paths
        from comfy.model_management import throw_exception_if_processing_interrupted
        from comfy.utils import ProgressBar
        if request.get('planner_loras'):
            raise ValueError('Use Tela Local Render for per-job LoRAs instead of the HTTP node.')
        progress = ProgressBar(100)
        return render(request, Path(folder_paths.get_output_directory()), timeout_minutes * 60,
                      throw_exception_if_processing_interrupted, progress.update_absolute)


from .local import Local
from .models import Loader
NODE_CLASS_MAPPINGS = {'MiniMaxOneTelaModelLoader': Loader, 'MiniMaxOneTelaPlan': Plan, 'MiniMaxOneTelaRender': Render, 'MiniMaxOneTelaLocal': Local}
NODE_DISPLAY_NAME_MAPPINGS = {'MiniMaxOneTelaModelLoader': 'MiniMax One · Tela Model Loader', 'MiniMaxOneTelaLocal': 'MiniMax One · Tela Local Render', 'MiniMaxOneTelaPlan': 'MiniMax One · Tela Segment Request',
                              'MiniMaxOneTelaRender': 'MiniMax One · Tela Render & Save'}
