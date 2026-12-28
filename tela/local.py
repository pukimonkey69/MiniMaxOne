"""Direct native H3 render with a per-job LoRA Manager stack. No HTTP service."""
import math
import os
import re
import subprocess
import tempfile
import time
import uuid
from pathlib import Path


def resolve_stack(entries, folders):
    resolved = []
    seen = set()
    roots = [Path(r).resolve() for r in folders.get_folder_paths('loras')]
    for row in entries:
        name, weight = row[:2]
        if not math.isfinite(float(weight)) or abs(float(weight)) > 100:
            raise ValueError('Invalid LoRA model strength.')
        if not float(weight):
            continue
        candidate = Path(name)
        if not candidate.is_absolute():
            candidate = Path(folders.get_full_path_or_raise('loras', str(candidate)))
        p = candidate.resolve(strict=True)
        if not any(root in p.parents for root in roots) or not p.is_file() or p.suffix.lower() != '.safetensors':
            raise ValueError('Select a .safetensors LoRA from ComfyUI’s LoRA folders.')
        if p in seen:
            raise ValueError(f'{p.name} is enabled twice. Remove it from the planner or LoRA Manager.')
        seen.add(p)
        resolved.append((p,float(weight)))
    return resolved


class Local:
    CATEGORY = 'MiniMax One/Tela'
    FUNCTION = 'run'
    OUTPUT_NODE = True
    RETURN_TYPES = ('STRING','STRING','VIDEO')
    RETURN_NAMES = ('mp4_path','status','Finished Video')
    DESCRIPTION = 'Tela native Ref2VA. Model strengths from Lora Stacker (LoraManager); CLIP weights and trigger words are not applied. For Turbo 8 use Euler, 8 steps.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'request':('MINIMAX_ONE_TELA_REQUEST',),
                            'steps':('INT',{'default':8,'min':1,'max':100}),
                            'sampler':(['euler','res_multistep','res_2s'],),
                            'lora_mode':(['fold','branch'],),
                            'audio':(['generate','none'],),
                            'require_lora':('BOOLEAN',{'default':True,'tooltip':'Prevent accidentally rendering an eight-step Turbo job without its LoRA.'})},
                'optional':{'lora_stack':('LORA_STACK',),'tela_model':('MINIMAX_ONE_TELA_MODEL',)}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    def run(self,request,steps=8,sampler='euler',lora_mode='fold',audio='generate',require_lora=True,lora_stack=None,tela_model=None):
        import folder_paths as folders
        from comfy.model_management import throw_exception_if_processing_interrupted as check
        from .client import local_file
        exe = Path(os.environ.get('MINIMAX_ONE_TELA_EXE','D:/ComfyUI_windows_portable/tela-0.5.23/bin/tela.exe'))
        models = Path(os.environ.get('MINIMAX_ONE_TELA_MODELS','D:/ComfyUI_Models/models'))
        if not exe.is_file() or not models.is_dir():
            raise FileNotFoundError('Check MINIMAX_ONE_TELA_EXE and MINIMAX_ONE_TELA_MODELS. Native Windows Tela required.')
        stack = resolve_stack(list(request.get('planner_loras',[])) + list(lora_stack or []), folders)
        if require_lora and not stack:
            raise ValueError('No active LoRA. Enable Ref2VA Turbo 8 in Lora Stacker or turn off require_lora for base inference.')
        if not re.fullmatch(r'\d+x\d+',request['size']) or lora_mode not in ('fold','branch') or sampler not in ('euler','res_multistep','res_2s') or audio not in ('generate','none'):
            raise ValueError('Invalid Tela job settings.')
        refs = []
        root = Path(folders.get_input_directory()).resolve()
        for ref in request.get('refs',[]):
            refs.append(local_file(root,Path(ref).resolve().relative_to(root).as_posix()))
        dest = Path(folders.get_output_directory())/'Tela'
        dest.mkdir(exist_ok=True,parents=True)
        path = dest/('MiniMaxOne_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]+'.mp4')
        from .models import arguments
        model_args, model_label = arguments(tela_model, folders)
        cmd = [str(exe),'render','--models',models.as_posix(),*model_args,
               '--frames',str(int(request['frames'])),'--size',request['size'],'--seed',str(int(request['seed'])),
               '--steps',str(int(steps)),'--sampler',sampler,'--audio',audio]
        for ref in refs:
            cmd.extend(['--ref',ref])
        for p,w in stack:
            cmd.extend(['--lora',f'{p.as_posix()}:{w}:{lora_mode}'])
        description = ', '.join(f'{p.name} × {w:g}' for p,w in stack) or 'base only'
        description = model_label + '\n' + description
        print(f'[MiniMax One] Tela {request["size"]}, {steps} steps: {description}',flush=True)
        start=time.monotonic()
        with tempfile.TemporaryDirectory(dir=dest,prefix='render_') as tmp:
            text = Path(tmp)/'prompt.txt'; text.write_text(request['prompt'],encoding='utf-8')
            movie = Path(tmp)/'video.mp4'
            cmd.extend(['--prompt','@'+text.as_posix(),'-o',movie.as_posix()])
            with tempfile.TemporaryFile() as logs:
                check()
                proc = subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=logs,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                try:
                    while proc.poll() is None:
                        check()
                        if time.monotonic()-start > 7200:
                            raise TimeoutError('Tela exceeded two hours.')
                        try: proc.wait(timeout=.5)
                        except subprocess.TimeoutExpired: pass
                finally:
                    if proc.poll() is None:
                        proc.kill();proc.wait()
                if proc.returncode or not movie.is_file() or movie.stat().st_size<256:
                    logs.seek(max(0,logs.tell()-1600))
                    raise RuntimeError(f'Tela exit {proc.returncode}: '+logs.read().decode('utf-8','replace'))
            movie.replace(path)
        status = f'Tela · {request["size"]} · {request["frames"]} frames · {time.monotonic()-start:.1f}s\n{description}\n{path}'
        from comfy_api.latest import InputImpl
        video = InputImpl.VideoFromFile(str(path))
        return {'ui':{'images':[{'filename':path.name,'subfolder':'Tela','type':'output','metadata':{'kind':'video'}}],'animated':[True]},'result':(str(path),status,video)}
