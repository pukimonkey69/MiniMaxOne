"""Explicit H3 model choices. Only resolve installed catalog entries, never remote URLs."""
from pathlib import Path

FILES = {
    'diffusion_model': ('diffusion_models','--checkpoint','minimaxH3INT8INT4_ref2vaINT8Pruned.safetensors'),
    'text_encoder': ('text_encoders','--text-encoder','qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'),
    'video_vae_encoder': ('vae','--video-vae','minimax_h3_video_vae_fp16.safetensors'),
    'video_vae_decoder': ('vae','--video-vae-decode','minimax_h3_video_vae_int8_convrot.safetensors'),
    'audio_vae': ('vae','--audio-vae','minimax_h3_audio_vae_fp32.safetensors'),
}
OPTIONS = {
    'model_precision':['int8','bf16','w4a8','w4a4','nvfp4','nvfp4a8'],
    'text_precision':['auto','nvfp4a8','nvfp4','int8','bf16','int4','w4a8','w4a16'],
    'attention':['auto','dense','spark'],
    'attention_precision':['auto','fp8','int8','fp4'],
    'vram_budget':['auto','28gb','24gb','20gb','16gb','12gb','8gb','6gb','4gb','3gb'],
}

def catalog(folders,kind):
    return [s for s in folders.get_filename_list(kind) if s.lower().endswith('.safetensors')]

class Loader:
    CATEGORY='MiniMax One/Tela'
    RETURN_TYPES=('MINIMAX_ONE_TELA_MODEL',)
    RETURN_NAMES=('tela_model',)
    FUNCTION='select'
    DESCRIPTION='Select local Tela-compatible H3 video weights. H3 files appear first. Other installed safetensors may not be compatible. Use a matching model precision and LoRA. No PyTorch model is loaded.'

    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths as folders
        inputs={}
        for key,(kind,_,preferred) in FILES.items():
            names=catalog(folders,kind)
            names.sort(key=lambda s:(s!=preferred,'h3' not in s.lower(),s.lower()))
            inputs[key]=(names or ['(no installed weights)'],{'tooltip':f'Select a compatible MiniMax H3 {key.replace("_"," ")}. Other file types and unrelated model families will not work.'})
        for key,choices in OPTIONS.items():
            inputs[key]=(choices,{'default':choices[0]})
        return {'required':inputs}

    def select(self,**kwargs):
        return (dict(kwargs),)


def arguments(settings,folders):
    if settings is None: # old saved graphs
        return ['--checkpoint',FILES['diffusion_model'][2],'--text-encoder',FILES['text_encoder'][2],'--quant','dit=int8','--quant','text=nvfp4a8'], FILES['diffusion_model'][2]
    opts={}
    for key,choices in OPTIONS.items():
        opts[key]=settings[key]
        if opts[key] not in choices: raise ValueError(f'Unsupported Tela option: {key}')
    command=[]
    for key,(kind,flag,_) in FILES.items():
        name=settings[key]
        if name not in catalog(folders,kind): raise ValueError(f'Missing Tela {key}: {name}. Refresh the model list and reselect.')
        selected=Path(folders.get_full_path_or_raise(kind,name)).resolve(strict=True)
        if not selected.is_file() or not any(Path(d).resolve() in selected.parents for d in folders.get_folder_paths(kind)):
            raise ValueError(f'Invalid model path: {name}')
        command.extend([flag,selected.as_posix()])
    command.extend(['--quant','dit='+opts['model_precision'],'--quant','text='+opts['text_precision'],'--vram-budget',opts['vram_budget']])
    if opts['attention']!='auto': command.extend(['--spark','on' if opts['attention']=='spark' else 'off'])
    if opts['attention_precision']!='auto': command.extend(['--quant','attn='+opts['attention_precision']])
    for kind,flag in [('video_vae_encoder','vae-video-enc'),('video_vae_decoder','vae-video-dec')]:
        name=Path(settings[kind]).name.lower()
        for fmt in ('int8','fp16'):
            if fmt in name:
                command.extend(['--quant',flag+'='+fmt]); break
    return command, settings['diffusion_model']+' · '+opts['model_precision']
