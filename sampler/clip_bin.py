"""Planner-owned Clip Bin: pick the parent, auto-save the take, and join a lineage into one MP4."""
import json
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import av
import folder_paths
import torch
from server import PromptServer

from ..prefixstream import nodes as bin_nodes
from ..prefixstream.engine.clip_bin_manager import get_clip_dir, load_project_index
from ..prefixstream.pipeline import latent_stitcher as stitch

SAVE_ID = 'MiniMaxOneClipBinAutoSave'
JOIN_ID = 'MiniMaxOneClipBinJoin'
SETTINGS = ('project_name', 'mode', 'filter_rating', 'clip_selection', 'custom_clip_path',
            'export_start_clip_id', 'branch_cut_frames', 'scene_cut_after_id')


def pick(settings):
    chosen = {key: settings[key] for key in SETTINGS if settings.get(key) not in (None, '')}
    return bin_nodes.MiniMaxClipBinPickerNode().pick_clip(**chosen)['result'][-1]


def prompt_text(timeline):
    segments = (timeline.get('segmentConfig') or {}).get('segments') or [{}]
    return str(segments[0].get('prompt') or timeline.get('globalPrompt') or '')


class AutoSave:
    """Internal output node, so the take is stored even when nothing else reads it."""
    CATEGORY = 'MiniMax One/Internal'
    DEV_ONLY = True
    OUTPUT_NODE = True
    RETURN_TYPES = ()
    FUNCTION = 'save'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'latent': ('LATENT',), 'images': ('IMAGE',), 'audio': ('AUDIO',),
                             'prompt': ('STRING', {'forceInput': True}), 'clip_context': ('MINIMAX_CLIP_CONTEXT',)}}

    def save(self, latent, images, audio, prompt, clip_context):
        clip_id = bin_nodes.MiniMaxClipBinSaverNode().save_clip(
            latent, images=images, audio=audio, prompt=prompt, clip_context=clip_context)['result'][0]
        PromptServer.instance.send_sync('minimax-one-clip-saved', {'clip_id': clip_id})
        return ()


class _FrameCounter:
    """Stands in for the video VAE: joining needs the timing of the lineage, not its pixels."""
    @staticmethod
    def decode(latent):
        frames = stitch.latent_steps_to_pixel_frames(int(latent.shape[2]))
        return torch.zeros(1, 1, 1, 1).expand(frames, 16, 16, 3)


def saved_chain(project, end, start=''):
    """[(video path, frames to keep)] from the root (or start) to the selected clip."""
    clips = {clip['clip_id']: clip for clip in load_project_index(project).get('clips', [])}
    if end not in clips:
        raise ValueError(f'Clip {end!r} is no longer in project {project!r}. Refresh the Clip Bin.')
    chain, cursor, child = [], end, None
    while cursor in clips:
        if any(clip['clip_id'] == cursor for clip, _ in chain):
            raise ValueError(f'The Clip Bin lineage loops at {cursor!r}.')
        clip = clips[cursor]
        keep = int(clip['frames'])
        # A mid-clip branch continues before this clip's end; its cut counts the hidden overlap too.
        if child and child.get('parent_end_frames') and child.get('link_type') != 'scene_cut':
            keep = min(keep, int(child['parent_end_frames']) - int(clip.get('minimax_prefix_frames') or 0))
        chain.append((clip, keep))
        if cursor == start:
            break
        child, cursor = clip, clip.get('parent_clip_id')
    result = []
    for clip, keep in reversed(chain):
        path = Path(get_clip_dir(project, clip['clip_id'])) / (clip.get('video_file') or 'video.mp4')
        if not path.is_file():
            raise ValueError(f"{clip.get('shot_tag') or clip['clip_id']} has no saved video. "
                             'Use the Clip Bin Lineage Decode node for this chain.')
        result.append((path, keep))
    return result


def _probe(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        codec = stream.codec_context
        return dict(frames=stream.frames, size=(codec.width, codec.height), tagged=int(codec.colorspace) == 1,
                    same=(codec.name, codec.width, codec.height, codec.pix_fmt, stream.average_rate,
                          int(codec.colorspace), bytes(codec.extradata or b'')))


def join_videos(parts, sound, target):
    """Copy the encoded frames when every clip matches; otherwise re-encode. Returns how it was done."""
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('ffmpeg is required to join clips and was not found in PATH.')
    probes = [_probe(path) for path, _ in parts]
    for (path, keep), info in zip(parts, probes):
        if info['frames'] < keep:
            raise ValueError(f"{path.parent.name} has {info['frames']} video frames but the Clip Bin expects {keep}.")
    copy = (probes[0]['same'][0] == 'h264' and all(info['same'] == probes[0]['same'] for info in probes)
            and all(info['frames'] == keep for (_, keep), info in zip(parts, probes)))
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        temp = Path(temp)
        command = [ffmpeg, '-y', '-v', 'error']
        if copy:
            listing = temp / 'clips.txt'
            listing.write_text(''.join("file '{}'\n".format(path.as_posix().replace("'", "'\\''"))
                                       for path, _ in parts), encoding='utf-8')
            command += ['-f', 'concat', '-safe', '0', '-i', str(listing)]
            video = ['-map', '0:v:0', '-c:v', 'copy']
            if not probes[0]['tagged']:
                # Clips saved before color tagging hold BT.601 data; say so, or players assume BT.709.
                video += ['-bsf:v', 'h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=6']
        else:
            for path, _ in parts:
                command += ['-i', str(path)]
            width, height = probes[0]['size']
            chains = [f'[{i}:v:0]trim=end_frame={keep},setpts=PTS-STARTPTS,scale={width}:{height}:'
                      f"in_color_matrix={'bt709' if info['tagged'] else 'bt601'}:out_color_matrix=bt709,"
                      f'setsar=1,format=yuv420p[v{i}]' for i, ((_, keep), info) in enumerate(zip(parts, probes))]
            chains.append(''.join(f'[v{i}]' for i in range(len(parts))) + f'concat=n={len(parts)}[v]')
            script = ';'.join(chains)
            video = ['-filter_complex', script, '-map', '[v]', '-r', '24', '-c:v', 'libx264', '-crf', '17',
                     '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
        if sound is not None:
            track = temp / 'sound.wav'
            pcm = sound['waveform'][0].clamp(-1, 1).mul(32767).round().to(torch.int16).t().contiguous().cpu()
            with wave.open(str(track), 'wb') as file:
                file.setnchannels(pcm.shape[1])
                file.setsampwidth(2)
                file.setframerate(int(sound['sample_rate']))
                file.writeframes(pcm.numpy().tobytes())
            command += ['-i', str(track)]
            video += ['-map', f"{1 if copy else len(parts)}:a:0", '-c:a', 'aac', '-b:a', '192k']
        partial = temp / 'joined.mp4'
        done = subprocess.run([*command, *video, '-movflags', '+faststart', str(partial)],
                              stdin=subprocess.DEVNULL, capture_output=True)
        if done.returncode:
            raise RuntimeError('ffmpeg could not join the clips: ' + done.stderr.decode('utf-8', 'replace')[-2000:])
        total = sum(keep for _, keep in parts)
        if _probe(partial)['frames'] != total:
            raise RuntimeError(f"The joined video has {_probe(partial)['frames']} frames instead of {total}.")
        os.replace(partial, target)
    return 'copied without re-encoding' if copy else 're-encoded because the clips differ'


class JoinClips:
    CATEGORY = 'MiniMaxH3/ClipBin'
    DESCRIPTION = 'Join saved Clip Bin videos into one MP4. Only the sound is decoded; no video VAE is needed.'
    OUTPUT_NODE = True
    RETURN_TYPES = ('STRING', 'STRING')
    RETURN_NAMES = ('video_path', 'report')
    FUNCTION = 'join'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {
            'lineage': ('STRING', {'forceInput': True, 'tooltip': 'Tree Picker lineage output.'}),
            'filename_prefix': ('STRING', {'default': 'MMH/Chain'}),
        }, 'optional': {'audio_vae': ('VAE', {'tooltip': 'MiniMax H3 audio VAE. Without it the video is silent.'})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float('nan')

    def join(self, lineage, filename_prefix, audio_vae=None):
        try:
            chosen = json.loads(lineage or '')
            project, end, start = chosen['project'], chosen['end_clip_id'], chosen.get('start_clip_id') or ''
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError('Select a saved clip in the Clip Bin before joining.') from exc
        parts = saved_chain(project, end, start)
        total = sum(keep for _, keep in parts)
        sound = None
        if audio_vae is not None:
            frames, sound, _ = stitch.decode_clip_bin_lineage_range(
                project, end, _FrameCounter(), audio_vae=audio_vae, start_clip_id=start)
            if len(frames) != total:
                raise ValueError(f'The saved videos have {total} frames but their latents have {len(frames)}. '
                                 'Use the Clip Bin Lineage Decode node for this chain.')
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        target = Path(folder) / f'{name}_{counter:05}_.mp4'
        how = join_videos(parts, sound, target)
        report = f"Joined {len(parts)} clip(s), {total / stitch.FPS:.1f} s, {how}{'' if sound else ', no sound'}."
        logging.info('[MiniMax One Clip Bin] %s %s', report, target)
        return {'ui': {'mm1_joined': [{'filename': target.name, 'subfolder': subfolder, 'type': 'output'}],
                       'mm1_report': [report]}, 'result': (str(target), report)}


NODE_CLASS_MAPPINGS = {SAVE_ID: AutoSave, JOIN_ID: JoinClips}
NODE_DISPLAY_NAME_MAPPINGS = {SAVE_ID: 'MiniMax One Clip Bin Auto Save (Internal)', JOIN_ID: 'MiniMax One · Join Clips'}
