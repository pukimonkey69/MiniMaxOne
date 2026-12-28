"""Opt-in PrefixStream adapter. Keep sample_N identities for One's RAM graph rewrite."""
import json
import torch
from comfy_api.latest import io

PRESETS = {'Off': None, 'Native': 'Off (Default)', 'Fixed Shot': 'Fixed Shot Keystone',
           'Dynamic Camera': 'Origin 1f (Global RoPE)'}
APPLY = 'MiniMaxOnePrefixContinue'
DECODE = 'MiniMaxOnePrefixDecode'
FL2VA_ERROR = ('FL2VA cannot continue a previous clip or use PrefixStream. Set Image Use to First Frame + Reference, '
               'or start a fresh clip with PrefixStream Off and no Tree Picker connected.')


def inputs():
    return [io.Boolean.Input('prefixstream_decode', optional=True, default=False,
                tooltip='Single Pass: stitch successive AV latents before decoding. Zero overlap starts a new scene.'),
            io.Combo.Input('prefixstream_preset', options=list(PRESETS), optional=True, default='Off',
                tooltip='Off keeps One sampling. Other modes replace Drift-Control at 5, 22, 39, … frame seams.'),
            io.Int.Input('prefixstream_overlap', optional=True, default=22, min=5, max=192, step=17,
                tooltip='Only for a single window continuing a Clip Bin parent. Included in the planned window length.'),
            io.Custom('MINIMAX_CLIP_CONTEXT').Input('prefixstream_context', optional=True,
                tooltip='Tree Picker clip_context. Single window: Single Pass with a preset, or SelfLift with Original / Per segment.')]


def validate(finite, preset, decode, context, overlap, *, single, fl2va, save, ram):
    if preset not in PRESETS:
        raise ValueError('Unknown PrefixStream preset')
    if fl2va:
        raise ValueError(FL2VA_ERROR)
    if not single or save:
        raise ValueError('PrefixStream requires Single Pass without raw MP4 segment export.')
    count = int(finite['segment_count'])
    seams = [0] + list(finite.get('segment_overlaps', [finite['overlap_frames']] * count)[1:])
    parent = None
    if context is not None:
        if count != 1 or preset == 'Off' or ram:
            raise ValueError('Clip Bin requires exactly one window, a PrefixStream preset and Segment RAM disabled.')
        if not isinstance(context, dict) or 'prev_latent' not in context:
            raise ValueError('Connect the PrefixStream Tree Picker clip_context output.')
        parent = context['prev_latent']
        if parent is not None:
            if not isinstance(parent, dict) or 'samples' not in parent:
                raise ValueError('Clip Bin parent has no AV latent.')
            if finite.get('trim_tail_frames'):
                raise ValueError('Clip Bin continuation requires an unpadded window.')
            seams[0] = overlap
            decode = True
    if len(seams) != count or any(type(n) is not int or (n != 0 and (n < 5 or n % 17 != 5)) for n in seams):
        raise ValueError('PrefixStream needs 0 (cut), 5, 22, 39, … frame seams; 1-frame guides are unsupported.')
    if parent is not None and not 5 <= overlap <= 192:
        raise ValueError('Choose a Clip Bin overlap of 5, 22, … 192 frames.')
    lengths = finite.get('segment_lengths')
    if lengths and any(n and (n >= lengths[i] or (i and n > lengths[i-1])) for i, n in enumerate(seams)):
        raise ValueError('PrefixStream overlap must fit the previous window and leave new frames in the next.')
    return seams, parent, decode


def selflift_parent(finite, preset, decode, context, overlap, *, fl2va, save, ram):
    from ..prefixstream.engine.continuation_state import SELFLIFT_CARRY_KEY
    from ..prefixstream.engine.h3_grid import latent_steps_to_pixel_frames
    from ..prefixstream.nodes import _unpack_latent
    if fl2va:
        raise ValueError(FL2VA_ERROR)
    if preset != 'Off' or decode:
        raise ValueError('SelfLift Clip Bin requires Original and Per segment in PrefixStream settings.')
    if (int(finite['segment_count']) != 1 or finite.get('trim_tail_frames') or save or ram):
        raise ValueError('SelfLift Clip Bin needs one unpadded window, without raw segment export, or Segment RAM.')
    if not isinstance(context, dict) or 'prev_latent' not in context:
        raise ValueError('Connect the Tree Picker clip_context to SelfLift Clip Bin.')
    parent = context['prev_latent']
    if parent is None:
        return None
    if context.get('parent_end_steps') or context.get('parent_end_frames'):
        raise ValueError('SelfLift Clip Bin cannot branch mid-clip. Continue from the card’s end instead.')
    carry = parent.get(SELFLIFT_CARRY_KEY) if isinstance(parent, dict) else None
    if not torch.is_tensor(carry) or carry.ndim != 5:
        raise ValueError('This parent has no saved SelfLift low-resolution state. Use a SelfLift take or start an Independent Root.')
    video, audio = _unpack_latent(parent)
    if video is None or audio is None or carry.shape[:3] != video.shape[:3]:
        raise ValueError('The saved SelfLift parent is missing compatible video, audio, or low-resolution state.')
    if (not 5 <= overlap <= 192 or overlap % 17 != 5 or overlap >= finite['segment_lengths'][0]
            or overlap > latent_steps_to_pixel_frames(video.shape[2])):
        raise ValueError('SelfLift Clip Bin overlap must be 5, 22, … 192 frames, fit the parent, and leave new frames.')
    return parent


def wire_selflift(graph, results, extra, get, parent, overlap, vae, audio_vae):
    if graph[results[2][0]]['class_type'] in {'MiniMaxH3LockedAudioMaster', 'MiniMaxH3SilentAudioMaster'}:
        raise ValueError('SelfLift Clip Bin continuation requires generated audio.')
    _, continuation = get('continue', 'MiniMaxH3FiniteLatentContinuation')
    sample, _ = get('sample', 'MiniMaxH3TimelineSelfLiftSampler')
    continuation.update(previous_latent=parent, iteration=1, overlap_frames=overlap, clip_bin=True)
    decoded = extra.node(DECODE, id='one_selflift_clip_bin_decode', vae=vae, audio_vae=audio_vae,
                         parent=parent, seams=json.dumps([overlap]), window_1=sample)
    results[1:3] = [decoded.out(0), decoded.out(1)]


class PrefixContinue(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=APPLY, category='MiniMax One/Internal', is_dev_only=True,
            inputs=[io.Model.Input('model'), io.Conditioning.Input('positive'), io.Latent.Input('target_latent'),
                    io.Latent.Input('previous_latent'), io.Int.Input('overlap_frames', min=5, force_input=True),
                    io.Boolean.Input('continue_audio_latent'), io.Combo.Input('preset', options=list(PRESETS)[1:])],
            outputs=[io.Conditioning.Output(), io.Latent.Output(), io.Int.Output(), io.Model.Output()])

    @classmethod
    def execute(cls, model, positive, target_latent, previous_latent, overlap_frames, continue_audio_latent, preset):
        from ..prefixstream import nodes as ps
        from ..prefixstream.engine.continuation_state import REFERENCES_KEY, ANCHOR_KEY
        # Never reinsert an image the planner removed from the current segment.
        previous = dict(previous_latent)
        previous.pop(REFERENCES_KEY, None)
        previous.pop(ANCHOR_KEY, None)
        video, _ = ps._unpack_latent(previous)
        if video is None or (video.shape[2] + int(previous.get('minimax_video_start_step', 0))) % 5 != 2:
            raise ValueError('PrefixStream requires a phase-aligned H3 parent ending on 5 + 17k frames.')
        native = preset == 'Native'
        cfg, = ps.MiniMaxPrefixCacheConfigNode().create_config(
            continuation_frames=overlap_frames, anchor_sink_mode=PRESETS[preset],
            audio_continuation_mode='Auto (Recommended)' if continue_audio_latent else 'Masked Prefix',
            spectral_clamp_strength=0.0 if native else 0.55, dit_feature_guard=0.0 if native else 0.55,
            ref_lighting_balance=1.0 if native else 1.5)
        patched, cond, session, latent = ps.MiniMaxPrefixCacheApplierNode().apply_cache(
            model=model, conditioning=positive, cache_config=cfg, context_latent=previous,
            target_latent=target_latent)
        if (session.last_rolling_frames != overlap_frames or latent.get('minimax_prefix_frames') != overlap_frames
                or 'noise_mask' not in latent):
            raise ValueError('PrefixStream could not protect the requested overlap. Shorten it or lengthen the windows.')
        if not continue_audio_latent:
            # The downstream One audio lock still runs for locked and muted plans.
            video, _ = ps._unpack_latent(latent)
            _, audio = ps._unpack_latent(target_latent)
            vm, am = latent['noise_mask'].unbind()
            latent = ps.pack_av_latent(video, audio, latent)
            latent['noise_mask'] = ps._pack_nested_streams(vm, torch.ones_like(am))
        return io.NodeOutput(cond, latent, overlap_frames, patched)


class PrefixDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id=DECODE, category='MiniMax One/Internal', is_dev_only=True,
            inputs=[io.Vae.Input('vae'), io.Vae.Input('audio_vae'), io.String.Input('seams', force_input=True),
                    io.Audio.Input('master', optional=True), io.Latent.Input('parent', optional=True),
                    *[io.Latent.Input(f'window_{i}', optional=i > 1) for i in range(1, 13)]],
            outputs=[io.Image.Output(), io.Audio.Output()])

    @classmethod
    def execute(cls, vae, audio_vae, seams, master=None, parent=None, **windows):
        from ..prefixstream.pipeline import latent_stitcher as stitch
        scenes = []
        for i, n in enumerate(json.loads(seams), 1):
            latent = windows[f'window_{i}']
            video, audio, _ = stitch._extract_av_tensors(latent)
            if video is None or video.shape[0] != 1 or audio is None or audio.shape[0] != 1:
                raise ValueError('PrefixStream requires one complete H3 AV sample per window.')
            if i == 1 or not n:
                scenes.append([])
            # Explicit planner overlaps, never similarity guesses on restored takes.
            scenes[-1].append(dict(samples=latent['samples'], minimax_prefix_frames=n))
        if parent is not None:
            images, audio, info = stitch.decode_single_clip_with_context(
                vae, scenes[0][0], audio_vae=audio_vae, prev_latent=parent)
            if not info['used_prev_context'] or audio is None:
                raise ValueError('PrefixStream could not combine the selected parent and current AV window.')
            return io.NodeOutput(images, audio)
        frames, waves = [], []
        rate = None
        elapsed_frames = elapsed_samples = 0
        for scene in scenes:
            video, audio, summary = stitch.stitch_latent_chain(scene)
            if any(row['overlap_frames'] != item['minimax_prefix_frames']
                   for row, item in zip(summary['windows'], scene)):
                raise ValueError('PrefixStream overlap does not match the planner grid.')
            images = stitch.decode_video_continuous(vae, video)
            if len(images) != summary['total_video_frames']:
                raise ValueError('PrefixStream decoded a different frame count than the H3 latent grid.')
            frames.append(images)
            if master is None:
                sound = stitch.decode_audio_chunked(audio_vae, audio)
                if rate is not None and sound['sample_rate'] != rate:
                    raise ValueError('PrefixStream requires a consistent audio sample rate across cuts.')
                rate = sound['sample_rate']
                elapsed_frames += len(images)
                end = round(elapsed_frames * rate / stitch.FPS)
                waves.append(stitch.fit_audio_length(sound['waveform'], end - elapsed_samples))
                elapsed_samples = end
        images = frames[0] if len(frames) == 1 else torch.cat(frames, dim=0)
        if master is None:
            master = {'waveform': waves[0] if len(waves) == 1 else torch.cat(waves, dim=-1), 'sample_rate': rate}
        return io.NodeOutput(images, master)


def wire(graph, results, extra, get_segment, preset, seams, parent, decode, vae, audio_vae):
    master = results[2] if graph[results[2][0]]['class_type'] in {
        'MiniMaxH3LockedAudioMaster', 'MiniMaxH3SilentAudioMaster'} else None
    if master is not None and parent is not None:
        raise ValueError('Clip Bin continuation cannot shift locked or muted audio. Use generated audio.')
    windows = {}
    for i, overlap in enumerate(seams, 1):
        get = get_segment(graph, i)
        windows[f'window_{i}'], _ = get('sample', 'SamplerCustomAdvanced')
        if overlap and preset != 'Off':
            edge, original = get('continue', 'MiniMaxH3FiniteLatentContinuation')
            args = {k: original[k] for k in ('model', 'positive', 'target_latent', 'continue_audio_latent')}
            args.update(previous_latent=parent if i == 1 else original['previous_latent'],
                        overlap_frames=overlap, preset=preset)
            graph[edge[0]] = {'class_type': APPLY, 'inputs': args}
    if decode:
        combined = extra.node(DECODE, id='one_prefix_decode', vae=vae, audio_vae=audio_vae,
                              seams=json.dumps(seams), parent=parent, master=master, **windows)
        trim = graph[results[1][0]]
        if parent is None and trim['class_type'] == 'MiniMaxH3FiniteOutputTrim':
            trim['inputs'].update(images=combined.out(0), audio=combined.out(1))
        else:
            results[1] = combined.out(0)
            if master is None:
                results[2] = combined.out(1)
    results[3] += (f' PrefixStream: {preset} sampling preset; overlaps {seams}; '
                   + ('continuous scene decode.' if decode else 'per-segment decode.'))
    if parent is not None:
        results[3] += ' Clip Bin: returned only new frames/audio; last latent retains the prefix.'


NODE_CLASS_MAPPINGS = {APPLY: PrefixContinue, DECODE: PrefixDecode}
