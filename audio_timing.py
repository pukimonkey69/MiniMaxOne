"""Optional final-stage audio correction. Never changes the source or its duration."""

class AudioTiming:
    CATEGORY = 'MiniMax One/Finishing'
    FUNCTION = 'align'
    RETURN_TYPES = ('AUDIO',)
    RETURN_NAMES = ('aligned_audio',)
    DESCRIPTION = 'Adjust the final mix by whole 24 fps frames without resampling. Negative = earlier, positive = later. Clips one end and pads the other with silence. Not automatic lip sync.'

    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'audio': ('AUDIO',), 'offset_frames': ('INT', {'default':0,'min':-24,'max':24,'step':1,'tooltip':cls.DESCRIPTION})}}

    def align(self,audio,offset_frames):
        if type(offset_frames) is not int or abs(offset_frames)>24:
            raise ValueError('Specify -24 to +24 whole frames at 24 fps.')
        if not offset_frames:
            return (audio,)
        wave=audio['waveform']
        rate=int(audio['sample_rate'])
        count=round(abs(offset_frames)*rate/24)
        if not 0<count<wave.shape[-1]:
            raise ValueError('Choose an offset shorter than the audio.')
        aligned=wave.new_zeros(wave.shape)
        if offset_frames<0:
            aligned[...,:-count]=wave[...,count:]
        else:
            aligned[...,count:]=wave[...,:-count]
        return ({**audio,'waveform':aligned},)
