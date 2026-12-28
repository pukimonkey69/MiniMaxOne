"""Apply grain before the sole delivery encode, without an intermediate file."""
import torch
from comfy_api.latest import io

class MiniMaxOneTensorGrain(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='MiniMaxOneTensorGrain', display_name='MiniMax One Tensor Grain',
            category='MiniMax One/video', is_dev_only=True,
            inputs=[io.Image.Input('images'), io.Float.Input('strength', min=0., max=1.),
                    io.Int.Input('seed', min=0, max=2**64-1)], outputs=[io.Image.Output()])

    @classmethod
    def execute(cls, images, strength, seed):
        gen = torch.Generator(device=images.device).manual_seed(seed)
        out = torch.empty_like(images)
        for start in range(0, len(images), 4):
            batch = images[start:start+4]
            grain = torch.randn(batch.shape, device=batch.device, dtype=batch.dtype, generator=gen)
            grain[..., 0].mul_(2)
            grain[..., 2].mul_(3)
            noise = grain.mul(.25).add_(grain[..., 1:2], alpha=.75)
            out[start:start+4] = batch.add(noise, alpha=strength).clamp_(0, 1)
        return io.NodeOutput(out)
