"""Separately named H3 RefMod Segments integration pack."""
from . import nodes, seedseek, selflift_seedseek, super_sampler
from .tensor_grain import MiniMaxOneTensorGrain
from . import clip_bin, one_explorer, opening, prefix_bridge

NODE_CLASS_MAPPINGS = {**prefix_bridge.NODE_CLASS_MAPPINGS, **one_explorer.NODE_CLASS_MAPPINGS, opening.OPENING_ID: opening.OpeningStrip,
                       **nodes.NODE_CLASS_MAPPINGS, **super_sampler.NODE_CLASS_MAPPINGS,
                       "MiniMaxOneTensorGrain": MiniMaxOneTensorGrain, **seedseek.NODE_CLASS_MAPPINGS, **selflift_seedseek.NODE_CLASS_MAPPINGS,
                       **clip_bin.NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {**nodes.NODE_DISPLAY_NAME_MAPPINGS, **super_sampler.NODE_DISPLAY_NAME_MAPPINGS,
                              **clip_bin.NODE_DISPLAY_NAME_MAPPINGS}
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
