"""Model registry for the plaque segmentation project."""

from __future__ import annotations

import inspect

from .baseline import (
    AttentionUNet,
    HiFormer,
    MSEUNet,
    NNUNet2D,
    PlainUNet,
    ResNetUNet,
    SegFormer,
    SwinUNet,
    TransUNet,
    UNetPlusPlus,
    VGG16UNet,
)
from .convnext_unet import ConvNeXtUNet
from .spc_net import SPCNet
from .unet import UNet

MODEL_REGISTRY = {
    # project models (presence / multi-task capable)
    "unet": UNet,
    "convnext_unet": ConvNeXtUNet,
    "spc_net": SPCNet,
    # plain segmentation baselines (single mask output, Dice+BCE training)
    "plain_unet": PlainUNet,
    "attention_unet": AttentionUNet,
    "unetpp": UNetPlusPlus,
    "nnunet": NNUNet2D,
    "resnet_unet": ResNetUNet,
    "mseunet": MSEUNet,
    "segformer": SegFormer,
    "swin_unet": SwinUNet,
    "transunet": TransUNet,
    "hiformer": HiFormer,
    "vgg16_unet": VGG16UNet,
}


def build_model(name: str, **kwargs):
    """Instantiate a registered model, ignoring unsupported kwargs."""
    key = str(name).lower()
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Available: {sorted(MODEL_REGISTRY)}")
    cls = MODEL_REGISTRY[key]
    parameters = inspect.signature(cls.__init__).parameters
    # Classes written with **kwargs accept optional architecture switches
    # (window_size, embed_dim, se_ratio, ...); pass everything to them.
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return cls(**kwargs)
    accepted = set(parameters) - {"self", "kwargs"}
    return cls(**{key: value for key, value in kwargs.items() if key in accepted})


__all__ = [
    "MODEL_REGISTRY",
    "AttentionUNet",
    "ConvNeXtUNet",
    "HiFormer",
    "MSEUNet",
    "NNUNet2D",
    "PlainUNet",
    "SPCNet",
    "ResNetUNet",
    "SegFormer",
    "SwinUNet",
    "TransUNet",
    "UNet",
    "UNetPlusPlus",
    "VGG16UNet",
    "build_model",
]
