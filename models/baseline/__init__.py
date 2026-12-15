"""Self-contained baseline segmentation networks for comparison."""

from .attention_unet import AttentionUNet
from .hiformer import HiFormer
from .mseunet import MSEUNet
from .nnunet import NNUNet2D
from .resnet_unet import ResNetUNet
from .segformer import SegFormer
from .swin_unet import SwinUNet
from .transunet import TransUNet
from .unet import UNet as PlainUNet
from .unetpp import UNetPlusPlus
from .vgg16_unet import VGG16UNet

__all__ = [
    "AttentionUNet",
    "HiFormer",
    "MSEUNet",
    "NNUNet2D",
    "ResNetUNet",
    "PlainUNet",
    "SegFormer",
    "SwinUNet",
    "TransUNet",
    "UNetPlusPlus",
    "VGG16UNet",
]
