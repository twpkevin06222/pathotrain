"""Segmentation networks from segmentation_models_pytorch (SMP) and nnU-Net.

Every builder returns a plain ``nn.Module`` mapping ``(B, C, H, W)`` images to
``(B, num_classes, H, W)`` logits, so the engine can train any of them::

    build_model("smp:unet", num_classes=6, encoder_name="resnet34", encoder_weights="imagenet")
    build_model("nnunet:resenc", num_classes=6)
    build_model("smp:unet", num_classes=6, encoder_name="midnight-12k")  # foundation model
"""

import segmentation_models_pytorch as smp
from dynamic_network_architectures.architectures.unet import PlainConvUNet, ResidualEncoderUNet
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from torch import nn

from pathotrain.pathofm import FOUNDATION_MODELS, SAM_MODELS
from pathotrain.segmentation.encoders import build_fm_model, freeze_encoder


def build_model(name: str, num_classes: int, in_channels: int = 3, **kwargs) -> nn.Module:
    """Build ``"smp:<arch>"``, ``"nnunet:plain"`` / ``"nnunet:resenc"``, or a cell
    segmentation network ``"cellseg:<arch>"`` (see :func:`pathotrain.cellseg.build_model`).

    Args:
        name: ``<library>:<architecture>``. SMP architectures are those of
            ``smp.create_model`` (``unet``, ``unetplusplus``, ``deeplabv3plus``,
            ``fpn``, ``segformer``, ...).
        num_classes: Output channels, including background.
        in_channels: Image channels.
        **kwargs: Passed to ``smp.create_model`` (e.g. ``encoder_name``,
            ``encoder_weights``) or to :func:`nnunet`. ``encoder_name`` can be a
            foundation model from ``pathotrain.pathofm`` (``"midnight-12k"``,
            ``"spectra-midnight-12k"``) or a ViT module; it is wrapped in a
            :class:`ViTPyramidEncoder`, configured by ``encoder_kwargs``
            (``layers``, ``channels``, ``freeze``, ``adaptation``). For SMP's own encoders
            ``encoder_kwargs`` takes only ``freeze`` (default false; see
            :func:`~pathotrain.segmentation.encoders.freeze_encoder`).
    """
    library, _, arch = name.partition(":")
    encoder = kwargs.get("encoder_name")
    vit = encoder in FOUNDATION_MODELS or encoder in SAM_MODELS or isinstance(encoder, nn.Module)
    if library == "smp" and vit:
        kwargs.pop("encoder_weights", None)  # the foundation model loads its own weights
        return build_fm_model(arch, kwargs.pop("encoder_name"), num_classes, in_channels, **kwargs)
    if library == "smp":
        # SMP would ignore encoder_kwargs, so handle or refuse every key here.
        encoder_kwargs = dict(kwargs.pop("encoder_kwargs", None) or {})
        freeze = encoder_kwargs.pop("freeze", False)
        if encoder_kwargs:
            raise ValueError(
                f"encoder_kwargs {sorted(encoder_kwargs)} are for foundation-model encoders; "
                f"{encoder or 'this encoder'} takes only freeze"
            )
        model = smp.create_model(arch, in_channels=in_channels, classes=num_classes, **kwargs)
        if freeze:
            freeze_encoder(model.encoder)
        return model
    if library == "nnunet":
        return nnunet(arch, num_classes, in_channels, **kwargs)
    if library == "cellseg":
        from pathotrain.cellseg import build_model as build_cell_model  # cellseg imports this

        return build_cell_model(arch, num_classes, in_channels, **kwargs)
    raise ValueError(
        f"unknown model {name!r}, expected 'smp:<arch>', 'nnunet:<arch>' or 'cellseg:<arch>'"
    )


def nnunet(
    arch: str,
    num_classes: int,
    in_channels: int = 3,
    n_stages: int = 7,
    base_features: int = 32,
    max_features: int = 512,
) -> nn.Module:
    """2D nnU-Net network (architecture only, no nnU-Net pipeline).

    Mirrors nnU-Net's 2D defaults: features double per stage from
    ``base_features`` up to ``max_features``, 3x3 convs, stride-2 downsampling,
    instance norm, leaky ReLU and He initialisation. ``"plain"`` is the original
    U-Net, ``"resenc"`` the residual encoder (ResEnc) variant. Deep supervision
    is off, so the output is a single logit map. The input side must be
    divisible by ``2 ** (n_stages - 1)`` (64 by default). No pretrained weights.
    """
    common = {
        "input_channels": in_channels,
        "n_stages": n_stages,
        "features_per_stage": [min(base_features * 2**i, max_features) for i in range(n_stages)],
        "conv_op": nn.Conv2d,
        "kernel_sizes": 3,
        "strides": [1] + [2] * (n_stages - 1),
        "num_classes": num_classes,
        "conv_bias": True,
        "norm_op": nn.InstanceNorm2d,
        "norm_op_kwargs": {"eps": 1e-5, "affine": True},
        "nonlin": nn.LeakyReLU,
        "nonlin_kwargs": {"inplace": True},
    }
    if arch == "plain":
        model = PlainConvUNet(n_conv_per_stage=2, n_conv_per_stage_decoder=2, **common)
    elif arch == "resenc":
        blocks = [1, 3, 4] + [6] * (n_stages - 3)
        model = ResidualEncoderUNet(
            n_blocks_per_stage=blocks[:n_stages], n_conv_per_stage_decoder=1, **common
        )
    else:
        raise ValueError(f"unknown nnU-Net architecture {arch!r}, expected 'plain' or 'resenc'")
    model.apply(InitWeights_He(1e-2))
    return model
