"""Teacher model factory.

Every factory returns an `nn.Module` whose forward maps `[B,3,H,W] -> [B,num_classes]`
logits (see docs/CONVENTIONS.md). Models resolve through timm. The DINOv2 ViT-B/14
backbone is `vit_base_patch14_dinov2` in timm; the alias "dinov2_vitb14" is kept because
the proposal and the conventions use it.

Offline tests build with `pretrained=False`; real runs on Greene use `pretrained=True`
(default), which downloads the backbone weights from the HF hub on first use.
"""
from __future__ import annotations

import inspect

import torch.nn as nn

# alias -> timm name. Add entries here, never special-case names elsewhere.
TEACHER_ALIASES: dict[str, str] = {
    "dinov2_vitb14": "vit_base_patch14_dinov2",
    "dinov2_vits14": "vit_small_patch14_dinov2",
    "dinov2_vitl14": "vit_large_patch14_dinov2",
    "dinov2_vitb14_reg4": "vit_base_patch14_reg4_dinov2",
    "tiny": "vit_tiny_patch16_224",
    "vit_tiny": "vit_tiny_patch16_224",
    "resnet18": "resnet18",
}


def resolve_teacher_name(name: str) -> str:
    """Map an alias (or a raw timm name) to a timm model name, verifying it exists."""
    import timm

    timm_name = TEACHER_ALIASES.get(name, name)
    if timm.is_model(timm_name):
        return timm_name
    # Build a helpful error: list what timm actually has for the family the user asked for.
    family = "dinov2" if "dinov2" in name.lower() else name.split("_")[0]
    matches = timm.list_models(f"*{family}*")
    raise ValueError(
        f"Teacher '{name}' (timm name '{timm_name}') is not available in timm {timm.__version__}. "
        f"Models matching '*{family}*': {matches if matches else 'none'}. "
        f"Known aliases: {sorted(TEACHER_ALIASES)}"
    )


def _supports_kwarg(cls_or_fn, kwarg: str) -> bool:
    try:
        return kwarg in inspect.signature(cls_or_fn).parameters
    except (TypeError, ValueError):
        return False


def build_teacher(
    name: str = "dinov2_vitb14",
    num_classes: int = 6,
    pretrained: bool = True,
    img_size: int = 224,
    drop_path: float = 0.1,
    grad_checkpointing: bool = False,
) -> nn.Module:
    """Build a teacher classifier through timm.

    Args:
        name: alias from `TEACHER_ALIASES` or any timm model name.
        num_classes: size of the classification head (6 for Carinthia).
        pretrained: load backbone weights. Must be False in offline tests.
        img_size: input resolution for ViTs. `dynamic_img_size=True` is also set so the
            same module accepts 224 / 518 / 1022 px inputs later (positional embeddings
            are interpolated on the fly). Ignored by CNNs such as resnet18.
        drop_path: stochastic depth rate (ViTs). Ignored by models that do not take it.
        grad_checkpointing: enable timm's gradient checkpointing after build.
    """
    import timm

    timm_name = resolve_teacher_name(name)
    kwargs: dict = {"pretrained": pretrained, "num_classes": num_classes}

    is_vit = timm_name.startswith("vit_") or timm_name.startswith("deit")
    if is_vit:
        kwargs["img_size"] = img_size
        kwargs["dynamic_img_size"] = True
    if drop_path:
        kwargs["drop_path_rate"] = drop_path

    try:
        model = timm.create_model(timm_name, **kwargs)
    except TypeError:
        # Some architectures reject img_size / dynamic_img_size / drop_path_rate; retry minimal.
        model = timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes)

    if grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    model.semdefect_timm_name = timm_name  # type: ignore[attr-defined]
    return model


def param_groups(model: nn.Module, lr_head: float, lr_backbone: float, weight_decay: float = 0.05) -> list[dict]:
    """Two param groups: classifier head at `lr_head`, everything else at `lr_backbone`.

    No weight decay on biases and 1-D params (norms, pos embed, cls token), following common
    ViT fine-tuning practice.
    """
    head_module = model.get_classifier() if hasattr(model, "get_classifier") else None
    head_ids = {id(p) for p in head_module.parameters()} if head_module is not None else set()
    groups: dict[tuple[str, bool], list] = {}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        is_head = id(p) in head_ids
        decay = p.ndim > 1
        groups.setdefault(("head" if is_head else "backbone", decay), []).append(p)
    out = []
    for (which, decay), params in groups.items():
        out.append(
            {
                "params": params,
                "lr": lr_head if which == "head" else lr_backbone,
                "weight_decay": weight_decay if decay else 0.0,
                "name": f"{which}_{'decay' if decay else 'no_decay'}",
            }
        )
    return out
