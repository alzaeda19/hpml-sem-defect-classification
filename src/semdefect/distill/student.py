"""Student model factories for distillation.

Every factory returns an ``nn.Module`` whose forward maps ``[B, 3, H, W]`` to
``[B, num_classes]`` logits, as required by docs/CONVENTIONS.md. All students
resolve through timm; offline tests pass ``pretrained=False``.
"""
from __future__ import annotations

import logging

import torch
from torch import nn

log = logging.getLogger(__name__)

# Friendly name -> timm model name.
STUDENT_NAMES: dict[str, str] = {
    "efficientnet_b0": "efficientnet_b0",
    "mobilevit_s": "mobilevit_s",
    "mobilenetv3_small_100": "mobilenetv3_small_100",
    "resnet18": "resnet18",
}


def _resolve_timm_name(name: str) -> str:
    import timm

    timm_name = STUDENT_NAMES.get(name, name)
    if not timm.list_models(timm_name):
        known = ", ".join(sorted(STUDENT_NAMES))
        raise ValueError(
            f"Unknown student '{name}': timm {timm.__version__} has no model named '{timm_name}'. "
            f"Known students: {known}. Any other timm classification model name is also accepted."
        )
    return timm_name


def build_student(
    name: str = "efficientnet_b0",
    num_classes: int = 6,
    pretrained: bool = True,
    img_size: int = 224,
) -> nn.Module:
    """Build a timm student classifier.

    ``img_size`` is recorded on the module as ``module.img_size`` for the MAC estimate
    and passed to timm only for models that take it (mobilevit does not need it; its
    input only has to be divisible by 32).
    """
    import timm

    timm_name = _resolve_timm_name(name)
    kwargs: dict = {"pretrained": pretrained, "num_classes": num_classes}
    model = timm.create_model(timm_name, **kwargs)
    model.img_size = img_size
    model.student_name = name
    model.num_params = count_params(model)
    log.info("student %s (%s): %.2fM params", name, timm_name, model.num_params / 1e6)
    return model


def count_params(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def estimate_macs(model: nn.Module, img_size: int | None = None, in_chans: int = 3) -> float | None:
    """Estimate multiply-accumulates for one ``[1, 3, img_size, img_size]`` forward pass.

    Tries fvcore first, then thop. Returns ``None`` (and logs why) when neither
    library is installed or the count fails, so callers can skip the number gracefully.
    """
    img_size = img_size or getattr(model, "img_size", 224)
    x = torch.zeros(1, in_chans, img_size, img_size)
    was_training = model.training
    model.eval()
    try:
        try:
            from fvcore.nn import FlopCountAnalysis

            with torch.no_grad():
                fca = FlopCountAnalysis(model, x)
                fca.unsupported_ops_warnings(False)
                fca.uncalled_modules_warnings(False)
                return float(fca.total())  # fvcore reports fused multiply-adds, i.e. MACs
        except ImportError:
            pass
        try:
            from thop import profile

            with torch.no_grad():
                macs, _ = profile(model, inputs=(x,), verbose=False)
            return float(macs)
        except ImportError:
            log.info("MAC estimate skipped: neither fvcore nor thop is installed")
            return None
    except Exception as exc:  # pragma: no cover - depends on optional libraries
        log.warning("MAC estimate failed: %s", exc)
        return None
    finally:
        model.train(was_training)
