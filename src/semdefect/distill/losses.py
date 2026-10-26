"""Distillation losses.

``kd_loss`` is the classic Hinton et al. (2015) objective:

    L = alpha * T^2 * KL(softmax(t / T) || softmax(s / T)) + (1 - alpha) * CE(s, y, weight=class_weights)

optionally extended with an "OFA-lite" term (see ``OFALiteHead``):

    L += beta * T^2 * KL(softmax(t / T) || softmax(s_aux / T))

where ``s_aux`` are logits produced from an intermediate student feature by a small
linear head.

Note on OFA-lite. One-for-All (Hao et al., NeurIPS 2023, arXiv:2310.19444) distills
across heterogeneous architectures by attaching exit branches to several student
stages, projecting each stage into the teacher's logit space, and using an
adaptive target-enhancement that sharpens the teacher distribution per branch.
What is implemented here is a CHEAP APPROXIMATION, not the paper's method: one
intermediate feature, global-average-pooled, a single linear projection to logits,
plain temperature-scaled KL against the teacher logits, no target enhancement and
no per-stage schedule. It keeps the "distill in logit space from an intermediate
feature" idea so a CNN student can learn from a ViT teacher without matching
feature shapes, and nothing more. ``beta`` defaults to 0, which disables it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def soft_kl(student_logits: Tensor, teacher_logits: Tensor, temperature: float) -> Tensor:
    """T^2 * KL(softmax(t/T) || softmax(s/T)), batch-mean reduced.

    Uses log_softmax on both sides and ``F.kl_div(reduction="batchmean")`` with
    ``log_target=True``, which is numerically safer than passing probabilities.
    """
    t = float(temperature)
    log_p_s = F.log_softmax(student_logits.float() / t, dim=-1)
    log_p_t = F.log_softmax(teacher_logits.detach().float() / t, dim=-1)
    return F.kl_div(log_p_s, log_p_t, reduction="batchmean", log_target=True) * (t * t)


def kd_loss(
    student_logits: Tensor,
    teacher_logits: Tensor,
    labels: Tensor,
    temperature: float = 4.0,
    alpha: float = 0.7,
    class_weights: Tensor | None = None,
    aux_logits: Tensor | None = None,
    beta: float = 0.0,
    return_parts: bool = False,
) -> Tensor | tuple[Tensor, dict[str, float]]:
    """Hinton knowledge distillation loss, plus an optional OFA-lite auxiliary KL term.

    Args:
        student_logits: ``[B, C]`` logits from the student (gradients flow here).
        teacher_logits: ``[B, C]`` logits from the frozen teacher (detached inside).
        labels: ``[B]`` integer class ids in ``0..C-1``.
        temperature: softening temperature T.
        alpha: weight on the soft (KL) term; ``1 - alpha`` goes to hard-label CE.
        class_weights: optional ``[C]`` tensor passed to ``F.cross_entropy(weight=...)``.
        aux_logits: optional ``[B, C]`` logits from ``OFALiteHead``; ignored when ``beta == 0``.
        beta: weight on the OFA-lite KL term (default 0, disabled).
        return_parts: also return a dict with the detached scalar components.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    zero = student_logits.new_zeros(())
    kl = soft_kl(student_logits, teacher_logits, temperature) if alpha > 0 else zero
    if alpha < 1:
        weight = None if class_weights is None else class_weights.to(student_logits.device, torch.float32)
        ce = F.cross_entropy(student_logits.float(), labels, weight=weight)
    else:
        ce = zero
    loss = alpha * kl + (1.0 - alpha) * ce

    aux = zero
    if beta > 0:
        if aux_logits is None:
            raise ValueError("beta > 0 requires aux_logits from OFALiteHead")
        aux = soft_kl(aux_logits, teacher_logits, temperature)
        loss = loss + beta * aux

    if return_parts:
        parts = {"kl": float(kl.detach()), "ce": float(ce.detach()), "aux_kl": float(aux.detach()), "total": float(loss.detach())}
        return loss, parts
    return loss


class OFALiteHead(nn.Module):
    """Linear projection of a pooled intermediate feature map to class logits.

    This is the single-branch approximation of One-for-All described in the module
    docstring. ``feature_dim`` is the channel count of the intermediate feature
    (``[B, C, H, W]`` maps are global-average-pooled; ``[B, N, C]`` token sequences
    are mean-pooled over N; ``[B, C]`` vectors are used as-is).
    """

    def __init__(self, feature_dim: int, num_classes: int = 6):
        super().__init__()
        self.proj = nn.Linear(feature_dim, num_classes)

    @staticmethod
    def pool(feat: Tensor) -> Tensor:
        if feat.dim() == 4:
            return feat.mean(dim=(2, 3))
        if feat.dim() == 3:
            return feat.mean(dim=1)
        if feat.dim() == 2:
            return feat
        raise ValueError(f"unsupported feature shape {tuple(feat.shape)}")

    def forward(self, feat: Tensor) -> Tensor:
        return self.proj(self.pool(feat).float())


def student_forward_with_feature(model: nn.Module, x: Tensor) -> tuple[Tensor, Tensor | None]:
    """Return ``(logits, intermediate_feature)`` for a timm model.

    timm classifiers expose ``forward_features`` (backbone output before pooling)
    and ``forward_head`` (pool plus classifier). When those are missing the model
    is called normally and the feature is ``None`` (OFA-lite then cannot be used).
    """
    if hasattr(model, "forward_features") and hasattr(model, "forward_head"):
        feat = model.forward_features(x)
        logits = model.forward_head(feat)
        return logits, feat
    return model(x), None


def infer_feature_dim(model: nn.Module, img_size: int, in_chans: int = 3) -> int | None:
    """Run one dummy forward to find the channel dimension of the intermediate feature."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            _, feat = student_forward_with_feature(model, torch.zeros(1, in_chans, img_size, img_size))
    finally:
        model.train(was_training)
    if feat is None:
        return None
    if feat.dim() == 4:
        return int(feat.shape[1])
    return int(feat.shape[-1])
