"""kd_loss matches its definition at the alpha extremes and routes gradients only to the student."""
import pytest
import torch
import torch.nn.functional as F

from semdefect.distill import OFALiteHead, kd_loss
from semdefect.distill.losses import soft_kl


def _batch(seed=0, B=8, C=6):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(B, C, generator=g)
    t = torch.randn(B, C, generator=g) * 2
    y = torch.randint(0, C, (B,), generator=g)
    return s, t, y


def test_alpha_zero_is_cross_entropy():
    s, t, y = _batch()
    assert torch.allclose(kd_loss(s, t, y, temperature=4.0, alpha=0.0), F.cross_entropy(s, y), atol=1e-6)


def test_alpha_zero_respects_class_weights():
    s, t, y = _batch()
    w = torch.tensor([1.0, 5.0, 1.0, 1.0, 5.0, 0.5])
    assert torch.allclose(kd_loss(s, t, y, alpha=0.0, class_weights=w), F.cross_entropy(s, y, weight=w), atol=1e-6)


@pytest.mark.parametrize("T", [1.0, 2.0, 4.0, 8.0])
def test_alpha_one_is_t_squared_kl(T):
    s, t, y = _batch()
    expected = F.kl_div(F.log_softmax(s / T, dim=-1), F.softmax(t / T, dim=-1), reduction="batchmean") * T * T
    assert torch.allclose(kd_loss(s, t, y, temperature=T, alpha=1.0), expected, atol=1e-5)


def test_mixture_is_convex_combination():
    s, t, y = _batch()
    kl = kd_loss(s, t, y, temperature=4.0, alpha=1.0)
    ce = kd_loss(s, t, y, temperature=4.0, alpha=0.0)
    assert torch.allclose(kd_loss(s, t, y, temperature=4.0, alpha=0.7), 0.7 * kl + 0.3 * ce, atol=1e-5)


def test_kl_is_zero_when_student_equals_teacher():
    s, _, y = _batch()
    assert soft_kl(s, s.clone(), 4.0).abs().item() < 1e-6
    assert kd_loss(s, s.clone(), y, alpha=1.0).abs().item() < 1e-6


def test_gradient_flows_to_student_only():
    s, t, y = _batch()
    s = s.requires_grad_(True)
    t = t.requires_grad_(True)
    loss = kd_loss(s, t, y, temperature=4.0, alpha=0.7)
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all() and s.grad.abs().sum() > 0
    assert t.grad is None


def test_ofa_lite_term_adds_beta_weighted_kl():
    s, t, y = _batch()
    feat = torch.randn(8, 16, 4, 4)
    head = OFALiteHead(16, 6)
    aux = head(feat)
    base = kd_loss(s, t, y, temperature=2.0, alpha=0.5)
    with_aux, parts = kd_loss(s, t, y, temperature=2.0, alpha=0.5, aux_logits=aux, beta=0.3, return_parts=True)
    assert torch.allclose(with_aux, base + 0.3 * soft_kl(aux, t, 2.0), atol=1e-5)
    assert parts["aux_kl"] > 0
    with pytest.raises(ValueError):
        kd_loss(s, t, y, beta=0.3)


def test_invalid_args_raise():
    s, t, y = _batch()
    with pytest.raises(ValueError):
        kd_loss(s, t, y, alpha=1.5)
    with pytest.raises(ValueError):
        kd_loss(s, t, y, temperature=0.0)
