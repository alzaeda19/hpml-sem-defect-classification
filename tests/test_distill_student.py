"""Student factories build offline and map [B,3,H,W] -> [B,6]."""
import pytest
import torch

from semdefect.distill import STUDENT_NAMES, build_student, count_params, estimate_macs


@pytest.mark.parametrize("name", sorted(STUDENT_NAMES))
def test_student_builds_and_maps_to_logits(name):
    # mobilevit_s needs inputs divisible by 32, so every student is checked at 64 px.
    model = build_student(name, num_classes=6, pretrained=False, img_size=64)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 6)
    assert torch.isfinite(out).all()
    assert model.num_params == count_params(model) > 0
    assert model.student_name == name


def test_unknown_student_raises_clear_error():
    with pytest.raises(ValueError, match="Unknown student 'not_a_model'"):
        build_student("not_a_model", pretrained=False)


def test_estimate_macs_is_number_or_none():
    model = build_student("resnet18", pretrained=False, img_size=32)
    macs = estimate_macs(model, img_size=32)
    assert macs is None or macs > 0
    assert model.training  # estimate_macs restores the training flag
