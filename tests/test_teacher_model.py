"""Teacher model factory tests. CPU only, pretrained=False, no network."""
import pytest
import torch

from semdefect.teacher import build_teacher, resolve_teacher_name
from semdefect.teacher.model import param_groups


@pytest.mark.parametrize("name", ["resnet18", "vit_tiny_patch16_224"])
def test_build_and_forward_shape(name):
    model = build_teacher(name, num_classes=6, pretrained=False, img_size=64, drop_path=0.0)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 6)


def test_vit_dynamic_img_size_accepts_other_resolutions():
    model = build_teacher("tiny", num_classes=6, pretrained=False, img_size=64, drop_path=0.0).eval()
    with torch.no_grad():
        assert model(torch.randn(1, 3, 96, 96)).shape == (1, 6)


def test_dinov2_alias_resolution():
    import timm

    if timm.is_model("vit_base_patch14_dinov2"):
        assert resolve_teacher_name("dinov2_vitb14") == "vit_base_patch14_dinov2"
        # Build without downloading anything: pretrained=False, tiny input to keep it quick.
        model = build_teacher("dinov2_vitb14", num_classes=6, pretrained=False, img_size=28, drop_path=0.0).eval()
        with torch.no_grad():
            assert model(torch.randn(1, 3, 28, 28)).shape == (1, 6)
    else:
        with pytest.raises(ValueError, match="dinov2"):
            resolve_teacher_name("dinov2_vitb14")


def test_unknown_name_raises_with_matches():
    with pytest.raises(ValueError, match="Known aliases"):
        resolve_teacher_name("dinov2_vitb14_does_not_exist")


def test_param_groups_split_head_and_backbone():
    model = build_teacher("resnet18", num_classes=6, pretrained=False)
    groups = param_groups(model, lr_head=1e-3, lr_backbone=1e-5, weight_decay=0.05)
    names = {g["name"] for g in groups}
    assert "head_decay" in names and "backbone_decay" in names
    total = sum(p.numel() for g in groups for p in g["params"])
    assert total == sum(p.numel() for p in model.parameters())
    head = [g for g in groups if g["name"].startswith("head")]
    assert all(g["lr"] == 1e-3 for g in head)
