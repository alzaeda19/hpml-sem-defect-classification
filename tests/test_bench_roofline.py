"""Roofline tests: hook FLOP counter against hand computation, roofline_point, plot."""
from __future__ import annotations

import math
import sys

import pytest
import torch
from torch import nn

# Two OMP threads on the 2-core CI box spin-wait and make a resnet18 forward 30x slower.
torch.set_num_threads(1)

from semdefect.bench import roofline as rl


def test_conv_flops_match_hand_computation():
    # Conv2d(3 -> 8, k=3, stride 1, pad 1) on 16x16: out 8x16x16, MACs = 8*16*16*3*3*3 = 55296
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))
    rep = rl.count_flops(model, img_size=16, batch_size=1, prefer=("hooks",))
    expected_macs = 8 * 16 * 16 * (3 * 3 * 3)
    assert rep.counter == "hooks"
    assert rep.macs == expected_macs
    assert rep.flops == 2 * expected_macs
    assert rep.params == 8 * 3 * 3 * 3 + 8
    assert rep.flops_per_image == rep.flops
    # batch scaling
    rep2 = rl.count_flops(model, img_size=16, batch_size=4, prefer=("hooks",))
    assert rep2.macs == 4 * expected_macs and rep2.flops_per_image == rep.flops_per_image


def test_depthwise_conv_and_linear_flops():
    model = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1, groups=4), nn.Flatten(), nn.Linear(4 * 8 * 8, 6))

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(3, 4, 1)
            self.body = model

        def forward(self, x):
            return self.body(self.stem(x))

    rep = rl.count_flops(Wrap(), img_size=8, batch_size=1, prefer=("hooks",))
    stem = 4 * 8 * 8 * 3            # 1x1 conv
    dw = 4 * 8 * 8 * 9 * 1          # depthwise: cin_per_group = 1
    fc = 6 * (4 * 8 * 8)
    assert rep.macs == stem + dw + fc


def test_count_flops_default_prefers_available_counter():
    rep = rl.count_flops(nn.Sequential(nn.Conv2d(3, 2, 1)), img_size=4)
    assert rep.counter in ("fvcore", "thop", "hooks")
    assert rep.flops == 2 * (2 * 4 * 4 * 3)


def test_estimate_bytes_and_intensity():
    model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))
    br = rl.estimate_bytes(model, img_size=16, batch_size=1, dtype="fp32")
    assert br.weight_bytes == (8 * 27 + 8) * 4
    assert br.input_bytes == 3 * 16 * 16 * 4 and br.output_bytes == 8 * 16 * 16 * 4
    assert br.activation_bytes == (3 * 16 * 16 + 8 * 16 * 16) * 4
    br16 = rl.estimate_bytes(model, img_size=16, batch_size=1, dtype="fp16")
    assert br16.total_bytes == br.total_bytes / 2
    assert rl.arithmetic_intensity(1000.0, 10.0) == 100.0


def test_roofline_point_values():
    pt = rl.roofline_point(flops=2e9, bytes_moved=1e7, measured_time_s=1e-3, hardware="A100-40GB", precision="fp32")
    assert math.isclose(pt.achieved_gflops, 2000.0)
    assert math.isclose(pt.intensity, 200.0)
    assert math.isclose(pt.achieved_bandwidth_gb_s, 10.0)
    # ridge for fp32 on A100-40GB = 19.5e12 / 1555e9 = 12.54 FLOP/B, so 200 is compute bound
    assert pt.bound == "compute"
    assert math.isclose(pt.attainable_flops_per_s, 19.5e12)
    assert math.isclose(pt.efficiency, 2e12 / 19.5e12)
    low = rl.roofline_point(flops=1e6, bytes_moved=1e6, measured_time_s=1e-3, hardware="A100-80GB", precision="bf16")
    assert low.bound == "memory"
    with pytest.raises(ValueError):
        rl.roofline_point(1.0, 1.0, 0.0)


def test_hardware_table():
    assert rl.HARDWARE["A100-40GB"]["bandwidth_bytes_per_s"] == 1555e9
    assert rl.HARDWARE["A100-80GB"]["bandwidth_bytes_per_s"] == 2039e9
    for key in ("A100-40GB", "A100-80GB"):
        p = rl.HARDWARE[key]["peak_flops"]
        assert p["fp32"] == 19.5e12 and p["tf32"] == 156e12 and p["bf16"] == 312e12 and p["int8"] == 624e12
    assert math.isclose(rl.ridge_point("A100-40GB", "fp32"), 19.5e12 / 1555e9)


def test_plot_roofline_writes_png_or_skips(tmp_path, capsys):
    pt = rl.roofline_point(2e9, 1e7, 1e-3, "A100-40GB")
    out = rl.plot_roofline([("resnet18 bs1", pt)], out_path=str(tmp_path / "roof.png"))
    try:
        import matplotlib  # noqa: F401

        have_mpl = True
    except ImportError:
        have_mpl = False
    if have_mpl:
        assert out is not None and (tmp_path / "roof.png").stat().st_size > 0
    else:
        assert out is None and "skipping plot" in capsys.readouterr().out


def test_plot_roofline_skips_without_matplotlib(tmp_path, monkeypatch, capsys):
    """Simulate a missing matplotlib by poisoning sys.modules."""
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)
    pt = rl.roofline_point(2e9, 1e7, 1e-3)
    out = rl.plot_roofline([("x", pt)], out_path=str(tmp_path / "never.png"))
    assert out is None
    assert not (tmp_path / "never.png").exists()
    assert "skipping plot" in capsys.readouterr().out


def test_model_roofline_summary_resnet18():
    import timm

    m = timm.create_model("resnet18", pretrained=False, num_classes=6)
    s = rl.model_roofline_summary(m, latency_s=0.01, batch_size=1, img_size=32)
    assert s["gflops_per_image"] > 0 and s["intensity"] > 0 and s["bound"] in ("memory", "compute")
