"""Profiling on CPU with resnet18 (no CUDA kernel table expected)."""
from semdefect.teacher import build_teacher
from semdefect.teacher.profile import REQUIRED_KEYS, nsys_command, profile_model


def test_profile_resnet18_cpu(tmp_path):
    model = build_teacher("resnet18", num_classes=6, pretrained=False)
    res = profile_model(model, batch_size=2, img_size=32, device="cpu", steps=4, warmup=1, out_dir=tmp_path)
    for k in REQUIRED_KEYS:
        assert k in res, k
    assert res["latency_ms_p99"] >= res["latency_ms_p50"] > 0
    assert res["images_per_sec"] > 0
    assert res["num_params"] > 1_000_000
    assert res["peak_memory_mb"] == 0 and "CPU" in res["peak_memory_note"]
    assert res["kernel_table_path"] is None


def test_nsys_command_string():
    cmd = nsys_command(["--model", "dinov2_vitb14", "--img-size", "224"], out_name="x")
    assert cmd.startswith("nsys profile --trace=cuda,nvtx")
    assert "semdefect.teacher.profile" in cmd and "-o x" in cmd
