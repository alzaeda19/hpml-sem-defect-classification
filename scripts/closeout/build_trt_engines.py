"""Build fixed-shape TensorRT engines from ONNX with the TensorRT Python API (no trtexec needed).

    python scripts/closeout/build_trt_engines.py <student_fp32.onnx> <student_qdq_qat.onnx> <out dir>

Writes <out>/{fp32,qdq}_b{1,64}.engine, mirroring job 51645: one fixed-shape profile per batch size,
FP32 engine with TF32 disabled, Q/DQ engine with the INT8 flag only (explicit quantization from the
Q/DQ nodes; layers without Q/DQ stay FP32). Also writes engines.json with build time, engine size and
the builder's device-memory figure for each engine.
"""
import json
import sys
import time
from pathlib import Path

import tensorrt as trt


def build(onnx_path: Path, engine_path: Path, batch: int, int8: bool) -> dict:
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed for {onnx_path}: {errs}")
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    cfg.clear_flag(trt.BuilderFlag.TF32)
    if int8 and hasattr(trt.BuilderFlag, "INT8"):
        cfg.set_flag(trt.BuilderFlag.INT8)  # TensorRT 10.x
    # TensorRT 11 removed BuilderFlag.INT8: networks are strongly typed and the Q/DQ nodes alone set INT8.
    inp = network.get_input(0)
    shape = (batch, 3, 224, 224)
    prof = builder.create_optimization_profile()
    prof.set_shape(inp.name, shape, shape, shape)
    cfg.add_optimization_profile(prof)
    t = time.time()
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        raise RuntimeError(f"engine build failed: {engine_path}")
    engine_path.write_bytes(bytes(blob))
    engine = trt.Runtime(logger).deserialize_cuda_engine(bytes(blob))
    dev_mem = getattr(engine, "device_memory_size_v2", None) or engine.device_memory_size
    return dict(engine=engine_path.name, onnx=onnx_path.name, batch=batch, int8=int8, tf32=False,
                build_s=round(time.time() - t, 1), engine_mb=round(engine_path.stat().st_size / 2**20, 2),
                activation_device_memory_mib=round(dev_mem / 2**20, 2), tensorrt=trt.__version__)


def main() -> int:
    fp32, qdq, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, onnx, int8 in (("fp32", fp32, False), ("qdq", qdq, True)):
        if not onnx.is_file():
            print(f"skip {kind}: {onnx} missing")
            continue
        for b in (1, 64):
            rows.append(build(onnx, out / f"{kind}_b{b}.engine", b, int8))
            print(json.dumps(rows[-1]), flush=True)
    (out / "engines.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
