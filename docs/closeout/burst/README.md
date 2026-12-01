# NYU Burst reproduction launchers

These are archived run scripts, not portable one-command installers. They expect the pinned source revision, authorized Carinthia data, matching checkpoints and environment, and NYU Burst scratch paths. See the closeout results and evidence for run IDs and receipts. The archived held-out scripts document the frozen protocol; use validation, not that test split, for follow-on experiments. TensorRT scripts are diagnostic only.

## TensorRT job 51645

With the measured source revision and job 43321 artifacts staged, [export the same-weights FP32 baseline](quant-attention/sem-qat-matched-fp32-val.py) and [materialize the static weight scales](quant-attention/sem-trt-static-scales.sh). The archived scale script also bundles the earlier job 50573 logs and expects its diagnostic inputs on scratch. The resulting validation receipt records 82 scales, 688 matching predictions and zero logit difference from the original Q/DQ export.

The [paired launcher](quant-attention/sem-trt-paired.sbatch) takes four arguments in order. Pass the verified TensorRT executable or SIF, the same-weights FP32 ONNX, the static-scale Q/DQ ONNX, and the label `diagnostic`. It builds and times batch 1 and batch 64 on the same A100. [Input hashes, results and run archive](../TENSORRT_51645.md)
