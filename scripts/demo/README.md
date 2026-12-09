# Laptop CPU demo

`app.py` streams validation SEM images through the DINOv2 ViT-B/14 teacher (PyTorch, CPU) and the
EfficientNet-B0 student (ONNX Runtime CPU, PyTorch fallback) side by side. For every image it shows the true
class, both predictions with confidence and latency, and running statistics: latency p50/p99, images per
second, macro-F1 over the four populated classes and over all six, model agreement and the student speedup.

Preprocessing matches training: grayscale, 4 px right-border crop (removes the border-width label leak),
RGB replication, resize to 224, ImageNet normalization. Only validation images are used.

## Inputs

The bundle comes from `scripts/closeout/gpu_gapfill.sh demo` (`demo_bundle.tar.gz`):

```
demo_bundle/
  teacher.pt  student_ce.pt  student_fp32.onnx  teacher_fp32.onnx
  images/*.jpg  demo_val.csv   (file_name,label with label 1..6)
```

## Run

From the repository root, in an environment with `pip install -e ".[export]" gradio`:

```bash
PYTHONPATH=src python scripts/demo/app.py --bundle path/to/demo_bundle        # opens http://127.0.0.1:7860
PYTHONPATH=src python scripts/demo/app.py --bundle path/to/demo_bundle --headless-check   # JSON summary, no UI
PYTHONPATH=src python scripts/demo/app.py --smoke --headless-check            # random weights, synthetic images
```

Options: `--threads 4` (CPU threads for both models), `--student-backend auto|ort|torch`, `--limit N`,
`--delay 0.15` (pause between images so the stream is watchable), `--port`.

Smoke mode exists only to check the code path; its numbers are meaningless. Laptop CPU latency is not the
A100 study's latency; the A100 results are in `docs/closeout/figures/results_table.md`.

## UI

Light theme in `wafer_ui.py`: a wafer map with one die per streamed image (coloured by the student's predicted class, red outline when the student is wrong), KPI tiles (speedup, agreement, images, student img/s), teacher and student cards with latency and confidence, and a log-scale per-image latency trace. The wafer layout is illustrative; the dataset has no wafer coordinates.
