"""Teacher workstream: DINOv2 ViT-B/14 fine-tuning, evaluation and profiling."""
from .model import TEACHER_ALIASES, build_teacher, resolve_teacher_name
from .train import evaluate, train_teacher

__all__ = ["TEACHER_ALIASES", "build_teacher", "resolve_teacher_name", "train_teacher", "evaluate"]
