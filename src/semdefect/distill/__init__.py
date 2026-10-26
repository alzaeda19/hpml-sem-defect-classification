"""Knowledge distillation (workstream 3): compact students trained from the ViT teacher."""
from .losses import OFALiteHead, kd_loss
from .student import STUDENT_NAMES, build_student, count_params, estimate_macs

__all__ = [
    "OFALiteHead",
    "STUDENT_NAMES",
    "build_student",
    "count_params",
    "distill",
    "estimate_macs",
    "kd_loss",
    "run_sweep",
]


def __getattr__(name: str):
    # ``train`` is loaded lazily so that ``python -m semdefect.distill.train`` does not
    # import the module twice (which triggers a RuntimeWarning from runpy).
    if name in ("distill", "run_sweep"):
        from . import train

        return getattr(train, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
