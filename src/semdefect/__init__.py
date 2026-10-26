"""semdefect: fast, lightweight SEM defect classification (ECE-GY 9143 HPML, Fall 2026)."""

__version__ = "0.0.1"
NUM_CLASSES = 6
# Carinthia labels are 1..6 in carinthia.csv; we map to 0..5 everywhere in code.
CLASS_NAMES = ["c1", "c2", "c3", "c4", "c5", "c6_no_defect"]
