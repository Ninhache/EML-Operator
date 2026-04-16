"""
EML — all elementary functions from a single operator.

eml(x, y) = exp(x) − ln(y)   Grammar: S → 1 | eml(S, S)

Reference: Odrzywołek (2026) arXiv:2603.21852
"""
from .core import eml, verify_constructions
from .formula import EMLMasterFormula
from .train import train_formula, multi_restart, snap_and_evaluate
from .viz import render_tree_svg, push_screen

__all__ = [
    "eml", "verify_constructions",
    "EMLMasterFormula",
    "train_formula", "multi_restart", "snap_and_evaluate",
    "render_tree_svg", "push_screen",
]
