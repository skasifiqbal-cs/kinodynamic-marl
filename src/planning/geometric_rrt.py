"""Geometric RRT for K-ARC's initial kinematic paths (Alg. 1 line 3).

Re-exports implementation from src.core.guide.geometric_rrt for core layering compliance.
"""
from __future__ import annotations

from src.core.guide.geometric_rrt import (
    _edge_free,
    _free,
    _shortcut,
    plan_path,
)

__all__ = ["plan_path", "_shortcut", "_free", "_edge_free"]
