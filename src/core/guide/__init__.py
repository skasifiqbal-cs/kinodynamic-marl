"""Guide planning, resampling, tracking, and scenario caching (proposal §3.2, §3.3).

Provides 2D geometric guides for kinodynamic multi-robot navigation.
"""
from __future__ import annotations

from src.core.guide.cache import GuideCache
from src.core.guide.geometric_rrt import plan_path
from src.core.guide.resample import path_arc_lengths, resample_path
from src.core.guide.tracker import ActiveGuideTracker, GuideStatus

__all__ = [
    "resample_path",
    "path_arc_lengths",
    "ActiveGuideTracker",
    "GuideStatus",
    "GuideCache",
    "plan_path",
]
