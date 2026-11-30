"""Path resampling to uniform arc-length spacing (proposal §3.2).

Resamples a piecewise-linear path G = (g_1, ..., g_M) so adjacent points
are spaced by exactly delta = 0.2 m along the polyline.
"""
from __future__ import annotations

import numpy as np


def path_arc_lengths(path: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute cumulative arc lengths along a 2D polyline.

    Returns:
        cum_dists: array of shape (N,) with cumulative distances from start.
        total_length: scalar total path length.
    """
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) <= 1:
        return np.zeros(len(pts), dtype=np.float64), 0.0

    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum_dists = np.concatenate([[0.0], np.cumsum(seg_lens)])
    return cum_dists, float(cum_dists[-1])


def resample_path(path: np.ndarray, delta: float = 0.2) -> np.ndarray:
    """Resample polyline path to uniform arc-length spacing `delta`.

    Args:
        path: array of shape (N, 2) defining waypoints.
        delta: arc-length spacing in meters (default 0.2 m, per proposal §3.2).

    Returns:
        resampled: array of shape (M, 2) where adjacent points are spaced by delta,
                   preserving start and goal vertices exactly.
    """
    pts = np.asarray(path, dtype=np.float64)
    if len(pts) == 0:
        raise ValueError("Cannot resample an empty path.")
    if len(pts) == 1:
        return pts.copy()

    cum_dists, total_len = path_arc_lengths(pts)

    # Degenerate path (start == goal or very close)
    if total_len < 1e-4:
        return np.array([pts[0], pts[-1]], dtype=np.float64)

    # Uniform query distances: 0, delta, 2*delta, ...
    target_dists = np.arange(0.0, total_len, delta)

    # Ensure final goal vertex is represented
    if len(target_dists) == 0 or (total_len - target_dists[-1]) > 1e-4:
        target_dists = np.append(target_dists, total_len)

    # Piecewise linear interpolation along cumulative distance
    rx = np.interp(target_dists, cum_dists, pts[:, 0])
    ry = np.interp(target_dists, cum_dists, pts[:, 1])

    resampled = np.column_stack([rx, ry])
    # Exact start and goal anchoring
    resampled[0] = pts[0]
    resampled[-1] = pts[-1]
    return resampled
