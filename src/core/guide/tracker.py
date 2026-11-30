"""Active guide tracking, anchor bookkeeping, and body-frame lookaheads (proposal §3.2, §3.3).

Tracks progress along a resampled guide G = (g_1, ..., g_M) with spacing delta = 0.2 m.
Maintains monotonic anchor index m_t >= m_{t-1}, arc length s_t, cross-track error e_t,
progress Delta s_t, and body-frame lookahead points g~_j for lambda in {0.3, 0.6, 0.9} m.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.core.guide.resample import resample_path


def _rotate_into_body(dx: float, dy: float, c: float, s: float) -> tuple[float, float]:
    """Rotate world-frame displacement (dx, dy) by -theta into robot's body frame."""
    return dx * c + dy * s, -dx * s + dy * c


@dataclass
class GuideStatus:
    """Snapshot of guide tracking state at time t."""
    anchor_idx: int            # m_t (0-indexed)
    arc_length: float          # s_t = m_t * delta
    progress: float            # Delta s_t = s_t - s_{t-1}
    cross_track_error: float   # e_t = ||p_t - g_{m_t}||
    length_left: float         # (M - 1 - m_t) * delta
    lookahead_body: np.ndarray # shape (len(lambdas) * 2,) in body frame
    goal_reached: bool         # whether anchor reached end and distance < goal_radius


class ActiveGuideTracker:
    """Maintains monotonic anchor index and computes guide features for one robot.

    Args:
        path: Raw or resampled waypoints, shape (M, 2).
        delta: Arc-length spacing between consecutive vertices (default 0.2 m).
        lookahead_distances: Distance offsets lambda in meters (default (0.3, 0.6, 0.9)).
        goal_radius: Distance threshold to consider goal reached (default 0.2 m).
    """

    def __init__(
        self,
        path: np.ndarray,
        delta: float = 0.2,
        lookahead_distances: Sequence[float] = (0.3, 0.6, 0.9),
        goal_radius: float = 0.2,
    ) -> None:
        self.delta = float(delta)
        self.lookahead_distances = tuple(float(l) for l in lookahead_distances)
        self.goal_radius = float(goal_radius)

        # Store uniformly spaced guide vertices
        self._path = resample_path(path, delta=self.delta)
        self._M = len(self._path)
        self._total_length = float((self._M - 1) * self.delta)

        self._anchor_idx = 0
        self._prev_arc_length = 0.0
        self._last_progress = 0.0

    @property
    def path(self) -> np.ndarray:
        """The resampled guide vertices, shape (M, 2)."""
        return self._path

    @property
    def num_points(self) -> int:
        return self._M

    @property
    def total_length(self) -> float:
        return self._total_length

    @property
    def anchor_idx(self) -> int:
        return self._anchor_idx

    @property
    def arc_length(self) -> float:
        return float(self._anchor_idx * self.delta)

    @property
    def start_point(self) -> np.ndarray:
        return self._path[0].copy()

    @property
    def goal_point(self) -> np.ndarray:
        return self._path[-1].copy()

    def reset(self, initial_position: np.ndarray) -> GuideStatus:
        """Initialize or reset tracking to the given start position.

        Anchor is chosen over all points m >= 0, and progress Delta s is set to 0.
        """
        p0 = np.asarray(initial_position, dtype=np.float64)[:2]
        dists = np.linalg.norm(self._path - p0, axis=1)
        self._anchor_idx = int(np.argmin(dists))
        self._prev_arc_length = float(self._anchor_idx * self.delta)
        self._last_progress = 0.0
        # Default heading theta=0.0 on reset if heading is not given
        return self.update(initial_position)

    def switch_guide(self, new_path: np.ndarray, current_position: np.ndarray) -> None:
        """Switch to a new active guide path (proposal §3.2).

        'On a guide switch the anchor is recomputed and Delta s set to zero for that step.'
        """
        self._path = resample_path(new_path, delta=self.delta)
        self._M = len(self._path)
        self._total_length = float((self._M - 1) * self.delta)

        pos = np.asarray(current_position, dtype=np.float64)[:2]
        dists = np.linalg.norm(self._path - pos, axis=1)
        self._anchor_idx = int(np.argmin(dists))
        self._prev_arc_length = float(self._anchor_idx * self.delta)
        self._last_progress = 0.0

    def update(self, pose: np.ndarray) -> GuideStatus:
        """Update tracker with robot's current pose [x, y, theta, ...].

        Monotonic anchor update:
            m_t = argmin_{m >= m_{t-1}} ||p_t - g_m||

        Returns:
            GuideStatus with anchor, arc_length, progress, e_t, length_left, and body lookaheads.
        """
        p_t = np.asarray(pose, dtype=np.float64)[:2]
        theta_t = float(pose[2]) if len(pose) > 2 else 0.0
        c, s = np.cos(theta_t), np.sin(theta_t)

        # Monotonic anchor search m >= m_{t-1}
        m_prev = self._anchor_idx
        candidate_pts = self._path[m_prev:]
        rel_dists = np.linalg.norm(candidate_pts - p_t, axis=1)
        best_offset = int(np.argmin(rel_dists))
        m_t = m_prev + best_offset

        self._anchor_idx = m_t
        
        # --- NEW CONTINUOUS PROGRESS MATH ---
        g_anchor = self._path[m_t]
        proj = 0.0
        
        if m_t < self._M - 1:
            segment_vec = self._path[m_t + 1] - g_anchor
            segment_len = np.linalg.norm(segment_vec)
            
            if segment_len > 1e-6:
                segment_dir = segment_vec / segment_len
                robot_vec = p_t - g_anchor
                raw_proj = float(np.dot(robot_vec, segment_dir))
                proj = max(0.0, min(self.delta, raw_proj))

        s_t = float(m_t * self.delta) + proj
        # ------------------------------------

        # Progress Delta s_t
        delta_s = max(0.0, s_t - self._prev_arc_length)
        self._last_progress = delta_s
        self._prev_arc_length = s_t

        # Cross-track error e_t = ||p_t - g_{m_t}||
        g_anchor = self._path[m_t]
        e_t = float(np.linalg.norm(p_t - g_anchor))

        # Length left = (M - 1 - m_t) * delta
        length_left = float(max(0.0, (self._M - 1 - m_t) * self.delta))

        # Lookahead points in body frame: g~_j = R(-theta_t) (g_{m(s_t + lambda_j)} - p_t)
        lookaheads_body = []
        for lam in self.lookahead_distances:
            target_idx = min(self._M - 1, m_t + int(np.round(lam / self.delta)))
            g_target = self._path[target_idx]
            bx, by = _rotate_into_body(g_target[0] - p_t[0], g_target[1] - p_t[1], c, s)
            lookaheads_body.extend([bx, by])

        dist_to_goal = float(np.linalg.norm(p_t - self._path[-1]))
        reached = (m_t >= self._M - 1) and (dist_to_goal < self.goal_radius)

        return GuideStatus(
            anchor_idx=m_t,
            arc_length=s_t,
            progress=delta_s,
            cross_track_error=e_t,
            length_left=length_left,
            lookahead_body=np.asarray(lookaheads_body, dtype=np.float32),
            goal_reached=reached,
        )

    def get_world_lookahead_points(self, n_points: int = 2) -> np.ndarray:
        """Returns the world-frame positions of the next n lookahead points.

        Used for Tier 3 intent broadcasting (proposal §4).
        """
        pts = []
        for lam in self.lookahead_distances[:n_points]:
            target_idx = min(self._M - 1, self._anchor_idx + int(np.round(lam / self.delta)))
            pts.append(self._path[target_idx])
        return np.asarray(pts, dtype=np.float32)

    def obs_features(self, pose: np.ndarray) -> np.ndarray:
        """8-element ego guide observation vector:

        [lookahead_1_x, lookahead_1_y, lookahead_2_x, lookahead_2_y, lookahead_3_x, lookahead_3_y,
         cross_track_error e_t, length_left]
        """
        status = self.update(pose)
        return np.concatenate([
            status.lookahead_body,
            np.array([status.cross_track_error, status.length_left], dtype=np.float32),
        ])
