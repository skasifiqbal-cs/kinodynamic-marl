"""Guided observation builder (proposal §3.3, §4).

Builds fixed-size observation vector oi in R^d:
  d = 2 (heading) + ndyn (v, omega) + 3 (goal) + 6 (lookahead) + 2 (et, length left)
      + 9K (K-nearest neighbours) + 6Nobs (obstacles) + 4 (walls)

For ndyn = 2, K = 3, Nobs = 4: d = 70.
Fixed dimension independent of team size N, enabling zero-shot scaling.
"""
from __future__ import annotations

from typing import List

import numpy as np

from src.core.collision.shapes import Obstacle
from src.core.guide.tracker import ActiveGuideTracker
from src.core.obs.base import BaseObsBuilder
from src.core.robot.base import BaseRobot


def _rotate_into_body(dx: float, dy: float, c: float, s: float) -> tuple[float, float]:
    """Rotate world vector (dx, dy) by -theta into robot's body frame."""
    return dx * c + dy * s, -dx * s + dy * c


class GuidedObsBuilder(BaseObsBuilder):
    """Observation builder with geometric guide lookahead and K-nearest neighbor intent (proposal §3.3).

    Args:
        n_agents: Total number of agents in scenario (for compatibility).
        n_obstacles: Number of obstacles in scenario.
        world_size: Workspace extent.
        n_dyn: Internal velocity features (2 for second-order [v, omega], 0 for first-order).
        k_neighbors: Number of nearest neighbors in observation (default K = 3).
        n_obs_keep: Number of nearest obstacles in observation (default Nobs = 4).
        intent_tier: 1 (pos/vel), 2 (sensing + extrapolated lookahead), 3 (broadcast lookahead).
    """

    def __init__(
        self,
        n_agents: int,
        n_obstacles: int,
        world_size: float,
        n_dyn: int = 2,
        k_neighbors: int = 3,
        n_obs_keep: int = 4,
        intent_tier: int = 2,
    ) -> None:
        self._n_agents = n_agents
        self._ws = float(world_size)
        self._n_dyn = int(n_dyn)
        self._k_neighbors = int(k_neighbors)
        self._n_obs_keep = int(n_obs_keep)
        self._intent_tier = int(intent_tier)

        # d = 2 (heading) + n_dyn + 3 (goal) + 6 (lookaheads) + 2 (guide status)
        #     + 9 * K (neighbors) + 6 * Nobs (obstacles) + 4 (walls)
        self._dim = (
            2
            + self._n_dyn
            + 3
            + 6
            + 2
            + 9 * self._k_neighbors
            + 6 * self._n_obs_keep
            + 4
        )

    def obs_dim(self) -> int:
        return self._dim

    @property
    def intent_tier(self) -> int:
        return self._intent_tier

    def build(
        self,
        own_state: np.ndarray,
        own_robot: BaseRobot,
        goal: np.ndarray,
        other_states: List[np.ndarray],
        obstacles: List[Obstacle],
        *,
        guide_tracker: ActiveGuideTracker | None = None,
        other_trackers: List[ActiveGuideTracker] | None = None,
        other_robots: List[BaseRobot] | None = None,
        **kwargs,
    ) -> np.ndarray:
        x, y, theta = float(own_state[0]), float(own_state[1]), float(own_state[2])
        c, s = np.cos(theta), np.sin(theta)

        # 1. Heading [sin theta, cos theta] (2)
        heading_feat = np.array([s, c], dtype=np.float32)

        # 2. Internal dynamics [v, omega] (ndyn)
        if self._n_dyn > 0:
            dyn_feat = own_robot.dynamic_features(own_state).astype(np.float32)
            if len(dyn_feat) < self._n_dyn:
                dyn_feat = np.pad(dyn_feat, (0, self._n_dyn - len(dyn_feat)))
            dyn_feat = dyn_feat[:self._n_dyn]
        else:
            dyn_feat = np.array([], dtype=np.float32)

        # 3. Goal in body frame [dist, sin(bearing), cos(bearing)] (3)
        gdx, gdy = float(goal[0]) - x, float(goal[1]) - y
        gbx, gby = _rotate_into_body(gdx, gdy, c, s)
        dist = float(np.hypot(gbx, gby))
        if dist > 1e-6:
            goal_feat = np.array([dist, gby / dist, gbx / dist], dtype=np.float32)
        else:
            goal_feat = np.array([0.0, 0.0, 1.0], dtype=np.float32)

        # 4 & 5. Guide lookahead points (6) and guide status [e_t, length_left] (2)
        if guide_tracker is not None:
            status = guide_tracker.update(own_state)
            lookahead_feat = status.lookahead_body.astype(np.float32)
            if len(lookahead_feat) < 6:
                lookahead_feat = np.pad(lookahead_feat, (0, 6 - len(lookahead_feat)))
            lookahead_feat = lookahead_feat[:6]
            guide_status_feat = np.array(
                [status.cross_track_error, status.length_left], dtype=np.float32
            )
        else:
            # Fallback when guide is absent: direct vector toward goal
            lookaheads = []
            for lam in (0.3, 0.6, 0.9):
                t_dist = min(dist, lam)
                ratio = t_dist / max(dist, 1e-6)
                lookaheads.extend([gbx * ratio, gby * ratio])
            lookahead_feat = np.array(lookaheads, dtype=np.float32)
            guide_status_feat = np.array([0.0, dist], dtype=np.float32)

        # 6. K-nearest neighbours (9 * K)
        # Ego velocity in world frame
        v_ego = float(own_state[3]) if len(own_state) > 3 else 0.0
        v_ego_world = np.array([v_ego * c, v_ego * s], dtype=np.float64)

        neighbor_features: List[np.ndarray] = []
        if other_states:
            # Compute distances to all other agents
            dists = [
                float(np.hypot(float(o[0]) - x, float(o[1]) - y))
                for o in other_states
            ]
            sorted_order = np.argsort(dists)

            for rank in range(self._k_neighbors):
                if rank < len(sorted_order):
                    j = int(sorted_order[rank])
                    oj = other_states[j]
                    jx, jy = float(oj[0]), float(oj[1])
                    j_theta = float(oj[2]) if len(oj) > 2 else 0.0
                    j_v = float(oj[3]) if len(oj) > 3 else 0.0
                    jc, js = np.cos(j_theta), np.sin(j_theta)
                    v_j_world = np.array([j_v * jc, j_v * js], dtype=np.float64)

                    # Relative position in body frame (2)
                    rel_bx, rel_by = _rotate_into_body(jx - x, jy - y, c, s)

                    # Relative velocity in body frame (2)
                    rel_vx_w = v_j_world[0] - v_ego_world[0]
                    rel_vy_w = v_j_world[1] - v_ego_world[1]
                    rel_bvx, rel_bvy = _rotate_into_body(rel_vx_w, rel_vy_w, c, s)

                    # Next two lookahead points in ego body frame (4)
                    if self._intent_tier == 1:
                        # Tier 1: sensing only pos/vel
                        lookahead_j = [0.0, 0.0, 0.0, 0.0]
                    elif self._intent_tier == 2 or other_trackers is None:
                        # Tier 2: own extrapolation of neighbor's next points (sensing)
                        # Extrapolate neighbor position at tau1 = 0.3 s and tau2 = 0.6 s
                        tau1, tau2 = 0.3, 0.6
                        p1_extrap = np.array([jx, jy]) + v_j_world * tau1
                        p2_extrap = np.array([jx, jy]) + v_j_world * tau2
                        b1x, b1y = _rotate_into_body(p1_extrap[0] - x, p1_extrap[1] - y, c, s)
                        b2x, b2y = _rotate_into_body(p2_extrap[0] - x, p2_extrap[1] - y, c, s)
                        lookahead_j = [b1x, b1y, b2x, b2y]
                    else:
                        # Tier 3: broadcast actual lookahead points (radio)
                        if j < len(other_trackers) and other_trackers[j] is not None:
                            pts_w = other_trackers[j].get_world_lookahead_points(n_points=2)
                            b1x, b1y = _rotate_into_body(pts_w[0][0] - x, pts_w[0][1] - y, c, s)
                            b2x, b2y = _rotate_into_body(pts_w[1][0] - x, pts_w[1][1] - y, c, s)
                            lookahead_j = [b1x, b1y, b2x, b2y]
                        else:
                            # Fallback extrapolation
                            p1_extrap = np.array([jx, jy]) + v_j_world * 0.3
                            p2_extrap = np.array([jx, jy]) + v_j_world * 0.6
                            b1x, b1y = _rotate_into_body(p1_extrap[0] - x, p1_extrap[1] - y, c, s)
                            b2x, b2y = _rotate_into_body(p2_extrap[0] - x, p2_extrap[1] - y, c, s)
                            lookahead_j = [b1x, b1y, b2x, b2y]

                    # Dynamics class flag (1): 1.0 for second-order, 0.0 for first-order
                    if other_robots is not None and j < len(other_robots):
                        is_second_order = 1.0 if other_robots[j].state_dim >= 5 else 0.0
                    else:
                        is_second_order = 1.0 if len(oj) >= 5 else 0.0

                    neighbor_feat = np.array(
                        [rel_bx, rel_by, rel_bvx, rel_bvy, *lookahead_j, is_second_order],
                        dtype=np.float32,
                    )
                    neighbor_features.append(neighbor_feat)
                else:
                    # Pad slot with zeros
                    neighbor_features.append(np.zeros(9, dtype=np.float32))
        else:
            for _ in range(self._k_neighbors):
                neighbor_features.append(np.zeros(9, dtype=np.float32))

        neighbors_vec = (
            np.concatenate(neighbor_features)
            if neighbor_features
            else np.array([], dtype=np.float32)
        )

        # 7. N_obs nearest obstacles (6 * Nobs)
        obs_features: List[np.ndarray] = []
        if obstacles and self._n_obs_keep > 0:
            obs_dists = [
                float(np.hypot(obs.x - x, obs.y - y))
                for obs in obstacles
            ]
            sorted_obs_idx = np.argsort(obs_dists)

            for rank in range(self._n_obs_keep):
                if rank < len(sorted_obs_idx):
                    k_idx = int(sorted_obs_idx[rank])
                    obs = obstacles[k_idx]
                    feat = obs.obs_repr.copy().astype(np.float32)  # [_, _, hw, hl, sin a, cos a]
                    obx, oby = _rotate_into_body(obs.x - x, obs.y - y, c, s)
                    feat[0], feat[1] = obx, oby
                    sin_a, cos_a = float(feat[4]), float(feat[5])
                    feat[4] = sin_a * c - cos_a * s
                    feat[5] = cos_a * c + sin_a * s
                    obs_features.append(feat)
                else:
                    obs_features.append(np.zeros(6, dtype=np.float32))
        else:
            for _ in range(self._n_obs_keep):
                obs_features.append(np.zeros(6, dtype=np.float32))

        obstacles_vec = (
            np.concatenate(obs_features)
            if obs_features
            else np.array([], dtype=np.float32)
        )


        # 8. Walls (4)
        ws = self._ws
        r = float(own_robot.shape.bounding_radius)
        walls_vec = np.array(
            [(x - r) / ws, (ws - x - r) / ws, (y - r) / ws, (ws - y - r) / ws],
            dtype=np.float32,
        )

        # Full observation concatenation
        obs_vec = np.concatenate([
            heading_feat,
            dyn_feat,
            goal_feat,
            lookahead_feat,
            guide_status_feat,
            neighbors_vec,
            obstacles_vec,
            walls_vec,
        ])
        return obs_vec.astype(np.float32)
