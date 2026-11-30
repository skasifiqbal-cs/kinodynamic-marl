"""Scenario guide caching and multi-guide sampling (proposal §3.2, §7).

Each robot holds k candidate guides from independent geometric RRT runs with shortcutting.
Guides are computed once per scenario, resampled to spacing delta = 0.2 m, and cached to disk.
At the start of each episode, one guide is drawn uniformly at random per robot.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Sequence

import numpy as np

from src.core.collision.shapes import Obstacle
from src.core.guide.geometric_rrt import plan_path
from src.core.guide.resample import resample_path
from src.core.guide.tracker import ActiveGuideTracker


def _scenario_hash(
    starts: Sequence[Sequence[float]],
    goals: Sequence[Sequence[float]],
    obstacles: Sequence[Obstacle],
    world_size: float,
    robot_radius: float,
    k: int,
    delta: float,
) -> str:
    """Deterministic hash of scenario geometry and guide parameters."""
    data = {
        "starts": [[round(float(x), 4) for x in s[:2]] for s in starts],
        "goals": [[round(float(x), 4) for x in g[:2]] for g in goals],
        "world_size": round(float(world_size), 4),
        "robot_radius": round(float(robot_radius), 4),
        "k": int(k),
        "delta": round(float(delta), 4),
        "obstacles": [
            [round(float(o.x), 4), round(float(o.y), 4), round(float(o.shape.bounding_radius), 4)]
            for o in obstacles
        ],
    }
    raw = json.dumps(data, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class GuideCache:
    """Manages offline-computed and cached candidate guides for an N-robot scenario.

    Args:
        starts: Agent start positions [[x, y, ...], ...].
        goals: Agent goal positions [[x, y, ...], ...].
        obstacles: Environment obstacles.
        world_size: Workspace size in meters.
        robot_radius: Bounding collision radius (default 0.13 m).
        k: Number of candidate guides per robot (default 3, proposal §3.2, §7).
        delta: Resampling spacing along the guide (default 0.2 m).
        cache_dir: Directory for cached guide files.
    """

    def __init__(
        self,
        starts: Sequence[Sequence[float]],
        goals: Sequence[Sequence[float]],
        obstacles: Sequence[Obstacle] | None = None,
        world_size: float = 17.0,
        robot_radius: float = 0.13,
        k: int = 3,
        delta: float = 0.2,
        cache_dir: str | Path = ".cache/guides",
    ) -> None:
        self.starts = [np.asarray(s, dtype=np.float64)[:2] for s in starts]
        self.goals = [np.asarray(g, dtype=np.float64)[:2] for g in goals]
        self.obstacles = list(obstacles) if obstacles is not None else []
        self.world_size = float(world_size)
        self.robot_radius = float(robot_radius)
        self.k = int(k)
        self.delta = float(delta)
        self.cache_dir = Path(cache_dir)
        self.n_agents = len(self.starts)

        # List of length n_agents, each holding k resampled paths (shape (M, 2))
        self._guides: List[List[np.ndarray]] = self._load_or_compute_guides()

    @property
    def guides(self) -> List[List[np.ndarray]]:
        return self._guides

    def get_agent_guides(self, agent_idx: int) -> List[np.ndarray]:
        """All k candidate guides for agent agent_idx."""
        return self._guides[agent_idx]

    def draw_active_trackers(self, rng: np.random.Generator | None = None) -> List[ActiveGuideTracker]:
        """Draw one guide uniformly at random per robot and return initialized trackers."""
        rng = np.random.default_rng() if rng is None else rng
        trackers = []
        for i in range(self.n_agents):
            k_choices = self._guides[i]
            choice_idx = int(rng.integers(0, len(k_choices)))
            chosen_path = k_choices[choice_idx]
            tracker = ActiveGuideTracker(
                path=chosen_path,
                delta=self.delta,
                goal_radius=self.robot_radius * 1.5,
            )
            tracker.reset(self.starts[i])
            trackers.append(tracker)
        return trackers

    def get_trackers_for_combination(self, combination_indices: Sequence[int]) -> List[ActiveGuideTracker]:
        """Instantiate trackers for a specific guide assignment (e.g. for Section 7's 81 rollouts)."""
        if len(combination_indices) != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} indices, got {len(combination_indices)}")
        trackers = []
        for i, idx in enumerate(combination_indices):
            chosen_path = self._guides[i][idx]
            tracker = ActiveGuideTracker(
                path=chosen_path,
                delta=self.delta,
                goal_radius=self.robot_radius * 1.5,
            )
            tracker.reset(self.starts[i])
            trackers.append(tracker)
        return trackers

    def _load_or_compute_guides(self) -> List[List[np.ndarray]]:
        """Load guides from cache directory or compute them with geometric RRT."""
        h = _scenario_hash(
            self.starts, self.goals, self.obstacles, self.world_size,
            self.robot_radius, self.k, self.delta,
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / f"guides_{h}.npz"

        if cache_file.exists():
            try:
                data = np.load(cache_file, allow_pickle=True)
                guides: List[List[np.ndarray]] = []
                for i in range(self.n_agents):
                    agent_guides = [data[f"agent_{i}_k_{j}"] for j in range(self.k)]
                    guides.append(agent_guides)
                return guides
            except Exception:
                # If cache file is corrupt, recompute
                pass

        # Compute guides using geometric RRT with shortcutting
        guides = []
        for i in range(self.n_agents):
            agent_guides: List[np.ndarray] = []
            s = self.starts[i]
            g = self.goals[i]

            for j in range(self.k):
                seed = 1000 * i + j + 42
                rng = np.random.default_rng(seed)
                # Compute path with shortcutting enabled
                raw_path = plan_path(
                    start=s,
                    goal=g,
                    obstacles=self.obstacles,
                    world_size=self.world_size,
                    radius=self.robot_radius,
                    shortcut=True,
                    rng=rng,
                )
                if raw_path is None:
                    # Fallback to straight line if direct segment is free
                    raw_path = np.array([s, g], dtype=np.float64)

                resampled = resample_path(raw_path, delta=self.delta)
                agent_guides.append(resampled)
            guides.append(agent_guides)

        # Save to cache file
        save_dict = {}
        for i in range(self.n_agents):
            for j in range(self.k):
                save_dict[f"agent_{i}_k_{j}"] = guides[i][j]
        np.savez_compressed(cache_file, **save_dict)

        return guides
