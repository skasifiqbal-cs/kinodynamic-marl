"""Tests for guide representation, resampling, tracking, caching, and single-robot control (proposal §3.2, §6)."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.core.collision.shapes import CircleShape, Obstacle
from src.core.guide import (
    ActiveGuideTracker,
    GuideCache,
    path_arc_lengths,
    resample_path,
)
from src.core.robot.unicycle import Unicycle2Model


def test_resample_path_basic():
    # Straight segment from (0, 0) to (1.0, 0) with delta = 0.2
    raw = np.array([[0.0, 0.0], [1.0, 0.0]])
    res = resample_path(raw, delta=0.2)

    assert len(res) == 6
    np.testing.assert_allclose(res[0], [0.0, 0.0])
    np.testing.assert_allclose(res[-1], [1.0, 0.0])

    diffs = np.linalg.norm(np.diff(res, axis=0), axis=1)
    np.testing.assert_allclose(diffs, 0.2, atol=1e-5)


def test_resample_path_polyline_corners():
    # L-shaped polyline: (0,0) -> (1,0) -> (1,1)
    raw = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    res = resample_path(raw, delta=0.2)

    cum, total_len = path_arc_lengths(res)
    assert pytest.approx(total_len, abs=1e-4) == 2.0
    np.testing.assert_allclose(res[0], [0.0, 0.0])
    np.testing.assert_allclose(res[-1], [1.0, 1.0])


def test_active_guide_tracker_monotonic_anchor_and_progress():
    # Straight path along x axis from 0 to 2 m
    path = np.array([[0.0, 0.0], [2.0, 0.0]])
    tracker = ActiveGuideTracker(path, delta=0.2, lookahead_distances=(0.3, 0.6, 0.9))

    # Initial reset at (0, 0, theta=0)
    status0 = tracker.reset(np.array([0.0, 0.0, 0.0]))
    assert status0.anchor_idx == 0
    assert status0.arc_length == 0.0
    assert status0.progress == 0.0
    assert status0.cross_track_error == pytest.approx(0.0)
    assert status0.length_left == pytest.approx(2.0)

    # Robot moves forward to x = 0.45, heading 0
    status1 = tracker.update(np.array([0.45, 0.05, 0.0]))
    # Closest vertex is m=2 (0.4 m)
    assert status1.anchor_idx == 2
    assert status1.arc_length == pytest.approx(0.45)
    assert status1.progress == pytest.approx(0.45)
    assert status1.cross_track_error == pytest.approx(np.hypot(0.45 - 0.4, 0.05))

    # Robot deviates backwards to x = 0.1 (monotonicity check: anchor must NOT decrease)
    status2 = tracker.update(np.array([0.1, 0.0, 0.0]))
    assert status2.anchor_idx >= status1.anchor_idx  # monotonic constraint m_t >= m_{t-1}
    assert status2.progress == 0.0


def test_active_guide_tracker_body_lookaheads():
    path = np.array([[0.0, 0.0], [3.0, 0.0]])
    tracker = ActiveGuideTracker(path, delta=0.2, lookahead_distances=(0.3, 0.6, 0.9))
    tracker.reset(np.array([0.0, 0.0, 0.0]))

    # Facing north (theta = pi/2) at (0, 0)
    # Guide runs along +x, so guide points should appear to the robot's right (negative y in body frame)
    status = tracker.update(np.array([0.0, 0.0, np.pi / 2]))
    # Lookahead body has 6 values: [bx1, by1, bx2, by2, bx3, by3]
    assert len(status.lookahead_body) == 6
    # For theta=pi/2, world vector (dx, 0) becomes body vector (0, -dx)
    np.testing.assert_allclose(status.lookahead_body[0], 0.0, atol=1e-5)
    assert status.lookahead_body[1] < 0.0  # to robot's right


def test_active_guide_tracker_switch_guide():
    path1 = np.array([[0.0, 0.0], [2.0, 0.0]])
    path2 = np.array([[0.0, 0.0], [0.0, 2.0]])
    tracker = ActiveGuideTracker(path1, delta=0.2)
    tracker.reset(np.array([0.0, 0.0, 0.0]))

    tracker.update(np.array([1.0, 0.0, 0.0]))
    assert tracker.anchor_idx > 0

    # Switch to path2
    tracker.switch_guide(path2, current_position=np.array([1.0, 0.0]))
    # Anchor recomputed against path2 and progress reset to zero
    assert tracker.anchor_idx == 0
    status = tracker.update(np.array([0.0, 0.2, np.pi / 2]))
    assert status.anchor_idx == 1
    assert status.progress == pytest.approx(0.2)


def test_guide_cache_generation_and_loading():
    tmp_dir = Path(tempfile.mkdtemp())
    try:
        starts = [[1.0, 1.0], [1.0, 8.0]]
        goals = [[8.0, 1.0], [8.0, 8.0]]
        obs = [Obstacle(5.0, 4.0, CircleShape(radius=1.0))]

        cache1 = GuideCache(
            starts=starts,
            goals=goals,
            obstacles=obs,
            world_size=10.0,
            robot_radius=0.13,
            k=3,
            delta=0.2,
            cache_dir=tmp_dir,
        )

        assert len(cache1.guides) == 2  # 2 agents
        assert len(cache1.guides[0]) == 3  # 3 candidate guides each
        assert len(cache1.guides[1]) == 3

        # Verify caching reload
        cache2 = GuideCache(
            starts=starts,
            goals=goals,
            obstacles=obs,
            world_size=10.0,
            robot_radius=0.13,
            k=3,
            delta=0.2,
            cache_dir=tmp_dir,
        )
        for i in range(2):
            for j in range(3):
                np.testing.assert_allclose(cache1.guides[i][j], cache2.guides[i][j])

        # Test uniform drawing
        trackers = cache2.draw_active_trackers()
        assert len(trackers) == 2
        assert trackers[0].num_points > 1

        # Test specific combination (for Section 7's 81 rollouts)
        comb_trackers = cache2.get_trackers_for_combination([0, 2])
        assert len(comb_trackers) == 2
        np.testing.assert_allclose(comb_trackers[0].path, cache2.guides[0][0])
        np.testing.assert_allclose(comb_trackers[1].path, cache2.guides[1][2])

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_single_robot_follows_guide_to_end():
    """Proposal §6 Part one Step 1:

    'Check: a robot placed on its guide reaches the end under its own control.'
    """
    # Second-order unicycle with accel controls
    robot = Unicycle2Model(
        v_max=1.0,
        v_min=0.0,
        omega_max=1.5708,
        omega_min=-1.5708,
        a_max=2.0,
        alpha_max=5.0,
        shape=CircleShape(radius=0.13),
    )

    # Curved guide path: (1.0, 1.0) -> (4.0, 1.0) -> (4.0, 5.0)
    raw_path = np.array([[1.0, 1.0], [4.0, 1.0], [4.0, 5.0]])
    tracker = ActiveGuideTracker(raw_path, delta=0.2, lookahead_distances=(0.3, 0.6, 0.9), goal_radius=0.25)

    # Initial state: [x, y, theta, v, omega]
    state = np.array([1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    tracker.reset(state[:2])

    dt = 0.1
    max_steps = 300
    reached = False

    for _ in range(max_steps):
        status = tracker.update(state)
        if status.goal_reached:
            reached = True
            break

        # Simple lookahead controller:
        # First lookahead point in body frame: [bx, by]
        bx, by = status.lookahead_body[0], status.lookahead_body[1]
        dist = float(np.hypot(bx, by))
        heading_err = float(np.arctan2(by, bx))

        # Proportional speed and angular steering acceleration
        target_v = min(robot.v_max, max(0.2, 1.5 * dist))
        # Slow down near the end of guide
        if status.length_left < 0.6:
            target_v = min(target_v, 0.3)

        curr_v = float(state[3])
        curr_omega = float(state[4])

        # Control accelerations [a, alpha]
        a = np.clip(3.0 * (target_v - curr_v), robot.a_min, robot.a_max)
        alpha = np.clip(6.0 * heading_err - 2.0 * curr_omega, robot.alpha_min, robot.alpha_max)

        state = robot.step(state, np.array([a, alpha]), dt)

    assert reached, f"Robot failed to reach end of guide. Anchor={status.anchor_idx}/{tracker.num_points}, pos={state[:2]}"
    assert status.anchor_idx == tracker.num_points - 1
