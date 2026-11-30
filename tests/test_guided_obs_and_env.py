"""Tests for GuidedObsBuilder and MultiAgentNav guided reward (proposal §3.3, §3.4, §4)."""
from __future__ import annotations

import numpy as np
from omegaconf import OmegaConf

from src.core.collision.shapes import CircleShape, Obstacle
from src.core.env.factory import build_env
from src.core.guide.tracker import ActiveGuideTracker
from src.core.obs.guided import GuidedObsBuilder
from src.core.robot.unicycle import Unicycle2Model


def test_guided_obs_builder_dimension():
    # ndyn=2, K=3, Nobs=4 -> d = 70
    builder = GuidedObsBuilder(
        n_agents=4,
        n_obstacles=4,
        world_size=10.0,
        n_dyn=2,
        k_neighbors=3,
        n_obs_keep=4,
        intent_tier=2,
    )
    assert builder.obs_dim() == 70

    robot = Unicycle2Model(
        v_max=1.0,
        v_min=0.0,
        omega_max=1.5708,
        omega_min=-1.5708,
        a_max=2.0,
        alpha_max=5.0,
        shape=CircleShape(radius=0.13),
    )

    state_i = np.array([2.0, 2.0, 0.0, 0.5, 0.1], dtype=np.float64)
    goal_i = np.array([8.0, 2.0, 0.0], dtype=np.float64)

    # 3 other agents
    other_states = [
        np.array([4.0, 2.0, np.pi, 0.4, 0.0], dtype=np.float64),
        np.array([2.0, 5.0, 0.0, 0.0, 0.0], dtype=np.float64),
        np.array([8.0, 8.0, 0.0, 0.8, 0.0], dtype=np.float64),
    ]
    obstacles = [
        Obstacle(5.0, 5.0, CircleShape(radius=0.5)),
    ]

    path = np.array([[2.0, 2.0], [8.0, 2.0]])
    tracker = ActiveGuideTracker(path, delta=0.2)
    tracker.reset(state_i[:2])

    obs = builder.build(
        own_state=state_i,
        own_robot=robot,
        goal=goal_i,
        other_states=other_states,
        obstacles=obstacles,
        guide_tracker=tracker,
    )

    assert obs.shape == (70,)
    assert obs.dtype == np.float32


def test_guided_obs_intent_tiers():
    robot = Unicycle2Model(
        v_max=1.0, v_min=0.0, omega_max=1.5708, omega_min=-1.5708,
        a_max=2.0, alpha_max=5.0, shape=CircleShape(radius=0.13),
    )
    state_i = np.array([0.0, 0.0, 0.0, 0.0, 0.0])
    goal_i = np.array([5.0, 0.0, 0.0])
    # Neighbor moving north at 1 m/s from (2, 0)
    other_states = [np.array([2.0, 0.0, np.pi / 2, 1.0, 0.0])]

    path_j = np.array([[2.0, 0.0], [2.0, 4.0]])
    tracker_j = ActiveGuideTracker(path_j, delta=0.2)
    tracker_j.reset(other_states[0][:2])

    # Tier 1: lookahead features of neighbor should be 0
    builder1 = GuidedObsBuilder(2, 0, 10.0, n_dyn=2, k_neighbors=1, n_obs_keep=0, intent_tier=1)
    obs1 = builder1.build(state_i, robot, goal_i, other_states, [], other_trackers=[tracker_j])
    # Relative neighbor features start after ego block (2+2+3+6+2 = 15)
    # Neighbor block is 9 wide: rel_pos(2), rel_vel(2), lookahead(4), dyn_flag(1)
    # Lookaheads are at indices 15+4 to 15+8
    np.testing.assert_allclose(obs1[19:23], 0.0)

    # Tier 2: extrapolated lookahead features (sensing)
    builder2 = GuidedObsBuilder(2, 0, 10.0, n_dyn=2, k_neighbors=1, n_obs_keep=0, intent_tier=2)
    obs2 = builder2.build(state_i, robot, goal_i, other_states, [], other_trackers=[tracker_j])
    assert not np.allclose(obs2[19:23], 0.0)

    # Tier 3: broadcast lookahead features
    builder3 = GuidedObsBuilder(2, 0, 10.0, n_dyn=2, k_neighbors=1, n_obs_keep=0, intent_tier=3)
    obs3 = builder3.build(state_i, robot, goal_i, other_states, [], other_trackers=[tracker_j])
    assert not np.allclose(obs3[19:23], 0.0)


def test_multiagent_nav_guided_rewards():
    cfg = OmegaConf.create({
        "env": {
            "world_size": 10.0,
            "dt": 0.1,
            "max_steps": 100,
            "goal_radius": 0.2,
            "terminate_on_collision": False,
            "use_guides": True,
            "reward": {
                "reach": 20.0,
                "collision": -20.0,
                "step_penalty": -0.02,
                "shaping_scale": 0.0,
                "guide_progress": 2.0,
                "cross_track_penalty": -0.1,
                "braking_penalty": -0.5,
                "m_safe": 0.26,
            },
            "obstacles": [],
            "agents": [
                {
                    "id": "agent_0",
                    "start": [4.0, 5.0, 0.0, 0.0, 0.0],
                    "goal": [9.0, 5.0, 0.0, 0.0, 0.0],
                    "robot": "unicycle_v2",
                },
                {
                    "id": "agent_1",
                    "start": [6.0, 5.0, 3.14159, 0.0, 0.0],
                    "goal": [1.0, 5.0, 3.14159, 0.0, 0.0],
                    "robot": "unicycle_v2",
                },
            ],
        },
        "robot": {
            "type": "unicycle2",
            "v_max": 1.0,
            "v_min": 0.0,
            "omega_max": 1.5708,
            "omega_min": -1.5708,
            "a_max": 2.0,
            "alpha_max": 5.0,
            "shape": {"type": "circle", "radius": 0.13},
        },
        "obs": {
            "type": "guided",
            "k_neighbors": 3,
            "n_obstacles": 4,
            "intent_tier": 2,
        },
        "shaping": {"type": "none", "gamma": 0.99},
        "init": {"type": "fixed"},
    })

    env = build_env(cfg)
    obs, _ = env.reset()

    assert "agent_0" in obs
    assert obs["agent_0"].shape == (70,)
    assert hasattr(env, "_guide_trackers")
    assert len(env._guide_trackers) == 2

    total_reward = 0.0
    progress_awarded = False
    braking_penalty_fired = False

    # Step forward along guides
    for _ in range(20):
        actions = {
            "agent_0": np.array([2.0, 0.0]),  # accelerate forward along guide
            "agent_1": np.array([2.0, 0.0]),  # accelerate head-on
        }
        next_obs, rewards, terminations, truncations, infos = env.step(actions)
        total_reward += rewards["agent_0"]

        if rewards["agent_0"] > 0.0:
            progress_awarded = True

        # Check if robots close in enough for braking penalty
        if rewards["agent_0"] < -0.1:  # braking penalty or collision
            braking_penalty_fired = True

        if any(terminations.values()) or any(truncations.values()):
            break

    assert progress_awarded, "Guide progress reward ws * Delta s was never awarded"
    assert env._guide_trackers[0].anchor_idx > 0, "Anchor did not advance along guide"
    assert braking_penalty_fired, "Braking penalty should fire when robots close in head-on"


