import argparse
from pathlib import Path
import yaml

def generate_open_cross_env(n_agents: int, world_size: float = 17.0, traverse: float = 15.0) -> dict:
    """Generates the environment dictionary for N swap robots following K-ARC rules."""
    if n_agents % 2 != 0:
        raise ValueError("Number of robots must be even for head-on swap pairs.")
    
    n_pairs = n_agents // 2
    # Row spacing calculation as documented in opencross_8_unicycle2.yaml
    if n_pairs == 1:
        row_spacings = [traverse / 2.0] # Fallback for single pair centered
    else:
        row_spacings = [1.0 + i * (traverse / (n_pairs - 1)) for i in range(n_pairs)]

    agents = []
    for i in range(n_pairs):
        y_pos = row_spacings[i]
        # Agent moving left-to-right (start at left wall, goal at right wall)
        agents.append({
            f"id": f"agent_{2*i}",
            "start": [1.0, y_pos, 0.0, 0.0, 0.0],
            "goal": [1.0 + traverse, y_pos, 0.0, 0.0, 0.0],
            "robot": "unicycle_db"
        })
        # Agent moving right-to-left (start at right wall, goal at left wall, mirrored heading)
        agents.append({
            f"id": f"agent_{2*i + 1}",
            "start": [1.0 + traverse, y_pos, 3.14159, 0.0, 0.0],
            "goal": [1.0, y_pos, 3.14159, 0.0, 0.0],
            "robot": "unicycle_db"
        })

    # Observation width rule: 11 + 2 * (N - 1)
    obs_width = 11 + 2 * (n_agents - 1)
    
    env_config = {
        "world_size": world_size,
        "dt": 0.1,
        "max_steps": 650,
        "goal_radius": 0.2,
        "reward": {
            "reach": 50.0,
            "collision": -2.0,
            "step_penalty": -0.01,
            "shaping_scale": 4.0,
            "effort_penalty": -0.002,
            "omega_penalty": -0.04
        },
        "omega_max_override": None,
        "terminate_on_collision": False,
        "require_stop_at_goal": True,
        "stop_speed": 0.4,
        "obstacles": [],
        "agents": agents
    }
    return env_config

def main():
    parser = argparse.ArgumentParser(description="Dynamic Open Cross Training Wrapper")
    parser.add_argument("--robots", type=int, default=8, help="Number of even robots (e.g., 4, 8, 16)")
    parser.add_argument("--shaping", type=str, default="euclidean", help="Shaping approach")
    parsed_args, unknown_args = parser.parse_known_args()

    if parsed_args.robots % 2 != 0:
        print("Error: Number of robots must be an even number.")
        return

    # 1. Generate config dictionary
    env_dict = generate_open_cross_env(parsed_args.robots)
    
    # 2. Save to conf/env/ dynamically
    env_filename = f"open_cross_{parsed_args.robots}_unicycle2.yaml"
    env_path = Path("conf/env") / env_filename
    env_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(env_path, "w") as f:
        f.write(f"# @package env\n# AUTO-GENERATED for N={parsed_args.robots}\n")
        yaml.dump(env_dict, f, sort_keys=False)
    
    print(f"-> Generated environment config at: {env_path}")

    # 3. Trigger training using standard train.py / Hydra command via subprocess or direct call
    import sys
    from train import main as train_main
    
    # Mutate sys.argv to pass the new env parameter to Hydra
    sys.argv = [
        "train.py",
        f"env=open_cross_{parsed_args.robots}_unicycle2",
        f"shaping={parsed_args.shaping}"
    ] + unknown_args
    
    print(f"-> Starting training with command: python {' '.join(sys.argv)}")
    train_main()

if __name__ == "__main__":
    main()

# """Train an RL policy. One approach, one job — see main.py to dispatch on either.

#     python train.py                                  # defaults: dijkstra shaping, mlp
#     python train.py shaping=braking env=swap1_unicycle2
#     python train.py train.timesteps=2000000 train.checkpoint_interval=100000

# Writes to runs/{shaping}_{network}_{obs}/{timestamp}/, and saves the config there so
# `python evaluate.py eval.checkpoint=<that dir>/checkpoints/agent_N.pt` needs no other
# flags.
# """
# import hydra
# from omegaconf import DictConfig


# @hydra.main(config_path="conf", config_name="config", version_base="1.3")
# def main(cfg: DictConfig) -> None:
#     from src.approach.rl.train import run_training  # import after sys.path is set by hydra
#     run_training(cfg)


# if __name__ == "__main__":
#     main()
