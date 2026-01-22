
import argparse
import os
import gymnasium as gym
import numpy as np
from stable_baselines3 import DQN

from envs.cloud_env import CloudEnv, SimulatorConfig
from envs.utils import seed_everything

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masked", type=str, default="false", help="Ignored for DQN ")
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", type=str, default="results/models/dqn_agent")
    parser.add_argument("--log_dir", type=str, default="results/train_logs/dqn")
    return parser.parse_args()

def main():
    args = parse_args()
    
    seed_everything(args.seed)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    config = SimulatorConfig(seed=args.seed)
    env = CloudEnv(config)
    
    print(f"Training Standard DQN (Unmasked) with seed {args.seed} for {args.timesteps} steps...")
    # Standard DQN (Unmasked)
    model = DQN(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log=args.log_dir,
        seed=args.seed,
        gamma=0.99,
        learning_rate=1e-3
    )

    model.learn(total_timesteps=args.timesteps)
    model.save(args.save_path)
    print(f"Model saved to {args.save_path}")

if __name__ == "__main__":
    main()
