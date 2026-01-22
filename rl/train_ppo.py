
import argparse
import os
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from envs.cloud_env import CloudEnv, SimulatorConfig
from envs.utils import seed_everything

def mask_fn(env: gym.Env) -> np.ndarray:
    return env.action_masks()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--masked", type=str, default="true", help="Use MaskablePPO")
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", type=str, default="results/models/ppo_agent")
    parser.add_argument("--log_dir", type=str, default="results/train_logs/ppo")
    return parser.parse_args()

def main():
    args = parse_args()
    use_masking = args.masked.lower() == "true"
    
    seed_everything(args.seed)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    
    config = SimulatorConfig(seed=args.seed)
    env = CloudEnv(config)
    
    if use_masking:
        print(f"Training MaskablePPO with seed {args.seed} for {args.timesteps} steps...")
        env = ActionMasker(env, mask_fn)
        model = MaskablePPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=args.log_dir,
            seed=args.seed,
            gamma=0.99,
            learning_rate=3e-4
        )
    else:
        print(f"Training Standard PPO (Unmasked) with seed {args.seed} for {args.timesteps} steps...")
        model = PPO(
            "MlpPolicy",
            env,
            verbose=1,
            tensorboard_log=args.log_dir,
            seed=args.seed,
            gamma=0.99,
            learning_rate=3e-4
        )

    model.learn(total_timesteps=args.timesteps)
    model.save(args.save_path)
    print(f"Model saved to {args.save_path}")

if __name__ == "__main__":
    main()
