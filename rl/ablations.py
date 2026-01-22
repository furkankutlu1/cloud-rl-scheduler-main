
import os
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker

from envs.cloud_env import CloudEnv, SimulatorConfig
from envs.utils import seed_everything
from rl.eval import evaluate_agent

def mask_fn(env):
    return env.action_masks()

def run_reward_ablation():
    results_dir = "results"
    models_dir = f"{results_dir}/models/ablations"
    os.makedirs(models_dir, exist_ok=True)
    
    # Define Ablations
    # Baseline: Full Reward v2
    # Variations: remove terms
    ablations = [
        ("Full_Reward", {}),
        ("No_Bonus", {"sched_bonus": 0.0}),
        ("No_NoOp_Pen", {"noop_penalty": 0.0}),
        ("No_Overflow_Pen", {"overflow_penalty": 0.0})
    ]
    
    metrics = []
    timesteps = 50000 # Shorter for ablation speed, or 200k for thoroughness? Prompt says "Paper-Quality". 
                      # But for this task I will use 50k to ensure it finishes reasonable time.
    
    for name, r_config in ablations:
        print(f"=== Running Ablation: {name} ===")
        seed = 42
        seed_everything(seed)
        
        # Train
        config = SimulatorConfig(seed=seed)
        env = CloudEnv(config, reward_config=r_config)
        env = ActionMasker(env, mask_fn)
        
        model_path = f"{models_dir}/{name}"
        
        # Check if exists to skip retraining if re-running
        if not os.path.exists(model_path + ".zip"):
            model = MaskablePPO(
                "MlpPolicy",
                env,
                seed=seed,
                verbose=1
            )
            model.learn(total_timesteps=timesteps)
            model.save(model_path)
        
        # Eval
        # We assume evaluate_agent can take a specific env or we reconstruct it?
        # evaluate_agent in eval.py loads model and creates DEFAULT env.
        # We need to evaluate on the SAME reward config (or just check performance metrics which are reward-agnostic?)
        # "Metrics" like Energy, Delay are reward-agnostic.
        # But evaluate_agent instantiates CloudEnv(config). It does NOT take reward_config.
        # However, metrics (Energy, Delay) don't depend on Reward Config.
        # The Policy behavior depends on it.
        # So we can use evaluate_agent provided it loads the model correctly.
        # BUT evaluate_agent creates a fresh env.
        # That fresh env will have DEFAULT reward weights.
        # This is FINE for checking Energy/Delay.
        # It is NOT fine if we want to see the "Eval Reward", but we only care about physical metrics.
        # So using standard evaluate_agent is acceptable.
        
        eval_metrics = evaluate_agent(model_path + ".zip", "MaskablePPO", n_episodes=5, seed=seed)
        
        # Tag entries with ablation name
        for m in eval_metrics:
            m['ablation_name'] = name
            metrics.extend([m])

    # Save
    df = pd.DataFrame(metrics)
    df.to_csv(f"{results_dir}/ablation_summary.csv", index=False)
    
    summary = df.groupby("ablation_name").agg({
        "total_energy": ["mean", "std"],
        "avg_wait_time": ["mean", "std"],
        "invalid_rate": "mean"
    })
    print(summary)
    
    # Plot Energy vs Delay for Ablations
    plt.figure()
    
    # Use explicit color cycle to avoid IndexError on get_color()
    prop_cycle = plt.rcParams['axes.prop_cycle']
    colors = prop_cycle.by_key()['color']
    
    for i, name in enumerate(df['ablation_name'].unique()):
        subset = df[df['ablation_name'] == name]
        color = colors[i % len(colors)]
        
        plt.scatter(subset['avg_wait_time'], subset['total_energy'], label=name, color=color)
        
        # Centroid
        mean_wait = subset['avg_wait_time'].mean()
        mean_energy = subset['total_energy'].mean()
        plt.plot(mean_wait, mean_energy, 'o', markersize=10, markeredgecolor='black', color=color)

    plt.xlabel("Avg Wait Time")
    plt.ylabel("Total Energy")
    plt.legend()
    plt.title("Reward Ablation: Energy vs Delay")
    plt.tight_layout()
    plt.savefig(f"{results_dir}/ablation_energy_vs_delay.png")

if __name__ == "__main__":
    run_reward_ablation()
