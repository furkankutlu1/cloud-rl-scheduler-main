
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from gymnasium.wrappers import TimeLimit
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3 import PPO, DQN

from envs.cloud_env import CloudEnv, SimulatorConfig
from envs.utils import seed_everything
from baselines.fcfs import run_fcfs
from baselines.round_robin import run_rr
from baselines.sjf import run_sjf

def mask_fn(env):
    return env.action_masks()

def evaluate_agent(model_path, algorithm, n_episodes=10, seed=42, masked=True):
    config = SimulatorConfig(seed=seed)
    env = CloudEnv(config)
    if masked:
        env = ActionMasker(env, mask_fn)
        
    metrics = []
    
    if algorithm == "MaskablePPO":
        model = MaskablePPO.load(model_path)
    elif algorithm == "PPO":
        model = PPO.load(model_path)
    elif algorithm == "DQN":
        model = DQN.load(model_path)
    else:
        raise ValueError(f"Unknown algo {algorithm}")

    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed+i)
        done = False
        truncated = False
        
        # Trackers
        ep_energy = 0
        ep_invalid = 0
        ep_noop = 0
        ep_steps = 0
        
        while not (done or truncated):
            if masked and "Maskable" in algorithm:
                action_masks = env.action_masks()
                action, _ = model.predict(obs, deterministic=True, action_masks=action_masks)
            else:
                action, _ = model.predict(obs, deterministic=True)
            
            # Check validity for stats (even if masked, we track NoOps)
            # In Gym env, invalid actions result in penalty + flag, but simulator continues
            
            obs, reward, done, truncated, info = env.step(action)
            
            ep_energy += info['energy'] # from step info
            if info['invalid_action']:
                ep_invalid += 1
            if info['no_op']:
                ep_noop += 1
            ep_steps += 1
            
            if ep_steps >= 2500: # Safety break if env doesn't terminate
                truncated = True
        
        # Collect Sim metrics
        if masked:
            # Unwrap ActionMasker -> CloudEnv
            sim = env.env.sim
        else:
            sim = env.sim
            
        latency = sim.accumulated_wait_time / max(1, len(sim.completed_jobs))
        throughput = len(sim.completed_jobs) / sim.time
        
        metrics.append({
            "method": algorithm,
            "episode": i,
            "total_energy": sim.total_energy,
            "avg_wait_time": latency,
            "completed_jobs": len(sim.completed_jobs),
            "invalid_rate": ep_invalid / max(1, ep_steps),
            "noop_rate": ep_noop / max(1, ep_steps),
            "throughput": throughput
        })
        
    return metrics

def evaluate_baseline(name, run_func, n_episodes=10, seed=42):
    metrics = []
    for i in range(n_episodes):
        config = SimulatorConfig(seed=seed+i)
        sim = run_func(config)
        
        latency = sim.accumulated_wait_time / max(1, len(sim.completed_jobs))
        throughput = len(sim.completed_jobs) / sim.time
        
        metrics.append({
            "method": name,
            "episode": i,
            "total_energy": sim.total_energy,
            "avg_wait_time": latency,
            "completed_jobs": len(sim.completed_jobs),
            "invalid_rate": 0.0, # Baselines are valid by def (or use NoOp)
            "noop_rate": 0.0, # We don't track explicit NoOp count for baselines easily unless we return it
            "throughput": throughput
        })
    return metrics

def main():
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    all_metrics = []
    
    # 1. Baselines
    print("Evaluating FCFS...")
    all_metrics.extend(evaluate_baseline("FCFS", run_fcfs))
    print("Evaluating Round Robin...")
    all_metrics.extend(evaluate_baseline("RR", run_rr))
    print("Evaluating SJF...")
    all_metrics.extend(evaluate_baseline("SJF", run_sjf))
    
    # 2. RL Agents
    # Check if models exist
    models = [
        ("MaskablePPO", "results/models/ppo_agent.zip", True),
        ("DQN", "results/models/dqn_agent.zip", False)
    ]
    
    for name, path, masked in models:
        if os.path.exists(path):
            print(f"Evaluating {name}...")
            all_metrics.extend(evaluate_agent(path, name, masked=masked))
        else:
            print(f"Warning: {path} not found. Skipping.")

    # Save Metrics
    df = pd.DataFrame(all_metrics)
    df.to_csv(f"{results_dir}/metrics.csv", index=False)
    
    summary = df.groupby("method").agg(['mean', 'std'])
    summary.to_json(f"{results_dir}/summary.json")
    print(summary)
    
    # Plots
    # Energy Boxplot
    plt.figure()
    df.boxplot(column='total_energy', by='method', rot=45)
    plt.tight_layout()
    plt.savefig(f"{results_dir}/energy_boxplot.png")
    
    # Wait Time Boxplot
    plt.figure()
    df.boxplot(column='avg_wait_time', by='method', rot=45)
    plt.tight_layout()
    plt.savefig(f"{results_dir}/waittime_boxplot.png")
    
    # Invalid Rate Boxplot
    plt.figure()
    df.boxplot(column='invalid_rate', by='method', rot=45)
    plt.tight_layout()
    plt.savefig(f"{results_dir}/invalid_rate_boxplot.png")

    # Scatter
    plt.figure()
    for method in df['method'].unique():
        subset = df[df['method'] == method]
        plt.scatter(subset['avg_wait_time'], subset['total_energy'], label=method)
    plt.xlabel("Avg Wait Time")
    plt.ylabel("Total Energy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{results_dir}/energy_vs_delay_scatter.png")

if __name__ == "__main__":
    main()
