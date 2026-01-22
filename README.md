# Cloud RL Scheduler  (Research Prototype)

This repository contains a unified Cloud Job Scheduling simulator and Reinforcement Learning environment (Gymnasium).
It implements **Constraint-Aware RL** (Action Masking) to address the "Invalid Action" problem commonly observed in cloud scheduling tasks.

- **Action Masking**: Agents (MaskablePPO) only select valid VMs that can accommodate the incoming job.
- **No-Op Action**: Explicit action to skip scheduling for a tick, controlled by a penalty term.
- **Simulator Core**: Shared deterministic `SimulatorCore` ensures Baselines and RL agents use identical dynamics.
- **Reward v2**: Dynamic reward weighting based on queue pressure, normalized logic, and alignment signals to prevent degenerate ("lazy") policies.
- **Ablations**: Dedicated scripts to analyze the contribution of individual reward components.

## Installation
```bash
pip install -r requirements.txt


## Usage

### Run Everything
```bash
bash scripts/run_all.sh
```
This will:
1. Train MaskablePPO (100k steps).
2. Evaluate them against FCFS, Round Robin, and SJF.
3. Run an ablation study on reward terms.
4. Generate plots in `results/`.

### Training Manually
```bash
# Masked PPO (Recommended)
python -m rl.train_ppo --masked true --timesteps 100000

# Unmasked PPO (Legacy / Baseline)
python -m rl.train_ppo --masked false --timesteps 100000

# DQN (Value-based baseline, no action masking)
python -m rl.train_dqn --timesteps 100000
```

### Evaluation
```bash
python -m rl.eval --algorithm PPO
python -m rl.eval --algorithm MaskablePPO
python -m rl.eval --algorithm DQN
```
Generates `metrics.csv`, `summary.json`, and boxplots.

### Interpretation
- **Invalid Rate**: Should be near 0% for masked agents.
- **No-Op Rate**: Indicates how often the agent chooses to wait. High No-Op with high queue = bad policy.
- **Energy vs Delay**: The trade-off curve. Better policies are closer to (0,0) or the Pareto front.

## Results Structure
- `results/models/`: Saved trained models.
- `results/train_logs/`: Tensorboard logs.
- `results/metrics.csv`: Raw episode metrics.
- `results/ablation_summary.csv`: Ablation study results.
