#!/bin/bash
# 1. Install Dependencies
pip install -r requirements.txt

# 2. Train Agents
echo "Training Standard DQN..."
python -m rl.train_dqn --timesteps 100000

echo "Training MaskablePPO..."
python -m rl.train_ppo --masked true --timesteps 100000

# 3. Evaluate All Methods
echo "Running Evaluation..."
python -m rl.eval

# 4. Run Ablations
echo "Running Ablation Study..."
python -m rl.ablations

echo "Done! Check results/ folder."
