@echo off

echo Installing dependencies...
pip install -r requirements.txt
if %errorlevel% neq 0 exit /b %errorlevel%

echo Training Standard DQN...
python -m rl.train_dqn --timesteps 100000
if %errorlevel% neq 0 exit /b %errorlevel%

echo Training MaskablePPO...
python -m rl.train_ppo --masked true --timesteps 100000
if %errorlevel% neq 0 exit /b %errorlevel%

echo Running Evaluation...
python -m rl.eval
if %errorlevel% neq 0 exit /b %errorlevel%

echo Running Ablation Study...
python -m rl.ablations
if %errorlevel% neq 0 exit /b %errorlevel%

echo Done. Check results/ folder.
