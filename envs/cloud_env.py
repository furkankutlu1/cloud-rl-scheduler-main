
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.simulator_core import SimulatorCore, SimulatorConfig

class CloudEnv(gym.Env):
    def __init__(self, config: SimulatorConfig = None, reward_config: dict = None):
        super().__init__()
        if config is None:
            config = SimulatorConfig()
        self.sim = SimulatorCore(config)
        self.n_vms = config.n_vms
        
        # Action space: 0..n_vms-1 (Assign to VM), n_vms (No-Op)
        self.action_space = spaces.Discrete(self.n_vms + 1)
        
        # Observation space
        # [Job_CPU, Job_Mem,
        #  VM1_CPU_Util, VM1_Mem_Util, ... VM_n_CPU_Util, VM_n_Mem_Util,
        #  Queue_Pressure, Valid_Ratio]
        # Size: 2 + 2*n_vms + 2
        obs_dim = 2 + 2 * self.n_vms + 2
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        
        # Reward Config
        self.sched_bonus = 0.02
        self.noop_penalty = 0.02
        self.invalid_penalty = 0.2
        self.overflow_penalty = 0.05
        
        if reward_config:
            self.sched_bonus = reward_config.get("sched_bonus", self.sched_bonus)
            self.noop_penalty = reward_config.get("noop_penalty", self.noop_penalty)
            self.invalid_penalty = reward_config.get("invalid_penalty", self.invalid_penalty)
            self.overflow_penalty = reward_config.get("overflow_penalty", self.overflow_penalty)
        
        # Normalization refs
        self.E_ref = 5.0  # Approx max energy per tick (scaled)
        self.D_ref = 50.0 # Approx max delay per tick (queue len * dt)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.sim.reset(seed)
        self.sim.tick_arrivals() # Populate initial queue
        return self._get_obs(), {}

    def step(self, action):
        # 1. Apply Action
        job = self.sim.get_current_job()
        
        reward = 0.0
        terminated = False
        truncated = False
        info = {}
        
        # Track specific events for info
        invalid_action = False
        sched_success = False
        
        # Action Logic
        if action == self.n_vms:
            # NO-OP
            pass
        else:
            # Schedule attempt
            if job and self.sim.valid_vm_mask(job)[action]:
                self.sim.assign(job, action)
                sched_success = True
            else:
                # Invalid action (No job or invalid VM)
                invalid_action = True
        
        # 2. Step Simulator
        # We process execution and arrivals for the next tick
        self.sim.tick_progress()
        self.sim.tick_arrivals()
        
        # 3. Compute Reward terms
        # E_t: Energy this tick
        E_t = sum(vm.power_usage for vm in self.sim.vms) * self.sim.config.dt
        
        # D_t: Delay this tick (queue waiting time integral)
        D_t = len(self.sim.queue) * self.sim.config.dt
        
        # Queue state
        q_len = len(self.sim.queue)
        q_max = self.sim.config.max_queue_len
        w = np.clip(q_len / q_max, 0, 1)
        
        # Norms
        E_norm = E_t / (self.n_vms * 200.0) # Normalize by max possible power approx
        D_norm = D_t / q_max # Normalize roughly
        
        # Let's align with prompt spec more precisely if possible, 
        # but reasonable values are key.
        # Prompt: r_t = -((1 - w) * E_norm + w * D_norm) + bonuses
        
        neg_cost = -((1.0 - w) * E_norm + w * D_norm)
        
        reward += neg_cost
        
        if sched_success:
            reward += self.sched_bonus
            
        if action == self.n_vms and q_len > 0:
            reward -= self.noop_penalty
            
        if invalid_action:
            reward -= self.invalid_penalty
            
        # Overflow penalty (soft check if we treat max_queue as soft or just pressure)
        # Using the prompt formula: max(0, len-Qmax)
        overflow = max(0, q_len - q_max)
        if overflow > 0:
            reward -= self.overflow_penalty * (overflow / q_max)

        # 4. Construct Info
        info["invalid_action"] = invalid_action
        info["no_op"] = (action == self.n_vms)
        info["queue_len"] = q_len
        info["energy"] = E_t
        info["delay"] = D_t
        
        # 5. Check Termination (Sim doesn't inherently end effectively infinite, 
        # but we can rely on MaxSteps wrapped by TimeLimit, or just run forever)
        # Often cloud sims are continuous. We'll rely on TimeLimit in registration or runner.
        
        return self._get_obs(), reward, terminated, truncated, info

    def _get_obs(self):
        job = self.sim.get_current_job()
        
        # Job features
        if job:
            # Normalize reasonably
            j_cpu = job.cpu_req / 16.0 # Assuming max 16 usually
            j_mem = job.mem_req / 32.0 
        else:
            j_cpu = 0.0
            j_mem = 0.0
            
        # VM features
        vm_feats = []
        for vm in self.sim.vms:
            vm_feats.append(vm.cpu_util)
            vm_feats.append(vm.mem_util)
            
        # Global features
        q_pressure = min(len(self.sim.queue) / self.sim.config.max_queue_len, 1.0)
        
        # Valid ratio
        mask = self.sim.valid_vm_mask(job)
        valid_ratio = np.sum(mask) / self.n_vms
        
        obs = np.concatenate(([j_cpu, j_mem], vm_feats, [q_pressure, valid_ratio]))
        return obs.astype(np.float32)

    def action_masks(self):
        # Returns bool mask of valid actions
        # Indices 0..n_vms-1 correspond to VMs
        # Index n_vms is No-Op
        
        job = self.sim.get_current_job()
        vm_mask = self.sim.valid_vm_mask(job)
        
        # No-Op is always valid
        full_mask = np.append(vm_mask, True)
        return full_mask
