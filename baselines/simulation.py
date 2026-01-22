from typing import List, Dict, Any, Tuple
import numpy as np

from envs.models import Job, VM
from envs.workloads import WorkloadGenerator
from envs.energy import compute_energy_batch

class BaselineSimulator:
    """
    A non-Gym simulator for baselines (FCFS, RR, SJF).
    Mirrors CloudEnv logic but allows picking *any* job from queue.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.n_vms = config["n_vms"]
        
        # State
        self.vms: List[VM] = []
        for i in range(self.n_vms):
            self.vms.append(VM(
                id=i, 
                cpu_cap=config["cpu_cap"], 
                mem_cap=config["mem_cap"],
                power_idle=config.get("power_idle", 50.0),
                power_max=config.get("power_max", 200.0)
            ))

        self.queue: List[Job] = []
        self.time = 0.0
        self.workload_gen = WorkloadGenerator(config, seed=config.get("seed", 42))
        
        # Metrics
        self.total_energy = 0.0
        self.total_delay = 0.0
        self.completed_jobs = 0
        self.total_waiting_time = 0.0
        
        # Init
        self._initial_tick()

    def _initial_tick(self):
        # We need to replicate CloudEnv reset behavior -> tick
        self.time = 0.0
        seed = self.config.get("seed", 42)
        self.workload_gen.reset(seed)
        self.tick() # First tick to populate

    def tick(self):
        self.time += 1.0
        
        # 1. Arrivals
        new_jobs = self.workload_gen.step(self.time)
        self.queue.extend(new_jobs)
        
        # 2. VM Update
        for vm in self.vms:
            next_running = []
            for job, rem in vm.running_jobs:
                rem -= 1.0
                if rem <= 1e-6:
                    vm.release(job)
                    job.finish_time = self.time
                    self.completed_jobs += 1
                else:
                    next_running.append((job, rem))
            vm.running_jobs = next_running

        # 3. Energy Accumulation (for this tick)
        E_t = compute_energy_batch(self.vms, dt=1.0)
        self.total_energy += E_t
        
        # 4. Delay Accumulation
        D_t = len(self.queue) * 1.0
        self.total_delay += D_t

    def can_assign(self, job: Job, vm_idx: int) -> bool:
        return self.vms[vm_idx].can_fit(job)

    def assign(self, job: Job, vm_idx: int):
        self.vms[vm_idx].allocate(job)
        job.start_time = self.time
        # Remove from queue
        # Note: job object identity must match
        if job in self.queue:
            self.queue.remove(job)

    def is_done(self):
        return self.time >= self.config["max_steps"]
