import numpy as np
from typing import List, Dict, Optional
from .models import Job

class WorkloadGenerator:
    def __init__(self, config: Dict, seed: int = 42):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.current_time = 0.0
        self.job_counter = 0
        
        # Load config
        self.cpu_min = config.get("cpu_min", 0.5)
        self.cpu_max = config.get("cpu_max", 2.0)
        self.mem_min = config.get("mem_min", 0.5)
        self.mem_max = config.get("mem_max", 4.0)
        self.len_min = config.get("len_min", 5.0)
        self.len_max = config.get("len_max", 20.0)
        
        # Lambda schedule: list of (duration, lambda_val)
        # e.g. [(1000, 0.5), (1000, 1.5)] meaning first 1000 ticks lambda=0.5, then...
        self.lambda_schedule = config.get("lambda_schedule", [(200000, 0.8)])
        self.schedule_idx = 0
        self.schedule_start_tick = 0
    
    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.current_time = 0.0
        self.job_counter = 0
        self.schedule_idx = 0
        self.schedule_start_tick = 0

    def step(self, current_tick: int) -> List[Job]:
        """
        Returns a list of new jobs arriving at this tick.
        """
        # Determine current lambda
        if self.schedule_idx < len(self.lambda_schedule):
            duration, lam = self.lambda_schedule[self.schedule_idx]
            if current_tick >= self.schedule_start_tick + duration:
                # Move to next schedule segment
                self.schedule_start_tick += duration
                self.schedule_idx += 1
                if self.schedule_idx < len(self.lambda_schedule):
                    lam = self.lambda_schedule[self.schedule_idx][1]
        
        if self.schedule_idx >= len(self.lambda_schedule):
            # Fallback to last lambda
            lam = self.lambda_schedule[-1][1]

        # Poisson arrivals: number of arrivals k ~ Poisson(lambda)
        n_arrivals = self.rng.poisson(lam)
        
        new_jobs = []
        for _ in range(n_arrivals):
            job = self._sample_job(current_tick)
            new_jobs.append(job)
            
        return new_jobs

    def _sample_job(self, arrival_time: float) -> Job:
        self.job_counter += 1
        cpu = self.rng.uniform(self.cpu_min, self.cpu_max)
        mem = self.rng.uniform(self.mem_min, self.mem_max)
        length = self.rng.uniform(self.len_min, self.len_max)
        
        return Job(
            id=self.job_counter,
            arrival_time=arrival_time,
            cpu_req=cpu,
            mem_req=mem,
            length=length
        )
