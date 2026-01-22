
import numpy as np
from envs.simulator_core import SimulatorCore, SimulatorConfig

def run_sjf(config: SimulatorConfig):
    sim = SimulatorCore(config)
    max_steps = 2500
    
    for _ in range(max_steps):
        sim.tick_arrivals()
        
        # SJF Logic:
        # Search ENTIRE queue for shortest Duration job that can be assigned.
        # This gives it an advantage over FCFS/RL which only see head.
        
        if sim.queue:
            # Sort indices by duration
            sorted_jobs = sorted(sim.queue, key=lambda j: j.duration)
            
            for job in sorted_jobs:
                mask = sim.valid_vm_mask(job)
                if np.any(mask):
                    # Found a job we can schedule.
                    # Pick first valid VM (FCFS for VM selection)
                    for i in range(config.n_vms):
                        if mask[i]:
                            sim.assign(job, i)
                            break
                    break # Only schedule one per tick to match RL rate
        
        sim.tick_progress()
    
    return sim
