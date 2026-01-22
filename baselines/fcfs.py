
import numpy as np
from envs.simulator_core import SimulatorCore, SimulatorConfig

def run_fcfs(config: SimulatorConfig):
    sim = SimulatorCore(config)
    
    # We run for a fixed duration or until a max time?
    # Usually RL runs for N steps. Let's assume 2000 steps usually match the schedule?
    # Schedule goes up to 2000. Let's run 2500 to clear queue.
    max_steps = 2500
    
    for _ in range(max_steps):
        sim.tick_arrivals()
        
        # FCFS Logic:
        # Try to schedule head of queue to first valid VM
        job = sim.get_current_job()
        if job:
            mask = sim.valid_vm_mask(job)
            assigned = False
            for i in range(config.n_vms):
                if mask[i]:
                    sim.assign(job, i)
                    assigned = True
                    break
            # If not assigned, we do nothing (No-Op) for this job this tick
        
        sim.tick_progress()
        
    return sim
