
import numpy as np
from envs.simulator_core import SimulatorCore, SimulatorConfig

def run_rr(config: SimulatorConfig):
    sim = SimulatorCore(config)
    max_steps = 2500
    
    current_vm_idx = 0
    
    for _ in range(max_steps):
        sim.tick_arrivals()
        
        job = sim.get_current_job()
        if job:
            mask = sim.valid_vm_mask(job)
            
            # Simple RR: try current_vm_idx. If valid, assign. 
            # If not, skip? Or search forward?
            # Standard "Load Balancing RR" usually just cycles.
            # But let's try to find *some* VM if the RR one is full, or just fail?
            # Sticking to strict RR: Check VM[i], if full, wait. 
            # BUT efficient RR might search. 
            # Let's do: Start at current_idx, search for first valid. 
            # This balances load somewhat better than FCFS (which always starts at 0).
            
            assigned = False
            start_idx = current_vm_idx
            
            for i in range(config.n_vms):
                idx = (start_idx + i) % config.n_vms
                if mask[idx]:
                    sim.assign(job, idx)
                    current_vm_idx = (idx + 1) % config.n_vms
                    assigned = True
                    break
            
            # If assigned or not, we moved only if assigned usually.
        
        sim.tick_progress()
        
    return sim
