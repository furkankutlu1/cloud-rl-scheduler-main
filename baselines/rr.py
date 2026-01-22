from envs.cloud_env import CloudEnv

class RRPolicy:
    def __init__(self, n_vms: int):
        self.n_vms = n_vms
        self.vm_ptr = 0

    def step(self, env: CloudEnv):
        # For each job in queue (in order), try valid VMs starting from vm_ptr
        # If assigned, rotate vm_ptr.
        
        i = 0
        while i < len(env.queue):
            job = env.queue[i]
            assigned = False
            
            # Try Vms starting from ptr
            start_ptr = self.vm_ptr
            for offset in range(self.n_vms):
                vm_idx = (start_ptr + offset) % self.n_vms
                if env.can_assign(job, vm_idx):
                    env.manual_assign(i, vm_idx)
                    assigned = True
                    
                    # Updates for next time
                    self.vm_ptr = (vm_idx + 1) % self.n_vms
                    break
            
            if assigned:
                pass
            else:
                i += 1
