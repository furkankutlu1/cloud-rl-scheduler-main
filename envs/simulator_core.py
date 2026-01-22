
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

@dataclass
class Job:
    id: int
    arrival_time: float
    duration: float
    cpu_req: float
    mem_req: float
    start_time: Optional[float] = None
    finish_time: Optional[float] = None
    assigned_vm: Optional[int] = None

@dataclass
class VM:
    id: int
    cpu_cap: float
    mem_cap: float
    cpu_alloc: float = 0.0
    mem_alloc: float = 0.0
    power_min: float = 50.0 # Watts
    power_max: float = 200.0 # Watts
    pwr_curve_k: float = 0.5 # For non-linear power model

    @property
    def cpu_util(self):
        return self.cpu_alloc / self.cpu_cap if self.cpu_cap > 0 else 0.0
    
    @property
    def mem_util(self):
        return self.mem_alloc / self.mem_cap if self.mem_cap > 0 else 0.0

    @property
    def power_usage(self):
        # Power = P_min + (P_max - P_min) * (2*u - u^k) or similar
        # Using simple linear or convex model from standard cloud sim papers
        # Let's use P(u) = P_min + (P_max - P_min) * u
        u = self.cpu_util
        return self.power_min + (self.power_max - self.power_min) * u

@dataclass
class SimulatorConfig:
    n_vms: int = 5
    vm_cpu: float = 16.0
    vm_mem: float = 32.0
    max_queue_len: int = 50
    arrival_rate_schedule: List[Tuple[float, float, float]] = field(
        default_factory=lambda: [(0, 700, 1.0), (700, 1400, 3.0), (1400, 2000, 1.5)]
    )
    burst_prob: float = 0.05
    burst_factor: float = 2.0
    burst_duration: int = 20
    dt: float = 1.0
    seed: int = 42

class SimulatorCore:
    def __init__(self, config: SimulatorConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.time = 0.0
        self.vms = [VM(i, config.vm_cpu, config.vm_mem) for i in range(config.n_vms)]
        self.queue: List[Job] = []
        self.running_jobs: List[Job] = []
        self.completed_jobs: List[Job] = []
        self.job_counter = 0
        
        # Metrics accumulation
        self.total_energy = 0.0
        self.total_delay_time = 0.0 # Sum of (wait time * dt) or similar
        self.accumulated_wait_time = 0.0 # Standard wait time sum for completed jobs
        
        self.current_arrival_rate = 0.0
        self.in_burst = False
        self.burst_timer = 0

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.config.seed = seed
            self.rng = np.random.default_rng(seed)
        
        self.time = 0.0
        self.vms = [VM(i, self.config.vm_cpu, self.config.vm_mem) for i in range(self.config.n_vms)]
        self.queue = []
        self.running_jobs = []
        self.completed_jobs = []
        self.job_counter = 0
        self.total_energy = 0.0
        self.total_delay_time = 0.0
        self.accumulated_wait_time = 0.0
        self.burst_timer = 0
        self.in_burst = False
        
        return self._get_state_snapshot()

    def tick_arrivals(self):
        # Determine current based arrival rate from schedule
        base_rate = 0.0
        for start, end, rate in self.config.arrival_rate_schedule:
            if start <= self.time < end:
                base_rate = rate
                break
        
        # Apply burst logic
        if self.in_burst:
            self.burst_timer -= 1
            if self.burst_timer <= 0:
                self.in_burst = False
        else:
            if self.rng.random() < self.config.burst_prob:
                self.in_burst = True
                self.burst_timer = self.config.burst_duration
        
        final_rate = base_rate * (self.config.burst_factor if self.in_burst else 1.0)
        self.current_arrival_rate = final_rate

        # Poisson arrivals
        n_arrivals = self.rng.poisson(final_rate * self.config.dt)
        
        for _ in range(n_arrivals):
            # Generate job reqs
            cpu = self.rng.uniform(0.5, 4.0) # slightly heavier
            mem = self.rng.uniform(1.0, 8.0)
            duration = self.rng.exponential(10.0)
            
            job = Job(
                id=self.job_counter,
                arrival_time=self.time,
                duration=duration,
                cpu_req=cpu,
                mem_req=mem
            )
            self.job_counter += 1
            
            if len(self.queue) < self.config.max_queue_len:
                self.queue.append(job)
            else:
                # Overflow (dropped or just counted as overflow)
                # For now we just drop or keep simpler logic? 
                # Prompt says "backlog overflow = max(0, len(queue) - Qmax)" used in reward
                # So we likely allow queue to grow but penalize, or cap it. 
                # Let's cap it STRICTLY to avoid infinite memory issues, 
                # but the reward function assumes we might overflow?
                # "if queue can exceed Qmax". Let's stick to Soft Cap or Hard Cap.
                # Given Qmax is in observation, let's allow it to go slightly over if needed, 
                # OR stick to hard cap. Let's stick to HARD CAP for simplicity of arrays,
                # but track dropped jobs contextually if needed.
                pass 

    def tick_progress(self):
        # Advance time
        dt = self.config.dt
        self.time += dt
        
        # Energy calc
        step_energy = sum(vm.power_usage for vm in self.vms) * dt
        self.total_energy += step_energy
        
        # Queue delay calc (integral of queue length)
        # Delay = sum of waiting jobs * dt
        self.total_delay_time += len(self.queue) * dt
        
        # Progress running jobs
        active_jobs = []
        for job in self.running_jobs:
            if self.time - job.start_time >= job.duration:
                # Complete
                job.finish_time = self.time
                self.completed_jobs.append(job)
                self.accumulated_wait_time += (job.start_time - job.arrival_time)
                
                # Free resources
                vm = self.vms[job.assigned_vm]
                vm.cpu_alloc -= job.cpu_req
                vm.mem_alloc -= job.mem_req
            else:
                active_jobs.append(job)
        self.running_jobs = active_jobs

    def get_current_job(self) -> Optional[Job]:
        if not self.queue:
            return None
        return self.queue[0]

    def valid_vm_mask(self, job: Optional[Job] = None) -> np.ndarray:
        # Returns bool array of shape (n_vms,)
        # If job is None, use current head of queue
        if job is None:
            job = self.get_current_job()
            
        mask = np.zeros(self.config.n_vms, dtype=bool)
        if job is None:
            return mask # No job to schedule, all False (except NoOp which handles external)
            
        for i, vm in enumerate(self.vms):
            if (vm.cpu_alloc + job.cpu_req <= vm.cpu_cap + 1e-5) and \
               (vm.mem_alloc + job.mem_req <= vm.mem_cap + 1e-5):
                mask[i] = True
        return mask

    def assign(self, job: Job, vm_index: int):
        # Assumes validity checked by caller
        vm = self.vms[vm_index]
        vm.cpu_alloc += job.cpu_req
        vm.mem_alloc += job.mem_req
        
        job.start_time = self.time
        job.assigned_vm = vm_index
        
        self.running_jobs.append(job)
        # Remove from queue (assuming it was head)
        if job in self.queue:
            self.queue.remove(job)

    def _get_state_snapshot(self):
        # Minimal state needed for external observers if they want raw objects
        return {
            "time": self.time,
            "queue_len": len(self.queue),
            "n_running": len(self.running_jobs),
            "vms": self.vms
        }
