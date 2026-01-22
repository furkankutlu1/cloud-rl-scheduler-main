from typing import Protocol, Tuple, Optional
from envs.cloud_env import CloudEnv

class HeuristicPolicy(Protocol):
    def step(self, env: CloudEnv) -> None:
        """
        Inspect env.queue and env.vms.
        Perform env.manual_assign(job_idx, vm_idx) as needed.
        """
        ...
