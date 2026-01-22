from dataclasses import dataclass, field
from typing import List, Tuple, Optional

@dataclass
class Job:
    id: int
    arrival_time: float
    cpu_req: float
    mem_req: float
    length: float  # service time units
    start_time: Optional[float] = None
    finish_time: Optional[float] = None

@dataclass
class VM:
    id: int
    cpu_cap: float
    mem_cap: float
    cpu_used: float = 0.0
    mem_used: float = 0.0
    # List of (Job, remaining_time)
    running_jobs: List[Tuple['Job', float]] = field(default_factory=list)
    power_idle: float = 100.0  # Default, can be overridden
    power_max: float = 200.0   # Default, can be overridden
