def compute_vm_power(cpu_util: float, p_idle: float, p_max: float, alpha: float = 1.0) -> float:
    """
    Computes power consumption for a single VM based on CPU utilization.
    P = P_idle + (P_max - P_idle) * (cpu_util ** alpha)
    """
    return p_idle + (p_max - p_idle) * (cpu_util ** alpha)
