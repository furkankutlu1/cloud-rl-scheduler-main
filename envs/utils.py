import random
import numpy as np
import torch

def seed_everything(seed: int):
    """
    Sets the seed for generating random numbers in random, numpy, and torch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_linear_schedule(start_val, end_val, steps):
    """
    Linearly interpolates between start_val and end_val over steps.
    """
    return np.linspace(start_val, end_val, steps)
