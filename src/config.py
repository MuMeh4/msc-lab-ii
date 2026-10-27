"""
Global configuration and reproducibility settings.
"""

import os
import random
from typing import Optional
import numpy as np

DEFAULT_RANDOM_SEED: int = 42
_CURRENT_RANDOM_SEED: int = DEFAULT_RANDOM_SEED


def set_random_seed(seed: int = DEFAULT_RANDOM_SEED) -> int:
    """
    Sets global random seeds across standard Python libraries, NumPy, and environment
    to ensure reproducible results across dataset sampling, model evaluation, and clustering.

    Args:
        seed (int): The random seed integer. Default is 42.

    Returns:
        int: The seed that was set.
    """
    global _CURRENT_RANDOM_SEED
    _CURRENT_RANDOM_SEED = seed

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass

    return seed


def get_random_seed() -> int:
    """
    Returns the current global random seed.
    """
    return _CURRENT_RANDOM_SEED
