"""Shared bounded mapping from normalized SAC actions to physical gains."""
import numpy as np


def map_gain_action(nominal: float, action: float, lower: float, upper: float) -> float:
    action = float(np.clip(action, -1.0, 1.0))
    if action >= 0.0:
        mapped = nominal + action * (upper - nominal)
    else:
        mapped = nominal + action * (nominal - lower)
    return float(np.clip(mapped, lower, upper))
