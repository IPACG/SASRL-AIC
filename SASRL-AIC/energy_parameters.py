"""One normal-channel tank configuration shared by controller and evaluations."""
import math


DEFAULT_ENERGY_PARAMETERS = {
    "E_tank_min": 0.5,
    "E_tank_max": 2.0,
    "E_tank_init": 2.0,
    "E_tank_smoothing_width": 1.0,  # 0.5 J full-gain buffer below E_init=2 J.
    "E_tank_beta_min": 0.4,
    "damping_recovery_ratio": 1.0,
}


def get_energy_parameters(smoothing_width=None):
    """Return a fresh global configuration; CLI overrides apply to every case."""
    parameters = dict(DEFAULT_ENERGY_PARAMETERS)
    if smoothing_width is not None:
        width = float(smoothing_width)
        if not math.isfinite(width) or width <= 0:
            raise ValueError("Energy smoothing width must be finite and positive.")
        parameters["E_tank_smoothing_width"] = width
    return parameters
