"""Shared runtime-ablation definitions and audit helpers."""

import math

DEFAULT_SAFETY_RELAXATION = 1.0
TRAINING_PROTOCOL = "unconstrained_rl_pretraining_moderate_domain_randomization"
DEFAULT_STEADY_MAX_DELTA = (0.006, 0.006, 0.005, 0.006, 0.008)


def resolve_steady_max_delta(values=None):
    """Five normalized per-decision increments; transient stages have separate limits."""
    result = list(DEFAULT_STEADY_MAX_DELTA if values is None else values)
    if len(result) != 5 or any(not math.isfinite(float(x)) or not 0 < float(x) <= 2
                               for x in result):
        raise ValueError("steady_max_delta requires five finite values in (0, 2].")
    return [float(x) for x in result]


def add_steady_rate_argument(parser):
    parser.add_argument("--steady-max-delta", nargs=5, type=float, default=None,
        metavar=("KP_F", "KI_F", "KD_F", "KP_Z", "KD_Z"),
        help="Evaluation override: normalized action increments per decision only after 1.2 s; preserve all transient rates.")

METHODS = (
    {"name": "Fixed Impedance", "slug": "fixed_impedance", "rl_scheduler": False,
     "full_safety": False, "energy_regulation": False},
    {"name": "Adaptive Impedance", "slug": "adaptive_impedance", "rl_scheduler": False,
     "full_safety": False, "energy_regulation": False},
    {"name": "RL-based Scheduler", "slug": "rl_based_scheduler", "rl_scheduler": True,
     "full_safety": False, "energy_regulation": False},
    {"name": "Ours w/o Safety", "slug": "ours_wo_safety", "rl_scheduler": True,
     "full_safety": False, "energy_regulation": True},
    {"name": "Ours w/o Energy", "slug": "ours_wo_energy", "rl_scheduler": True,
     "full_safety": True, "energy_regulation": False},
    {"name": "Proposed Method", "slug": "proposed_method", "rl_scheduler": True,
     "full_safety": True, "energy_regulation": True},
)


def audit_switches(name, *, stage_safety, energy, rl):
    expected = next(method for method in METHODS if method["name"] == name)
    actual = {"rl_scheduler": bool(rl), "stage_safety_enabled": bool(stage_safety),
              "energy_regulation_enabled": bool(energy)}
    wanted = {"rl_scheduler": expected["rl_scheduler"],
              "stage_safety_enabled": expected["full_safety"],
              "energy_regulation_enabled": expected["energy_regulation"]}
    if actual != wanted:
        raise AssertionError(f"{name} switch mismatch: actual={actual}, expected={wanted}")
    return {"method": name, **actual, "passed": True}


def validate_training_summary(summary, safety_relaxation=DEFAULT_SAFETY_RELAXATION):
    if not summary or summary.get("training_protocol") != TRAINING_PROTOCOL:
        raise ValueError("The model lacks metadata for the current runtime-safety training protocol.")
    if summary.get("stage_safety_enabled") is not False:
        raise ValueError("The shared policy must be pretrained without the runtime stage-safety layer.")
    if summary.get("energy_regulation_enabled") is not False:
        raise ValueError("The shared policy must be pretrained without energy output regulation.")
    if float(summary.get("safety_relaxation", -1)) != float(safety_relaxation):
        raise ValueError("Training/evaluation safety_relaxation mismatch.")
