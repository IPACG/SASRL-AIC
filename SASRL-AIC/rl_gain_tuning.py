from __future__ import annotations

import copy
from dataclasses import dataclass
import importlib.util
import os
import sys
from typing import Any

import numpy as np
from gain_mapping import map_gain_action
from experiment_protocol import resolve_steady_max_delta
import torch as th
from stable_baselines3.sac.policies import SACPolicy

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces


ENV_IMPL_FILES = {
    "reward": "RL_line_reward.py",
    "reward_and_pinv": "RL_line_reward_and_pinv.py",
}
ENV_IMPL_CHOICES = tuple(ENV_IMPL_FILES.keys())
DEFAULT_ENV_IMPL = "reward_and_pinv"
_ROBOT_ENV_CLASS_CACHE: dict[str, type] = {}


def get_robot_env_class(env_impl: str = DEFAULT_ENV_IMPL) -> type:
    if env_impl not in ENV_IMPL_FILES:
        raise ValueError(f"Unsupported env_impl '{env_impl}'. Expected one of {ENV_IMPL_CHOICES}.")
    if env_impl in _ROBOT_ENV_CLASS_CACHE:
        return _ROBOT_ENV_CLASS_CACHE[env_impl]

    module_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ENV_IMPL_FILES[env_impl])
    module_name = f"rl_gain_tuning_env_{env_impl}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load RobotEnv module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "RobotEnv"):
        raise AttributeError(f"Module {module_path} does not define RobotEnv")

    robot_env_cls = module.RobotEnv
    _ROBOT_ENV_CLASS_CACHE[env_impl] = robot_env_cls
    return robot_env_cls


RobotEnv = get_robot_env_class(DEFAULT_ENV_IMPL)


class ZeroInitSACPolicy(SACPolicy):
    """
    Start deterministic SAC control from the nominal zero-action controller.
    This keeps early evaluation rollouts near the baseline gains instead of
    random saturated actions, which makes pure-penalty learning curves easier
    to interpret and stabilizes the first phase of training.
    """

    def _build(self, lr_schedule) -> None:
        super()._build(lr_schedule)
        actor_mu = self.actor.mu
        if isinstance(actor_mu, th.nn.Linear):
            th.nn.init.zeros_(actor_mu.weight)
            th.nn.init.zeros_(actor_mu.bias)
        elif isinstance(actor_mu, th.nn.Sequential):
            for module in reversed(actor_mu):
                if isinstance(module, th.nn.Linear):
                    th.nn.init.zeros_(module.weight)
                    th.nn.init.zeros_(module.bias)
                    break


DEFAULT_FORCE_GAINS = {
    "kp_force": 1.0,
    "ki_force": 4.0,
    "kd_force": 0.5,
    "kp_z": 10.0,
    "kd_z": 500.0,
}
DEFAULT_FULL5D_POLICY_ACTION_TEMPLATE = np.array(
    [0.4895243, 0.9350195, -0.34834927, -0.2590806, -0.06088838], dtype=np.float32
)
# A frozen bare actor uses a neutral reference template at deployment. Retain
# the template formula for compatibility, without pulling it toward old 10 N gains.
FULL5D_POLICY_TEMPLATE_WEIGHT = 0.0
DEFAULT_SAFETY_RELAXATION = 1.0

ORIGINAL_BASELINE_ENV_OVERRIDES = {
    "pre_contact_min_speed_scale": 0.10,
    "transient_damping_boost": 0.25,
    "transient_damping_duration": 0.20,
    "force_integral_delay": 0.12,
    "steady_ripple_enabled": False,
    "reward_weights": {
        "force_error": 5.0,
        "z_error": 1.0,
        "force_step": 0.8,
        "contact_shock": 5.0,
        "contact_overshoot": 4.5,
        "transient_force_error": 4.0,
        "transient_undershoot": 8.0,
        "settling_error": 3.0,
        "action_l2": 0.02,
        "action_delta": 0.02,
    },
}

TARGET_SMOOTH_TRACKING_ENV_OVERRIDES = {
    "pre_contact_min_speed_scale": 0.08,
    "transient_damping_boost": 0.35,
    "transient_damping_duration": 0.28,
    "force_integral_delay": 0.10,
    "steady_ripple_enabled": True,
    "steady_ripple_amp": 0.06,
    "steady_ripple_hf_amp": 0.02,
    "surface_force_bias_limit": 1.4,
    "reward_weights": {
        "force_error": 8.0,
        "z_error": 0.35,
        "force_step": 1.1,
        "contact_shock": 6.0,
        "contact_overshoot": 4.5,
        "action_l2": 0.02,
        "action_delta": 0.02,
    },
}

TRANSIENT_SAFE_RL_ENV_OVERRIDES = {
    "pre_contact_slow_enabled": True,
    "virtual_wall_enabled": True,
    "pre_contact_min_speed_scale": 0.10,
    "transient_damping_boost": 0.20,
    "transient_damping_duration": 0.18,
    "force_integral_delay": 0.08,
    "steady_ripple_enabled": False,
    "reward_weights": {
        "force_error": 8.0,
        "z_error": 0.35,
        "force_step": 1.1,
        "contact_shock": 6.0,
        "contact_overshoot": 4.5,
        "transient_force_error": 4.5,
        "transient_undershoot": 7.5,
        "settling_error": 3.0,
        "action_l2": 0.02,
        "action_delta": 0.02,
    },
}


ENV_PROFILE_OVERRIDES = {
    "raw": None,
    "original_reference": ORIGINAL_BASELINE_ENV_OVERRIDES,
    "target_smooth_tracking": TARGET_SMOOTH_TRACKING_ENV_OVERRIDES,
    "transient_safe_rl": TRANSIENT_SAFE_RL_ENV_OVERRIDES,
}

TRANSIENT_CONTACT_WINDOW_S = 1.20
SETTLING_ERROR_BAND_N = 0.50
SETTLING_HOLD_S = 0.25
SETTLING_GRACE_S = 0.20
STAGED_EXTRA_OBS_DIM = 3
STAGE_TEMPLATE_TRANSIENT_HOLD_S = 0.28
STAGE_TEMPLATE_KP_Z_BOOST = 0.044
STAGE_TEMPLATE_KD_Z_OFFSET = -0.005
STAGE_TEMPLATE_REFERENCE_FORCE_MAE_N = 4.362
STAGE_TEMPLATE_REFERENCE_TRANSIENT_MAE_N = 2.664
STAGE_TEMPLATE_REFERENCE_UNDERSHOOT_N = 1.036
STAGE_TEMPLATE_REFERENCE_STEADY_MAE_N = 0.998
STAGE_TEMPLATE_REFERENCE_SETTLING_S = 1.478
FULL5D_CONTACT_TEMPLATE_RAMP_S = 0.18
PURE_PENALTY_REWARD_MODE = "pure_penalty"
LEGACY_STAGE_SHAPING_REWARD_MODE = "legacy_stage_shaping"
REWARD_MODE_CHOICES = (
    PURE_PENALTY_REWARD_MODE,
    LEGACY_STAGE_SHAPING_REWARD_MODE,
)
POLICY_ACTION_MODE_STAGE_2D = "stage_2d"
POLICY_ACTION_MODE_FULL_5D = "full_5d"
POLICY_ACTION_MODE_CHOICES = (
    POLICY_ACTION_MODE_STAGE_2D,
    POLICY_ACTION_MODE_FULL_5D,
)
POLICY_ACTION_NAMES = {
    POLICY_ACTION_MODE_STAGE_2D: ("kp_z", "kd_z"),
    POLICY_ACTION_MODE_FULL_5D: ("kp_force", "ki_force", "kd_force", "kp_z", "kd_z"),
}


def get_policy_action_names(policy_action_mode: str) -> tuple[str, ...]:
    if policy_action_mode not in POLICY_ACTION_NAMES:
        raise ValueError(
            f"Unsupported policy_action_mode '{policy_action_mode}'. Expected one of {POLICY_ACTION_MODE_CHOICES}."
        )
    return POLICY_ACTION_NAMES[policy_action_mode]


def get_policy_action_dim(policy_action_mode: str) -> int:
    return len(get_policy_action_names(policy_action_mode))


def get_default_full5d_policy_action_template() -> np.ndarray:
    return DEFAULT_FULL5D_POLICY_ACTION_TEMPLATE.copy()


def action_to_force_gains(action: np.ndarray) -> dict[str, float]:
    action = np.asarray(action, dtype=np.float32).reshape(5,)
    kp_z_action = float(np.clip(action[3], -1.0, 1.0))
    kd_z_action = float(np.clip(action[4], -1.0, 1.0))

    kp_z_min, kp_z_max = 6.0, 18.0
    kd_z_min, kd_z_max = 320.0, 700.0

    if kp_z_action >= 0.0:
        kp_z = DEFAULT_FORCE_GAINS["kp_z"] + kp_z_action * (kp_z_max - DEFAULT_FORCE_GAINS["kp_z"])
    else:
        kp_z = DEFAULT_FORCE_GAINS["kp_z"] + kp_z_action * (DEFAULT_FORCE_GAINS["kp_z"] - kp_z_min)

    if kd_z_action >= 0.0:
        kd_z = DEFAULT_FORCE_GAINS["kd_z"] + kd_z_action * (kd_z_max - DEFAULT_FORCE_GAINS["kd_z"])
    else:
        kd_z = DEFAULT_FORCE_GAINS["kd_z"] + kd_z_action * (DEFAULT_FORCE_GAINS["kd_z"] - kd_z_min)

    force_bounds = {
        "kp_force": (0.2, 3.0),
        "ki_force": (0.5, 10.0),
        "kd_force": (0.35, 2.5),
    }
    force_gains = {}
    for name, action_value in zip(("kp_force", "ki_force", "kd_force"), action[:3]):
        nominal = DEFAULT_FORCE_GAINS[name]
        lower, upper = force_bounds[name]
        force_gains[name] = map_gain_action(nominal, action_value, lower, upper)
    return {
        **{name: float(np.clip(value, *force_bounds[name])) for name, value in force_gains.items()},
        "kp_z": float(np.clip(kp_z, kp_z_min, kp_z_max)),
        "kd_z": float(np.clip(kd_z, kd_z_min, kd_z_max)),
    }


def scalar_to_float(value: Any) -> float:
    return float(np.asarray(value).reshape(()))


def apply_env_overrides(env: RobotEnv, overrides: dict[str, Any] | None) -> None:
    if not overrides:
        return
    for key, value in overrides.items():
        # Isolate each environment instance from shared mutable override payloads.
        setattr(env, key, copy.deepcopy(value))


def get_terminal_observation(env: RobotEnv) -> np.ndarray:
    return np.asarray(env._flatten_obs(env._build_obs_dict()), dtype=np.float32)


@dataclass
class EpisodeResult:
    action: np.ndarray
    action_trace: np.ndarray | None
    metrics: dict[str, float]
    time_s: np.ndarray
    contact_age_s: np.ndarray | None
    desired_force_z: np.ndarray
    force_z: np.ndarray
    force_error_z: np.ndarray
    z_error: np.ndarray
    actual_p: np.ndarray
    desired_p: np.ndarray
    reward_trace: np.ndarray
    kp_force_trace: np.ndarray
    ki_force_trace: np.ndarray
    kd_force_trace: np.ndarray
    kp_z_trace: np.ndarray
    kd_z_trace: np.ndarray
    power_trace: np.ndarray
    energy_trace: np.ndarray
    scaling_trace: np.ndarray
    damping_dissipation_power_trace: np.ndarray
    damping_recovered_power_trace: np.ndarray
    normal_energy_trace: list[dict[str, float]] | None = None
    audit: dict[str, Any] | None = None


def compute_episode_metrics(
    force_error_z: np.ndarray,
    z_error: np.ndarray,
    reward_trace: np.ndarray,
    gains: dict[str, float],
    contact_age_s: np.ndarray | None = None,
) -> dict[str, float]:
    steady_window = int(min(500, max(50, len(force_error_z) // 5)))
    metrics = {
        "episode_return": float(np.sum(reward_trace)),
        "force_mae": float(np.mean(np.abs(force_error_z))),
        "force_rmse": float(np.sqrt(np.mean(force_error_z ** 2))),
        "force_steady_mae": float(np.mean(np.abs(force_error_z[-steady_window:]))),
        "z_error_mae": float(np.mean(np.abs(z_error))),
        "z_error_max": float(np.max(np.abs(z_error))),
        "kp_force": float(gains["kp_force"]),
        "ki_force": float(gains["ki_force"]),
        "kd_force": float(gains["kd_force"]),
        "kp_z": float(gains["kp_z"]),
        "kd_z": float(gains["kd_z"]),
    }
    if contact_age_s is not None and len(contact_age_s) == len(force_error_z):
        contact_age_s = np.asarray(contact_age_s, dtype=np.float64)
        contact_mask = np.isfinite(contact_age_s) & (contact_age_s >= 0.0)
        transient_mask = contact_mask & (contact_age_s <= TRANSIENT_CONTACT_WINDOW_S)
        metrics["transient_force_mae"] = float(np.mean(np.abs(force_error_z[transient_mask]))) if np.any(transient_mask) else 0.0
        metrics["max_force_undershoot"] = float(np.max(np.maximum(0.0, -force_error_z[transient_mask]))) if np.any(transient_mask) else 0.0

        settling_time_s = None
        if np.any(contact_mask):
            contact_dt = np.diff(contact_age_s[contact_mask])
            positive_dt = contact_dt[contact_dt > 0.0]
            dt_est = float(np.median(positive_dt)) if positive_dt.size else SETTLING_HOLD_S
            hold_steps = max(1, int(np.ceil(SETTLING_HOLD_S / max(dt_est, 1e-6))))
            in_band_count = 0
            for idx in np.where(contact_mask)[0]:
                if abs(float(force_error_z[idx])) <= SETTLING_ERROR_BAND_N:
                    in_band_count += 1
                    if in_band_count >= hold_steps:
                        settling_time_s = max(0.0, float(contact_age_s[idx] - (hold_steps - 1) * dt_est))
                        break
                else:
                    in_band_count = 0

        last_contact_age = float(contact_age_s[contact_mask][-1]) if np.any(contact_mask) else 0.0
        metrics["settling_time_s"] = float(settling_time_s if settling_time_s is not None else last_contact_age)
        metrics["settled_within_band"] = float(settling_time_s is not None)
    return metrics


def parameter_variation_metrics(gain_trace: np.ndarray, action_trace=None,
                                initial_gains=None, initial_action=None) -> dict[str, float]:
    """Absolute total variation in physical gain units and normalized range units."""
    gains = np.asarray(gain_trace, dtype=np.float64).reshape(-1, 5)
    spans = np.asarray([2.8, 9.5, 2.15, 12.0, 380.0], dtype=np.float64)
    names = tuple(DEFAULT_FORCE_GAINS)
    # Every controller starts at the same nominal gains. Count the initial
    # nominal-to-first-command transition for both raw and filtered policies.
    gain_start = np.asarray(list(DEFAULT_FORCE_GAINS.values()) if initial_gains is None
                            else initial_gains, dtype=np.float64).reshape(5)
    tv = np.abs(np.diff(np.vstack((gain_start, gains)), axis=0)).sum(axis=0)
    values = {f"{name}_total_variation": float(value) for name, value in zip(names, tv)}
    values["parameter_total_variation_normalized"] = float(np.sum(tv / spans))
    # Also expose the conventional adjacent-sample TV, so smoothing claims
    # cannot depend on including a common nominal-to-first-command jump.
    sample_tv = np.abs(np.diff(gains, axis=0)).sum(axis=0)
    values["parameter_total_variation_sample_only_normalized"] = float(np.sum(sample_tv / spans))
    values["parameter_initial_transition_normalized"] = float(
        np.sum(np.abs(gains[0] - gain_start) / spans)) if len(gains) else 0.0
    if action_trace is not None:
        actions = np.asarray(action_trace, dtype=np.float64).reshape(-1, 5)
        action_start = np.zeros(5) if initial_action is None else np.asarray(initial_action).reshape(5)
        values["action_total_variation"] = float(np.abs(np.diff(
            np.vstack((action_start, actions)), axis=0)).sum())
        values["action_total_variation_sample_only"] = float(np.abs(np.diff(actions, axis=0)).sum())
    return values


def _augment_episode_metrics(metrics, gain_traces, action_trace, scaling_trace):
    gains = np.column_stack(gain_traces) if gain_traces else np.zeros((0, 5))
    metrics.update(parameter_variation_metrics(gains, action_trace))
    beta = np.asarray(scaling_trace, dtype=np.float64)
    if beta.size:
        metrics.update(min_beta=float(beta.min()), final_beta=float(beta[-1]),
                       beta_trigger_fraction=float(np.mean(beta < 1.0 - 1e-9)))
    metrics["max_contact_overshoot_N"] = float(metrics.get("max_force_undershoot", 0.0))
    return metrics


def _augment_damping_recovery_metrics(metrics, dissipation_power, recovered_power, time_s):
    dissipation = np.asarray(dissipation_power, dtype=np.float64)
    recovered = np.asarray(recovered_power, dtype=np.float64)
    t = np.asarray(time_s, dtype=np.float64)
    sample_dt = float(np.median(np.diff(t))) if t.size > 1 else 0.0
    metrics["mean_damping_dissipation_power_W"] = float(np.mean(dissipation)) if dissipation.size else 0.0
    metrics["mean_damping_recovered_power_W"] = float(np.mean(recovered)) if recovered.size else 0.0
    metrics["damping_recovered_energy_J"] = float(np.sum(recovered) * sample_dt)


def _simulate_static_action_episode(
    env: RobotEnv,
    action: np.ndarray,
    *,
    reset_env: bool = True,
) -> EpisodeResult:
    if reset_env:
        env.reset()
    action = np.clip(np.asarray(action, dtype=np.float32).reshape(5,), -1.0, 1.0)
    gains = action_to_force_gains(action)

    time_s = []
    desired_force_z = []
    force_z = []
    force_error_z = []
    z_error = []
    contact_age_s = []
    actual_p = []
    desired_p = []
    reward_trace = []
    kp_force_trace = []
    ki_force_trace = []
    kd_force_trace = []
    kp_z_trace = []
    kd_z_trace = []
    power_trace = []
    energy_trace = []
    scaling_trace = []
    damping_dissipation_power_trace = []
    damping_recovered_power_trace = []

    for _ in range(env.max_iter):
        obs, reward, done, info = env.step(action)
        t = (env.iter - 1) * env.dt
        p, _ = env.robot_state.get_pose()
        pd = env.pd_t(t).reshape((-1,))
        desired_force = -env._get_desired_normal_force(t)
        actual_force = scalar_to_float(env.get_FT_value()[2, 0])

        time_s.append(t)
        desired_force_z.append(desired_force)
        force_z.append(actual_force)
        force_error_z.append(actual_force - desired_force)
        z_error.append(float(info["z_error"]))
        contact_age = float(info.get("contact_age_s", -1.0))
        contact_age_s.append(contact_age if contact_age >= 0.0 else np.nan)
        actual_p.append(np.asarray(p, dtype=np.float64))
        desired_p.append(np.asarray(pd, dtype=np.float64))
        reward_trace.append(float(reward))
        kp_force_trace.append(float(info["kp_force"]))
        ki_force_trace.append(float(info["ki_force"]))
        kd_force_trace.append(float(info["kd_force"]))
        kp_z_trace.append(float(info["kp_z"]))
        kd_z_trace.append(float(info["kd_z"]))
        power_trace.append(float(info.get("power", 0.0)))
        energy_trace.append(float(info.get("energy", 0.0)))
        scaling_trace.append(float(info.get("scaling_beta", 1.0)))
        damping_dissipation_power_trace.append(float(info.get("damping_dissipation_power", 0.0)))
        damping_recovered_power_trace.append(float(info.get("damping_recovered_power", 0.0)))

        if done:
            break

    metrics = compute_episode_metrics(
        force_error_z=np.asarray(force_error_z, dtype=np.float64),
        z_error=np.asarray(z_error, dtype=np.float64),
        reward_trace=np.asarray(reward_trace, dtype=np.float64),
        gains=gains,
        contact_age_s=np.asarray(contact_age_s, dtype=np.float64),
    )
    _augment_episode_metrics(metrics,
        (kp_force_trace, ki_force_trace, kd_force_trace, kp_z_trace, kd_z_trace),
        np.repeat(action.reshape(1, -1), len(time_s), axis=0),
        np.asarray(scaling_trace, dtype=np.float64))
    _augment_damping_recovery_metrics(metrics, damping_dissipation_power_trace,
                                      damping_recovered_power_trace, time_s)

    result = EpisodeResult(
        action=action.copy(),
        action_trace=np.repeat(action.reshape(1, -1), len(time_s), axis=0),
        metrics=metrics,
        time_s=np.asarray(time_s, dtype=np.float64),
        contact_age_s=np.asarray(contact_age_s, dtype=np.float64),
        desired_force_z=np.asarray(desired_force_z, dtype=np.float64),
        force_z=np.asarray(force_z, dtype=np.float64),
        force_error_z=np.asarray(force_error_z, dtype=np.float64),
        z_error=np.asarray(z_error, dtype=np.float64),
        actual_p=np.asarray(actual_p, dtype=np.float64),
        desired_p=np.asarray(desired_p, dtype=np.float64),
        reward_trace=np.asarray(reward_trace, dtype=np.float64),
        kp_force_trace=np.asarray(kp_force_trace, dtype=np.float64),
        ki_force_trace=np.asarray(ki_force_trace, dtype=np.float64),
        kd_force_trace=np.asarray(kd_force_trace, dtype=np.float64),
        kp_z_trace=np.asarray(kp_z_trace, dtype=np.float64),
        kd_z_trace=np.asarray(kd_z_trace, dtype=np.float64),
        power_trace=np.asarray(power_trace, dtype=np.float64),
        energy_trace=np.asarray(energy_trace, dtype=np.float64),
        scaling_trace=np.asarray(scaling_trace, dtype=np.float64),
        damping_dissipation_power_trace=np.asarray(damping_dissipation_power_trace, dtype=np.float64),
        damping_recovered_power_trace=np.asarray(damping_recovered_power_trace, dtype=np.float64),
    )
    result.normal_energy_trace = list(env.normal_energy_trace)
    return result


def _collect_episode_result(
    *,
    action_trace: list[np.ndarray],
    time_s: list[float],
    desired_force_z: list[float],
    force_z: list[float],
    force_error_z: list[float],
    z_error: list[float],
    contact_age_s: list[float],
    actual_p: list[np.ndarray],
    desired_p: list[np.ndarray],
    reward_trace: list[float],
    kp_force_trace: list[float],
    ki_force_trace: list[float],
    kd_force_trace: list[float],
    kp_z_trace: list[float],
    kd_z_trace: list[float],
    power_trace: list[float],
    energy_trace: list[float],
    scaling_trace: list[float],
    damping_dissipation_power_trace: list[float],
    damping_recovered_power_trace: list[float],
) -> EpisodeResult:
    if action_trace:
        action_arr = np.asarray(action_trace, dtype=np.float64)
        representative_action = np.mean(action_arr, axis=0)
    else:
        action_arr = np.zeros((0, 5), dtype=np.float64)
        representative_action = np.zeros((5,), dtype=np.float64)

    representative_gains = {
        "kp_force": float(np.mean(kp_force_trace)) if kp_force_trace else DEFAULT_FORCE_GAINS["kp_force"],
        "ki_force": float(np.mean(ki_force_trace)) if ki_force_trace else DEFAULT_FORCE_GAINS["ki_force"],
        "kd_force": float(np.mean(kd_force_trace)) if kd_force_trace else DEFAULT_FORCE_GAINS["kd_force"],
        "kp_z": float(np.mean(kp_z_trace)) if kp_z_trace else DEFAULT_FORCE_GAINS["kp_z"],
        "kd_z": float(np.mean(kd_z_trace)) if kd_z_trace else DEFAULT_FORCE_GAINS["kd_z"],
    }

    metrics = compute_episode_metrics(
        force_error_z=np.asarray(force_error_z, dtype=np.float64),
        z_error=np.asarray(z_error, dtype=np.float64),
        reward_trace=np.asarray(reward_trace, dtype=np.float64),
        gains=representative_gains,
        contact_age_s=np.asarray(contact_age_s, dtype=np.float64),
    )
    _augment_episode_metrics(metrics,
        (kp_force_trace, ki_force_trace, kd_force_trace, kp_z_trace, kd_z_trace),
        action_arr, np.asarray(scaling_trace, dtype=np.float64))
    _augment_damping_recovery_metrics(metrics, damping_dissipation_power_trace,
                                      damping_recovered_power_trace, time_s)
    metrics["max_contact_overshoot_N"] = float(metrics.get("max_force_undershoot", 0.0))

    return EpisodeResult(
        action=np.asarray(representative_action, dtype=np.float64),
        action_trace=action_arr,
        metrics=metrics,
        time_s=np.asarray(time_s, dtype=np.float64),
        contact_age_s=np.asarray(contact_age_s, dtype=np.float64),
        desired_force_z=np.asarray(desired_force_z, dtype=np.float64),
        force_z=np.asarray(force_z, dtype=np.float64),
        force_error_z=np.asarray(force_error_z, dtype=np.float64),
        z_error=np.asarray(z_error, dtype=np.float64),
        actual_p=np.asarray(actual_p, dtype=np.float64),
        desired_p=np.asarray(desired_p, dtype=np.float64),
        reward_trace=np.asarray(reward_trace, dtype=np.float64),
        kp_force_trace=np.asarray(kp_force_trace, dtype=np.float64),
        ki_force_trace=np.asarray(ki_force_trace, dtype=np.float64),
        kd_force_trace=np.asarray(kd_force_trace, dtype=np.float64),
        kp_z_trace=np.asarray(kp_z_trace, dtype=np.float64),
        kd_z_trace=np.asarray(kd_z_trace, dtype=np.float64),
        power_trace=np.asarray(power_trace, dtype=np.float64),
        energy_trace=np.asarray(energy_trace, dtype=np.float64),
        scaling_trace=np.asarray(scaling_trace, dtype=np.float64),
        damping_dissipation_power_trace=np.asarray(damping_dissipation_power_trace, dtype=np.float64),
        damping_recovered_power_trace=np.asarray(damping_recovered_power_trace, dtype=np.float64),
    )


def _simulate_online_policy_episode(
    env: RobotEnv,
    policy_fn,
    *,
    reset_env: bool = True,
) -> EpisodeResult:
    if reset_env:
        obs = env.reset()
    else:
        obs = env._flatten_obs(env._build_obs_dict())

    time_s = []
    desired_force_z = []
    force_z = []
    force_error_z = []
    z_error = []
    contact_age_s = []
    actual_p = []
    desired_p = []
    reward_trace = []
    action_trace = []
    kp_force_trace = []
    ki_force_trace = []
    kd_force_trace = []
    kp_z_trace = []
    kd_z_trace = []
    power_trace = []
    energy_trace = []
    scaling_trace = []
    damping_dissipation_power_trace = []
    damping_recovered_power_trace = []

    for step_idx in range(env.max_iter):
        action = np.asarray(policy_fn(obs, step_idx, env), dtype=np.float32).reshape(5,)
        obs, reward, done, info = env.step(action)
        t = (env.iter - 1) * env.dt
        p, _ = env.robot_state.get_pose()
        pd = env.pd_t(t).reshape((-1,))
        desired_force = -env._get_desired_normal_force(t)
        actual_force = scalar_to_float(env.get_FT_value()[2, 0])

        time_s.append(t)
        desired_force_z.append(desired_force)
        force_z.append(actual_force)
        force_error_z.append(actual_force - desired_force)
        z_error.append(float(info["z_error"]))
        contact_age = float(info.get("contact_age_s", -1.0))
        contact_age_s.append(contact_age if contact_age >= 0.0 else np.nan)
        actual_p.append(np.asarray(p, dtype=np.float64))
        desired_p.append(np.asarray(pd, dtype=np.float64))
        reward_trace.append(float(reward))
        action_trace.append(action.astype(np.float64))
        kp_force_trace.append(float(info["kp_force"]))
        ki_force_trace.append(float(info["ki_force"]))
        kd_force_trace.append(float(info["kd_force"]))
        kp_z_trace.append(float(info["kp_z"]))
        kd_z_trace.append(float(info["kd_z"]))
        power_trace.append(float(info.get("power", 0.0)))
        energy_trace.append(float(info.get("energy", 0.0)))
        scaling_trace.append(float(info.get("scaling_beta", 1.0)))
        damping_dissipation_power_trace.append(float(info.get("damping_dissipation_power", 0.0)))
        damping_recovered_power_trace.append(float(info.get("damping_recovered_power", 0.0)))

        if done:
            break

    result = _collect_episode_result(
        action_trace=action_trace,
        time_s=time_s,
        desired_force_z=desired_force_z,
        force_z=force_z,
        force_error_z=force_error_z,
        z_error=z_error,
        contact_age_s=contact_age_s,
        actual_p=actual_p,
        desired_p=desired_p,
        reward_trace=reward_trace,
        kp_force_trace=kp_force_trace,
        ki_force_trace=ki_force_trace,
        kd_force_trace=kd_force_trace,
        kp_z_trace=kp_z_trace,
        kd_z_trace=kd_z_trace,
        power_trace=power_trace,
        energy_trace=energy_trace,
        scaling_trace=scaling_trace,
        damping_dissipation_power_trace=damping_dissipation_power_trace,
        damping_recovered_power_trace=damping_recovered_power_trace,
    )
    result.normal_energy_trace = list(env.normal_energy_trace)
    return result


def run_controller_episode(
    action: np.ndarray,
    *,
    max_time: float,
    force_profile_mode: str,
    force_profile_config: dict[str, Any] | None = None,
    surface_profile_mode: str = "flat",
    surface_profile_config: dict[str, Any] | None = None,
    fz: float = 10.0,
    randomized_start: bool = False,
    mode: str = "gufic",
    env_overrides: dict[str, Any] | None = None,
    env_impl: str = DEFAULT_ENV_IMPL,
    frame_skip: int | None = None,
) -> EpisodeResult:
    robot_env_cls = get_robot_env_class(env_impl)
    env = robot_env_cls(
        robot_name="indy7",
        max_time=max_time,
        show_viewer=False,
        fz=fz,
        randomized_start=randomized_start,
        mode=mode,
        force_profile_mode=force_profile_mode,
        force_profile_config=force_profile_config,
        surface_profile_mode=surface_profile_mode,
        surface_profile_config=surface_profile_config,
        frame_skip=frame_skip if frame_skip is not None else 50,
    )
    try:
        apply_env_overrides(env, env_overrides)
        result = _simulate_static_action_episode(env, action=np.asarray(action, dtype=np.float32))
        result.audit = {"stage_safety_enabled": False,
                        "energy_regulation_enabled": bool(env.energy_regulation_enabled),
                        "target_force_step_log": list(env.target_force_step_log)}
        return result
    finally:
        env.close()


def run_online_controller_episode(
    policy_fn,
    *,
    max_time: float,
    force_profile_mode: str,
    surface_profile_mode: str = "flat",
    surface_profile_config: dict[str, Any] | None = None,
    fz: float = 10.0,
    randomized_start: bool = False,
    mode: str = "gufic",
    env_overrides: dict[str, Any] | None = None,
    env_impl: str = DEFAULT_ENV_IMPL,
    frame_skip: int | None = None,
) -> EpisodeResult:
    robot_env_cls = get_robot_env_class(env_impl)
    env = robot_env_cls(
        robot_name="indy7",
        max_time=max_time,
        show_viewer=False,
        fz=fz,
        randomized_start=randomized_start,
        mode=mode,
        force_profile_mode=force_profile_mode,
        surface_profile_mode=surface_profile_mode,
        surface_profile_config=surface_profile_config,
        frame_skip=frame_skip if frame_skip is not None else 50,
    )
    try:
        apply_env_overrides(env, env_overrides)
        return _simulate_online_policy_episode(env, policy_fn=policy_fn)
    finally:
        env.close()


class GainTuningEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        max_time: float = 2.0,
        force_profile_mode: str = "constant",
        fz: float = 10.0,
        randomized_start: bool = False,
        mode: str = "gufic",
        env_impl: str = DEFAULT_ENV_IMPL,
        frame_skip: int | None = None,
        env_verbose: bool = False,
    ) -> None:
        super().__init__()
        self.max_time = max_time
        self.force_profile_mode = force_profile_mode
        self.fz = fz
        self.randomized_start = randomized_start
        self.mode = mode
        self.env_impl = env_impl
        self.frame_skip = frame_skip
        self.env_verbose = env_verbose
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)
        self.base_env: RobotEnv | None = None
        self.last_episode: EpisodeResult | None = None
        self._last_obs = np.zeros((18,), dtype=np.float32)

    def _build_env(self) -> RobotEnv:
        robot_env_cls = get_robot_env_class(self.env_impl)
        return robot_env_cls(
            robot_name="indy7",
            max_time=self.max_time,
            show_viewer=False,
            fz=self.fz,
            randomized_start=self.randomized_start,
            mode=self.mode,
            force_profile_mode=self.force_profile_mode,
            frame_skip=self.frame_skip if self.frame_skip is not None else 50,
            verbose=self.env_verbose,
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        if self.base_env is None:
            self.base_env = self._build_env()
        self.last_episode = None
        self._last_obs = np.asarray(self.base_env.reset(), dtype=np.float32)
        return self._last_obs.copy(), {}

    def step(self, action):
        if self.base_env is None:
            raise RuntimeError("Call reset() before step().")

        self.last_episode = _simulate_static_action_episode(
            self.base_env,
            action=np.asarray(action, dtype=np.float32),
            reset_env=False,
        )
        self._last_obs = get_terminal_observation(self.base_env)

        metrics = dict(self.last_episode.metrics)
        reward = float(
            -8.0 * metrics["force_mae"]
            - 4.0 * metrics["force_rmse"]
            - 20.0 * metrics["force_steady_mae"]
            - 10.0 * metrics["z_error_mae"]
            - 0.15 * max(0.0, metrics["kp_z"] - DEFAULT_FORCE_GAINS["kp_z"])
        )
        metrics["episode_reward"] = reward
        metrics["action_0"] = float(self.last_episode.action[0])
        metrics["action_1"] = float(self.last_episode.action[1])
        metrics["action_2"] = float(self.last_episode.action[2])
        metrics["action_3"] = float(self.last_episode.action[3])
        metrics["action_4"] = float(self.last_episode.action[4])

        return self._last_obs.copy(), reward, True, False, metrics

    def close(self):
        if self.base_env is not None:
            self.base_env.close()
            self.base_env = None


class OnlineGainTuningEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        max_time: float = 2.0,
        force_profile_mode: str = "constant",
        fz: float = 10.0,
        randomized_start: bool = False,
        mode: str = "gufic",
        env_overrides: dict[str, Any] | None = None,
        env_impl: str = DEFAULT_ENV_IMPL,
        frame_skip: int | None = None,
        env_verbose: bool = False,
    ) -> None:
        super().__init__()
        self.max_time = max_time
        self.force_profile_mode = force_profile_mode
        self.fz = fz
        self.randomized_start = randomized_start
        self.mode = mode
        self.env_impl = env_impl
        self.env_overrides = dict(env_overrides) if env_overrides else None
        self.frame_skip = frame_skip
        self.env_verbose = env_verbose
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)
        self.base_env: RobotEnv | None = None
        self._last_obs = np.zeros((18,), dtype=np.float32)
        self._reset_episode_buffers()

    def _reset_episode_buffers(self) -> None:
        self._episode_reward = 0.0
        self._force_error_z = []
        self._z_error = []
        self._action_trace = []
        self._kp_force_trace = []
        self._ki_force_trace = []
        self._kd_force_trace = []
        self._kp_z_trace = []
        self._kd_z_trace = []

    def _build_env(self) -> RobotEnv:
        robot_env_cls = get_robot_env_class(self.env_impl)
        env = robot_env_cls(
            robot_name="indy7",
            max_time=self.max_time,
            show_viewer=False,
            fz=self.fz,
            randomized_start=self.randomized_start,
            mode=self.mode,
            force_profile_mode=self.force_profile_mode,
            frame_skip=self.frame_skip if self.frame_skip is not None else 50,
            verbose=self.env_verbose,
        )
        apply_env_overrides(env, self.env_overrides)
        return env

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        if self.base_env is None:
            self.base_env = self._build_env()
        self._last_obs = np.asarray(self.base_env.reset(), dtype=np.float32)
        self._reset_episode_buffers()
        return self._last_obs.copy(), {}

    def step(self, action):
        if self.base_env is None:
            raise RuntimeError("Call reset() before step().")

        action = np.asarray(action, dtype=np.float32).reshape(5,)
        obs, reward, done, info = self.base_env.step(action)
        self._last_obs = np.asarray(obs, dtype=np.float32)

        self._episode_reward += float(reward)
        self._force_error_z.append(float(info["force_error_z"]))
        self._z_error.append(float(info["z_error"]))
        self._action_trace.append(action.astype(np.float64))
        self._kp_force_trace.append(float(info["kp_force"]))
        self._ki_force_trace.append(float(info["ki_force"]))
        self._kd_force_trace.append(float(info["kd_force"]))
        self._kp_z_trace.append(float(info["kp_z"]))
        self._kd_z_trace.append(float(info["kd_z"]))

        info = dict(info)
        if done:
            representative_gains = {
                "kp_force": float(np.mean(self._kp_force_trace)),
                "ki_force": float(np.mean(self._ki_force_trace)),
                "kd_force": float(np.mean(self._kd_force_trace)),
                "kp_z": float(np.mean(self._kp_z_trace)),
                "kd_z": float(np.mean(self._kd_z_trace)),
            }
            metrics = compute_episode_metrics(
                force_error_z=np.asarray(self._force_error_z, dtype=np.float64),
                z_error=np.asarray(self._z_error, dtype=np.float64),
                reward_trace=np.asarray([self._episode_reward], dtype=np.float64),
                gains=representative_gains,
            )
            info.update(metrics)
            info["episode_reward"] = float(self._episode_reward)
            mean_action = np.mean(np.asarray(self._action_trace, dtype=np.float64), axis=0)
            final_action = np.asarray(self._action_trace[-1], dtype=np.float64)
            for idx, value in enumerate(mean_action):
                info[f"mean_action_{idx}"] = float(value)
            for idx, value in enumerate(final_action):
                info[f"final_action_{idx}"] = float(value)

        return self._last_obs.copy(), float(reward), bool(done), False, info

    def close(self):
        if self.base_env is not None:
            self.base_env.close()
            self.base_env = None


class OnlineImpedanceTuningEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        max_time: float = 2.0,
        force_profile_mode: str = "constant",
        surface_profile_mode: str = "flat",
        surface_profile_config: dict[str, Any] | None = None,
        fz: float = 10.0,
        randomized_start: bool = False,
        mode: str = "gufic",
        fixed_force_action: np.ndarray | None = None,
        env_overrides: dict[str, Any] | None = None,
        env_impl: str = DEFAULT_ENV_IMPL,
        frame_skip: int | None = None,
        env_verbose: bool = False,
    ) -> None:
        super().__init__()
        self.max_time = max_time
        self.force_profile_mode = force_profile_mode
        self.surface_profile_mode = surface_profile_mode
        self.surface_profile_config = dict(surface_profile_config) if surface_profile_config else None
        self.fz = fz
        self.randomized_start = randomized_start
        self.mode = mode
        self.env_impl = env_impl
        self.env_overrides = dict(env_overrides) if env_overrides else None
        self.frame_skip = frame_skip
        self.env_verbose = env_verbose
        self.fixed_force_action = np.zeros((3,), dtype=np.float32) if fixed_force_action is None else np.asarray(
            fixed_force_action, dtype=np.float32
        ).reshape(3,)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)
        self.base_env: RobotEnv | None = None
        self._last_obs = np.zeros((18,), dtype=np.float32)
        self._reset_episode_buffers()

    def _reset_episode_buffers(self) -> None:
        self._episode_reward = 0.0
        self._force_error_z = []
        self._z_error = []
        self._action_trace = []
        self._kp_force_trace = []
        self._ki_force_trace = []
        self._kd_force_trace = []
        self._kp_z_trace = []
        self._kd_z_trace = []
        self._contact_shock_trace = []
        self._contact_overshoot_trace = []

    def _build_env(self) -> RobotEnv:
        robot_env_cls = get_robot_env_class(self.env_impl)
        env = robot_env_cls(
            robot_name="indy7",
            max_time=self.max_time,
            show_viewer=False,
            fz=self.fz,
            randomized_start=self.randomized_start,
            mode=self.mode,
            force_profile_mode=self.force_profile_mode,
            surface_profile_mode=self.surface_profile_mode,
            surface_profile_config=self.surface_profile_config,
            frame_skip=self.frame_skip if self.frame_skip is not None else 50,
            verbose=self.env_verbose,
        )
        apply_env_overrides(env, self.env_overrides)
        return env

    def _compose_action(self, action_2d: np.ndarray) -> np.ndarray:
        action_2d = np.asarray(action_2d, dtype=np.float32).reshape(2,)
        return np.concatenate([self.fixed_force_action, action_2d], axis=0).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        if self.base_env is None:
            self.base_env = self._build_env()
        self._last_obs = np.asarray(self.base_env.reset(), dtype=np.float32)
        self._reset_episode_buffers()
        return self._last_obs.copy(), {}

    def step(self, action):
        if self.base_env is None:
            raise RuntimeError("Call reset() before step().")

        full_action = self._compose_action(action)
        obs, reward, done, info = self.base_env.step(full_action)
        self._last_obs = np.asarray(obs, dtype=np.float32)

        contact_shock_penalty = float(info.get("contact_shock_penalty", 0.0))
        contact_overshoot_penalty = float(info.get("contact_overshoot_penalty", 0.0))
        shaped_reward = float(reward - 4.0 * contact_shock_penalty ** 2 - 2.0 * contact_overshoot_penalty ** 2)

        self._episode_reward += shaped_reward
        self._force_error_z.append(float(info["force_error_z"]))
        self._z_error.append(float(info["z_error"]))
        self._action_trace.append(full_action.astype(np.float64))
        self._kp_force_trace.append(float(info["kp_force"]))
        self._ki_force_trace.append(float(info["ki_force"]))
        self._kd_force_trace.append(float(info["kd_force"]))
        self._kp_z_trace.append(float(info["kp_z"]))
        self._kd_z_trace.append(float(info["kd_z"]))
        self._contact_shock_trace.append(contact_shock_penalty)
        self._contact_overshoot_trace.append(contact_overshoot_penalty)

        info = dict(info)
        if done:
            representative_gains = {
                "kp_force": float(np.mean(self._kp_force_trace)),
                "ki_force": float(np.mean(self._ki_force_trace)),
                "kd_force": float(np.mean(self._kd_force_trace)),
                "kp_z": float(np.mean(self._kp_z_trace)),
                "kd_z": float(np.mean(self._kd_z_trace)),
            }
            metrics = compute_episode_metrics(
                force_error_z=np.asarray(self._force_error_z, dtype=np.float64),
                z_error=np.asarray(self._z_error, dtype=np.float64),
                reward_trace=np.asarray([self._episode_reward], dtype=np.float64),
                gains=representative_gains,
            )
            info.update(metrics)
            info["episode_reward"] = float(self._episode_reward)
            info["contact_shock_penalty"] = float(np.max(self._contact_shock_trace)) if self._contact_shock_trace else 0.0
            info["contact_overshoot_penalty"] = float(np.max(self._contact_overshoot_trace)) if self._contact_overshoot_trace else 0.0
            mean_action = np.mean(np.asarray(self._action_trace, dtype=np.float64), axis=0)
            final_action = np.asarray(self._action_trace[-1], dtype=np.float64)
            for idx, value in enumerate(mean_action):
                info[f"mean_action_{idx}"] = float(value)
            for idx, value in enumerate(final_action):
                info[f"final_action_{idx}"] = float(value)

        return self._last_obs.copy(), shaped_reward, bool(done), False, info

    def close(self):
        if self.base_env is not None:
            self.base_env.close()
            self.base_env = None


class OnlineImpedanceStageTuningEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        max_time: float = 2.0,
        force_profile_mode: str = "constant",
        force_profile_config: dict[str, Any] | None = None,
        surface_profile_mode: str = "flat",
        surface_profile_config: dict[str, Any] | None = None,
        fz: float = 10.0,
        randomized_start: bool = False,
        mode: str = "gufic",
        fixed_force_action: np.ndarray | None = None,
        env_overrides: dict[str, Any] | None = None,
        env_impl: str = DEFAULT_ENV_IMPL,
        frame_skip: int | None = None,
        env_verbose: bool = False,
        reward_mode: str = PURE_PENALTY_REWARD_MODE,
        policy_action_mode: str = POLICY_ACTION_MODE_FULL_5D,
        policy_action_template: np.ndarray | None = None,
        stage_safety_enabled: bool = True,
        safety_relaxation: float = 1.0,
        domain_randomization: dict[str, Any] | None = None,
        steady_max_delta: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.max_time = max_time
        self.force_profile_mode = force_profile_mode
        self.force_profile_config = dict(force_profile_config) if force_profile_config else None
        self.surface_profile_mode = surface_profile_mode
        self.surface_profile_config = dict(surface_profile_config) if surface_profile_config else None
        self.fz = fz
        self.domain_randomization = dict(domain_randomization or {})
        self.domain_history: list[dict[str, float | str]] = []
        if self.domain_randomization and env_impl != "reward_and_pinv":
            raise ValueError("Physical stiffness randomization requires env_impl='reward_and_pinv'.")
        self.randomized_start = randomized_start
        self.mode = mode
        self.env_impl = env_impl
        self.env_overrides = dict(env_overrides) if env_overrides else None
        self.frame_skip = frame_skip
        self.env_verbose = env_verbose
        self.stage_safety_enabled = bool(stage_safety_enabled)
        self.safety_relaxation = float(np.clip(float(safety_relaxation), 1.0, 3.0))
        self.steady_max_delta = np.asarray(resolve_steady_max_delta(steady_max_delta), dtype=np.float32)
        if reward_mode not in REWARD_MODE_CHOICES:
            raise ValueError(f"Unsupported reward_mode '{reward_mode}'. Expected one of {REWARD_MODE_CHOICES}.")
        self.reward_mode = reward_mode
        if policy_action_mode not in POLICY_ACTION_MODE_CHOICES:
            raise ValueError(
                f"Unsupported policy_action_mode '{policy_action_mode}'. Expected one of {POLICY_ACTION_MODE_CHOICES}."
            )
        if policy_action_mode == POLICY_ACTION_MODE_FULL_5D and reward_mode != PURE_PENALTY_REWARD_MODE:
            raise ValueError("policy_action_mode='full_5d' currently supports only reward_mode='pure_penalty'.")
        self.policy_action_mode = policy_action_mode
        self.policy_action_names = get_policy_action_names(policy_action_mode)
        self.policy_action_dim = len(self.policy_action_names)
        self.uses_stage_policy = self.policy_action_mode == POLICY_ACTION_MODE_STAGE_2D
        if policy_action_template is None:
            if self.policy_action_mode == POLICY_ACTION_MODE_FULL_5D:
                policy_action_template = get_default_full5d_policy_action_template()
            else:
                policy_action_template = np.zeros((self.policy_action_dim,), dtype=np.float32)
        self.policy_action_template = np.asarray(policy_action_template, dtype=np.float32).reshape(self.policy_action_dim,)
        self.fixed_force_action = np.zeros((3,), dtype=np.float32) if fixed_force_action is None else np.asarray(
            fixed_force_action, dtype=np.float32
        ).reshape(3,)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.policy_action_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(18 + STAGED_EXTRA_OBS_DIM,),
            dtype=np.float32,
        )
        self.prev_action = -np.ones(self.policy_action_dim, dtype=np.float32)
        self.base_env: RobotEnv | None = None
        self._last_obs = np.zeros((18 + STAGED_EXTRA_OBS_DIM,), dtype=np.float32)
        self._prev_stage_action = np.zeros((2,), dtype=np.float32)
        self._prev_full_residual_action = np.zeros((5,), dtype=np.float32)
        self._full_action_initialized = False
        self._template_contact_start_iter: int | None = None
        self._last_stage_blend = 0.0
        self._reset_episode_buffers()

    def _reset_episode_buffers(self) -> None:
        self._episode_reward = 0.0
        self._force_error_z = []
        self._z_error = []
        self._action_trace = []
        self._kp_force_trace = []
        self._ki_force_trace = []
        self._kd_force_trace = []
        self._kp_z_trace = []
        self._kd_z_trace = []
        self._contact_shock_trace = []
        self._contact_overshoot_trace = []
        self._contact_age_trace = []
        self._peak_force_undershoot = 0.0
        self._settling_time_s = None
        self._settling_in_band_steps = 0
        self._prev_contact_age_s = None
        self._prev_stage_action = np.zeros((2,), dtype=np.float32)
        self._prev_full_residual_action = np.zeros((5,), dtype=np.float32)
        self._full_action_initialized = False
        self._template_contact_start_iter = None
        self._last_stage_blend = 0.0
        self._prev_abs_force_error_z = None
        self._prev_applied_stage_action_for_reward: np.ndarray | None = None

    def _build_env(self) -> RobotEnv:
        robot_env_cls = get_robot_env_class(self.env_impl)
        env = robot_env_cls(
            robot_name="indy7",
            max_time=self.max_time,
            show_viewer=False,
            fz=self.fz,
            randomized_start=self.randomized_start,
            mode=self.mode,
            force_profile_mode=self.force_profile_mode,
            force_profile_config=self.force_profile_config,
            surface_profile_mode=self.surface_profile_mode,
            surface_profile_config=self.surface_profile_config,
            frame_skip=self.frame_skip if self.frame_skip is not None else 50,
            verbose=self.env_verbose,
            **({"environment_stiffness": float(np.mean(self.domain_randomization.get(
                "stiffness_range", (1500.0, 4000.0))))} if self.domain_randomization else {}),
        )
        apply_env_overrides(env, self.env_overrides)
        return env

    def _stage_progress(self) -> tuple[float, float]:
        if self.base_env is None or (not self.base_env.contact_made) or self.base_env.contact_start_iter is None:
            return 0.0, 0.0
        contact_age_s = max(0.0, (self.base_env.iter - self.base_env.contact_start_iter) * self.base_env.dt)
        transient_blend = float(np.clip(contact_age_s / 0.45, 0.0, 1.0))
        steady_blend = float(np.clip((contact_age_s - 0.45) / 0.80, 0.0, 1.0))
        return transient_blend, steady_blend

    def _stage_template_action(self, contact_age_s: float | None) -> np.ndarray:
        if contact_age_s is None:
            return np.zeros((2,), dtype=np.float32)
        if contact_age_s <= STAGE_TEMPLATE_TRANSIENT_HOLD_S:
            return np.zeros((2,), dtype=np.float32)
        return np.asarray([STAGE_TEMPLATE_KP_Z_BOOST, STAGE_TEMPLATE_KD_Z_OFFSET], dtype=np.float32)

    def _apply_stage_constraints(self, raw_action_2d: np.ndarray) -> np.ndarray:
        """
        Interpret SAC action as a symmetric residual around a safe stage template.
        """
        raw_action_2d = np.asarray(raw_action_2d, dtype=np.float32).reshape(2,)
        relaxation = self.safety_relaxation
        contact_age_s = self._current_safety_age_s()
        template_action = self._stage_template_action(contact_age_s)
        if contact_age_s is None:
            residual_limit = np.asarray([0.0, 0.0], dtype=np.float32)
            max_delta = np.asarray([0.01, 0.01], dtype=np.float32)
        elif contact_age_s <= STAGE_TEMPLATE_TRANSIENT_HOLD_S:
            residual_limit = np.asarray([0.0, 0.0], dtype=np.float32)
            max_delta = np.asarray([0.01, 0.01], dtype=np.float32)
        elif contact_age_s <= TRANSIENT_CONTACT_WINDOW_S:
            residual_limit = np.asarray([0.012, 0.018], dtype=np.float32)
            max_delta = np.asarray([0.05, 0.03], dtype=np.float32)
        else:
            residual_limit = np.asarray([0.020, 0.030], dtype=np.float32)
            max_delta = np.asarray([0.03, 0.02], dtype=np.float32)
        max_delta = max_delta * relaxation

        clipped_raw_action = np.clip(raw_action_2d, -1.0, 1.0)
        target_action = template_action + clipped_raw_action * residual_limit
        lower = template_action - residual_limit
        upper = template_action + residual_limit
        lower = np.maximum(lower, np.asarray([-0.20, -0.10], dtype=np.float32))
        upper = np.minimum(upper, np.asarray([0.18, 0.08], dtype=np.float32))

        clipped_action = np.clip(target_action, lower, upper)
        constrained_action = self._prev_stage_action + np.clip(
            clipped_action - self._prev_stage_action,
            -max_delta,
            max_delta,
        )
        self._prev_stage_action = constrained_action.astype(np.float32)
        return constrained_action.astype(np.float32)

    def _apply_full_action_constraints(self, raw_action_5d: np.ndarray) -> np.ndarray:
        raw_action_5d = np.clip(np.asarray(raw_action_5d, dtype=np.float32).reshape(5,), -1.0, 1.0)
        if not self._full_action_initialized:
            # The frozen actor chooses the initial gain setting for every RL
            # variant. Limit subsequent changes, without inventing a separate
            # zero-to-policy ramp that only shielded variants must traverse.
            self._prev_full_residual_action = raw_action_5d.copy()
            self._full_action_initialized = True
        relaxation = self.safety_relaxation
        contact_age_s = self._current_safety_age_s()
        if (self.base_env is not None and self.base_env.contact_made
                and self._template_contact_start_iter is None):
            self._template_contact_start_iter = int(self.base_env.contact_start_iter)
        # Keep pre-contact actions conservative, then allow faster adaptation
        # right after contact where the transient penalties dominate.
        if contact_age_s is None:
            max_delta = np.asarray([0.035, 0.035, 0.025, 0.020, 0.020], dtype=np.float32)
        elif contact_age_s <= 0.20:
            max_delta = np.asarray([0.03, 0.03, 0.02, 0.02, 0.02], dtype=np.float32)
        elif contact_age_s <= TRANSIENT_CONTACT_WINDOW_S:
            max_delta = np.asarray([0.01, 0.01, 0.008, 0.01, 0.01], dtype=np.float32)
        else:
            max_delta = self.steady_max_delta.copy()
        max_delta = max_delta * relaxation
        constrained_residual = self._prev_full_residual_action + np.clip(
            raw_action_5d - self._prev_full_residual_action,
            -max_delta,
            max_delta,
        )
        constrained_residual = np.clip(constrained_residual, -1.0, 1.0).astype(np.float32)
        template = (
            FULL5D_POLICY_TEMPLATE_WEIGHT
            * self.policy_action_template.astype(np.float32)
        )
        template_contact_age_s = self._template_contact_age_s()
        if template_contact_age_s is None:
            template = np.zeros_like(template)
        else:
            contact_blend = float(np.clip(
                template_contact_age_s / FULL5D_CONTACT_TEMPLATE_RAMP_S, 0.0, 1.0))
            template = (contact_blend * template).astype(np.float32)
        positive = constrained_residual >= 0.0
        constrained_action = np.where(
            positive,
            template + constrained_residual * (1.0 - template),
            template + constrained_residual * (template + 1.0),
        )
        constrained_action = np.clip(constrained_action, -1.0, 1.0).astype(np.float32)
        self._prev_full_residual_action = constrained_residual.copy()
        return constrained_action

    def _compose_action(self, policy_action: np.ndarray) -> np.ndarray:
        policy_action = np.asarray(policy_action, dtype=np.float32).reshape(self.policy_action_dim,)
        if not self.stage_safety_enabled:
            if self.uses_stage_policy:
                return np.concatenate([self.fixed_force_action, np.clip(policy_action, -1.0, 1.0)], axis=0).astype(np.float32)
            return np.clip(policy_action, -1.0, 1.0).astype(np.float32)
        if self.uses_stage_policy:
            constrained_2d = self._apply_stage_constraints(policy_action)
            return np.concatenate([self.fixed_force_action, constrained_2d], axis=0).astype(np.float32)
        return self._apply_full_action_constraints(policy_action)

    def _stage_features(self, info: dict[str, Any] | None = None) -> np.ndarray:
        if info is None:
            contact_age_s = self._current_contact_age_s()
            force_step_change = 0.0
        else:
            raw_contact_age = float(info.get("contact_age_s", -1.0))
            contact_age_s = raw_contact_age if raw_contact_age >= 0.0 else None
            force_step_change = float(info.get("force_step_change", 0.0))

        contact_flag = 1.0 if contact_age_s is not None else 0.0
        contact_age_norm = 0.0 if contact_age_s is None else float(np.clip(contact_age_s / TRANSIENT_CONTACT_WINDOW_S, 0.0, 2.0))
        force_scale = max(float(self.fz), 1.0)
        force_step_norm = float(np.clip(force_step_change / force_scale, -2.0, 2.0))
        return np.asarray([contact_flag, contact_age_norm, force_step_norm], dtype=np.float32)

    def _augment_obs(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> np.ndarray:
        base_obs = np.asarray(obs, dtype=np.float32).reshape(-1)
        return np.concatenate([base_obs, self._stage_features(info)], axis=0).astype(np.float32)

    def _current_contact_age_s(self) -> float | None:
        if self.base_env is None or (not self.base_env.contact_made) or self.base_env.contact_start_iter is None:
            return None
        return max(0.0, (self.base_env.iter - self.base_env.contact_start_iter) * self.base_env.dt)

    def _current_safety_age_s(self) -> float | None:
        """Transient limiter age; reference steps do not reset physical contact."""
        if self.base_env is None or not self.base_env.contact_made:
            return None
        start = getattr(self.base_env, "safety_stage_start_iter", None)
        if start is None:
            start = self.base_env.contact_start_iter
        return None if start is None else max(0.0, (self.base_env.iter - start) * self.base_env.dt)

    def _template_contact_age_s(self) -> float | None:
        """Monotonic time since first contact; target-force steps do not restart template blending."""
        if self.base_env is None or not self.base_env.contact_made:
            return None
        if self._template_contact_start_iter is None:
            self._template_contact_start_iter = int(self.base_env.contact_start_iter)
        return max(0.0, (self.base_env.iter - self._template_contact_start_iter) * self.base_env.dt)

    def _update_settling_state(self, force_error_z: float, contact_age_s: float | None) -> None:
        if self.base_env is None or contact_age_s is None:
            self._settling_in_band_steps = 0
            self._prev_contact_age_s = None
            return

        if self._prev_contact_age_s is None:
            sample_dt_s = float(max(self.base_env.dt, self.base_env.dt * getattr(self.base_env, "frame_skip", 1)))
        else:
            sample_dt_s = float(max(self.base_env.dt, contact_age_s - self._prev_contact_age_s))
        self._prev_contact_age_s = contact_age_s
        hold_steps = max(1, int(np.ceil(SETTLING_HOLD_S / max(sample_dt_s, 1e-6))))
        if abs(force_error_z) <= SETTLING_ERROR_BAND_N:
            self._settling_in_band_steps += 1
            if self._settling_time_s is None and self._settling_in_band_steps >= hold_steps:
                self._settling_time_s = max(0.0, contact_age_s - (hold_steps - 1) * sample_dt_s)
        else:
            self._settling_in_band_steps = 0

    @staticmethod
    def _terminal_alignment_bonus(metrics: dict[str, float]) -> float:
        force_mae_gain = STAGE_TEMPLATE_REFERENCE_FORCE_MAE_N - float(metrics.get("force_mae", STAGE_TEMPLATE_REFERENCE_FORCE_MAE_N))
        transient_mae_gain = STAGE_TEMPLATE_REFERENCE_TRANSIENT_MAE_N - float(
            metrics.get("transient_force_mae", STAGE_TEMPLATE_REFERENCE_TRANSIENT_MAE_N)
        )
        undershoot_gain = STAGE_TEMPLATE_REFERENCE_UNDERSHOOT_N - float(
            metrics.get("max_force_undershoot", STAGE_TEMPLATE_REFERENCE_UNDERSHOOT_N)
        )
        steady_mae_gain = STAGE_TEMPLATE_REFERENCE_STEADY_MAE_N - float(
            metrics.get("force_steady_mae", STAGE_TEMPLATE_REFERENCE_STEADY_MAE_N)
        )

        bonus = (
            26.0 * force_mae_gain
            + 36.0 * transient_mae_gain
            + 30.0 * undershoot_gain
            + 16.0 * steady_mae_gain
        )

        if float(metrics.get("settled_within_band", 0.0)) > 0.5:
            bonus += 2.0
            bonus += 3.0 * max(0.0, STAGE_TEMPLATE_REFERENCE_SETTLING_S - float(metrics.get("settling_time_s", STAGE_TEMPLATE_REFERENCE_SETTLING_S)))
        else:
            bonus -= 2.0

        return float(np.clip(bonus, -8.0, 14.0))

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        if self.base_env is None:
            self.base_env = self._build_env()
        self.base_env.reset()
        if self.domain_randomization:
            cfg = self.domain_randomization
            k_low, k_high = cfg.get("stiffness_range", (1500.0, 4000.0))
            f_low, f_high = cfg.get("force_range", (5.0, 12.0))
            stiffness = float(self.np_random.uniform(k_low, k_high))
            initial_force = float(self.np_random.uniform(f_low, f_high))
            noise_std = float(cfg.get("force_noise_std", 0.05))
            gentle_change = bool(self.np_random.random() < cfg.get("single_change_probability", 0.5))
            ramp_delta = 0.0
            mode = "constant"
            profile = {}
            if gentle_change:
                max_delta = min(2.0, f_high - f_low)
                ramp_delta = float(self.np_random.uniform(-max_delta, max_delta))
                ramp_delta = float(np.clip(ramp_delta, f_low - initial_force, f_high - initial_force))
                mode = "time_varying"
                profile = {
                    "ramp_start": min(2.0, 0.3 * self.max_time),
                    "ramp_duration": min(1.0, max(0.25, 0.2 * self.max_time)),
                    "ramp_delta": ramp_delta,
                }
            self.base_env.environment_stiffness = stiffness
            self.base_env.model.jnt_stiffness[self.base_env.environment_spring_joint] = stiffness
            self.base_env.force_sensor_noise_std = noise_std
            self.base_env.rng = self.np_random
            self.base_env.fz = self.fz = initial_force
            self.base_env.force_profile_mode = mode
            self.base_env.force_profile_config.update(profile)
            self.domain_history.append({
                "stiffness_N_m": stiffness, "initial_force_N": initial_force,
                "ramp_delta_N": ramp_delta, "force_profile_mode": mode,
                "force_noise_std_N": noise_std,
            })
        self._last_obs = self._augment_obs(np.asarray(
            self.base_env._flatten_obs(self.base_env._build_obs_dict()), dtype=np.float32))
        self._reset_episode_buffers()
        self.prev_action.fill(-1.0)
        return self._last_obs.copy(), {}

    def step(self, action):
        if self.base_env is None:
            raise RuntimeError("Call reset() before step().")

        self.base_env.sync_target_force_stage()
        full_action = self._compose_action(action)
        obs, reward, done, info = self.base_env.step(full_action)
        self._last_obs = self._augment_obs(np.asarray(obs, dtype=np.float32), info)

        contact_shock_penalty = float(info.get("contact_shock_penalty", 0.0))
        contact_overshoot_penalty = float(info.get("contact_overshoot_penalty", 0.0))
        contact_age_s = self._current_contact_age_s()
        force_error_z = float(info["force_error_z"])
        abs_force_error_z = abs(force_error_z)
        force_undershoot = max(0.0, -force_error_z)
        force_scale = max(float(self.fz), 1.0)
        previous_peak_force_undershoot = self._peak_force_undershoot
        if (contact_age_s is not None and self._prev_contact_age_s is not None
                and contact_age_s < self._prev_contact_age_s):
            self._settling_time_s = None
            self._settling_in_band_steps = 0
        self._update_settling_state(force_error_z, contact_age_s)

        if contact_age_s is None:
            stage = "pre_contact"
        elif contact_age_s <= TRANSIENT_CONTACT_WINDOW_S:
            stage = "contact_transient"
        else:
            stage = "steady"

        stage_bonus = 0.0
        if contact_age_s is not None:
            self._contact_age_trace.append(contact_age_s)
            self._peak_force_undershoot = max(self._peak_force_undershoot, force_undershoot)
        else:
            self._contact_age_trace.append(np.nan)

        if self.reward_mode == LEGACY_STAGE_SHAPING_REWARD_MODE:
            if contact_age_s is not None:
                if contact_age_s <= TRANSIENT_CONTACT_WINDOW_S:
                    peak_undershoot_increment = max(0.0, force_undershoot - previous_peak_force_undershoot)
                    transient_error_excess = max(0.0, abs_force_error_z - SETTLING_ERROR_BAND_N) / force_scale
                    stage_bonus -= 5.0 * (peak_undershoot_increment / force_scale) ** 2
                    stage_bonus -= 1.2 * transient_error_excess ** 2
                    stage_bonus -= 0.35 * (float(info["force_step_change"]) / force_scale) ** 2

                if contact_age_s >= SETTLING_GRACE_S and self._settling_time_s is None:
                    settling_error_excess = max(0.0, abs_force_error_z - SETTLING_ERROR_BAND_N) / force_scale
                    stage_bonus -= 1.1 * settling_error_excess ** 2
                    stage_bonus -= 0.08 * max(0.0, contact_age_s - SETTLING_GRACE_S)
                elif self._settling_time_s is not None:
                    steady_error_excess = max(0.0, abs_force_error_z - SETTLING_ERROR_BAND_N) / force_scale
                    stage_bonus -= 0.10 * steady_error_excess ** 2

            if done and contact_age_s is not None and self._settling_time_s is None:
                stage_bonus -= 3.0

            if self._prev_abs_force_error_z is not None:
                force_error_improvement = (self._prev_abs_force_error_z - abs_force_error_z) / force_scale
                stage_bonus += 0.25 * force_error_improvement
            self._prev_abs_force_error_z = abs_force_error_z

            # Penalize deviation and switching in the applied stage action,
            # not in the raw SAC action, to avoid biasing the policy toward
            # one edge of the normalized action range.
            applied_stage_action = full_action[3:].astype(np.float64)
            template_action = self._stage_template_action(contact_age_s).astype(np.float64)
            stage_residual = applied_stage_action - template_action
            action_penalty = 80.0 * np.sum(stage_residual ** 2)
            if self._prev_applied_stage_action_for_reward is None:
                action_smooth_penalty = 0.0
            else:
                delta_applied_action = applied_stage_action - self._prev_applied_stage_action_for_reward
                action_smooth_penalty = 60.0 * np.sum(delta_applied_action ** 2)
            stage_bonus -= action_penalty + action_smooth_penalty
            self._prev_applied_stage_action_for_reward = applied_stage_action.copy()
        self.prev_action = action.copy()

        shaped_reward = float(reward if self.reward_mode == PURE_PENALTY_REWARD_MODE else reward + stage_bonus)

        self._episode_reward += shaped_reward
        self._force_error_z.append(float(info["force_error_z"]))
        self._z_error.append(float(info["z_error"]))
        self._action_trace.append(full_action.astype(np.float64))
        self._kp_force_trace.append(float(info["kp_force"]))
        self._ki_force_trace.append(float(info["ki_force"]))
        self._kd_force_trace.append(float(info["kd_force"]))
        self._kp_z_trace.append(float(info["kp_z"]))
        self._kd_z_trace.append(float(info["kd_z"]))
        self._contact_shock_trace.append(contact_shock_penalty)
        self._contact_overshoot_trace.append(contact_overshoot_penalty)

        info = dict(info)
        info["stage"] = stage
        for idx, value in enumerate(full_action):
            info[f"applied_action_{idx}"] = float(value)
        if done:
            representative_gains = {
                "kp_force": float(np.mean(self._kp_force_trace)),
                "ki_force": float(np.mean(self._ki_force_trace)),
                "kd_force": float(np.mean(self._kd_force_trace)),
                "kp_z": float(np.mean(self._kp_z_trace)),
                "kd_z": float(np.mean(self._kd_z_trace)),
            }
            metrics = compute_episode_metrics(
                force_error_z=np.asarray(self._force_error_z, dtype=np.float64),
                z_error=np.asarray(self._z_error, dtype=np.float64),
                reward_trace=np.asarray([self._episode_reward], dtype=np.float64),
                gains=representative_gains,
                contact_age_s=np.asarray(self._contact_age_trace, dtype=np.float64),
            )
            terminal_alignment_bonus = 0.0
            if self.reward_mode == LEGACY_STAGE_SHAPING_REWARD_MODE:
                terminal_alignment_bonus = self._terminal_alignment_bonus(metrics)
                shaped_reward += terminal_alignment_bonus
                self._episode_reward += terminal_alignment_bonus
            metrics["episode_return"] = float(self._episode_reward)
            info.update(metrics)
            info["episode_reward"] = float(self._episode_reward)
            info["terminal_alignment_bonus"] = float(terminal_alignment_bonus)
            info["contact_shock_penalty"] = float(np.max(self._contact_shock_trace)) if self._contact_shock_trace else 0.0
            info["contact_overshoot_penalty"] = float(np.max(self._contact_overshoot_trace)) if self._contact_overshoot_trace else 0.0
            info["max_force_undershoot"] = float(self._peak_force_undershoot)
            info["settling_time_s"] = float(metrics.get("settling_time_s", 0.0))
            info["settled_within_band"] = float(metrics.get("settled_within_band", 0.0))
            mean_action = np.mean(np.asarray(self._action_trace, dtype=np.float64), axis=0)
            final_action = np.asarray(self._action_trace[-1], dtype=np.float64)
            for idx, value in enumerate(mean_action):
                info[f"mean_action_{idx}"] = float(value)
            for idx, value in enumerate(final_action):
                info[f"final_action_{idx}"] = float(value)

        return self._last_obs.copy(), shaped_reward, bool(done), False, info

    def close(self):
        if self.base_env is not None:
            self.base_env.close()
            self.base_env = None
