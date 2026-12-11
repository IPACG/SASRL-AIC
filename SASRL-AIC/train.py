from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import copy
import torch
from pathlib import Path
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from experiment_protocol import TRAINING_PROTOCOL, DEFAULT_SAFETY_RELAXATION, validate_training_summary

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load_local_stage_tuning_module():
    module_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rl_gain_tuning.py")
    spec = importlib.util.spec_from_file_location("rl_gain_tuning_stage2", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load staged tuning module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # Keep a stable alias so SB3 can deserialize custom policy classes
    # from checkpoints across training/evaluation scripts.
    sys.modules.setdefault("rl_gain_tuning_stage2", module)
    return module


_stage_tuning_module = _load_local_stage_tuning_module()
DEFAULT_ENV_IMPL = _stage_tuning_module.DEFAULT_ENV_IMPL
ENV_IMPL_CHOICES = _stage_tuning_module.ENV_IMPL_CHOICES
ENV_PROFILE_OVERRIDES = _stage_tuning_module.ENV_PROFILE_OVERRIDES
OnlineImpedanceStageTuningEnv = _stage_tuning_module.OnlineImpedanceStageTuningEnv
PURE_PENALTY_REWARD_MODE = _stage_tuning_module.PURE_PENALTY_REWARD_MODE
POLICY_ACTION_MODE_CHOICES = _stage_tuning_module.POLICY_ACTION_MODE_CHOICES
POLICY_ACTION_MODE_FULL_5D = _stage_tuning_module.POLICY_ACTION_MODE_FULL_5D
get_policy_action_dim = _stage_tuning_module.get_policy_action_dim
get_policy_action_names = _stage_tuning_module.get_policy_action_names
get_default_full5d_policy_action_template = _stage_tuning_module.get_default_full5d_policy_action_template
REWARD_MODE_CHOICES = _stage_tuning_module.REWARD_MODE_CHOICES
ZeroInitSACPolicy = _stage_tuning_module.ZeroInitSACPolicy


FIXED_FORCE_ACTION = np.array([0.0, 0.0, 0.0], dtype=np.float32)
MIN_RECOMMENDED_EPISODE_TIME_S = 7.0


class EpisodeMetricsCallback(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, float]] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        timesteps = self.num_timesteps
        for info in infos:
            if "episode_reward" in info:
                record = {"timesteps": float(timesteps)}
                for key, value in info.items():
                    if isinstance(value, (int, float, np.floating)):
                        record[key] = float(value)
                self.records.append(record)
        return True


class DeterministicBestModelCallback(BaseCallback):
    def __init__(
        self,
        *,
        eval_env_factory,
        eval_interval_timesteps: int,
        output_dir: str,
        checkpoint_interval_timesteps: int,
        patience_evals: int = 0,
    ) -> None:
        super().__init__()
        self.eval_env_factory = eval_env_factory
        self.eval_interval_timesteps = max(0, int(eval_interval_timesteps))
        self.output_dir = output_dir
        self.checkpoint_interval_timesteps = max(0, int(checkpoint_interval_timesteps))
        self.patience_evals = max(0, int(patience_evals))
        self.records: list[dict[str, float]] = []
        self.best_record: dict[str, float] = {}
        self.best_model_path = os.path.join(output_dir, "best_det_eval_model.zip")
        self.best_record_path = os.path.join(output_dir, "best_det_eval_record.json")
        self.metrics_csv_path = os.path.join(output_dir, "deterministic_eval_metrics.csv")
        self._eval_env = None
        self._last_eval_timestep = -1
        self._last_checkpoint_timestep = 0
        self._evals_since_improvement = 0

    def _init_eval_env(self):
        if self._eval_env is None:
            self._eval_env = self.eval_env_factory()
        return self._eval_env

    @staticmethod
    def _record_priority(record: dict[str, float]) -> tuple[float, float, float, float, float, float]:
        return (
            -float(record.get("transient_force_mae", float("inf"))),
            -float(record.get("max_force_undershoot", float("inf"))),
            -float(record.get("force_mae", float("inf"))),
            -float(record.get("force_steady_mae", float("inf"))),
            -float(record.get("settling_time_s", float("inf"))),
            float(record.get("episode_reward", float("-inf"))),
        )

    def _run_deterministic_eval(self) -> dict[str, float]:
        env = self._init_eval_env()
        obs, _ = env.reset()
        final_info: dict[str, float] = {}
        action_shape = env.action_space.shape

        while True:
            policy_action, _ = self.model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
            obs, _reward, done, truncated, info = env.step(np.asarray(policy_action, dtype=np.float32).reshape(action_shape))
            if done or truncated:
                final_info = {
                    key: float(value)
                    for key, value in info.items()
                    if isinstance(value, (int, float, np.floating))
                }
                break

        final_info["timesteps"] = float(self.num_timesteps)
        return final_info

    def _maybe_save_checkpoint(self) -> None:
        if self.checkpoint_interval_timesteps <= 0:
            return
        if self.num_timesteps - self._last_checkpoint_timestep < self.checkpoint_interval_timesteps:
            return
        checkpoint_name = f"checkpoint_{self.num_timesteps:07d}.zip"
        self.model.save(os.path.join(self.output_dir, checkpoint_name))
        self._last_checkpoint_timestep = self.num_timesteps

    def _maybe_run_eval(self, *, force: bool = False) -> None:
        if self.eval_interval_timesteps <= 0 and (not force):
            return
        if (not force) and self.num_timesteps - self._last_eval_timestep < self.eval_interval_timesteps:
            return

        record = self._run_deterministic_eval()
        self.records.append(record)
        self._last_eval_timestep = self.num_timesteps
        if not self.best_record or self._record_priority(record) > self._record_priority(self.best_record):
            self.best_record = dict(record)
            self._evals_since_improvement = 0
            self.model.save(self.best_model_path)
            with open(self.best_record_path, "w", encoding="utf-8") as f:
                json.dump(self.best_record, f, indent=2, ensure_ascii=False)
        else:
            self._evals_since_improvement += 1

    def _on_training_start(self) -> None:
        self._maybe_run_eval(force=True)

    def _on_step(self) -> bool:
        self._maybe_save_checkpoint()
        self._maybe_run_eval()
        if self.patience_evals > 0 and self._evals_since_improvement >= self.patience_evals:
            return False
        return True

    def _on_training_end(self) -> None:
        write_csv(self.records, self.metrics_csv_path)
        if self._eval_env is not None:
            self._eval_env.close()
            self._eval_env = None


def _smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values
    window = max(1, min(int(window), int(values.size)))
    if window % 2 == 0:
        window = max(1, window - 1)
    if window <= 1:
        return values.copy()
    pad_left = window // 2
    pad_right = window - 1 - pad_left
    kernel = np.ones(window, dtype=np.float64) / float(window)
    padded = np.pad(np.asarray(values, dtype=np.float64), (pad_left, pad_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _default_smoothing_window(num_points: int) -> int:
    if num_points <= 4:
        return 1
    window = min(15, max(5, num_points // 8))
    if window % 2 == 0:
        window += 1
    if window > num_points:
        window = num_points if num_points % 2 == 1 else num_points - 1
    return max(1, window)


def _series_summary_text(values: np.ndarray, *, lower_is_better: bool, unit: str = "") -> str:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "no finite data"

    span = min(10, max(3, finite.size // 5))
    first_mean = float(np.mean(finite[:span]))
    last_mean = float(np.mean(finite[-span:]))
    delta = last_mean - first_mean
    delta_display = f"{delta:+.3f}{unit}"
    direction = "improved" if (delta < 0.0 if lower_is_better else delta > 0.0) else "worse"
    return f"first{span}={first_mean:.3f}{unit}  last{span}={last_mean:.3f}{unit}  delta={delta_display} ({direction})"


def save_training_curve(
    records: list[dict[str, float]],
    output_path: str,
    *,
    title: str,
    learning_starts: int | None = None,
    policy_action_names: list[str] | tuple[str, ...] = ("kp_z", "kd_z"),
) -> None:
    if not records:
        return

    steps = np.asarray([row["timesteps"] for row in records], dtype=np.float64)
    rewards = np.asarray([row["episode_reward"] for row in records], dtype=np.float64)
    maes = np.asarray([row["force_mae"] for row in records], dtype=np.float64)
    transient_maes = np.asarray([row.get("transient_force_mae", np.nan) for row in records], dtype=np.float64)
    max_force_undershoot = np.asarray([row.get("max_force_undershoot", np.nan) for row in records], dtype=np.float64)
    policy_action_names = list(policy_action_names)
    action_series = [
        np.asarray([row.get(f"mean_action_{idx}", np.nan) for row in records], dtype=np.float64)
        for idx in range(len(policy_action_names))
    ]

    window = _default_smoothing_window(len(rewards))
    reward_smooth = _smooth_series(rewards, window)
    mae_smooth = _smooth_series(maes, window)
    transient_mae_smooth = _smooth_series(transient_maes, window)
    undershoot_smooth = _smooth_series(max_force_undershoot, window)
    action_smooth = [_smooth_series(series, window) for series in action_series]

    fig, axes = plt.subplots(5, 1, figsize=(10, 15), sharex=True)
    axes[0].plot(steps, rewards, color="tab:blue", alpha=0.25, label="Episode reward")
    axes[0].plot(steps, reward_smooth, color="tab:blue", linewidth=2, label="Smoothed")
    axes[0].set_ylabel("Reward")
    axes[0].set_title(_series_summary_text(rewards, lower_is_better=False))
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(steps, maes, color="tab:orange", alpha=0.25, label="Force MAE")
    axes[1].plot(steps, mae_smooth, color="tab:orange", linewidth=2, label="Smoothed")
    axes[1].set_ylabel("MAE (N)")
    axes[1].set_title(_series_summary_text(maes, lower_is_better=True, unit=" N"))
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(steps, transient_maes, color="tab:green", alpha=0.25, label="Transient force MAE")
    axes[2].plot(steps, transient_mae_smooth, color="tab:green", linewidth=2, label="Smoothed")
    axes[2].set_ylabel("Transient MAE (N)")
    axes[2].set_title(_series_summary_text(transient_maes, lower_is_better=True, unit=" N"))
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    axes[3].plot(steps, max_force_undershoot, color="tab:red", alpha=0.25, label="Max force undershoot")
    axes[3].plot(steps, undershoot_smooth, color="tab:red", linewidth=2, label="Smoothed")
    axes[3].set_ylabel("Undershoot (N)")
    axes[3].set_title(_series_summary_text(max_force_undershoot, lower_is_better=True, unit=" N"))
    axes[3].grid(True, alpha=0.3)
    axes[3].legend()

    action_colors = ["tab:purple", "tab:brown", "tab:pink", "tab:gray", "tab:cyan"]
    for idx, action_name in enumerate(policy_action_names):
        color = action_colors[idx % len(action_colors)]
        axes[4].plot(steps, action_series[idx], color=color, alpha=0.25, label=f"Mean {action_name} action")
        axes[4].plot(steps, action_smooth[idx], color=color, linewidth=2, label=f"{action_name} smoothed")
    axes[4].set_ylabel("Action")
    axes[4].set_xlabel("Training timesteps")
    axes[4].grid(True, alpha=0.3)
    axes[4].legend()

    if learning_starts is not None and learning_starts > 0:
        for ax in axes:
            ax.axvline(float(learning_starts), color="0.35", linestyle="--", linewidth=1.0, alpha=0.8)
        axes[0].text(
            float(learning_starts),
            axes[0].get_ylim()[1],
            " learning starts",
            color="0.35",
            ha="left",
            va="top",
        )

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_sac_hyperparameters(total_timesteps: int) -> dict[str, object]:
    total_timesteps = max(1, int(total_timesteps))
    small_budget = total_timesteps <= 30000
    medium_budget = total_timesteps <= 100000

    if small_budget:
        learning_rate = 3e-4
        gradient_steps = 4
        ent_coef = "auto_0.2"
        batch_size = 64
        tau = 0.02
        buffer_size = min(max(10000, total_timesteps * 5), 150000)
        learning_starts = min(max(100, total_timesteps // 20), 1000)
    elif medium_budget:
        learning_rate = 2.5e-4
        gradient_steps = 2
        ent_coef = "auto_0.2"
        batch_size = 96
        tau = 0.02
        buffer_size = min(max(50000, total_timesteps * 3), 250000)
        learning_starts = min(max(500, total_timesteps // 50), 1500)
    else:
        learning_rate = 2.5e-4
        gradient_steps = 2
        ent_coef = "auto_0.2"
        batch_size = 96
        tau = 0.02
        buffer_size = 250000
        learning_starts = 1000

    return {
        "learning_rate": learning_rate,
        "buffer_size": buffer_size,
        "learning_starts": learning_starts,
        "batch_size": batch_size,
        "tau": tau,
        "gamma": 0.99,
        "train_freq": 1,
        "gradient_steps": gradient_steps,
        "ent_coef": ent_coef,
        "policy_kwargs": dict(net_arch=[128, 128]),
    }


def apply_stability_overrides(
    sac_hyperparameters: dict[str, object],
    *,
    total_timesteps: int,
    reward_mode: str,
    policy_action_mode: str,
) -> dict[str, object]:
    params = dict(sac_hyperparameters)
    if reward_mode != PURE_PENALTY_REWARD_MODE or policy_action_mode != POLICY_ACTION_MODE_FULL_5D:
        return params

    params.update(
        {
            "learning_rate": 1.0e-4,
            "batch_size": 128,
            "tau": 0.01,
            "gradient_steps": 1,
            "ent_coef": "auto_0.02",
            "learning_starts": max(int(params["learning_starts"]), 700),
            "policy_kwargs": dict(net_arch=[128, 128], log_std_init=-5.0),
        }
    )
    if total_timesteps >= 10000:
        params["learning_rate"] = 1.5e-4
        params["learning_starts"] = max(int(params["learning_starts"]), 1000)
    return params


def write_csv(records: list[dict[str, float]], csv_path: str) -> None:
    if not records:
        return
    fieldnames = sorted({key for row in records for key in row.keys()})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train online SAC for impedance-gain tuning during the line task. "
            "The default setup now uses pure-penalty reward and full 5D gain tuning."
        )
    )
    parser.add_argument("--total-timesteps", type=int, default=300000, help="Number of SAC environment steps. For SAC contact-rich tasks, 100k+ steps is recommended.")
    parser.add_argument(
        "--episode-time",
        type=float,
        default=7.0,
        help=(
            "Seconds per training episode. The default matches the full nominal evaluation horizon so "
            "the pure-penalty return covers pre-contact, contact transient, and steady-state tracking."
        ),
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=20,
        help="Number of MuJoCo control steps executed per RL action. Lower values speed up training at the cost of denser policy queries.",
    )
    parser.add_argument("--output-dir", type=str, default=os.path.join("results_rl", "train_online_impedance2d_staged"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="Optional independent serial seeds; timesteps are per seed.")
    parser.add_argument("--safety-relaxation", type=float, default=DEFAULT_SAFETY_RELAXATION)
    parser.add_argument("--disable-domain-randomization", action="store_true")
    parser.add_argument("--stiffness-range", type=float, nargs=2, default=[1500.0, 4000.0])
    parser.add_argument("--force-range", type=float, nargs=2, default=[5.0, 12.0])
    parser.add_argument("--force-noise-std", type=float, default=0.05)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument(
        "--surface-profile-mode",
        type=str,
        default="flat",
        choices=["flat", "curved", "stiffness_gradient", "composite"],
        help="Contact surface profile used during training.",
    )
    parser.add_argument(
        "--env-profile",
        type=str,
        default="original_reference",
        choices=sorted(ENV_PROFILE_OVERRIDES.keys()),
        help="Environment preset used during training. Default matches the fixed baseline environment for fair comparison.",
    )
    parser.add_argument(
        "--controller-mode",
        type=str,
        default="gufic",
        choices=["gufic", "simplified"],
        help="Underlying impedance controller implementation used during training.",
    )
    parser.add_argument("--force-target", type=float, default=10.0, help="Desired normal force magnitude in newtons.")
    parser.add_argument("--surface-curvature", type=float, default=None, help="Override curved/composite surface curvature.")
    parser.add_argument("--stiffness-amp", type=float, default=None, help="Override stiffness-gradient amplitude.")
    parser.add_argument("--surface-wavelength", type=float, default=None, help="Override surface disturbance wavelength.")
    parser.add_argument("--surface-force-scale", type=float, default=None, help="Override curved/composite force scale.")
    parser.add_argument(
        "--policy-action-mode",
        type=str,
        default=POLICY_ACTION_MODE_FULL_5D,
        choices=POLICY_ACTION_MODE_CHOICES,
        help="Policy action parameterization. Default exposes all five gain dimensions to SAC.",
    )
    parser.add_argument(
        "--env-impl",
        type=str,
        default=DEFAULT_ENV_IMPL,
        choices=ENV_IMPL_CHOICES,
        help="Local RobotEnv implementation file to use.",
    )
    parser.add_argument(
        "--reward-mode",
        type=str,
        default=PURE_PENALTY_REWARD_MODE,
        choices=REWARD_MODE_CHOICES,
        help="Reward shaping mode used by the staged wrapper. Default keeps the reward as a pure penalty.",
    )
    parser.add_argument(
        "--resume-model-path",
        type=str,
        default=None,
        help="Optional SAC checkpoint to continue training from.",
    )
    parser.add_argument(
        "--det-eval-interval",
        type=int,
        default=1000,
        help="Run one deterministic staged-policy evaluation every N training timesteps and save the best checkpoint.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=5000,
        help="Save one periodic training checkpoint every N timesteps. Set <=0 to disable.",
    )
    parser.add_argument(
        "--early-stop-patience-evals",
        type=int,
        default=4,
        help="Stop training after this many deterministic evals without improvement. Set <=0 to disable.",
    )
    return parser.parse_args()


def build_objective_alignment_warning(args: argparse.Namespace) -> str | None:
    if args.reward_mode != PURE_PENALTY_REWARD_MODE:
        return None
    if args.episode_time >= MIN_RECOMMENDED_EPISODE_TIME_S:
        return None
    return (
        f"episode_time={args.episode_time:.2f}s is shorter than the recommended "
        f"{MIN_RECOMMENDED_EPISODE_TIME_S:.1f}s pure-penalty horizon, so the episode may end "
        "before the contact transient has fully settled."
    )


def resolve_policy_action_template(policy_action_mode: str) -> np.ndarray | None:
    if policy_action_mode == POLICY_ACTION_MODE_FULL_5D:
        return get_default_full5d_policy_action_template().astype(np.float32)
    return None


def build_surface_profile_config(args: argparse.Namespace) -> dict[str, float] | None:
    config = {}
    if args.surface_curvature is not None:
        config["curvature"] = args.surface_curvature
    if args.stiffness_amp is not None:
        config["stiffness_ratio_amp"] = args.stiffness_amp
    if args.surface_wavelength is not None:
        config["wavelength"] = args.surface_wavelength
    if args.surface_force_scale is not None:
        config["force_scale"] = args.surface_force_scale
    return config or None


def run_training(args):
    torch.set_num_threads(args.torch_threads)
    if not 1 <= args.safety_relaxation <= 3:
        raise ValueError("safety_relaxation must be within [1, 3]")
    if args.force_noise_std < 0:
        raise ValueError("force noise standard deviation must be nonnegative")
    for low, high in (args.stiffness_range, args.force_range):
        if low <= 0 or low > high:
            raise ValueError("randomization bounds must be positive and ordered")
    domain_randomization = None if args.disable_domain_randomization else {
        "stiffness_range": args.stiffness_range,
        "force_range": args.force_range,
        "force_noise_std": args.force_noise_std,
        "single_change_probability": 0.5,
    }
    os.makedirs(args.output_dir, exist_ok=True)
    env_overrides = copy.deepcopy(ENV_PROFILE_OVERRIDES[args.env_profile] or {})
    # The shared actor is pretrained without either deployment shield.
    env_overrides["energy_regulation_enabled"] = False
    surface_profile_config = build_surface_profile_config(args)
    sac_hyperparameters = apply_stability_overrides(
        build_sac_hyperparameters(args.total_timesteps),
        total_timesteps=args.total_timesteps,
        reward_mode=args.reward_mode,
        policy_action_mode=args.policy_action_mode,
    )
    policy_action_template = resolve_policy_action_template(args.policy_action_mode)
    objective_alignment_warning = build_objective_alignment_warning(args)
    training_force_profile_config = {
        "ramp_start": min(2.0, 0.3 * args.episode_time),
        "ramp_duration": min(1.0, max(0.25, 0.2 * args.episode_time)),
        "ramp_delta": 0.0,
    }
    if objective_alignment_warning:
        print(f"[warning] {objective_alignment_warning}")

    env = Monitor(
        OnlineImpedanceStageTuningEnv(
            max_time=args.episode_time,
            fz=args.force_target,
            force_profile_mode="time_varying",
            force_profile_config=training_force_profile_config,
            surface_profile_mode=args.surface_profile_mode,
            surface_profile_config=surface_profile_config,
            randomized_start=False,
            mode=args.controller_mode,
            fixed_force_action=FIXED_FORCE_ACTION,
            env_overrides=env_overrides,
            env_impl=args.env_impl,
            frame_skip=args.frame_skip,
            env_verbose=False,
            reward_mode=args.reward_mode,
            policy_action_mode=args.policy_action_mode,
            policy_action_template=policy_action_template,
            domain_randomization=domain_randomization,
            stage_safety_enabled=False,
            safety_relaxation=args.safety_relaxation,
        )
    )
    callback = EpisodeMetricsCallback()

    def make_det_eval_env():
        return OnlineImpedanceStageTuningEnv(
            max_time=args.episode_time,
            fz=args.force_target,
            force_profile_mode="time_varying",
            force_profile_config=training_force_profile_config,
            surface_profile_mode=args.surface_profile_mode,
            surface_profile_config=surface_profile_config,
            randomized_start=False,
            mode=args.controller_mode,
            fixed_force_action=FIXED_FORCE_ACTION,
            env_overrides=env_overrides,
            env_impl=args.env_impl,
            frame_skip=args.frame_skip,
            env_verbose=False,
            reward_mode=args.reward_mode,
            policy_action_mode=args.policy_action_mode,
            policy_action_template=policy_action_template,
            stage_safety_enabled=False,
            safety_relaxation=args.safety_relaxation,
        )

    best_model_callback = DeterministicBestModelCallback(
        eval_env_factory=make_det_eval_env,
        eval_interval_timesteps=args.det_eval_interval,
        output_dir=args.output_dir,
        checkpoint_interval_timesteps=args.checkpoint_interval,
        patience_evals=args.early_stop_patience_evals,
    )
    callback_list = CallbackList([callback, best_model_callback])

    if args.resume_model_path:
        summary_path = Path(args.resume_model_path).resolve().parent / "training_summary.json"
        if not summary_path.is_file():
            raise ValueError("Resuming requires the adjacent training_summary.json.")
        validate_training_summary(json.loads(summary_path.read_text(encoding="utf-8")), args.safety_relaxation)
        model = SAC.load(args.resume_model_path, env=env, seed=args.seed)
        model.verbose = 1
    else:
        model = SAC(
            ZeroInitSACPolicy,
            env,
            **sac_hyperparameters,
            verbose=1,
            seed=args.seed,
        )

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callback_list,
        progress_bar=False,
        reset_num_timesteps=args.resume_model_path is None,
    )

    model_path = os.path.join(args.output_dir, "sac_online_impedance2d_staged_tuner.zip")
    model.save(model_path)

    records = callback.records
    csv_path = os.path.join(args.output_dir, "training_metrics.csv")
    write_csv(records, csv_path)
    training_curve_path = os.path.join(args.output_dir, "training_curve.png")
    det_curve_path = os.path.join(args.output_dir, "deterministic_eval_curve.png")
    save_training_curve(
        records,
        training_curve_path,
        title="Staged online 2D impedance RL training metrics",
        learning_starts=int(sac_hyperparameters["learning_starts"]) if not args.resume_model_path else None,
        policy_action_names=list(get_policy_action_names(args.policy_action_mode)),
    )
    save_training_curve(
        best_model_callback.records,
        det_curve_path,
        title="Deterministic staged-policy evaluation during training",
        policy_action_names=list(get_policy_action_names(args.policy_action_mode)),
    )

    best = max(records, key=lambda row: row["episode_reward"]) if records else {}
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "total_timesteps": args.total_timesteps,
        "episode_time": args.episode_time,
        "force_target": args.force_target,
        "frame_skip": args.frame_skip,
        "seed": args.seed,
        "actual_timesteps": int(model.num_timesteps),
        "training_protocol": TRAINING_PROTOCOL,
        "stage_safety_enabled": False,
        "energy_regulation_enabled": False,
        "safety_relaxation": args.safety_relaxation,
        "domain_randomization": domain_randomization,
        "domain_history": env.unwrapped.domain_history,
        "force_profile_config": {"ramp_start": min(2.0, 0.3 * args.episode_time),
                                 "ramp_duration": min(1.0, max(0.25, 0.2 * args.episode_time))},
        "resume_model_path": args.resume_model_path,
        "sac_hyperparameters": sac_hyperparameters,
        "policy_class": "ZeroInitSACPolicy",
        "env_profile": args.env_profile,
        "controller_mode": args.controller_mode,
        "surface_profile_mode": args.surface_profile_mode,
        "env_impl": args.env_impl,
        "reward_mode": args.reward_mode,
        "policy_action_mode": args.policy_action_mode,
        "policy_action_dim": get_policy_action_dim(args.policy_action_mode),
        "policy_action_names": list(get_policy_action_names(args.policy_action_mode)),
        "policy_action_template": policy_action_template.tolist() if policy_action_template is not None else None,
        "surface_profile_config": surface_profile_config,
        "objective_alignment_warning": objective_alignment_warning,
        "fixed_force_action": FIXED_FORCE_ACTION.tolist(),
        "det_eval_interval": args.det_eval_interval,
        "checkpoint_interval": args.checkpoint_interval,
        "early_stop_patience_evals": args.early_stop_patience_evals,
        "records": len(records),
        "best_record": best,
        "best_deterministic_eval_record": best_model_callback.best_record,
        "diagnostics_note": (
            "The main curves emphasize reward, force MAE, transient force MAE, "
            "max force undershoot, and mean kp_z/kd_z actions. "
            "The default staged wrapper now uses pure-penalty reward aggregation, "
            "so an upward reward trend corresponds directly to lower error penalties "
            "and a return closer to zero. "
            "The default policy action mode now exposes all five gain dimensions, "
            "removing the old 2D bottleneck that kept force-related errors from improving. "
            "contact_shock_penalty is logged as an episode peak and can stay nearly constant "
            "under a fixed contact template, so it is omitted from the main curve. "
            "Smoothed curves now use edge-padded moving averages to avoid the false start/end cliffs "
            "created by zero padding, and the learning_starts boundary is marked on the training plot."
        ),
        "artifacts": {
            "model": model_path,
            "training_metrics_csv": csv_path,
            "training_curve_png": training_curve_path,
            "deterministic_eval_curve_png": det_curve_path if best_model_callback.records else None,
            "best_det_eval_model": best_model_callback.best_model_path if best_model_callback.best_record else None,
            "best_det_eval_record_json": best_model_callback.best_record_path if best_model_callback.best_record else None,
            "deterministic_eval_metrics_csv": best_model_callback.metrics_csv_path if best_model_callback.records else None,
        },
    }
    with open(os.path.join(args.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    env.close()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    args = parse_args()
    if not args.seeds:
        run_training(args)
        return
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must be unique")
    summaries = []
    for seed in args.seeds:
        child = copy.copy(args)
        child.seed = seed
        child.output_dir = os.path.join(args.output_dir, f"seed_{seed}")
        summaries.append(run_training(child))
    records = [item["best_deterministic_eval_record"] for item in summaries]
    keys = sorted(set.intersection(*(set(record) for record in records))) if records else []
    stats = {key: {"mean": float(np.mean([record[key] for record in records])),
                   "std": float(np.std([record[key] for record in records], ddof=1)) if len(records) > 1 else 0.0}
             for key in keys}
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    payload = {"seeds": args.seeds, "timesteps_per_seed": args.total_timesteps,
               "training_protocol": TRAINING_PROTOCOL, "metrics_mean_std": stats,
               "runs": [summary["artifacts"]["model"] for summary in summaries]}
    Path(args.output_dir, "multiseed_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_csv([{"metric": key, **value} for key, value in stats.items()],
              os.path.join(args.output_dir, "multiseed_metrics.csv"))


if __name__ == "__main__":
    main()
