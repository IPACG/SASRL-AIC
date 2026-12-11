"""Run the default stage-aware controller without saving experiment artifacts."""
from pathlib import Path
import argparse
import importlib
import sys

import numpy as np
from energy_parameters import get_energy_parameters
from rl_gain_tuning import OnlineImpedanceStageTuningEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path,
                        help='Optional existing SAC checkpoint; otherwise use nominal gains.')
    parser.add_argument('--duration', type=float, default=7.0)
    parser.add_argument('--force-target', type=float, default=10.0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error('--duration must be finite and positive')
    if not np.isfinite(args.force_target) or args.force_target <= 0:
        parser.error('--force-target must be finite and positive')
    model = None
    if args.model_path is not None:
        if not args.model_path.is_file():
            parser.error(f'Model not found: {args.model_path}')
        from stable_baselines3 import SAC
        sys.modules.setdefault('rl_gain_tuning_stage2', importlib.import_module('rl_gain_tuning'))
        model = SAC.load(str(args.model_path), device='cpu')
    env = OnlineImpedanceStageTuningEnv(
        max_time=args.duration, fz=args.force_target, frame_skip=20,
        env_impl='reward_and_pinv', policy_action_mode='full_5d',
        reward_mode='pure_penalty', force_profile_mode='constant',
        surface_profile_mode='flat', stage_safety_enabled=True,
        env_overrides={**get_energy_parameters(), 'energy_regulation_enabled': True},
    )
    try:
        observation, _ = env.reset(seed=args.seed)
        terminated = truncated = False
        steps = 0
        while not (terminated or truncated):
            action = (model.predict(observation, deterministic=True)[0] if model is not None
                      else np.zeros(env.action_space.shape, dtype=np.float32))
            observation, _, terminated, truncated, _ = env.step(action)
            steps += 1
        print(f'Completed {steps} controller decisions; '
              f'policy={"SAC" if model is not None else "nominal gains"}.')
    finally:
        env.close()


if __name__ == '__main__':
    main()
