# import mujoco

import mujoco
import mujoco.viewer
import numpy as np
import sympy as sp
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import time, csv, os, copy
try:
    import gymnasium as gym
    from gymnasium import spaces

except ImportError:
    import gym
    from gym import spaces

import pickle

# import matplotlib.pyplot as plt
from gufic_env.utils.robot_state import RobotState
from gufic_env.utils.mujoco import set_state, set_body_pose_rotm
from gufic_env.utils.misc_func import *
from gain_mapping import map_gain_action
from energy_parameters import get_energy_parameters

import matplotlib.pyplot as plt


_ARRAY_BACKEND = os.environ.get("GUFIC_ARRAY_BACKEND", "numpy").strip().lower()

if _ARRAY_BACKEND == "cupy":
    import cupy as cp
else:
    class _NumpyCompat:
        ndarray = np.ndarray
        float32 = np.float32
        float64 = np.float64
        int32 = np.int32
        int64 = np.int64
        pi = np.pi
        random = np.random
        linalg = np.linalg

        @staticmethod
        def asarray(array, dtype=None):
            return np.asarray(array, dtype=dtype)

        @staticmethod
        def asnumpy(array):
            return np.asarray(array)

        def __getattr__(self, name):
            return getattr(np, name)

    cp = _NumpyCompat()


def _as_cp(array, dtype=None):
    arr = cp.asarray(array)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def _as_np(array, dtype=None):
    arr = cp.asnumpy(array) if isinstance(array, cp.ndarray) else np.asarray(array)
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return arr


def _to_float(value):
    return float(cp.asnumpy(cp.asarray(value)).reshape(()))


def update_normal_energy_tank(
    energy, force_z, velocity_z, dt, energy_min, energy_max, smoothing_width, beta_min,
    damping_dissipation_power: float = 0.0, damping_recovery_ratio: float = 1.0,
):
    """Advance a bounded tank using paired active power and recovered damping.

    ``force_z`` is the active force component actually scaled by the returned
    pre-update beta. Positive force*velocity draws energy from the tank.
    """
    if not all(math.isfinite(x) for x in (
        energy, force_z, velocity_z, dt, energy_min, energy_max, smoothing_width,
        beta_min, damping_dissipation_power, damping_recovery_ratio,
    )):
        raise ValueError("Normal energy tank inputs must be finite.")
    if not (0.0 <= energy_min < energy_max and dt > 0.0 and smoothing_width > 0.0
            and 0.0 < beta_min <= 1.0 and damping_dissipation_power >= 0.0
            and 0.0 < damping_recovery_ratio <= 1.0):
        raise ValueError("Invalid normal energy tank bounds or scaling parameters.")
    if not energy_min <= energy <= energy_max:
        raise ValueError("Normal energy tank state is outside its configured bounds.")

    phase = min(1.0, max(0.0, (energy - energy_min) / smoothing_width))
    beta = beta_min + (1.0 - beta_min) * 0.5 * (1.0 - math.cos(math.pi * phase))
    power = force_z * velocity_z
    next_energy = min(energy_max, max(
        energy_min,
        energy + damping_recovery_ratio * damping_dissipation_power * dt - beta * power * dt,
    ))
    return next_energy, beta, power


def scale_active_normal_force(force_feedforward_z, active_force_z, beta):
    """Preserve passive/reference channels and scale only active force feedback."""
    if not all(math.isfinite(value) for value in (force_feedforward_z, active_force_z, beta)):
        raise ValueError("Normal-force scaling inputs must be finite.")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("The normal-force scaling factor must lie in [0, 1].")
    return float(force_feedforward_z + beta * active_force_z)


def hat_map(vec):
    v = cp.asarray(vec, dtype=cp.float64).reshape(3,)

    M = cp.zeros((3, 3), dtype=cp.float64)

    M[0, 1] = -v[2]
    M[0, 2] =  v[1]
    M[1, 0] =  v[2]
    M[1, 2] = -v[0]
    M[2, 0] = -v[1]
    M[2, 1] =  v[0]

    return M


def vee_map(mat):
    mat = _as_cp(mat, dtype=cp.float64).reshape(3, 3)
    return cp.array([mat[2, 1], mat[0, 2], mat[1, 0]], dtype=cp.float64)


def adjoint_g_ed(g):
    g = _as_cp(g, dtype=cp.float64).reshape(4, 4)
    R = g[:3, :3]
    p = g[:3, 3]
    p_hat = hat_map(p)
    adj = cp.zeros((6, 6), dtype=cp.float64)
    adj[:3, :3] = R
    adj[:3, 3:] = p_hat @ R
    adj[3:, 3:] = R
    return adj


def se3_exp_map(twist, dt):
    twist_arr = _as_cp(twist, dtype=cp.float64)
    if twist_arr.shape == (4, 4):
        v = twist_arr[:3, 3]
        w = vee_map(twist_arr[:3, :3])
    else:
        twist_arr = twist_arr.reshape(-1)
        if twist_arr.size != 6:
            raise ValueError("se3_exp_map expects a 6D twist vector or a 4x4 se(3) matrix.")
        v = twist_arr[:3]
        w = twist_arr[3:]

    omega_hat = hat_map(w)
    omega_hat_sq = omega_hat @ omega_hat
    omega_norm = _to_float(cp.linalg.norm(w))

    transform = cp.eye(4, dtype=cp.float64)
    if omega_norm < 1e-9:
        rot = cp.eye(3, dtype=cp.float64) + omega_hat * dt + 0.5 * omega_hat_sq * (dt ** 2)
        jac = cp.eye(3, dtype=cp.float64) * dt + 0.5 * omega_hat * (dt ** 2) + (omega_hat_sq * (dt ** 3)) / 6.0
    else:
        theta = omega_norm * dt
        sin_theta = cp.sin(theta)
        cos_theta = cp.cos(theta)
        omega_norm_sq = omega_norm ** 2
        omega_norm_cu = omega_norm_sq * omega_norm

        rot = (
            cp.eye(3, dtype=cp.float64)
            + (sin_theta / omega_norm) * omega_hat
            + ((1.0 - cos_theta) / omega_norm_sq) * omega_hat_sq
        )
        jac = (
            cp.eye(3, dtype=cp.float64) * dt
            + ((1.0 - cos_theta) / omega_norm_sq) * omega_hat
            + ((theta - sin_theta) / omega_norm_cu) * omega_hat_sq
        )

    transform[:3, :3] = rot
    transform[:3, 3] = jac @ v
    return transform


class RobotEnv:
    def __init__(self, robot_name='indy7', max_time=7, show_viewer=False, fz=10, observables=None,
                 fix_camera=False, randomized_start=False, inertia_shaping=False, mode=1,
                 virtual_wall_enabled=False,
                 pre_contact_slow_enabled=False,
                 energy_regulation_enabled=True,
                 force_profile_mode='time_varying', force_profile_config=None,
                 surface_profile_mode='flat', surface_profile_config=None,
                 frame_skip=50, verbose=None, environment_stiffness=None,
                 force_sensor_noise_std=0.0):

        self.robot_name = robot_name
        # 使用直线轨迹任务，与 env_gufic_velocity_field.py 中的设置保持一致
        self.task = 'line'  # Fixed task 任务
        self.randomized_start = randomized_start
        self.inertia_shaping = inertia_shaping
        self.mode = mode  # 'gufic' or 'simplified'
        self.energy_regulation_enabled = bool(energy_regulation_enabled)
        self.environment_stiffness = environment_stiffness
        self.force_sensor_noise_std = float(force_sensor_noise_std)
        self.rng = np.random.default_rng()

        if observables is not None:
            self.observables = observables
        else:
            self.observables = ['p', 'pd', 'R', 'Rd', 'E_tank', 'Fe', 'Fe_raw',
                                'Fd', 'Psi', 'rho', 'activation_force']

        self.fz = fz
        self.force_profile_mode = force_profile_mode
        self.force_profile_config = force_profile_config.copy() if force_profile_config else {}
        self.force_profile_config.setdefault('ramp_start', min(2.0, 0.3 * max_time))
        self.force_profile_config.setdefault('ramp_duration', 3.0)
        self.force_profile_config.setdefault('ramp_delta', 3.0)
        self.force_profile_config.setdefault('rapid_step_times', [0.0, 1.0, 2.0, 3.0])
        self.force_profile_config.setdefault('rapid_step_forces', [0.0, self.fz, 0.3 * self.fz, self.fz])
        self.surface_profile_mode = surface_profile_mode
        self.surface_profile_config = surface_profile_config.copy() if surface_profile_config else {}
        self.surface_profile_config.setdefault('curvature', 0.12)
        self.surface_profile_config.setdefault('stiffness_ratio_amp', 0.22)
        self.surface_profile_config.setdefault('wavelength', 0.11)
        self.surface_profile_config.setdefault('force_scale', 3000.0)
        self.surface_profile_config.setdefault('height_scale', 0.0005)
        self.surface_profile_config.setdefault('phase_bias', 0.0)
        self.fix_camera = fix_camera

        self.verbose = show_viewer if verbose is None else bool(verbose)
        if self.verbose:
            print('==============================================')
            print('USING GEOMETRIC UNIFED FORCE IMPEDANCE CONTROL')
            print('TASK: LINE')
            print('==============================================')

        self.p_plate = cp.array([0.50, 0.00, 0.11], dtype=cp.float64)
        self.R_plate = cp.array([[0, 1, 0],
                                 [1, 0, 0],
                                 [0, 0, -1]], dtype=cp.float64)

        self.z_init_offset = -0.1

        self.pd_t, self.Rd_t, self.dpd_t, self.dRd_t, self.ddpd_t, self.ddRd_t = initialize_trajectory(task=self.task)

        self.show_viewer = show_viewer
        self.load_xml()
        self.init_pause = 2.0 if self.show_viewer else 0.0

        self.robot_state = RobotState(self.model, self.data, "end_effector", self.robot_name)

        self.dt = self.model.opt.timestep
        self.max_iter = int(max_time / self.dt)

        self.iter = 0

        self.Fe = cp.zeros((6, 1), dtype=cp.float64)

        Kp, KR, Kd, self.kp_force, self.kd_force, self.ki_force, self.zeta = set_gains(
            controller='GUFIC', task=self.task)
        self.Kp = _as_cp(Kp, dtype=cp.float64)
        self.KR = _as_cp(KR, dtype=cp.float64)
        self.Kd = _as_cp(Kd, dtype=cp.float64)
        self.default_Kp = self.Kp.copy()
        self.default_KR = self.KR.copy()
        self.default_Kd = self.Kd.copy()
        self.default_kp_force = float(self.kp_force)
        self.default_kd_force = float(self.kd_force)
        self.default_ki_force = float(self.ki_force)
        self.default_kp_z = _to_float(self.default_Kp[2, 2])
        self.default_kd_z = _to_float(self.default_Kd[2, 2])
        self.prev_force_z = 0.0
        self.prev_action = cp.zeros((5,), dtype=cp.float32)
        self.contact_made = False
        self.contact_start_iter = None
        self.safety_stage_start_iter = None
        self.previous_desired_force = None
        self.target_force_step_count = 0
        self.target_force_step_log = []

        self.int_sat = 50

        ## For the force tracking
        self.e_force_prev = cp.zeros((6, 1), dtype=cp.float64)
        self.int_force_prev = cp.zeros((6, 1), dtype=cp.float64)

        self.d_max = 0.03
        self.eR_norm_max = 0.05

        ####### 单轴能量调节参数
        for name, value in get_energy_parameters().items():
            setattr(self, name, value)
        self.E_tank = self.E_tank_init  # 当前能量
        self.beta_mode = 'ratio'  # 'ratio' 或 'tanh' - 调制因子计算方式
        self.ev_prev = None  # 用于存储上一时刻的速度误差（简化模式用）

        ####### 虚拟力墙参数
        self.virtual_wall_enabled = virtual_wall_enabled  # 虚拟力墙开关
        self.pre_contact_slow_enabled = pre_contact_slow_enabled  # 预接触减速开关
        self.virtual_wall_distance = 0.05  # 虚拟力墙激活距离 (m)
        self.virtual_wall_k = 1000.0  # 虚拟弹簧刚度 (N/m)
        self.virtual_wall_d = 200.0  # 虚拟阻尼系数 (N·s/m)
        self.contact_force_threshold = 5.0  # 接触力阈值 (N) - 超过此值认为已接触
        # 预接触减速：靠近桌面时按距离缩放末端向下速度
        self.virtual_wall_d0 = self.virtual_wall_distance
        self.virtual_wall_d1 = 0.75 * self.virtual_wall_distance
        self.virtual_wall_d2 = 0.2 * self.virtual_wall_distance
        if self.virtual_wall_d2 >= self.virtual_wall_d1:
            self.virtual_wall_d2 = 0.5 * self.virtual_wall_d1
        self.pre_contact_min_speed_scale = 0.2
        # baseline 恢复为原始机制：不再默认叠加后续加入的接触瞬态补偿和稳态扰动
        self.transient_damping_boost = 0.0
        self.transient_damping_duration = 0.0
        self.force_integral_delay = 0.0
        self.steady_ripple_enabled = False
        self.steady_ripple_start_delay = 0.85
        self.steady_ripple_ramp_duration = 0.80
        self.steady_ripple_amp = 0.16
        self.steady_ripple_hf_amp = 0.06
        self.steady_ripple_freq = 0.90
        self.steady_ripple_hf_freq = 4.50
        self.steady_ripple_y_gain = 4.0
        self.surface_force_bias_limit = 4.5
        self.reward_weights = {
            "force_error": 5.0,
            "z_error": 1.0,
            "force_step": 0.4,
            "contact_shock": 4.0,
            "contact_overshoot": 3.0,
            "transient_force_error": 2.5,
            "transient_undershoot": 5.0,
            "settling_error": 2.0,
            "action_l2": 0.02,
            "action_delta": 0.02,
        }
        self.transient_reward_window = 1.20
        self.contact_overshoot_window = 1.20
        self.transient_force_tolerance = 0.50
        self.settling_error_band = 0.50
        self.settling_reward_grace = 0.20

        ####### 日志缓存（方便调试）
        self.Ff_list = []
        self.Vb_list = []
        self.Ff_activation = []
        self.rho_list = []
        self.Fd_star_list = []
        self.power = 0.0
        self.damping_dissipation_power = 0.0
        self.damping_recovered_power = 0.0
        self.energy_lower_clip_correction = 0.0
        self.energy_upper_discarded = 0.0
        self.normal_energy_trace = []
        self.energy = float(self.E_tank)
        self.scaling_beta = 1.0
        self.rho = cp.ones((6, 1), dtype=cp.float64)
        self.frame_skip = max(1, int(frame_skip))
        self._cached_reset_key = None
        self._cached_reset_qpos = None
        self._reset_runtime_cache()

        # 在所有属性初始化完成后再调用reset
        self.reset()

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(5,),
            dtype=np.float32,
        )
        obs_dim = 18
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

    def _reset_runtime_cache(self):
        self._state_cache_key = None
        self._pose_cache = None
        self._ft_cache = {}
        self._ft_raw_cache = {}

    def _invalidate_runtime_cache(self):
        self._state_cache_key = None
        self._pose_cache = None
        self._ft_cache.clear()
        self._ft_raw_cache.clear()

    def _current_state_cache_key(self):
        return self.iter, float(self.data.time)

    def load_xml(self):
        # Allow an ASCII alias (or another resource root) for MuJoCo on Windows.
        # Some MuJoCo builds cannot open XML/mesh paths containing non-ASCII
        # characters even though Python can access the same files.
        base_dir = os.environ.get("MUJOCO_MODEL_ROOT", os.path.dirname(__file__))
        if self.robot_name == 'ur5e':
            raise NotImplementedError

        elif self.robot_name == 'indy7':
            model_path = os.path.join(base_dir, 'mujoco_models', 'Indy7_wiping.xml')

        elif self.robot_name == 'panda':
            raise NotImplementedError

        else:
            raise NotImplementedError

        if self.environment_stiffness is None:
            self.model = mujoco.MjModel.from_xml_path(model_path)
        else:
            source = Path(model_path)
            xml = ET.parse(source).getroot()
            for node in xml.findall("asset/*[@file]"):
                node.set("file", str((source.parent / node.attrib["file"]).resolve()))
            plate = xml.find("worldbody/body[@name='hole']")
            if plate is None:
                raise ValueError("Training stiffness randomization requires the 'hole' support body.")
            plate.set("gravcomp", "1")
            ET.SubElement(plate, "inertial", pos="0 0 0", mass="1", diaginertia="0.01 0.01 0.01")
            ET.SubElement(plate, "joint", name="training_environment_z_spring", type="slide",
                          axis="0 0 1", stiffness=str(float(self.environment_stiffness)), damping="80",
                          armature="0", frictionloss="0", limited="false", springref="0")
            self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
            self.environment_spring_joint = self.model.joint("training_environment_z_spring").id

        # 创建模拟环境
        self.data = mujoco.MjData(self.model)

        # 启动 Viewer
        if self.show_viewer:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            if self.fix_camera:
                self.viewer.cam.fixedcamid = 0  # 使用预定义相机（如果在XML中有的话）
                self.viewer.cam.trackbodyid = -1  # 禁用跟踪任何物体
                # 或者手动设置自由相机视角：
                self.viewer.cam.lookat = np.array([0.5, 0.0, 0.3])  # 场景的中心点
                self.viewer.cam.distance = 1.5  # 离中心点的距离
                self.viewer.cam.azimuth = 180  # 水平角度
                self.viewer.cam.elevation = -20  # 垂直角度
        else:
            self.viewer = None

    def reset(self, angle_prefix=None):
        self.iter = 0
        self.Kp = self.default_Kp.copy()
        self.KR = self.default_KR.copy()
        self.Kd = self.default_Kd.copy()
        self.kp_force = float(self.default_kp_force)
        self.kd_force = float(self.default_kd_force)
        self.ki_force = float(self.default_ki_force)
        self.Kp[2, 2] = float(self.default_kp_z)
        self.Kd[2, 2] = float(self.default_kd_z)
        self.prev_force_z = 0.0
        self.prev_action = cp.zeros((5,), dtype=cp.float32)
        self.contact_made = False
        self.contact_start_iter = None
        self.safety_stage_start_iter = None
        self.previous_desired_force = None
        self.target_force_step_count = 0
        self.target_force_step_log = []
        self.e_force_prev = cp.zeros((6, 1), dtype=cp.float64)
        self.int_force_prev = cp.zeros((6, 1), dtype=cp.float64)
        self.Ff_list = []
        self.Vb_list = []
        self.Ff_activation = []
        self.rho_list = []
        self.Fd_star_list = []
        self.power = 0.0
        self.damping_dissipation_power = 0.0
        self.damping_recovered_power = 0.0
        self.energy_lower_clip_correction = 0.0
        self.energy_upper_discarded = 0.0
        self.normal_energy_trace = []
        self.E_tank = float(self.E_tank_init)
        self.energy = float(self.E_tank)
        self.scaling_beta = 1.0
        self.rho = cp.ones((6, 1), dtype=cp.float64)
        self.robot_state.reset_filter_state()
        self._reset_runtime_cache()

        pd = _as_cp(self.pd_t(0), dtype=cp.float64)
        Rd = _as_cp(self.Rd_t(0), dtype=cp.float64)

        if self.randomized_start:
            rand_xy = 2.0 * (cp.random.rand(2,) - 0.5) * 0.05
            rand_rpy = 2.0 * (cp.random.rand(3,) - 0.5) * 15.0 / 180.0 * cp.pi
        else:

            rand_xy = cp.array([0.05, -0.05], dtype=cp.float64)
            rand_rpy = cp.array([15, -15, 15], dtype=cp.float64) * cp.pi / 180.0

        r = float(rand_rpy[0].get() if hasattr(rand_rpy[0], 'get') else rand_rpy[0])
        p = float(rand_rpy[1].get() if hasattr(rand_rpy[1], 'get') else rand_rpy[1])
        y = float(rand_rpy[2].get() if hasattr(rand_rpy[2], 'get') else rand_rpy[2])
        Rx = cp.array([
            [1.0, 0.0, 0.0],
            [0.0, math.cos(r), -math.sin(r)],
            [0.0, math.sin(r), math.cos(r)]
        ], dtype=cp.float64)

        Ry = cp.array([
            [math.cos(p), 0.0, math.sin(p)],
            [0.0, 1.0, 0.0],
            [-math.sin(p), 0.0, math.cos(p)]
        ], dtype=cp.float64)

        Rz = cp.array([
            [math.cos(y), -math.sin(y), 0.0],
            [math.sin(y), math.cos(y), 0.0],
            [0.0, 0.0, 1.0]
        ], dtype=cp.float64)

        x_off = float(rand_xy[0].get() if hasattr(rand_xy[0], 'get') else rand_xy[0])
        y_off = float(rand_xy[1].get() if hasattr(rand_xy[1], 'get') else rand_xy[1])
        z_off = float(self.z_init_offset.get() if hasattr(self.z_init_offset, 'get') else self.z_init_offset)

        offset_vec = cp.array([x_off, y_off, z_off], dtype=cp.float64).reshape(-1, 1)
        p_init = pd.reshape((-1, 1)) + Rd @ offset_vec
        R_init = Rd @ Rz @ Ry @ Rx

        p_init = p_init.reshape((-1,))
        reset_cache_key = None
        if not self.randomized_start:
            reset_cache_key = (
                tuple(np.round(_as_np(p_init, np.float64), 12)),
                tuple(np.round(_as_np(R_init, np.float64).reshape(-1), 12)),
                int(self.model.nv),
            )

        if self.model.nv == 8:
            q0 = cp.array([0, 0, -cp.pi / 2, 0, -cp.pi / 2, cp.pi / 2, 0, 0], dtype=cp.float64)
        elif self.model.nv == 6:
            q0 = cp.array([0, 0, -cp.pi / 2, 0, -cp.pi / 2, cp.pi / 2], dtype=cp.float64)
        elif self.model.nu == 6 and self.model.nv > 6:
            # Additional passive environment joints are not robot actuators.
            q0 = cp.zeros(self.model.nq, dtype=cp.float64)
            q0[:6] = cp.array([0, 0, -cp.pi / 2, 0, -cp.pi / 2, cp.pi / 2], dtype=cp.float64)

        if reset_cache_key is not None and self._cached_reset_key == reset_cache_key and self._cached_reset_qpos is not None:
            self.data.qpos[:] = self._cached_reset_qpos
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
        else:
            self.robot_state.gauss_newton_IK(
                _as_np(p_init, np.float64),
                _as_np(R_init, np.float64),
                _as_np(q0, np.float64),
                verbose=self.verbose,
            )
            if reset_cache_key is not None:
                self._cached_reset_key = reset_cache_key
                self._cached_reset_qpos = self.data.qpos.copy()

        self.Fe = cp.zeros((6, 1), dtype=cp.float64)

        Rt = cp.eye(3, dtype=cp.float64)
        self.set_hole_pose(self.p_plate, Rt)

        self.robot_state.update()

        p, R = self._pose_cp()

        # 重置积分位姿变量
        self.gd = cp.eye(4, dtype=cp.float64)
        self.gd[:3, 3] = p
        self.gd[:3, :3] = R

        # 简化模式下重置统一能量池
        if self.mode == 'simplified':
            self.E_tank = self.E_tank_init
            # 初始化速度误差历史量（用于估计加速度）
            if not hasattr(self, 'ev_prev'):
                self.ev_prev = cp.zeros((6, 1), dtype=cp.float64)

        if self.show_viewer:
            self.viewer.sync()

        if self.verbose:
            print('Initialization Complete')
            print(f'Control Mode: {self.mode.upper()}')
        if self.init_pause > 0:
            time.sleep(self.init_pause)

        obs = self._build_obs_dict()
        return self._flatten_obs(obs)

    def run(self):
        """Return trajectory, normal-tank energy, force traces and raw sensor traces."""
        p_list = []
        R_list = []
        energy_list = []
        beta_list = []
        Fe_list = []
        Fd_list = []

        Fe_raw_list = []

        pd_list = []

        for i in range(self.max_iter):

            pd, Rd, vd, wd, dvd, dwd = self.update_desired_trajectory()

            obs, reward, done, info = self.step()

            p, R = self._pose_cp()
            Fe = self.get_FT_value()
            Fe_raw = self.get_FT_value_raw()

            p_list.append(_as_np(p))
            R_list.append(_as_np(R))
            energy_list.append(float(self.E_tank))
            beta_list.append(float(self.scaling_beta))
            Fe_list.append(_as_np(Fe))
            Fe_raw_list.append(_as_np(Fe_raw))
            Fd_list.append(0)
            pd_list.append(_as_np(pd))

            # print(reward) 记录奖励

            if self.show_viewer:
                if i % 10 == 0:
                    self.viewer.sync()
                if i in [4000]:
                    # print('Stopping here') 加入断点
                    pass

            if i % 1000 == 0:
                print(f"Time Step: {i}")

            if done:
                break

            # self.iter = i

        return p_list, R_list, energy_list, beta_list, Fe_list, Fd_list, pd_list, Fe_raw_list

    def update_desired_trajectory(self):
        # Return pd, Rd, vd, wd, dvd, dwd 返回期望位置、姿态及其导数
        t = self.iter * self.dt
        pd = _as_cp(self.pd_t(t), dtype=cp.float64)
        Rd = _as_cp(self.Rd_t(t), dtype=cp.float64)

        dpd = _as_cp(self.dpd_t(t), dtype=cp.float64)
        dRd = _as_cp(self.dRd_t(t), dtype=cp.float64)

        ddpd = _as_cp(self.ddpd_t(t), dtype=cp.float64)
        ddRd = _as_cp(self.ddRd_t(t), dtype=cp.float64)

        vd = Rd.T @ dpd.reshape((-1, 1))
        wd = vee_map(Rd.T @ dRd)

        dvd = Rd.T @ ddpd.reshape((-1, 1)) - hat_map(wd) @ Rd.T @ dpd.reshape((-1, 1))
        dwd = vee_map(Rd.T @ ddRd - hat_map(wd) @ Rd.T @ dRd)

        return pd.reshape((-1,)), Rd, vd.reshape((-1,)), wd.reshape((-1,)), dvd.reshape((-1,)), dwd.reshape((-1,))

    def get_velocity_field(self, g, V, t):
        zeta = self.zeta
        g = _as_cp(g, dtype=cp.float64)
        V = _as_cp(V, dtype=cp.float64)
        pd = _as_cp(self.pd_t(t), dtype=cp.float64).reshape((-1,))
        Rd = _as_cp(self.Rd_t(t), dtype=cp.float64)

        dpd = _as_cp(self.dpd_t(t), dtype=cp.float64).reshape((-1,))
        dRd = _as_cp(self.dRd_t(t), dtype=cp.float64)

        ddpd = _as_cp(self.ddpd_t(t), dtype=cp.float64).reshape((-1,))
        ddRd = _as_cp(self.ddRd_t(t), dtype=cp.float64)

        p = g[:3, 3]
        R = g[:3, :3]

        v = V[:3]
        w = V[3:]

        Vd_star = cp.zeros(6, dtype=cp.float64)
        vd_star = R.T @ dRd @ Rd.T @ (p - pd) + R.T @ dpd - zeta * R.T @ (p - pd)
        wd_star = vee_map(R.T @ dRd @ Rd.T @ R - zeta * (Rd.T @ R - R.T @ Rd)).reshape((-1,))

        dVd_star = cp.zeros(6, dtype=cp.float64)
        term1 = -hat_map(
            w) @ R.T @ dRd @ Rd.T @ R + R.T @ ddRd @ Rd.T @ R + R.T @ dRd @ dRd.T @ R + R.T @ dRd @ Rd.T @ R @ hat_map(
            w)
        term2 = -hat_map(w) @ R.T @ dRd @ Rd.T @ (p - pd) + R.T @ ddRd @ Rd.T @ (p - pd) + R.T @ dRd @ dRd.T @ (p - pd) \
                + R.T @ dRd @ Rd.T @ (R.T @ v - pd) - hat_map(w) @ R.T @ dpd + R.T @ ddpd
        term3 = dRd.T @ R + Rd.T @ R @ hat_map(w) + hat_map(w) @ R.T @ Rd - R.T @ dRd
        term4 = - hat_map(w) @ R.T @ (p - pd) + v - R.T @ dpd
        dvd_star = term2 - zeta * term4
        dwd_star = vee_map(term1 - zeta * term3).reshape((-1,))

        # 预接触减速：在接近桌面且末端朝下运动时，压低法向线速度与加速度
        if self.pre_contact_slow_enabled and hasattr(self, 'virtual_wall_distance'):
            distance_to_plate = _to_float(p[2] - self.p_plate[2])
            if distance_to_plate > 0:
                d0 = getattr(self, 'virtual_wall_d0', self.virtual_wall_distance)
                if distance_to_plate < d0:
                    v_world = R @ vd_star.reshape((3, 1))
                    if _to_float(v_world[2, 0]) < 0.0:
                        scale = getattr(self, 'pre_contact_min_speed_scale', 0.2)
                        scale = float(scale)
                        scale = max(0.05, min(1.0, scale))
                        alpha = distance_to_plate / d0
                        alpha = max(0.0, min(1.0, alpha))
                        s = scale + (1.0 - scale) * alpha
                        v_world[2, 0] *= s
                        vd_star = (R.T @ v_world).reshape((-1,))

                        a_world = R @ dvd_star.reshape((3, 1))
                        a_world[2, 0] *= s
                        dvd_star = (R.T @ a_world).reshape((-1,))

        Vd_star[:3] = vd_star
        Vd_star[3:] = wd_star

        dVd_star[:3] = dvd_star
        dVd_star[3:] = dwd_star

        return Vd_star, dVd_star

    def _flatten_obs(self, obs_dict):
        p = _as_cp(obs_dict['p'], dtype=cp.float64).reshape(-1)
        pd = _as_cp(obs_dict['pd'], dtype=cp.float64).reshape(-1)
        R = _as_cp(obs_dict.get('R', cp.eye(3, dtype=cp.float64)), dtype=cp.float64)
        Rd = _as_cp(obs_dict.get('Rd', cp.eye(3, dtype=cp.float64)), dtype=cp.float64)
        fe = _as_cp(obs_dict['Fe'], dtype=cp.float64).reshape(-1)
        fd = _as_cp(obs_dict['Fd'], dtype=cp.float64).reshape(-1)
        geometric_error = self.get_geometric_pose_error(p, R, pd, Rd)
        values = cp.concatenate(
            (
                geometric_error[:3],
                geometric_error[3:6],
                fe[:3],
                fd[:3],
                cp.asarray([obs_dict.get('Psi', 0.0)], dtype=cp.float64),
                cp.asarray(
                    [
                        self.kp_force,
                        self.ki_force,
                        self.kd_force,
                        _to_float(self.Kp[2, 2]),
                        _to_float(self.Kd[2, 2]),
                    ],
                    dtype=cp.float64,
                ),
            )
        )
        return _as_np(values[:18], np.float32)

    def _build_obs_dict(self):
        obs = {}
        p, R = self._pose_cp()
        pd = _as_cp(self.pd_t(self.iter * self.dt), dtype=cp.float64).reshape((-1,))
        Rd = _as_cp(self.Rd_t(self.iter * self.dt), dtype=cp.float64)

        for obs_name in self.observables:
            if obs_name == 'p':
                obs['p'] = p
            elif obs_name == 'pd':
                obs['pd'] = pd
            elif obs_name == 'R':
                obs['R'] = R
            elif obs_name == 'Rd':
                obs['Rd'] = Rd
            elif obs_name == 'E_tank':
                obs['E_tank'] = self.E_tank
            elif obs_name == 'Fe':
                obs['Fe'] = self.get_FT_value()
            elif obs_name == 'Fe_raw':
                obs['Fe_raw'] = self.get_FT_value_raw()
            elif obs_name == 'Fd':
                obs['Fd'] = self.get_force_field(self.gd, self.gd)
            elif obs_name == 'rho':
                obs['rho'] = self.rho
            elif obs_name == 'Psi':
                obs['Psi'] = _to_float(0.5 * cp.linalg.norm(p - pd) ** 2 + cp.trace(cp.eye(3, dtype=cp.float64) - Rd.T @ R))
            elif obs_name == 'activation_force':
                if len(self.Ff_activation) > 0:
                    obs['activation_force'] = self.Ff_activation[-1]
                else:
                    obs['activation_force'] = 1.0
            else:
                raise ValueError('Invalid observable name')

        return obs

    def step(self, action=None):
        if action is None:
            action = cp.zeros(5, dtype=cp.float32)
        else:
            action = _as_cp(action, dtype=cp.float32).reshape(-1)

        self.apply_rl_action(action)

        gripper = 0.03

        for _ in range(self.frame_skip):
            if self.iter >= self.max_iter:
                break

            self.sync_target_force_stage()
            self._invalidate_runtime_cache()
            self.robot_state.update()

            if self.mode == 'simplified':
                tau_cmd = self.simplified_energy_impedance_control()
            else:
                tau_cmd = self.geometric_unified_force_impedance_control()

            self.robot_state.set_control_torque(_as_np(tau_cmd, np.float64), gripper)
            self.robot_state.update_dynamic()
            self.iter += 1
            self._invalidate_runtime_cache()

            if not self.contact_made:
                Fe_step = self.get_FT_value()
                if _to_float(cp.abs(Fe_step[2, 0])) >= 1.0:
                    self.contact_made = True
                    self.contact_start_iter = self.iter
                    self.safety_stage_start_iter = self.iter

        if self.show_viewer:
            self.viewer.sync()

        obs = self._build_obs_dict()
        done = self.iter >= self.max_iter

        Fe = self.get_FT_value()
        force_z = _to_float(Fe[2, 0])
        desired_force_z = -float(self._get_desired_normal_force(self.iter * self.dt))
        fz_err = force_z - desired_force_z
        force_step_change = force_z - float(self.prev_force_z)
        self.prev_force_z = force_z
        p, _ = self._pose_cp()
        z_err = _to_float(p[2] - self.p_plate[2])

        contact_age_s = None
        contact_shock_penalty = 0.0
        contact_overshoot_penalty = 0.0
        transient_force_error_penalty = 0.0
        transient_undershoot_penalty = 0.0
        settling_error_penalty = 0.0
        if self.contact_made and self.contact_start_iter is not None:
            contact_age_s = max(0.0, (self.iter - self.contact_start_iter) * self.dt)
            if contact_age_s <= 0.35:
                contact_shock_penalty = max(0.0, abs(fz_err) - 1.0)
            if contact_age_s <= float(getattr(self, "contact_overshoot_window", 1.20)):
                contact_overshoot_penalty = max(0.0, desired_force_z - force_z)
            if contact_age_s <= float(getattr(self, "transient_reward_window", 1.20)):
                transient_force_error_penalty = max(
                    0.0,
                    abs(fz_err) - float(getattr(self, "transient_force_tolerance", 0.50)),
                )
                transient_undershoot_penalty = max(0.0, desired_force_z - force_z)
            if contact_age_s >= float(getattr(self, "settling_reward_grace", 0.20)):
                settling_error_penalty = max(
                    0.0,
                    abs(fz_err) - float(getattr(self, "settling_error_band", 0.50)),
                )

        action_delta = action - self.prev_action
        self.prev_action = action.copy()

        rw = getattr(self, "reward_weights", {})
        force_scale = max(abs(desired_force_z), 1.0)
        z_scale = 0.02
        fz_err_norm = fz_err / force_scale
        z_err_norm = z_err / z_scale
        force_step_norm = force_step_change / force_scale
        contact_shock_norm = contact_shock_penalty / force_scale
        contact_overshoot_norm = contact_overshoot_penalty / force_scale
        transient_force_error_norm = transient_force_error_penalty / force_scale
        transient_undershoot_norm = transient_undershoot_penalty / force_scale
        settling_error_norm = settling_error_penalty / force_scale
        reward = (
                - float(rw.get("force_error", 5.0)) * fz_err_norm ** 2  # 力跟踪
                - float(rw.get("z_error", 1.0)) * z_err_norm ** 2  # 位置稳定
                - float(rw.get("force_step", 0.4)) * force_step_norm ** 2  # 抑制接触瞬间力跃迁
                - float(rw.get("contact_shock", 4.0)) * contact_shock_norm ** 2  # 抑制接触初段冲击和超调
                - float(rw.get("contact_overshoot", 3.0)) * contact_overshoot_norm ** 2  # 对“压得过深”额外惩罚
                - float(rw.get("transient_force_error", 2.5)) * transient_force_error_norm ** 2  # 强化接触瞬态误差
                - float(rw.get("transient_undershoot", 5.0)) * transient_undershoot_norm ** 2  # 强化最深下冲惩罚
                - float(rw.get("settling_error", 2.0)) * settling_error_norm ** 2  # 强化恢复到稳态带之前的误差惩罚
                - float(rw.get("action_l2", 0.0)) * _to_float(cp.sum(action ** 2))  # 参数幅值惩罚
                - float(rw.get("action_delta", 0.0)) * _to_float(cp.sum(action_delta ** 2))  # 抑制在线调参过快跳变
                # - float(rw.get("action_l2", 0.02)) * np.sum(action ** 2) 
                # - float(rw.get("action_delta", 0.15)) * np.sum(action_delta ** 2) 

        )

        info = {
            "force_error_z": float(fz_err),
            "force_z": force_z,
            "force_step_change": float(force_step_change),
            "contact_age_s": float(contact_age_s) if contact_age_s is not None else -1.0,
            "contact_shock_penalty": float(contact_shock_penalty),
            "contact_overshoot_penalty": float(contact_overshoot_penalty),
            "transient_force_error_penalty": float(transient_force_error_penalty),
            "transient_undershoot_penalty": float(transient_undershoot_penalty),
            "settling_error_penalty": float(settling_error_penalty),
            "z_error": float(z_err),
            "kp_z": _to_float(self.Kp[2, 2]),
            "kd_z": _to_float(self.Kd[2, 2]),
            "kp_force": float(self.kp_force),
            "ki_force": float(self.ki_force),
            "kd_force": float(self.kd_force),
            "power": float(self.power),
            "damping_dissipation_power": float(self.damping_dissipation_power),
            "damping_recovered_power": float(self.damping_recovered_power),
            "lower_bound_energy_correction": float(self.energy_lower_clip_correction),
            "upper_bound_energy_discarded": float(self.energy_upper_discarded),
            "energy": float(self.energy),
            "scaling_beta": float(self.scaling_beta),
            "energy_regulation_enabled": bool(self.energy_regulation_enabled),
            "target_force_step_count": int(self.target_force_step_count),
            "environment_stiffness_N_m": (float(self.environment_stiffness)
                                           if self.environment_stiffness is not None else 0.0),
        }

        return self._flatten_obs(obs), reward, done, info

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def apply_rl_action(self, action):
        action = _as_cp(action, dtype=cp.float32).reshape(-1)
        if action.size < 5:
            raise ValueError("RL action must contain 5 values")

        self.kp_force = map_gain_action(self.default_kp_force, _to_float(action[0]), 0.2, 3.0)
        self.ki_force = map_gain_action(self.default_ki_force, _to_float(action[1]), 0.5, 10.0)
        self.kd_force = map_gain_action(self.default_kd_force, _to_float(action[2]), 0.35, 2.5)
        kp_action = float(np.clip(_to_float(action[3]), -1.0, 1.0))
        kd_action = float(np.clip(_to_float(action[4]), -1.0, 1.0))

        kp_min, kp_max = 6.0, 18.0
        kd_min, kd_max = 320.0, 700.0

        if kp_action >= 0.0:
            kp_target = self.default_kp_z + kp_action * (kp_max - self.default_kp_z)
        else:
            kp_target = self.default_kp_z + kp_action * (self.default_kp_z - kp_min)

        if kd_action >= 0.0:
            kd_target = self.default_kd_z + kd_action * (kd_max - self.default_kd_z)
        else:
            kd_target = self.default_kd_z + kd_action * (self.default_kd_z - kd_min)

        self.Kp[2, 2] = float(np.clip(kp_target, kp_min, kp_max))
        self.Kd[2, 2] = float(np.clip(kd_target, kd_min, kd_max))

    def sync_target_force_stage(self):
        """Restart only the safety rate-limit clock after a target-force step.

        Physical contact age, PID integral gating and template blending keep
        their own history; a reference step must not simulate a new contact.
        """
        target = float(self._get_desired_normal_force(self.iter * self.dt))
        if (self.previous_desired_force is not None
                and abs(target - self.previous_desired_force) > 0.5):
            self.target_force_step_count += 1
            if self.contact_made:
                self.safety_stage_start_iter = self.iter
            self.target_force_step_log.append({
                "time_s": float(self.iter * self.dt),
                "previous_force_N": float(self.previous_desired_force), "target_force_N": target,
                "contact_made": bool(self.contact_made),
                "physical_contact_start_iter": self.contact_start_iter,
                "safety_stage_start_iter": self.safety_stage_start_iter,
                "safety_age_s_after_reset": (float((self.iter - self.safety_stage_start_iter) * self.dt)
                    if self.safety_stage_start_iter is not None else None),
            })
        self.previous_desired_force = target

    def _pose_cp(self):
        cache_key = self._current_state_cache_key()
        if self._pose_cache is not None and self._state_cache_key == cache_key:
            return self._pose_cache

        p, R = self.robot_state.get_pose()
        pose = (_as_cp(p, dtype=cp.float64), _as_cp(R, dtype=cp.float64))
        self._state_cache_key = cache_key
        self._pose_cache = pose
        return pose

    def _body_jacobian_cp(self):
        return _as_cp(self.robot_state.get_body_jacobian(), dtype=cp.float64)

    def _bias_torque_cp(self):
        return _as_cp(self.robot_state.get_bias_torque(), dtype=cp.float64)

    def _full_inertia_cp(self):
        return _as_cp(self.robot_state.get_full_inertia(), dtype=cp.float64)

    def _body_ee_velocity_cp(self):
        return _as_cp(self.robot_state.get_body_ee_velocity(), dtype=cp.float64)

    def _compute_task_space_torque(self, Jb, M, desired_accel, Kd, ev, fg, force_term, qfrc_bias, Fe_raw=None):
        Jb_cp = _as_cp(Jb, dtype=cp.float64)
        M_cp = _as_cp(M, dtype=cp.float64)
        desired_accel_cp = _as_cp(desired_accel, dtype=cp.float64)
        Kd_cp = _as_cp(Kd, dtype=cp.float64)
        ev_cp = _as_cp(ev, dtype=cp.float64)
        fg_cp = _as_cp(fg, dtype=cp.float64)
        force_term_cp = _as_cp(force_term, dtype=cp.float64)
        qfrc_bias_cp = _as_cp(qfrc_bias, dtype=cp.float64).reshape((-1, 1))

        Minv_Jb_T = cp.linalg.solve(M_cp, Jb_cp.T)
        M_tilde_inv = Jb_cp @ Minv_Jb_T
        task_reg = 1e-8 * cp.eye(M_tilde_inv.shape[0], dtype=cp.float64)
        M_tilde = cp.linalg.solve(M_tilde_inv + task_reg, cp.eye(M_tilde_inv.shape[0], dtype=cp.float64))

        if self.inertia_shaping:
            if Fe_raw is None:
                raise ValueError("Fe_raw is required when inertia_shaping is enabled.")
            Fe_raw_cp = _as_cp(Fe_raw, dtype=cp.float64)
            M_d_cp = 10.0 * cp.eye(6, dtype=cp.float64)
            tau_tilde = M_tilde @ (
                desired_accel_cp
                + cp.linalg.solve(M_d_cp, (-Kd_cp @ ev_cp - fg_cp + force_term_cp + Fe_raw_cp))
            ) - Fe_raw_cp
        else:
            tau_tilde = M_tilde @ desired_accel_cp - Kd_cp @ ev_cp - fg_cp + force_term_cp

        tau_cmd = Jb_cp.T @ tau_tilde + qfrc_bias_cp
        return tau_cmd.reshape((-1,))

    def _surface_profile_disturbance(self, p, t, force_z):
        """
        用连续的小扰动模拟更复杂接触面，便于检验在线 RL 相对固定阻抗的优势。
        返回值：
        - surface_force_bias: 叠加到法向测力上的等效扰动
        - stiffness_scale: 当前局部接触刚度缩放，仅用于记录/扩展
        """
        mode = getattr(self, 'surface_profile_mode', 'flat')
        if mode in (None, 'flat'):
            return 0.0, 1.0

        cfg = getattr(self, 'surface_profile_config', {}) or {}
        p_cp = _as_cp(p, dtype=cp.float64).reshape(3,)
        force_z_cp = _as_cp(force_z, dtype=cp.float64)
        x_rel = p_cp[0] - self.p_plate[0]
        y_rel = p_cp[1] - self.p_plate[1]
        curvature = float(cfg.get('curvature', 0.12))
        stiffness_amp = float(cfg.get('stiffness_ratio_amp', 0.22))
        wavelength = max(1e-6, float(cfg.get('wavelength', 0.11)))
        force_scale = float(cfg.get('force_scale', 3000.0))
        phase_bias = float(cfg.get('phase_bias', 0.0))

        height_offset = cp.asarray(0.0, dtype=cp.float64)
        stiffness_scale = cp.asarray(1.0, dtype=cp.float64)
        if mode == 'curved':
            height_offset = curvature * (x_rel ** 2 + 0.35 * y_rel ** 2)
            surface_force_bias = force_scale * height_offset
        elif mode == 'stiffness_gradient':
            phase = 2.0 * cp.pi * (x_rel / wavelength + 0.45 * y_rel / wavelength) + phase_bias
            stiffness_scale = 1.0 + stiffness_amp * cp.sin(phase)
            surface_force_bias = force_z_cp * (stiffness_scale - 1.0) * 0.35
        elif mode == 'composite':
            phase = 2.0 * cp.pi * (x_rel / wavelength + 0.45 * y_rel / wavelength) + phase_bias
            height_offset = curvature * cp.sin(phase) + 0.25 * curvature * cp.cos(0.8 * phase)
            stiffness_scale = 1.0 + 0.5 * stiffness_amp * cp.sin(phase)
            surface_force_bias = force_scale * height_offset + force_z_cp * (stiffness_scale - 1.0) * 0.25
        else:
            surface_force_bias = cp.asarray(0.0, dtype=cp.float64)

        surface_force_bias = _to_float(
            cp.clip(surface_force_bias, -self.surface_force_bias_limit, self.surface_force_bias_limit)
        )
        return surface_force_bias, _to_float(stiffness_scale)

    def get_FT_value(self, return_derivative=False):
        cache_key = self._current_state_cache_key()
        cached = self._ft_cache.get(cache_key)
        if cached is None:
            Fe, dFe = self.robot_state.get_ee_force()
            Fe = _as_cp(Fe, dtype=cp.float64)
            dFe = _as_cp(dFe, dtype=cp.float64)
            p, _ = self._pose_cp()
            if self.force_sensor_noise_std > 0.0:
                Fe[2, 0] += self.rng.normal(0.0, self.force_sensor_noise_std)
            surface_force_bias, _ = self._surface_profile_disturbance(p, self.iter * self.dt, _to_float(Fe[2, 0]))
            ripple, ripple_dot = self._contact_force_ripple(self.iter * self.dt)
            if ripple != 0.0 or ripple_dot != 0.0:
                Fe[2, 0] += ripple
                dFe[2, 0] += ripple_dot
            if surface_force_bias != 0.0:
                Fe[2, 0] += surface_force_bias
            cached = (-Fe, -dFe)
            self._ft_cache[cache_key] = cached
        return cached if return_derivative else cached[0]

    def get_FT_value_raw(self):
        cache_key = self._current_state_cache_key()
        cached = self._ft_raw_cache.get(cache_key)
        if cached is None:
            Fe, dFe = self.robot_state.get_ee_force_raw()
            Fe = _as_cp(Fe, dtype=cp.float64)
            p, _ = self._pose_cp()
            surface_force_bias, _ = self._surface_profile_disturbance(p, self.iter * self.dt, _to_float(Fe[2, 0]))
            ripple, ripple_dot = self._contact_force_ripple(self.iter * self.dt)
            if ripple != 0.0 or ripple_dot != 0.0:
                Fe[2, 0] += ripple
            if surface_force_bias != 0.0:
                Fe[2, 0] += surface_force_bias
            cached = -Fe
            self._ft_raw_cache[cache_key] = cached
        return cached

    def _contact_force_ripple(self, t):
        """
        在接触稳定后叠加一个很小的周期扰动，模拟真实磨削中表面纹理和微小载荷波动。
        这样可以让后半段结果更接近真实工程场景，而不是完全理想的直线。
        """
        if (not self.steady_ripple_enabled) or (not self.contact_made) or (self.contact_start_iter is None):
            return 0.0, 0.0

        contact_age_s = max(0.0, (self.iter - self.contact_start_iter) * self.dt)
        if contact_age_s <= self.steady_ripple_start_delay:
            return 0.0, 0.0

        ramp_t = min(
            1.0,
            (contact_age_s - self.steady_ripple_start_delay) / max(1e-6, self.steady_ripple_ramp_duration),
        )
        ramp_t_cp = _as_cp(ramp_t, dtype=cp.float64)
        smooth = 0.5 - 0.5 * cp.cos(cp.pi * ramp_t_cp)
        smooth_dot = cp.asarray(0.0, dtype=cp.float64)
        if contact_age_s < self.steady_ripple_start_delay + self.steady_ripple_ramp_duration:
            smooth_dot = 0.5 * cp.pi * cp.sin(cp.pi * ramp_t_cp) / max(1e-6, self.steady_ripple_ramp_duration)

        p, _ = self._pose_cp()
        t_cp = _as_cp(t, dtype=cp.float64)
        y = p[1]
        phase = 2.0 * cp.pi * self.steady_ripple_freq * t_cp + self.steady_ripple_y_gain * y
        phase_hf = 2.0 * cp.pi * self.steady_ripple_hf_freq * t_cp + 0.5 * self.steady_ripple_y_gain * y

        base = (
            self.steady_ripple_amp * cp.sin(phase)
            + self.steady_ripple_hf_amp * cp.sin(phase_hf)
        )
        base_dot = (
            self.steady_ripple_amp * 2.0 * cp.pi * self.steady_ripple_freq * cp.cos(phase)
            + self.steady_ripple_hf_amp * 2.0 * cp.pi * self.steady_ripple_hf_freq * cp.cos(phase_hf)
        )

        ripple = smooth * base
        ripple_dot = smooth_dot * base + smooth * base_dot
        return _to_float(ripple), _to_float(ripple_dot)

    def get_eg(self, g, gd):
        p = g[:3, 3]
        R = g[:3, :3]

        pd = gd[:3, 3]
        Rd = gd[:3, :3]

        ep, eR = self.get_geometric_pose_error(p, R, pd, Rd).reshape(2, 3)

        return cp.hstack((ep, eR)).reshape((-1, 1))

    @staticmethod
    def get_geometric_pose_error(p, R, pd, Rd):
        p = _as_cp(p, dtype=cp.float64).reshape(3,)
        pd = _as_cp(pd, dtype=cp.float64).reshape(3,)
        R = _as_cp(R, dtype=cp.float64).reshape(3, 3)
        Rd = _as_cp(Rd, dtype=cp.float64).reshape(3, 3)

        ep = R.T @ (p - pd)
        eR = vee_map(Rd.T @ R - R.T @ Rd).reshape(3,)
        return cp.hstack((ep, eR))

    def _get_desired_normal_force(self, t):
        mode = self.force_profile_mode
        if mode == 'rapid_step':
            step_times = np.asarray(self.force_profile_config.get('rapid_step_times'), dtype=np.float64).reshape(-1)
            step_forces = np.asarray(self.force_profile_config.get('rapid_step_forces'), dtype=np.float64).reshape(-1)
            if step_times.size != step_forces.size or step_times.size < 2:
                raise ValueError('rapid_step profile requires equally sized rapid_step_times/rapid_step_forces with >=2 entries')
            if np.any(np.diff(step_times) <= 0.0):
                raise ValueError('rapid_step_times must be strictly increasing')
            step_index = int(np.searchsorted(step_times, float(t), side='right') - 1)
            step_index = int(np.clip(step_index, 0, step_forces.size - 1))
            return float(step_forces[step_index])
        if mode == 'time_varying':
            ramp_start = self.force_profile_config.get('ramp_start', 7.0)
            ramp_duration = max(1e-6, self.force_profile_config.get('ramp_duration', 3.0))
            ramp_delta = self.force_profile_config.get('ramp_delta', 3.0)

            if t < ramp_start:
                return self.fz
            if t <= ramp_start + ramp_duration:
                alpha = (t - ramp_start) / ramp_duration
                return self.fz + ramp_delta * alpha
            return self.fz + ramp_delta

        # 默认恒力
        return self.fz

    def get_force_field(self, g, gd):
        t = self.iter * self.dt
        fz = self._get_desired_normal_force(t)

        Fd = cp.array([0.0, 0.0, fz, 0.0, 0.0, 0.0], dtype=cp.float64)
        return Fd

    def _compute_virtual_wall_force(self, p, Vb, Fe, Fd_star):
        """
        虚拟力墙：根据末端与桌面间距及接触力，提供单轴弹簧阻尼保护。
        仅在虚拟力墙开启且尚未接触时生效，返回 6x1 力/力矩向量。
        """
        p_cp = _as_cp(p, dtype=cp.float64).reshape(3,)
        Vb_cp = _as_cp(Vb, dtype=cp.float64).reshape((-1, 1))
        Fe_cp = _as_cp(Fe, dtype=cp.float64).reshape((-1, 1))
        Fd_star_cp = _as_cp(Fd_star, dtype=cp.float64).reshape((-1, 1))
        F_virtual = cp.zeros((6, 1), dtype=cp.float64)

        if not self.virtual_wall_enabled:
            return F_virtual

        distance_to_plate = _to_float(p_cp[2] - self.p_plate[2])
        if distance_to_plate <= 0:
            return F_virtual

        if distance_to_plate >= self.virtual_wall_distance:
            return F_virtual

        Fe_z = _to_float(Fe_cp[2, 0]) if Fe_cp.shape[0] > 2 else 0.0
        Fd_z = _to_float(Fd_star_cp[2, 0]) if Fd_star_cp.shape[0] > 2 else 0.0
        is_contact = abs(Fe_z) > (abs(Fd_z) + self.contact_force_threshold)

        if is_contact:
            return F_virtual

        penetration = self.virtual_wall_distance - distance_to_plate
        penetration = max(0.0, penetration)
        penetration_cp = _as_cp(penetration, dtype=cp.float64)
        penetration_normalized = cp.clip(penetration_cp / self.virtual_wall_distance, 0.0, 1.0)

        smooth_factor = 0.5 * (1.0 - cp.cos(cp.pi * penetration_normalized))
        vz = Vb_cp[2, 0] if Vb_cp.shape[0] >= 3 else cp.asarray(0.0, dtype=cp.float64)

        F_virtual_z = -self.virtual_wall_k * penetration_cp * smooth_factor - self.virtual_wall_d * vz * smooth_factor
        F_virtual[2, 0] = F_virtual_z

        return F_virtual

    def geometric_unified_force_impedance_control(self):
        Jb = self._body_jacobian_cp()

        # 如需可同时计算质量、科氏与重力项，此处仅使用偏置力矩
        qfrc_bias = self._bias_torque_cp()
        M = self._full_inertia_cp()

        # 0 获取阻抗增益
        Kp = self.Kp
        KR = self.KR

        p, R = self._pose_cp()

        g = cp.eye(4, dtype=cp.float64)
        g[:3, :3] = R
        g[:3, 3] = p

        Vb = self._body_ee_velocity_cp()  # 末端体坐标速度 (6×1)

        # 更新期望速度场
        Vd_star, dVd_star = self.get_velocity_field(g, Vb.reshape((-1,)), t=self.iter * self.dt)

        Vd_star = Vd_star.reshape((-1, 1))
        dVd_star = dVd_star.reshape((-1, 1))

        # 几何统一控制的参考位姿
        gd = self.gd
        Rd = gd[:3, :3]
        pd = gd[:3, 3]

        g_ed = cp.linalg.inv(g) @ gd

        # 1 计算位置/姿态恢复力
        fp = R.T @ Rd @ Kp @ Rd.T @ (p - pd).reshape((-1, 1))
        fR = vee_map(KR @ Rd.T @ R - R.T @ Rd @ KR).reshape((-1, 1))

        fg = cp.vstack((fp, fR))

        gd_bar = cp.eye(4, dtype=cp.float64)
        t = self.iter * self.dt
        gd_bar[:3, :3] = _as_cp(self.Rd_t(t), dtype=cp.float64)
        gd_bar[:3, 3] = _as_cp(self.pd_t(t), dtype=cp.float64).reshape((-1,))
        Fd_star = self.get_force_field(g, gd_bar).reshape((-1, 1))

        Fe, d_Fe = self.get_FT_value(return_derivative=True)
        Fe = Fe.reshape((-1, 1))
        d_Fe = d_Fe.reshape((-1, 1))

        # 注意：力误差取实际力与期望力之差，方向与机器人状态类保持一致

        e_force = -Fe - Fd_star
        de_force = -d_Fe
        int_force = self.int_force_prev + e_force * self.dt

        transient_contact = False
        transient_damping_active = False
        if self.contact_made and self.contact_start_iter is not None:
            contact_age_s = max(0.0, (self.iter - self.contact_start_iter) * self.dt)
            transient_contact = contact_age_s <= self.force_integral_delay
            transient_damping_active = contact_age_s <= self.transient_damping_duration
        if transient_contact:
            int_force = cp.zeros_like(int_force)

        int_force = cp.clip(int_force, -self.int_sat, self.int_sat)
        damping_boost = 0.0
        if transient_damping_active:
            damping_boost = self.transient_damping_boost

        if self.force_profile_mode == "time_varying":  # Regular PID Control
            F_f = - self.kp_force * e_force - (self.kd_force + damping_boost) * de_force - self.ki_force * int_force + Fd_star
        else:  # 内环积分的力控制
            F_f = - self.kp_force * (-Fe) - self.ki_force * int_force - (self.kd_force + damping_boost) * de_force + Fd_star

        # ========== 虚拟力墙实现 ==========
        F_virtual = self._compute_virtual_wall_force(p, Vb, Fe, Fd_star)
        F_f = F_f + F_virtual
        # ========== 虚拟力墙实现结束 ==========

        # 2.5 对力控制输入应用形状函数
        f_d = Fd_star[:3].reshape((-1,))
        m_d = Fd_star[3:].reshape((-1,))

        t = self.iter * self.dt
        gd_t = cp.eye(4, dtype=cp.float64)
        gd_t[:3, :3] = _as_cp(self.Rd_t(t), dtype=cp.float64)
        gd_t[:3, 3] = _as_cp(self.pd_t(t), dtype=cp.float64).reshape((-1,))
        eg = self.get_eg(g, gd_t)

        ep = eg[:3, 0]
        eR = eg[3:, 0]

        rho_p = cp.zeros((3,), dtype=cp.float64)
        rho_R = cp.zeros((3,), dtype=cp.float64)

        ep_dot_fd = _to_float(ep @ f_d)
        if ep_dot_fd <= 0:
            rho_p[:] = 1.0
        elif ep_dot_fd > 0:
            for i in range(3):
                if _to_float(cp.abs(ep[i])) <= self.d_max:
                    rho_p[i] = 0.5 * (1.0 + cp.cos(cp.pi * ep[i] / self.d_max))
                elif _to_float(cp.abs(f_d[i])) <= 0.05:
                    rho_p[i] = 0.0
        else:
            rho_p[:] = 0.0

        eR_norm = _to_float(cp.linalg.norm(eR))
        eR_dot_md = _to_float(eR @ m_d)
        if eR_dot_md <= 0:
            rho_R[:] = 1.0
        elif eR_dot_md > 0:
            if eR_norm >= self.eR_norm_max:
                rho_R[:] = 0.5 * (
                    1.0 + cp.cos(cp.pi * _as_cp(eR_norm / self.eR_norm_max, dtype=cp.float64))
                )
        else:
            rho_R[:] = 0.0

        rho = cp.concatenate((rho_p, rho_R)).reshape((-1, 1))
        self.rho = rho

        # 逐元素缩放力
        F_f = F_f * rho

        self.e_force_prev = e_force
        self.int_force_prev = int_force

        Kd = self.Kd
        ev_mod = Vb - Vd_star
        desired_force_feedforward_z = _to_float(Fd_star[2, 0] * rho[2, 0])
        f_active_z = _to_float(F_f[2, 0]) - desired_force_feedforward_z
        velocity_z = _to_float(Vb[2, 0])
        active_channel_power = f_active_z * velocity_z
        damping_dissipation_power = _to_float(Kd[2, 2]) * _to_float(ev_mod[2, 0]) ** 2
        if self.energy_regulation_enabled:
            energy_before_update = self.E_tank
            self.E_tank, activation_force, normal_power = update_normal_energy_tank(
                self.E_tank,
                f_active_z,
                velocity_z,
                self.dt,
                self.E_tank_min,
                self.E_tank_max,
                self.E_tank_smoothing_width,
                self.E_tank_beta_min,
                damping_dissipation_power=damping_dissipation_power,
                damping_recovery_ratio=self.damping_recovery_ratio,
            )
            damping_recovered_power = self.damping_recovery_ratio * damping_dissipation_power
            raw_energy = (energy_before_update + damping_recovered_power * self.dt
                          - activation_force * normal_power * self.dt)
            self.energy_lower_clip_correction = max(0.0, self.E_tank_min - raw_energy)
            self.energy_upper_discarded = max(0.0, raw_energy - self.E_tank_max)
        else:
            activation_force = 1.0
            normal_power = active_channel_power
            damping_recovered_power = 0.0
            self.energy_lower_clip_correction = 0.0
            self.energy_upper_discarded = 0.0

        # Keep passive damping and desired-force feedforward unscaled; scale
        # only the remaining active normal force-control compensation.
        F_f_mod = F_f.copy()
        F_f_mod[2, 0] = scale_active_normal_force(
            desired_force_feedforward_z, f_active_z, activation_force)

        # 计算下一步参考位姿
        Vd_mod = adjoint_g_ed(cp.linalg.inv(g_ed)) @ Vd_star
        self.gd = gd @ se3_exp_map(Vd_mod.reshape(-1), self.dt)

        self.power = float(normal_power)
        self.damping_dissipation_power = float(damping_dissipation_power)
        self.damping_recovered_power = float(damping_recovered_power)
        self.energy = float(self.E_tank)
        self.scaling_beta = float(activation_force)
        self.normal_energy_trace.append({
            "time_s": float(self.iter * self.dt), "energy_J": float(self.E_tank),
            "beta": float(activation_force), "active_channel_power_W": float(normal_power),
            "damping_dissipation_power_W": float(damping_dissipation_power),
            "damping_recovered_power_W": float(damping_recovered_power),
            "lower_bound_energy_correction_J": float(self.energy_lower_clip_correction),
            "upper_bound_energy_discarded_J": float(self.energy_upper_discarded),
            "active_force_N": float(f_active_z),
            "feedforward_force_N": float(desired_force_feedforward_z),
            "force_term_after_N": _to_float(F_f_mod[2, 0]),
            "normal_velocity_m_s": float(velocity_z),
            "normal_velocity_error_m_s": _to_float(ev_mod[2, 0]),
            "normal_damping_Ns_m": _to_float(Kd[2, 2]),
        })

        # GUFIC control law

        Fe_raw = self.get_FT_value_raw().reshape((-1, 1))
        tau_cmd = self._compute_task_space_torque(
            Jb=Jb,
            M=M,
            desired_accel=dVd_star,
            Kd=Kd,
            ev=ev_mod,
            fg=fg,
            force_term=F_f_mod,
            qfrc_bias=qfrc_bias,
            Fe_raw=Fe_raw,
        )

        ####### 记录调试数据
        self.Fd_star_list.append(Fd_star)
        self.Ff_list.append(F_f)
        self.Vb_list.append(Vb)
        self.Ff_activation.append(activation_force)
        self.rho_list.append(rho)

        return tau_cmd.reshape((-1,))

    def simplified_energy_impedance_control(self):
        """
        Simplified impedance-control path with the shared normal energy tank.
        """
        Jb = self._body_jacobian_cp()
        qfrc_bias = self._bias_torque_cp()
        M = self._full_inertia_cp()

        # 获取阻抗增益
        Kp = self.Kp
        KR = self.KR
        Kd = self.Kd

        p, R = self._pose_cp()

        g = cp.eye(4, dtype=cp.float64)
        g[:3, :3] = R
        g[:3, 3] = p

        Vb = self._body_ee_velocity_cp()  # 末端体坐标速度（6×1）

        # 使用GUFIC的速度场（保持稳定性）
        Vd_star, dVd_star = self.get_velocity_field(g, Vb.reshape((-1,)), t=self.iter * self.dt)

        Vd_star = Vd_star.reshape((-1, 1))
        dVd_star = dVd_star.reshape((-1, 1))

        # 使用动态期望轨迹（保持平滑性）
        gd = self.gd
        Rd = gd[:3, :3]
        pd = gd[:3, 3]

        g_ed = cp.linalg.inv(g) @ gd

        # 计算几何恢复力（与GUFIC相同）
        fp = R.T @ Rd @ Kp @ Rd.T @ (p - pd).reshape((-1, 1))
        fR = vee_map(KR @ Rd.T @ R - R.T @ Rd @ KR).reshape((-1, 1))
        fg = cp.vstack((fp, fR))

        # 力控制部分（与GUFIC相同）
        gd_bar = cp.eye(4, dtype=cp.float64)
        t = self.iter * self.dt
        gd_bar[:3, :3] = _as_cp(self.Rd_t(t), dtype=cp.float64)
        gd_bar[:3, 3] = _as_cp(self.pd_t(t), dtype=cp.float64).reshape((-1,))
        Fd_star = self.get_force_field(g, gd_bar).reshape((-1, 1))

        Fe, d_Fe = self.get_FT_value(return_derivative=True)
        Fe = Fe.reshape((-1, 1))
        d_Fe = d_Fe.reshape((-1, 1))

        e_force = -Fe - Fd_star
        de_force = -d_Fe
        int_force = self.int_force_prev + e_force * self.dt
        int_force = cp.clip(int_force, -self.int_sat, self.int_sat)

        if self.force_profile_mode == "time_varying":
            F_f = - self.kp_force * e_force - self.kd_force * de_force - self.ki_force * int_force + Fd_star
        else:
            F_f = - self.kp_force * (-Fe) - self.ki_force * int_force - self.kd_force * de_force + Fd_star

        self.e_force_prev = e_force
        self.int_force_prev = int_force

        # 应用形状函数（保持平滑切换）
        f_d = Fd_star[:3].reshape((-1,))
        m_d = Fd_star[3:].reshape((-1,))

        t = self.iter * self.dt
        gd_t = cp.eye(4, dtype=cp.float64)
        gd_t[:3, :3] = _as_cp(self.Rd_t(t), dtype=cp.float64)
        gd_t[:3, 3] = _as_cp(self.pd_t(t), dtype=cp.float64).reshape((-1,))
        eg = self.get_eg(g, gd_t)

        ep = eg[:3, 0]
        eR = eg[3:, 0]

        rho_p = cp.zeros((3,), dtype=cp.float64)
        rho_R = cp.zeros((3,), dtype=cp.float64)

        ep_dot_fd = _to_float(ep @ f_d)
        if ep_dot_fd <= 0:
            rho_p[:] = 1.0
        elif ep_dot_fd > 0:
            for i in range(3):
                if _to_float(cp.abs(ep[i])) <= self.d_max:
                    rho_p[i] = 0.5 * (1.0 + cp.cos(cp.pi * ep[i] / self.d_max))
                elif _to_float(cp.abs(f_d[i])) <= 0.05:
                    rho_p[i] = 0.0
        else:
            rho_p[:] = 0.0

        eR_norm = _to_float(cp.linalg.norm(eR))
        eR_dot_md = _to_float(eR @ m_d)
        if eR_dot_md <= 0:
            rho_R[:] = 1.0
        elif eR_dot_md > 0:
            if eR_norm >= self.eR_norm_max:
                rho_R[:] = 0.5 * (
                    1.0 + cp.cos(cp.pi * _as_cp(eR_norm / self.eR_norm_max, dtype=cp.float64))
                )
        else:
            rho_R[:] = 0.0

        rho = cp.concatenate((rho_p, rho_R)).reshape((-1, 1))
        self.rho = rho

        F_f = F_f * rho

        # ========== 虚拟力墙实现 ==========
        F_virtual = self._compute_virtual_wall_force(p, Vb, Fe, Fd_star)
        # ========== 虚拟力墙实现结束 ==========

        # 计算速度误差（使用速度场）
        ev = Vb - Vd_star

        # 统一能量池更新
        # 计算总控制力（阻抗控制力 + 力控制力）
        # 注意：虚拟力墙力不参与能量池计算，因为它是一个保护机制
        F_total = -Kd @ ev - fg + F_f

        # 能量注入：F^T · Vb
        power_injection = (F_total.T @ Vb).reshape((-1,))[0]

        # 更新能量池（先更新，再检查是否需要调制）
        self.E_tank = self.E_tank + power_injection * self.dt

        # 计算调制因子（能量约束）
        # 如果能量池超过上限，计算调制因子来限制控制输入
        if self.E_tank > self.E_tank_max:
            if self.beta_mode == 'ratio':
                beta = self.E_tank_max / self.E_tank
            else:  # 'tanh'
                excess = self.E_tank - self.E_tank_max
                beta = _to_float(
                    1.0 - 0.5 * (1.0 - cp.tanh(_as_cp(-excess / 2.0, dtype=cp.float64)))
                )
            beta = _to_float(cp.clip(_as_cp(beta, dtype=cp.float64), 0.0, 1.0))
            # 当能量池超过上限时，限制能量池在安全范围内（但不超过上限太多）
            # 这样可以防止能量池无限增长，同时保持调制效果
            self.E_tank = _to_float(
                cp.clip(_as_cp(self.E_tank, dtype=cp.float64), 0.0, self.E_tank_max * 1.1)
            )
        else:
            beta = 1.0
            # 能量池未超过上限时，正常限制在0到E_tank_max之间
            self.E_tank = _to_float(
                cp.clip(_as_cp(self.E_tank, dtype=cp.float64), 0.0, self.E_tank_max)
            )

        if not self.energy_regulation_enabled:
            beta = 1.0

        # 应用调制因子到总控制力
        F_total_mod = beta * F_total
        self.power = _to_float(power_injection)
        self.damping_dissipation_power = 0.0
        self.damping_recovered_power = 0.0
        self.energy_lower_clip_correction = 0.0
        self.energy_upper_discarded = 0.0
        self.energy = float(self.E_tank)
        self.scaling_beta = float(beta)
        self.normal_energy_trace.append({
            "time_s": float(self.iter * self.dt), "energy_J": float(self.E_tank),
            "beta": float(beta), "active_channel_power_W": float(self.power),
            "damping_dissipation_power_W": 0.0,
            "damping_recovered_power_W": 0.0,
            "lower_bound_energy_correction_J": 0.0,
            "upper_bound_energy_discarded_J": 0.0,
        })

        # 更新动态期望轨迹（与GUFIC相同，但使用调制后的速度场）
        Vd_mod = beta * Vd_star  # 简化的处理：直接缩放速度场
        dVd_mod = beta * dVd_star

        # 计算下一时刻的参考位姿
        Vd_mod_body = adjoint_g_ed(cp.linalg.inv(g_ed)) @ Vd_mod
        self.gd = gd @ se3_exp_map(Vd_mod_body.reshape(-1), self.dt)

        # 计算控制力矩（使用调制后的速度误差）
        ev_mod = Vb - Vd_mod

        Fe_raw = self.get_FT_value_raw().reshape((-1, 1))
        tau_cmd = self._compute_task_space_torque(
            Jb=Jb,
            M=M,
            desired_accel=dVd_mod,
            Kd=Kd,
            ev=ev_mod,
            fg=fg,
            force_term=F_f + F_virtual,
            qfrc_bias=qfrc_bias,
            Fe_raw=Fe_raw,
        )

        # 保存调试信息
        self.Fd_star_list.append(Fd_star)
        self.Ff_list.append(F_f)
        self.Vb_list.append(Vb)
        self.Ff_activation.append(beta)  # 使用beta作为激活因子
        self.rho_list.append(rho)

        return tau_cmd.reshape((-1,))

    def set_hole_pose(self, pos, R):
        set_body_pose_rotm(self.model, 'hole', _as_np(pos, np.float64), _as_np(R, np.float64))


def generate_plots(data, task_name, mode='gufic', compare_data=None):
    """
    根据仿真数据生成多组可视化结果（仅显示不保存）

    Args:
        data: 主数据字典
        task_name: 任务名称
        mode: 控制模式 ('gufic' 或 'simplified')
        compare_data: 可选，用于对比的数据字典（如果提供，将显示对比图）
    """
    # 启用交互模式以同时显示所有图像
    plt.ion()

    dt = data['dt']
    Fe_arr = data['Fe']
    Fe_raw_arr = data['Fe_raw']
    Fd_arr = data['Fd']
    p_arr = data['p']
    pd_arr = data['pd']
    R_arr = data['R']
    Rd_arr = data['Rd']
    Psi_arr = data['Psi']

    E_tank_arr = data.get('E_tank', np.zeros(len(Fe_arr)))

    rho_arr = data.get('rho', np.ones((len(Fe_arr), 6)))

    # 获取调制因子数据
    activation_force_arr = data.get('activation_force', np.ones(len(Fe_arr)))

    # 构造时间轴
    N = len(Fe_arr)
    t_arr = np.array([i * dt for i in range(N)])

    # 以 20 倍步长下采样，便于绘图
    downsample_factor = 20
    Fe_arr_ds = Fe_arr[::downsample_factor]
    Fe_raw_arr_ds = Fe_raw_arr[::downsample_factor]
    Fd_arr_ds = Fd_arr[::downsample_factor]
    p_arr_ds = p_arr[::downsample_factor]
    pd_arr_ds = pd_arr[::downsample_factor]
    E_tank_arr_ds = E_tank_arr[::downsample_factor]
    rho_arr_ds = rho_arr[::downsample_factor] if len(rho_arr.shape) > 1 else np.ones((len(Fe_arr_ds), 6))
    Psi_arr_ds = Psi_arr[::downsample_factor]
    activation_force_arr_ds = activation_force_arr[::downsample_factor]
    t_arr_ds = t_arr[::downsample_factor]

    # 如果有对比数据，也进行下采样
    if compare_data is not None:
        Fe_arr_compare_ds = compare_data['Fe'][::downsample_factor]
        p_arr_compare_ds = compare_data['p'][::downsample_factor]
        pd_arr_compare_ds = compare_data['pd'][::downsample_factor]
        Psi_arr_compare_ds = compare_data['Psi'][::downsample_factor]
        E_tank_compare_ds = compare_data.get('E_tank', np.zeros(len(compare_data['Fe'])))[::downsample_factor]
        activation_force_compare_ds = compare_data.get('activation_force', np.ones(len(compare_data['Fe'])))[
            ::downsample_factor]

    # 图1：法向力跟踪
    plt.figure(1, figsize=(6, 4))
    plt.plot(t_arr_ds, -Fe_arr_ds[:, 2], 'r', label=f'Actual ({mode})')
    plt.plot(t_arr_ds, Fd_arr_ds[:, 2], 'k:', label='Desired')
    if compare_data is not None:
        plt.plot(t_arr_ds, -Fe_arr_compare_ds[:, 2], 'b--', label=f'Actual ({compare_data.get("mode", "gufic")})')
    plt.grid()
    plt.ylabel('$f_z$ (N)')
    plt.legend()
    plt.xlabel('Time (s)')
    plt.title(f'{task_name.upper()} Task - Force Profile Comparison')
    plt.tight_layout()
    plt.draw()

    # 图2：位置跟踪
    plt.figure(2, figsize=(6, 4.5))
    plt.subplot(311)
    plt.plot(t_arr_ds, p_arr_ds[:, 0], 'r', label=f'Actual ({mode})')
    plt.plot(t_arr_ds, pd_arr_ds[:, 0], 'k:', label='Desired')
    if compare_data is not None:
        plt.plot(t_arr_ds, p_arr_compare_ds[:, 0], 'b--', label=f'Actual ({compare_data.get("mode", "gufic")})')
    plt.grid()
    plt.legend(loc='upper right')
    plt.ylabel('$x$ (m)')
    plt.subplot(312)
    plt.plot(t_arr_ds, p_arr_ds[:, 1], 'r', label=f'Actual ({mode})')
    plt.plot(t_arr_ds, pd_arr_ds[:, 1], 'k:', label='Desired')
    if compare_data is not None:
        plt.plot(t_arr_ds, p_arr_compare_ds[:, 1], 'b--', label=f'Actual ({compare_data.get("mode", "gufic")})')
    plt.grid()
    plt.ylabel('$y$ (m)')
    plt.subplot(313)
    plt.plot(t_arr_ds, p_arr_ds[:, 2], 'r', label=f'Actual ({mode})')
    plt.plot(t_arr_ds, pd_arr_ds[:, 2], 'k:', label='Desired')
    if compare_data is not None:
        plt.plot(t_arr_ds, p_arr_compare_ds[:, 2], 'b--', label=f'Actual ({compare_data.get("mode", "gufic")})')
    plt.grid()
    plt.ylabel('$z$ (m)')
    plt.xlabel('Time (s)')
    plt.suptitle(f'{task_name.upper()} Task - Position Tracking Comparison')
    plt.tight_layout()
    plt.draw()

    # 图3：位置与力综合展示
    plt.figure(3, figsize=(6, 6))
    plt.subplot(411)
    plt.plot(t_arr_ds, p_arr_ds[:, 0], 'r', label='Actual')
    plt.plot(t_arr_ds, pd_arr_ds[:, 0], 'k:', label='Desired')
    plt.grid()
    plt.legend(loc='upper right')
    plt.ylabel('$x$ (m)')
    plt.subplot(412)
    plt.plot(t_arr_ds, p_arr_ds[:, 1], 'r', label='Actual')
    plt.plot(t_arr_ds, pd_arr_ds[:, 1], 'k:', label='Desired')
    plt.grid()
    plt.ylabel('$y$ (m)')
    plt.subplot(413)
    plt.plot(t_arr_ds, p_arr_ds[:, 2], 'r', label='Actual')
    plt.plot(t_arr_ds, pd_arr_ds[:, 2], 'k:', label='Desired')
    plt.grid()
    plt.ylabel('$z$ (m)')
    plt.subplot(414)
    plt.plot(t_arr_ds, -Fe_arr_ds[:, 2], 'r', label='Actual')
    plt.plot(t_arr_ds, Fd_arr_ds[:, 2], 'k:', label='Desired')
    plt.grid()
    plt.ylabel('$f_z$ (N)')
    plt.xlabel('Time (s)')
    plt.legend()
    plt.suptitle(f'{task_name.upper()} Task - Position and Force')
    plt.tight_layout()
    plt.draw()

    # Both controller paths report the same single-axis tank and output factor.
    plt.figure(4, figsize=(8, 6))
    plt.subplot(2, 1, 1)
    plt.plot(t_arr_ds, E_tank_arr_ds, 'r', label='Normal Energy Tank')
    if compare_data is not None:
        plt.plot(t_arr_ds, E_tank_compare_ds, 'b--', label=f'Compare ({compare_data.get("mode", "gufic")})')
    plt.grid()
    plt.ylabel('$E_{tank}$ (J)')
    plt.legend()
    plt.title('Normal Energy Tank')

    plt.subplot(2, 1, 2)
    plt.plot(t_arr_ds, activation_force_arr_ds, 'r', label='Output Scaling Factor ($\\beta$)')
    plt.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
    if compare_data is not None:
        plt.plot(t_arr_ds, activation_force_compare_ds, 'b--',
                 label=f'Compare ({compare_data.get("mode", "gufic")})')
    plt.grid()
    plt.ylabel('$\\beta$')
    plt.xlabel('Time (s)')
    plt.ylim([0, 1.1])
    plt.legend()
    plt.title('Energy-aware Output Scaling')
    plt.suptitle(f'{task_name.upper()} Task - Normal Energy Tank ({mode.upper()})')
    plt.tight_layout()
    plt.draw()

    # 图5：李雅普诺夫函数
    plt.figure(5, figsize=(6, 4.5))
    plt.plot(t_arr_ds, Psi_arr_ds, 'r', label=f'{mode.upper()}')
    if compare_data is not None:
        plt.plot(t_arr_ds, Psi_arr_compare_ds, 'b--', label=f'{compare_data.get("mode", "gufic").upper()}')
        plt.legend()
    plt.grid()
    plt.ylabel('$\Psi$')
    plt.xlabel('Time (s)')
    plt.title(f'{task_name.upper()} Task - Lyapunov Function Comparison')
    plt.tight_layout()
    plt.draw()

    # 显示所有图像并保持窗口
    plt.show(block=True)
    print("All plots displayed simultaneously (not saved)")


def prompt_control_mode(default='gufic'):
    """
    交互式选择控制模式的命令行小工具
    """
    options = {
        '1': 'gufic',
        '2': 'simplified',
        '3': 'compare',
        'g': 'gufic',
        's': 'simplified',
        'c': 'compare'
    }
    prompt_msg = (
        "\n请选择控制模式:\n"
        "  [1] GUFIC（法向单能量罐）\n"
        "  [2] Simplified（法向单能量罐）\n"
        "  [3] Compare（依次运行两种模式）\n"
        f"输入选项 (默认 {default}): "
    )
    while True:
        try:
            user_input = input(prompt_msg).strip().lower()
        except EOFError:
            print(f"未检测到输入，默认使用 {default}")
            return default

        if not user_input:
            print(f"使用默认模式 {default}")
            return default

        if user_input in options:
            selection = options[user_input]
            print(f"已选择控制模式: {selection}")
            return selection

        print("输入无效，请重新输入 1/2/3 或 gufic/simplified/compare。")


def prompt_force_profile(default='time_varying'):
    """
    交互式选择期望力曲线（恒定或随时间变化）
    """
    options = {
        '1': 'constant',
        '2': 'time_varying',
        'c': 'constant',
        't': 'time_varying',
        'constant': 'constant',
        'time_varying': 'time_varying',
        'time-varying': 'time_varying'
    }
    prompt_msg = (
        "\n请选择期望力模式:\n"
        "  [1] Constant（恒定法向力）\n"
        "  [2] Time-varying（分段线性变化）\n"
        f"输入选项 (默认 {default}): "
    )

    while True:
        try:
            user_input = input(prompt_msg).strip().lower()
        except EOFError:
            print(f"未检测到输入，默认使用 {default}")
            return default

        if not user_input:
            print(f"使用默认力模式 {default}")
            return default

        if user_input in options:
            selection = options[user_input]
            print(f"已选择期望力模式: {selection}")
            return selection

        print("输入无效，请输入 1/2 或 constant/time_varying。")


def prompt_yes_no(message, default=True):
    """
    简单的是/否确认提示，支持默认值
    """
    default_str = "Y/n" if default else "y/N"
    prompt_msg = f"{message} ({default_str}): "

    while True:
        try:
            user_input = input(prompt_msg).strip().lower()
        except EOFError:
            print(f"未检测到输入，默认选择 {'开启' if default else '关闭'}。")
            return default

        if not user_input:
            return default

        if user_input in ['y', 'yes', '1']:
            return True
        if user_input in ['n', 'no', '0']:
            return False

        print("请输入 y/n 或留空使用默认值。")


if __name__ == "__main__":
    robot_name = 'indy7'
    show_viewer = True
    randomized_start = False
    inertia_shaping = False
    generate_figures = True

    # 命令行交互式参数
    control_mode = prompt_control_mode(default='gufic')
    virtual_wall_enabled = prompt_yes_no("是否启用虚拟力墙?", default=True)
    pre_contact_slow_enabled = prompt_yes_no("是否启用预接触减速?", default=True)
    force_profile_mode = prompt_force_profile(default='time_varying')

    # 使用直线轨迹任务，与 env_gufic_velocity_field.py 的示例保持一致
    task = 'line'
    # 直线任务在原始 env_gufic_velocity_field.py 中对应的运行时间为 6s
    max_time = 8


    def run_simulation(mode='gufic', force_profile_mode='time_varying'):
        """运行单次仿真的辅助函数"""
        print(f"\n{'=' * 60}")
        print(f"Running simulation with mode: {mode.upper()}")
        print(f"{'=' * 60}\n")

        # 根据模式设置observables
        if mode == 'simplified':
            observables = ['p', 'pd', 'R', 'Rd', 'E_tank', 'Fe', 'Fd', 'Fe_raw', 'Psi', 'rho',
                           'activation_force']
        else:
            observables = ['p', 'pd', 'R', 'Rd', 'E_tank', 'Fe', 'Fd', 'rho', 'Fe_raw', 'Psi',
                           'activation_force']

        RE = RobotEnv(robot_name, show_viewer=show_viewer, max_time=max_time, fz=10,
                      observables=observables, fix_camera=True,
                      randomized_start=randomized_start, inertia_shaping=inertia_shaping,
                      mode=mode, virtual_wall_enabled=virtual_wall_enabled,
                      pre_contact_slow_enabled=pre_contact_slow_enabled,
                      force_profile_mode=force_profile_mode)

        dt = RE.dt
        max_iter = RE.max_iter

        # 初始化观测量字典
        data = {}
        for val in observables:
            data[val] = []

        # 执行仿真循环
        for i in range(max_iter):
            obs, reward, done, info = RE.step()
            obs_dict = RE._build_obs_dict()

            for val in observables:
                data[val].append(_as_np(obs_dict[val]))

            if show_viewer:
                if i % 10 == 0:
                    RE.viewer.sync()

            if i % 1000 == 0:
                print(f"Time Step: {i}")

            if done:
                break

        if show_viewer:
            RE.viewer.close()

        # 将列表转换为数组
        for val in observables:
            data[val] = np.asarray(data[val])

        data['dt'] = dt
        data['mode'] = mode
        data['force_profile_mode'] = force_profile_mode

        return data


    # 根据控制模式运行仿真
    if control_mode == 'compare':
        # 对比模式：运行两种控制器并对比
        print("\n" + "=" * 60)
        print("COMPARISON MODE: Running both controllers")
        print("=" * 60 + "\n")

        # 运行GUFIC控制器
        data_gufic = run_simulation(mode='gufic', force_profile_mode=force_profile_mode)

        # 运行简化控制器
        data_simplified = run_simulation(mode='simplified', force_profile_mode=force_profile_mode)

        # 生成对比图
        if generate_figures:
            print("\nGenerating comparison plots...")
            # 使用GUFIC数据作为主数据，简化数据作为对比数据
            generate_plots(data_gufic, task, mode='gufic', compare_data=data_simplified)
            print("Finished generating comparison plots")

            # 也可以单独显示简化模式的结果
            print("\nGenerating simplified mode plots...")
            generate_plots(data_simplified, task, mode='simplified', compare_data=data_gufic)
            print("Finished generating simplified mode plots")

    elif control_mode in ['gufic', 'simplified']:
        # 单模式运行
        data = run_simulation(mode=control_mode, force_profile_mode=force_profile_mode)

        # 生成图像
        if generate_figures:
            print("Generating plots...")
            generate_plots(data, task, mode=control_mode)
            print("Finished generating plots")

    else:
        raise ValueError(f"Invalid control_mode: {control_mode}. Must be 'gufic', 'simplified', or 'compare'")
