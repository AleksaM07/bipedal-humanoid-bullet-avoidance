import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env
from loguru import logger

from biomechanics_model import (
    LEG_ACTUATED_JOINTS,
    TRUNK_ACTUATED_JOINTS,
    HumanSpec,
    build_trainable_scene_xml,
)
from bvh_reference import load_bvh_references
from config import default_biomechanics_env_config, resolve_project_path
from curriculum import (
    CurriculumConfig,
    CurriculumState,
    command_for_level,
    command_hold_steps_for_level,
    curriculum_performance_score,
    update_curriculum_state,
)
from goal_locomotion import (
    APPROACH,
    GoalConfig,
    GoalState,
    goal_command,
    goal_observation,
    goal_reward,
    init_goal_state,
    update_goal_state,
)
from motion.dataset import load_processed_dataset
from phase1_backends import (
    make_data_kwargs,
    put_model_for_backend,
    select_data,
)
from phase1_termination import TERMINATION_REASON, TERMINATION_REASON_NAMES


@contextmanager
def _environment_stage(name: str):
    """Log environment construction stages with a long-operation heartbeat."""
    started = time.perf_counter()
    start_timestamp = datetime.now(timezone.utc).isoformat()
    stop = threading.Event()
    logger.info(
        "phase1 stage start | stage={} | timestamp={} | update_index=None | "
        "transitions=0",
        name,
        start_timestamp,
    )

    def heartbeat() -> None:
        while not stop.wait(30.0):
            logger.info(
                "[phase1_amp.train] stage={} elapsed={:.1f}s still_running=true",
                name,
                time.perf_counter() - started,
            )

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1.0)
        logger.info(
            "phase1 stage done | stage={} | timestamp={} | "
            "duration_seconds={:.3f} | update_index=None | transitions=0",
            name,
            datetime.now(timezone.utc).isoformat(),
            time.perf_counter() - started,
        )


def load_qpos_from_mjdata_file(path: str | Path, expected_size: int) -> np.ndarray:
    """Ucita QPOS blok iz MJDATA-style tekst fajla.
    ne korisitm, ovo je ideja da menjam pozu, al nisam se bavio"""
    qpos_path = resolve_project_path(path)
    text = qpos_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    start_index = 0
    for index, line in enumerate(lines):
        if line.strip().upper() == "QPOS":
            start_index = index + 1
            break

    qpos_lines = []
    for line in lines[start_index:]:
        stripped = line.strip()
        if qpos_lines and stripped.isalpha():
            break
        qpos_lines.append(line)

    values = [
        float(value)
        for value in re.findall(
            r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?",
            "\n".join(qpos_lines),
        )
    ]
    if len(values) != expected_size:
        raise ValueError(
            f"{qpos_path} ima {len(values)} QPOS vrednosti, "
            f"a model ocekuje nq={expected_size}."
        )
    return np.asarray(values, dtype=np.float64)

class BiomechanicsJoystickEnv(mjx_env.MjxEnv): # MuJoCo Playground environment, da bi bio pravi env mora da ima reset i step
    """Joystick locomotion env za humanoida iz `mujoco-biomechanics`."""

    WORLD_GRAVITY = jp.array([0.0, 0.0, -1.0])

    FOOT_SOLE_GEOMS = ("left_foot_sole", "right_foot_sole")
    FOOT_CONTACT_PRELOAD = 0.005
    FOOT_CONTACT_HEIGHT = 0.095
    FOOT_CONTACT_DISTANCE = 0.01
    FORWARD_SLOW_COMMAND_RANGE = (0.02, 0.12)
    FORWARD_SLOW_ZERO_COMMAND_PROBABILITY = 0.25
    FORWARD_COMMAND_RANGE = (0.15, 0.35)
    STEER_X_COMMAND_RANGE = (0.05, 0.60)
    STEER_Y_COMMAND_RANGE = (-0.20, 0.20)
    STEER_YAW_COMMAND_RANGE = (-0.35, 0.35)
    STEER_ZERO_COMMAND_PROBABILITY = 0.05
    STANDARD_EASY_X_COMMAND_RANGE = (-0.25, 0.65)
    STANDARD_EASY_Y_COMMAND_RANGE = (-0.25, 0.25)
    STANDARD_EASY_YAW_COMMAND_RANGE = (-0.45, 0.45)
    STANDARD_EASY_ZERO_COMMAND_PROBABILITY = 0.10
    STANDARD_X_COMMAND_RANGE = (-0.6, 0.8)
    STANDARD_Y_COMMAND_RANGE = (-0.45, 0.45)
    STANDARD_YAW_COMMAND_RANGE = (-0.8, 0.8)
    ZERO_COMMAND_PROBABILITY = 0.0
    STANDARD_ZERO_COMMAND_PROBABILITY = 0.1
    NEUTRAL_JOINT_POSE = {
        "left_hip_x": 0.18,
        "left_hip_y": 0.0,
        "left_hip_z": 0.03,
        "left_knee_z": -0.15,
        "left_ankle_y": 0.05,
        "left_ankle_z": 0.05,
        "right_hip_x": -0.18,
        "right_hip_y": 0.0,
        "right_hip_z": 0.03,
        "right_knee_z": -0.15,
        "right_ankle_y": -0.05,
        "right_ankle_z": 0.05,
    }
    TRUNK_ACTION_SCALE = {
        "abdomen_x": 0.08,
        "abdomen_y": 0.06,
        "abdomen_z": 0.08,
        "pelvis_x": 0.05,
        "pelvis_y": 0.04,
        "pelvis_z": 0.05,
    }
    LEG_ACTION_SCALE = {
        "left_hip_x": 0.35,
        "right_hip_x": 0.35,
        "left_hip_y": 0.12,
        "right_hip_y": 0.12,
        "left_hip_z": 0.14,
        "right_hip_z": 0.14,
        "left_knee_z": 0.55,
        "right_knee_z": 0.55,
        "left_ankle_y": 0.24,
        "right_ankle_y": 0.24,
        "left_ankle_z": 0.08,
        "right_ankle_z": 0.08,
    }
    POSTURE_STD_STANDING = {
        "trunk": 0.06,
        "hip_stride": 0.08,
        "knee": 0.10,
        "ankle_pitch": 0.07,
        "hip_lateral": 0.06,
        "ankle_lateral": 0.05,
    }
    POSTURE_STD_WALKING = {
        "trunk": 0.09,
        "hip_stride": 0.38,
        "knee": 0.55,
        "ankle_pitch": 0.24,
        "hip_lateral": 0.14,
        "ankle_lateral": 0.08,
    }
    INIT_TRUNK_NOISE = 0.005
    INIT_LEG_NOISE = 0.02
    HEIGHT_PENALTY_START_RATIO = 0.9
    MIN_STANDING_HEIGHT_RATIO = 0.6
    ALIVE_REWARD_SCALE = 0.05
    ACTION_COST_SCALE = 0.01
    ACTION_RATE_COST_SCALE = 0.005
    BASE_HEIGHT_REWARD_SCALE = 0.6
    POSTURE_REWARD_SCALE = 0.02
    VARIABLE_POSTURE_REWARD_SCALE = 0.45
    VARIABLE_POSTURE_COST_SCALE = 0.08
    TRUNK_POSTURE_COST_SCALE = 0.25
    VELOCITY_TRACKING_REWARD_SCALE = 1.5
    FORWARD_PROGRESS_REWARD_SCALE = 1.0
    UPRIGHT_REWARD_SCALE = 0.3
    HEAD_UP_REWARD_SCALE = 0.1
    OVERSPEED_COST_SCALE = 0.75
    VERTICAL_VELOCITY_COST_SCALE = 0.05
    ANGULAR_VELOCITY_COST_SCALE = 0.02
    GAIT_PERIOD_STEPS = 50
    FOOT_CLEARANCE_TARGET = 0.08
    FOOT_CLEARANCE_REWARD_SCALE = 1.1
    STANCE_CONTACT_REWARD_SCALE = 0.3
    FOOT_SLIP_FREE_SPEED = 0.03
    FOOT_SLIP_COST_SCALE = 1.0
    SWING_FOOT_DRAG_COST_SCALE = 2.0
    SWING_CLEARANCE_DEFICIT_COST_SCALE = 1.5
    REFERENCE_GAIT_REWARD_SCALE = 0.35
    REFERENCE_GAIT_ERROR_SCALE = 8.0
    REFERENCE_VELOCITY_REWARD_SCALE = 0.15
    REFERENCE_VELOCITY_ERROR_SCALE = 0.25
    CONTACT_FORCE_COST_SCALE = 1e-4
    CONTACT_FORCE_COST_CLIP = 1000.0
    STUCK_COMMAND_THRESHOLD = 0.10
    STUCK_VELOCITY_THRESHOLD = 0.05
    STUCK_PENALTY = 1.0
    MOTION_INIT_MAX_ATTEMPTS = 8
    LOW_HEIGHT_COST_SCALE = 20.0
    REWARD_MIN = -5.0
    REWARD_MAX = 3.0
    FALL_REWARD = -25.0

    def __init__( #ovo je sta se desi kad pozovem klasu
        self,
        env_version: str = "standard",
        human_spec: HumanSpec = HumanSpec(),
        config: config_dict.ConfigDict | None = None,
        config_overrides: dict | None = None,
    ) -> None:
        if config is None:
            config = default_biomechanics_env_config()
        super().__init__(config, config_overrides)
        with _environment_stage("env/load_xml"):
            configured_xml_path = self._config.get("xml_path", None)
            if configured_xml_path:
                self._xml_path = resolve_project_path(configured_xml_path)
            else:
                self._xml_path = build_trainable_scene_xml(env_version, human_spec)
        with _environment_stage("env/build_mujoco_model"):
            self._mj_model = mujoco.MjModel.from_xml_path(str(self._xml_path))
        self._mj_model.opt.timestep = self._sim_dt
        init_q = np.array(self._mj_model.keyframe("a-pose").qpos, copy=True)
        init_q = self._build_initial_qpos(init_q)
        self._physics_backend = self._config.get(
            "physics_backend",
            "mjx_warp" if self._config.impl == "warp" else "mjx_jax",
        )
        with _environment_stage("env/convert_model_to_backend"):
            try:
                self._mjx_model = put_model_for_backend(
                    self._mj_model,
                    backend=self._physics_backend,
                    graph_mode=self._config.get("warp_graph_mode", "warp"),
                )
            except Exception as exc:
                raise RuntimeError(
                    "Requested MuJoCo physics backend "
                    f"{self._physics_backend!r} is unavailable or incompatible. "
                    "No backend fallback was attempted.\n"
                    f"Backend diagnostic: {exc}"
                ) from exc
        self._init_q = jp.array(init_q)
        self._default_qpos = self._init_q[7:]
        self._actuator_qpos_indices = jp.array([
            self._mj_model.jnt_qposadr[joint_id]
            for joint_id in self._mj_model.actuator_trnid[:, 0]
        ])
        self._actuator_dof_indices = jp.array([
            self._mj_model.jnt_dofadr[joint_id]
            for joint_id in self._mj_model.actuator_trnid[:, 0]
        ])
        actuator_joint_names = tuple(
            mujoco.mj_id2name(
                self._mj_model,
                mujoco.mjtObj.mjOBJ_JOINT,
                int(joint_id),
            )
            for joint_id in self._mj_model.actuator_trnid[:, 0]
        )
        supported_joint_orders = (
            TRUNK_ACTUATED_JOINTS + LEG_ACTUATED_JOINTS,
            LEG_ACTUATED_JOINTS,
        )
        if actuator_joint_names not in supported_joint_orders:
            raise RuntimeError(
                "Neocekivan redosled aktuatora u generated XML-u: "
                f"{actuator_joint_names}"
            )
        self._actuator_joint_names = actuator_joint_names
        self._trunk_actuator_mask = jp.array([
            joint_name in TRUNK_ACTUATED_JOINTS
            for joint_name in actuator_joint_names
        ])
        self._action_scale = jp.array([
            self._joint_action_scale(joint_name)
            for joint_name in actuator_joint_names
        ])
        posture_std_pairs = [
            self._variable_posture_std_pair(joint_name)
            for joint_name in actuator_joint_names
        ]
        self._posture_std_standing = jp.array([
            std_pair[0] for std_pair in posture_std_pairs
        ])
        self._posture_std_walking = jp.array([
            std_pair[1] for std_pair in posture_std_pairs
        ])
        self._init_actuator_noise = jp.array([
            self.INIT_TRUNK_NOISE
            if joint_name in TRUNK_ACTUATED_JOINTS
            else self.INIT_LEG_NOISE
            for joint_name in actuator_joint_names
        ])
        self._torque_injection_scale = jp.array([
            0.2 if joint_name in TRUNK_ACTUATED_JOINTS else 1.0
            for joint_name in actuator_joint_names
        ])
        self._reference_gait_mask = jp.array([
            joint_name
            in {
                "left_hip_x",
                "right_hip_x",
                "left_knee_z",
                "right_knee_z",
                "left_ankle_y",
                "right_ankle_y",
            }
            for joint_name in actuator_joint_names
        ])
        self._reference_gait_sin_offsets = jp.array([
            {
                "left_hip_x": 0.22,
                "right_hip_x": -0.22,
                "left_ankle_y": -0.12,
                "right_ankle_y": 0.12,
            }.get(joint_name, 0.0)
            for joint_name in actuator_joint_names
        ])
        self._reference_gait_pos_sin_offsets = jp.array([
            {"left_knee_z": -0.45}.get(joint_name, 0.0)
            for joint_name in actuator_joint_names
        ])
        self._reference_gait_neg_sin_offsets = jp.array([
            {"right_knee_z": -0.45}.get(joint_name, 0.0)
            for joint_name in actuator_joint_names
        ])
        self._left_knee_actuator_index = actuator_joint_names.index("left_knee_z")
        self._right_knee_actuator_index = actuator_joint_names.index("right_knee_z")
        self._actuator_qpos_lower_limits_np = np.array([
            self._mj_model.jnt_range[joint_id, 0]
            if self._mj_model.jnt_limited[joint_id]
            else -np.inf
            for joint_id in self._mj_model.actuator_trnid[:, 0]
        ])
        self._actuator_qpos_upper_limits_np = np.array([
            self._mj_model.jnt_range[joint_id, 1]
            if self._mj_model.jnt_limited[joint_id]
            else np.inf
            for joint_id in self._mj_model.actuator_trnid[:, 0]
        ])
        self._actuator_qpos_lower_limits = jp.array(
            self._actuator_qpos_lower_limits_np
        )
        self._actuator_qpos_upper_limits = jp.array(
            self._actuator_qpos_upper_limits_np
        )
        self._default_ctrl = self._init_q[self._actuator_qpos_indices]
        self._bvh_reference_qpos_targets = jp.expand_dims(
            jp.expand_dims(self._default_ctrl, axis=0),
            axis=0,
        )
        self._bvh_reference_qvel_targets = jp.zeros_like(
            self._bvh_reference_qpos_targets
        )
        self._bvh_reference_frame_times = jp.array([self.dt], dtype=jp.float32)
        self._bvh_reference_frame_counts = jp.array([1], dtype=jp.int32)
        self._bvh_reference_clip_count = 1
        self._configure_bvh_reference()
        self._configure_phase1_task()
        self._configure_motion_initialization()
        self._n_substeps = int(round(self._ctrl_dt / self._sim_dt))
        self._torso_body_id = self._mj_model.body("thorax").id
        self._head_body_id = self._mj_model.body("head").id
        self._floor_geom_id = self._mj_model.geom("floor").id
        self._left_foot_sole_geom_id = self._mj_model.geom("left_foot_sole").id
        self._right_foot_sole_geom_id = self._mj_model.geom("right_foot_sole").id
        self._foot_geom_ids = jp.array([
            self._left_foot_sole_geom_id,
            self._right_foot_sole_geom_id,
        ])
        # Allocate MJX Data once outside jax.vmap/jit. Warp contact buffers are
        # DATA_NON_VMAP (shape naconmax); creating them inside vmap(reset) wraps
        # int32[naconmax] in a BatchTracer that escapes the transform.
        self._refresh_reset_data_template()
        self._configure_policy_observation_layout()

    def _refresh_reset_data_template(self) -> None:
        """Rebuild pristine reset Data after eager resets/forwards.

        An eager ``env.reset`` / ``mjx.forward`` can leave Warp contact buffers
        in a state where a later ``jit(vmap(reset))`` leaks ``int32[naconmax]``
        BatchTracers. Physics-only smoke (no prior eager reset) does not hit
        that path; production manifest/sample resets do.
        """
        with _environment_stage("env/make_reset_data_template"):
            self._reset_data_template = mjx.make_data(
                self._mj_model,
                **make_data_kwargs(
                    self._physics_backend,
                    self._config.get("warp_naconmax", None),
                    self._config.get("warp_njmax", None),
                ),
            ).replace(ctrl=self._default_ctrl)

    def _fresh_reset_data(self) -> mjx.Data:
        """Return reset Data without host-allocating under JAX transforms."""
        return self._reset_data_template.replace(ctrl=self._default_ctrl)

    def _configure_phase1_task(self) -> None:
        """Resolve immutable Phase 1 curriculum and goal settings."""
        self._curriculum_config = CurriculumConfig()
        dwell_steps = int(
            round(float(self._config.goal_dwell_time_seconds) / self.dt)
        )
        self._goal_config = GoalConfig(
            target_radius=float(self._config.goal_target_radius),
            brake_radius=float(self._config.goal_brake_radius),
            speed_tolerance=float(self._config.goal_speed_tolerance),
            yaw_tolerance_rad=float(self._config.goal_yaw_tolerance_rad),
            dwell_steps=dwell_steps,
        )
        if not np.isclose(dwell_steps * self.dt, 1.5, atol=1e-9):
            raise ValueError(
                "Phase 1 dwell must equal exactly 1.5 seconds in simulation time."
            )

    def _configure_motion_initialization(self) -> None:
        """Load static retargeted motion arrays for optional random resets."""
        self._motion_init_qpos = jp.reshape(self._init_q, (1, 1, -1))
        self._motion_init_qvel = jp.zeros((1, 1, self._mjx_model.nv))
        self._motion_init_frame_counts = jp.ones((1,), dtype=jp.int32)
        self._motion_init_valid_clip_ids = jp.zeros((1,), dtype=jp.int32)
        if not self._config.get("random_motion_init", False):
            return
        dataset_path = self._config.get("motion_init_dataset", None)
        if not dataset_path:
            raise ValueError("random_motion_init requires motion_init_dataset.")
        dataset = load_processed_dataset(dataset_path)
        if dataset.qpos.shape[-1] != self._mjx_model.nq:
            raise ValueError("Motion initialization qpos does not match canonical XML.")
        if dataset.qvel.shape[-1] != self._mjx_model.nv:
            raise ValueError("Motion initialization qvel does not match canonical XML.")
        valid_clip_ids = np.nonzero(np.asarray(dataset.frame_counts) > 0)[0]
        if valid_clip_ids.size == 0:
            raise ValueError("Motion initialization dataset has no non-empty clips.")
        self._motion_init_qpos = jp.asarray(dataset.qpos)
        self._motion_init_qvel = jp.asarray(dataset.qvel)
        self._motion_init_frame_counts = jp.asarray(dataset.frame_counts)
        self._motion_init_valid_clip_ids = jp.asarray(valid_clip_ids, dtype=jp.int32)

    def _configure_policy_observation_layout(self) -> None:
        """Reconstruct the policy observation layout saved in a checkpoint."""
        self._include_gait_phase_observation = True
        self._include_reference_target_observation = bool(
            self._config.get("reference_target_observation", False)
        )

        expected_size = self._config.get("policy_observation_size", None)
        if expected_size is None:
            return

        if self._config.get("goal_conditioned", False):
            return

        base_size = (
            12
            + (self._mj_model.nq - 7)
            + (self._mj_model.nv - 6)
            + self.action_size
        )
        optional_size = int(expected_size) - base_size
        layouts = {
            0: (False, False),
            2: (True, False),
            self.action_size: (False, True),
            self.action_size + 2: (True, True),
        }
        if optional_size not in layouts:
            raise ValueError(
                "Checkpoint observation layout ne odgovara izabranom XML-u: "
                f"checkpoint={expected_size}, osnovni_env={base_size}, "
                f"action_size={self.action_size}."
            )

        (
            self._include_gait_phase_observation,
            self._include_reference_target_observation,
        ) = layouts[optional_size]

    def _joint_action_scale(self, joint_name: str) -> float:
        """Unitree-style action prior: stride joints move more than twist joints."""
        global_scale = float(self._config.action_scale) / 0.5
        if joint_name in self.TRUNK_ACTION_SCALE:
            return self.TRUNK_ACTION_SCALE[joint_name] * global_scale
        if self._config.get("legacy_action_prior", False):
            return float(self._config.action_scale)
        if joint_name in self.LEG_ACTION_SCALE:
            return self.LEG_ACTION_SCALE[joint_name] * global_scale
        return float(self._config.action_scale)

    @classmethod
    def _variable_posture_std_pair(cls, joint_name: str) -> tuple[float, float]:
        """Vrati standing/walking toleranciju za promenljivi posture prior."""
        if joint_name in TRUNK_ACTUATED_JOINTS:
            category = "trunk"
        elif joint_name in {"left_hip_x", "right_hip_x"}:
            category = "hip_stride"
        elif joint_name in {"left_knee_z", "right_knee_z"}:
            category = "knee"
        elif joint_name in {"left_ankle_y", "right_ankle_y"}:
            category = "ankle_pitch"
        elif joint_name in {"left_ankle_z", "right_ankle_z"}:
            category = "ankle_lateral"
        else:
            category = "hip_lateral"
        return (
            cls.POSTURE_STD_STANDING[category],
            cls.POSTURE_STD_WALKING[category],
        )

    def _configure_bvh_reference(self) -> None:
        """Ucita BVH referencu ako je trazena u config-u."""
        if self._config.get("reference_gait", "none") != "bvh":
            return
        reference_gait_files = self._reference_gait_files()
        if not reference_gait_files:
            raise ValueError(
                "reference_gait='bvh' trazi bar jedan --reference-gait-file."
            )

        references = load_bvh_references(
            tuple(resolve_project_path(path) for path in reference_gait_files),
            self._actuator_joint_names,
            np.asarray(self._default_ctrl, dtype=np.float32),
            self._actuator_qpos_lower_limits_np,
            self._actuator_qpos_upper_limits_np,
        )
        self._bvh_reference_qpos_targets = jp.array(references.qpos_targets)
        self._bvh_reference_qvel_targets = jp.array(references.qvel_targets)
        self._bvh_reference_frame_times = jp.array(references.frame_times)
        self._bvh_reference_frame_counts = jp.array(references.frame_counts)
        self._bvh_reference_clip_count = len(references.source_paths)

    def _reference_gait_files(self) -> tuple[str, ...]:
        """Vrati BVH fajlove iz config-a kao tuple stringova."""
        reference_gait_file = self._config.get("reference_gait_file", None)
        if reference_gait_file is None:
            return ()
        if isinstance(reference_gait_file, str):
            return tuple(
                path.strip()
                for path in reference_gait_file.split(";")
                if path.strip()
            )
        return tuple(str(path) for path in reference_gait_file)

    def _build_initial_qpos(self, fallback_qpos: np.ndarray) -> np.ndarray:
        """Napravi pocetni qpos iz fajla ili iz stabilnije standing-home poze."""
        init_qpos_file = self._config.get("init_qpos_file", None)
        if init_qpos_file:
            qpos = load_qpos_from_mjdata_file(init_qpos_file, self._mj_model.nq)
            return self._prepare_loaded_qpos(qpos)
        return self._apply_locomotion_neutral_pose(fallback_qpos)

    def _prepare_loaded_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """Sanitizuje ucitani qpos i postavi stopala blizu poda."""
        qpos = np.asarray(qpos, dtype=np.float64).copy()
        self._normalize_root_quaternion(qpos)
        self._clip_limited_joints(qpos)
        return self._place_feet_on_floor(qpos)

    def _normalize_root_quaternion(self, qpos: np.ndarray) -> None:
        """Normalizuj free-joint quaternion iz eksternog MJDATA fajla."""
        quat_norm = np.linalg.norm(qpos[3:7])
        if not np.isfinite(quat_norm) or quat_norm < 1e-8:
            raise ValueError("QPOS root quaternion nije validan.")
        qpos[3:7] /= quat_norm

    def _clip_limited_joints(self, qpos: np.ndarray) -> None:
        """Drzi ucitani qpos unutar MuJoCo joint limita."""
        for joint_id in range(self._mj_model.njnt):
            if self._mj_model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
                continue
            if not self._mj_model.jnt_limited[joint_id]:
                continue
            qpos_id = self._mj_model.jnt_qposadr[joint_id]
            lower, upper = self._mj_model.jnt_range[joint_id]
            qpos[qpos_id] = np.clip(qpos[qpos_id], lower, upper)

    def _place_feet_on_floor(self, qpos: np.ndarray) -> np.ndarray:
        """Pomeraj root Z tako da najnizi djon pocne sa malim preload kontaktom."""
        data = mujoco.MjData(self._mj_model)
        data.qpos[:] = qpos
        mujoco.mj_forward(self._mj_model, data)
        qpos[2] -= self._minimum_geom_z(data) + self.FOOT_CONTACT_PRELOAD
        return qpos

    def _apply_locomotion_neutral_pose(self, qpos: np.ndarray) -> np.ndarray:
        """Centira akcije oko stabilnije stojece poze, ne oko krute A-poze."""
        for joint_name, joint_value in self.NEUTRAL_JOINT_POSE.items():
            joint_id = mujoco.mj_name2id(
                self._mj_model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_name,
            )
            qpos[self._mj_model.jnt_qposadr[joint_id]] = joint_value

        return self._place_feet_on_floor(qpos)

    def _minimum_geom_z(self, data: mujoco.MjData) -> float:
        """Vraca najnizu world-Z tacku djonova u trenutnoj pozi."""
        min_z = np.inf
        for geom_name in self.FOOT_SOLE_GEOMS:
            geom_id = mujoco.mj_name2id(
                self._mj_model,
                mujoco.mjtObj.mjOBJ_GEOM,
                geom_name,
            )
            min_z = min(min_z, self._geom_min_z(data, geom_id))
        return float(min_z)

    def _geom_min_z(self, data: mujoco.MjData, geom_id: int) -> float:
        """Proceni donju Z tacku za foot geom, uz ispravan capsule tretman."""
        geom_pos = data.geom_xpos[geom_id]
        geom_xmat = data.geom_xmat[geom_id].reshape(3, 3)
        geom_size = self._mj_model.geom_size[geom_id]
        geom_type = self._mj_model.geom_type[geom_id]

        if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            min_z = np.inf
            for signs in product((-1.0, 1.0), repeat=3):
                corner = geom_pos + geom_xmat @ (geom_size * np.array(signs))
                min_z = min(min_z, corner[2])
            return float(min_z)

        if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            return float(geom_pos[2] - geom_size[0])

        if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
            radius = geom_size[0]
            half_length = geom_size[1]
            axis = geom_xmat[:, 2]
            endpoint_a = geom_pos + axis * half_length
            endpoint_b = geom_pos - axis * half_length
            return float(min(endpoint_a[2], endpoint_b[2]) - radius)

        # Conservative fallback for simple geoms that may appear in generated feet.
        return float(geom_pos[2] - np.max(geom_size))

    def reset(self, rng: jax.Array) -> mjx_env.State:
        """Resetuje humana u pocetnu pozu i uzorkuje joystick komandu."""
        (
            rng,
            command_key,
            pose_key,
            erfi_key,
            bias_key,
            gait_key,
            bvh_key,
            motion_key,
            heading_key,
            goal_key,
        ) = (
            jax.random.split(rng, 10)
        )
        ctrl = self._default_ctrl
        base_data = self._fresh_reset_data()
        (
            data,
            init_motion_count,
            init_rejected_count,
            init_fallback_count,
        ) = self._sample_reset_data(
            base_data,
            motion_key,
            heading_key,
            pose_key,
        )
        qpos = data.qpos
        command = self.sample_command(command_key)
        info = {
            "rng": rng,
            "warp_world_id": jp.array(0, dtype=jp.int32),
            "command": command,
            "last_action": jp.zeros(self.action_size),
            "episode_torque_offset": self.sample_episode_torque_offset(bias_key),
            "use_rfi": jax.random.bernoulli(erfi_key, p=0.5),
            "step": jp.array(0),
            "gait_step": jax.random.randint(
                gait_key,
                shape=(),
                minval=0,
                maxval=int(self.GAIT_PERIOD_STEPS),
            ),
            "bvh_reference_clip_id": jax.random.randint(
                bvh_key,
                shape=(),
                minval=0,
                maxval=int(self._bvh_reference_clip_count),
            ),
            "last_foot_xy": self._foot_xy(data),
            "terminated": jp.array(False),
            "truncated": jp.array(False),
            "termination_reason": jp.array(TERMINATION_REASON.NONE, dtype=jp.int32),
            "init_motion_count": init_motion_count,
            "init_rejected_count": init_rejected_count,
            "init_fallback_count": init_fallback_count,
        }
        self._initialize_curriculum_info(info, command_key)
        if self._config.get("goal_conditioned", False):
            self._initialize_goal_info(info, data, goal_key)
        obs = self._get_obs(data, info)
        metrics = {
            "reward": jp.array(0.0),
            "tracking_lin_vel": jp.array(0.0),
            "forward_vel": jp.array(0.0),
            "command_norm": jp.array(0.0),
            "command_progress": jp.array(0.0),
            "torso_up": jp.array(1.0),
            "head_up": jp.array(1.0),
            "height": qpos[2],
            "foot_slip": jp.array(0.0),
            "swing_drag": jp.array(0.0),
            "swing_clearance": jp.array(0.0),
            "swing_clearance_deficit": jp.array(0.0),
            "base_height": jp.array(1.0),
            "variable_posture": jp.array(1.0),
            "gait_reward": jp.array(0.0),
            "reference_gait": jp.array(0.0),
            "reference_velocity": jp.array(0.0),
            "contact_force": jp.array(0.0),
            "done_low_height": jp.array(0.0),
            "done_tipped": jp.array(0.0),
            "done_invalid": jp.array(0.0),
            "done": jp.array(0.0),
            "terminated": jp.array(0.0),
            "truncated": jp.array(0.0),
            "termination_reason": jp.array(0.0),
            "init/motion_count": init_motion_count.astype(jp.float32),
            "init/rejected_count": init_rejected_count.astype(jp.float32),
            "init/fallback_count": init_fallback_count.astype(jp.float32),
            **{
                f"termination/{name}": jp.array(0.0)
                for name in TERMINATION_REASON_NAMES.values()
            },
            "curriculum/level": info["curriculum_level"].astype(jp.float32),
            "curriculum/success_ema": info["curriculum_success_ema"],
        }
        if self._config.get("curriculum_enabled", False):
            metrics.update(
                {
                    "curriculum/score": jp.array(0.0),
                    "curriculum/linear_tracking": jp.array(0.0),
                    "curriculum/yaw_tracking": jp.array(0.0),
                    "curriculum/stop_success": jp.array(0.0),
                }
            )
        if self._config.get("goal_conditioned", False):
            initial_goal_state = self._goal_state_from_info(info)
            reset_reward_breakdown, reset_goal_terms = self._get_goal_reward_breakdown(
                data,
                jp.zeros(self.action_size),
                jp.zeros(self.action_size),
                info,
                initial_goal_state,
                initial_goal_state,
            )
            metrics.update(
                {
                    "goal/distance": info["previous_target_distance"],
                    "goal/yaw_error": jp.array(0.0),
                    "goal/success": jp.array(0.0),
                    "goal/connected_goals_count": jp.array(0.0),
                    "goal/dwell_counter": jp.array(0.0),
                    "goal/dwell_valid": jp.array(0.0),
                    "goal/level": info["goal_level"].astype(jp.float32),
                    **reset_goal_terms,
                }
            )
        else:
            reset_reward_breakdown = self._get_reward_breakdown(
                data,
                jp.zeros(self.action_size),
                jp.zeros(self.action_size),
                info,
            )
        self._add_reward_metrics(metrics, reset_reward_breakdown)
        return mjx_env.State(
            data,
            obs,
            jp.array(0.0),
            jp.array(0.0),
            metrics,
            info,
        )

    def _sample_initial_state(
        self,
        motion_key: jax.Array,
        heading_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Sample standing or a valid retargeted motion phase and heading."""
        clip_key, frame_key, use_key = jax.random.split(motion_key, 3)
        clip_id = jax.random.randint(
            clip_key,
            shape=(),
            minval=0,
            maxval=self._motion_init_qpos.shape[0],
        )
        frame_id = jax.random.randint(
            frame_key,
            shape=(),
            minval=0,
            maxval=self._motion_init_frame_counts[clip_id],
        )
        motion_qpos = self._motion_init_qpos[clip_id, frame_id]
        motion_qvel = self._motion_init_qvel[clip_id, frame_id]
        standing_qpos = self._init_q.at[2].set(self._standing_height())
        use_motion = (
            self._config.get("random_motion_init", False)
            and jax.random.bernoulli(
                use_key,
                p=float(self._config.get("motion_init_probability", 0.8)),
            )
        )
        qpos = jp.where(use_motion, motion_qpos, standing_qpos)
        qvel = jp.where(use_motion, motion_qvel, jp.zeros(self._mjx_model.nv))
        qpos = qpos.at[:2].set(jp.zeros(2))
        if self._config.get("random_heading_init", False):
            yaw = jax.random.uniform(heading_key, minval=-jp.pi, maxval=jp.pi)
            qpos, qvel = self._apply_random_heading(qpos, qvel, yaw)
        return qpos, qvel

    def _sample_reset_data(
        self,
        base_data: mjx.Data,
        motion_key: jax.Array,
        heading_key: jax.Array,
        pose_key: jax.Array,
    ) -> tuple[mjx.Data, jax.Array, jax.Array, jax.Array]:
        """Sample a reset state, rejecting terminal motion frames before reset."""
        standing_heading_key, fallback_heading_key, motion_heading_key = jax.random.split(
            heading_key,
            3,
        )
        standing_pose_key, fallback_pose_key, motion_pose_key = jax.random.split(
            pose_key,
            3,
        )
        standing_qpos, standing_qvel = self._sample_standing_initial_state(
            standing_heading_key,
            standing_pose_key,
            apply_noise=True,
        )
        fallback_qpos, fallback_qvel = self._sample_standing_initial_state(
            fallback_heading_key,
            fallback_pose_key,
            apply_noise=False,
        )
        if not self._config.get("random_motion_init", False):
            standing_data = self._build_reset_data(
                base_data,
                standing_qpos,
                standing_qvel,
            )
            return (
                standing_data,
                jp.array(0, dtype=jp.int32),
                jp.array(0, dtype=jp.int32),
                jp.array(0, dtype=jp.int32),
            )

        # MJX-Warp: never select_data()/Data.where on full Data under vmap.
        # Contact buffers are DATA_NON_VMAP (int32[naconmax]); where/merge under
        # BatchTracer leaks them. Physics smoke has random_motion_init=False and
        # passes; the goal preset enables motion init and hit that path.
        if self._physics_backend == "mjx_warp":
            return self._sample_reset_data_warp(
                base_data,
                motion_key,
                motion_heading_key,
                motion_pose_key,
                standing_qpos,
                standing_qvel,
                fallback_qpos,
                fallback_qvel,
            )

        standing_data = self._build_reset_data(base_data, standing_qpos, standing_qvel)
        fallback_data = self._build_reset_data(base_data, fallback_qpos, fallback_qvel)
        use_key, motion_sample_key = jax.random.split(motion_key)
        use_motion = jax.random.bernoulli(
            use_key,
            p=float(self._config.get("motion_init_probability", 0.8)),
        )
        selected_motion_data = fallback_data
        accepted = jp.array(False)
        rejected_count = jp.array(0, dtype=jp.int32)
        motion_count = jp.array(0, dtype=jp.int32)
        next_motion_key = motion_sample_key
        next_heading_key = motion_heading_key
        next_pose_key = motion_pose_key

        for _ in range(self.MOTION_INIT_MAX_ATTEMPTS):
            pending = use_motion & (~accepted)
            next_motion_key, sample_motion_key = jax.random.split(next_motion_key)
            next_heading_key, sample_heading_key = jax.random.split(next_heading_key)
            next_pose_key, sample_pose_key = jax.random.split(next_pose_key)
            candidate_qpos, candidate_qvel = self._sample_motion_initial_state(
                sample_motion_key,
                sample_heading_key,
                sample_pose_key,
            )
            candidate_data = self._build_reset_data(
                base_data,
                candidate_qpos,
                candidate_qvel,
            )
            invalid = self._get_done(candidate_data)
            take_candidate = pending & (~invalid)
            selected_motion_data = select_data(
                selected_motion_data,
                take_candidate,
                candidate_data,
                self._physics_backend,
            )
            motion_count = motion_count + pending.astype(jp.int32)
            rejected_count = rejected_count + (pending & invalid).astype(jp.int32)
            accepted = accepted | take_candidate

        motion_or_fallback = selected_motion_data
        selected_data = select_data(
            standing_data,
            use_motion,
            motion_or_fallback,
            self._physics_backend,
        )
        fallback_count = jp.where(
            use_motion & (~accepted),
            jp.array(1, dtype=jp.int32),
            jp.array(0, dtype=jp.int32),
        )
        return selected_data, motion_count, rejected_count, fallback_count

    def _motion_qpos_qvel_invalid(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
    ) -> jax.Array:
        """Cheap motion-init reject without mjx.forward (Warp vmap safe)."""
        too_low = qpos[2] < (
            self.MIN_STANDING_HEIGHT_RATIO * self._standing_height()
        )
        invalid = jp.isnan(qpos).any() | jp.isnan(qvel).any()
        return too_low | invalid

    def _sample_reset_data_warp(
        self,
        base_data: mjx.Data,
        motion_key: jax.Array,
        motion_heading_key: jax.Array,
        motion_pose_key: jax.Array,
        standing_qpos: jax.Array,
        standing_qvel: jax.Array,
        fallback_qpos: jax.Array,
        fallback_qvel: jax.Array,
    ) -> tuple[mjx.Data, jax.Array, jax.Array, jax.Array]:
        """Motion-init reset that only forwards once and never Data.where's contacts."""
        use_key, motion_sample_key = jax.random.split(motion_key)
        use_motion = jax.random.bernoulli(
            use_key,
            p=float(self._config.get("motion_init_probability", 0.8)),
        )
        selected_qpos = fallback_qpos
        selected_qvel = fallback_qvel
        accepted = jp.array(False)
        rejected_count = jp.array(0, dtype=jp.int32)
        motion_count = jp.array(0, dtype=jp.int32)
        next_motion_key = motion_sample_key
        next_heading_key = motion_heading_key
        next_pose_key = motion_pose_key

        for _ in range(self.MOTION_INIT_MAX_ATTEMPTS):
            pending = use_motion & (~accepted)
            next_motion_key, sample_motion_key = jax.random.split(next_motion_key)
            next_heading_key, sample_heading_key = jax.random.split(next_heading_key)
            next_pose_key, sample_pose_key = jax.random.split(next_pose_key)
            candidate_qpos, candidate_qvel = self._sample_motion_initial_state(
                sample_motion_key,
                sample_heading_key,
                sample_pose_key,
            )
            invalid = self._motion_qpos_qvel_invalid(candidate_qpos, candidate_qvel)
            take_candidate = pending & (~invalid)
            selected_qpos = jp.where(take_candidate, candidate_qpos, selected_qpos)
            selected_qvel = jp.where(take_candidate, candidate_qvel, selected_qvel)
            motion_count = motion_count + pending.astype(jp.int32)
            rejected_count = rejected_count + (pending & invalid).astype(jp.int32)
            accepted = accepted | take_candidate

        qpos = jp.where(use_motion, selected_qpos, standing_qpos)
        qvel = jp.where(use_motion, selected_qvel, standing_qvel)
        data = self._build_reset_data(base_data, qpos, qvel)
        fallback_count = jp.where(
            use_motion & (~accepted),
            jp.array(1, dtype=jp.int32),
            jp.array(0, dtype=jp.int32),
        )
        return data, motion_count, rejected_count, fallback_count

    def _build_reset_data(
        self,
        base_data: mjx.Data,
        qpos: jax.Array,
        qvel: jax.Array,
    ) -> mjx.Data:
        """Build and forward one candidate reset state."""
        return mjx.forward(
            self._mjx_model,
            base_data.replace(qpos=qpos, qvel=qvel),
        )

    def _sample_standing_initial_state(
        self,
        heading_key: jax.Array,
        pose_key: jax.Array,
        *,
        apply_noise: bool,
    ) -> tuple[jax.Array, jax.Array]:
        """Return the known valid standing init, optionally with reset noise."""
        qpos = self._init_q.at[:2].set(jp.zeros(2))
        qvel = jp.zeros(self._mjx_model.nv)
        if self._config.get("random_heading_init", False):
            yaw = jax.random.uniform(heading_key, minval=-jp.pi, maxval=jp.pi)
            qpos, qvel = self._apply_random_heading(qpos, qvel, yaw)
        if apply_noise:
            qpos = self._apply_initial_pose_noise(qpos, pose_key)
        return qpos, qvel

    def _sample_motion_initial_state(
        self,
        motion_key: jax.Array,
        heading_key: jax.Array,
        pose_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Sample one coherent motion frame and transform it into reset space."""
        clip_key, frame_key = jax.random.split(motion_key)
        clip_index = jax.random.randint(
            clip_key,
            shape=(),
            minval=0,
            maxval=self._motion_init_valid_clip_ids.shape[0],
        )
        clip_id = self._motion_init_valid_clip_ids[clip_index]
        frame_count = jp.maximum(self._motion_init_frame_counts[clip_id], 1)
        frame_id = jax.random.randint(
            frame_key,
            shape=(),
            minval=0,
            maxval=frame_count,
        )
        qpos = self._motion_init_qpos[clip_id, frame_id]
        qvel = self._motion_init_qvel[clip_id, frame_id]
        qpos = qpos.at[3:7].set(
            qpos[3:7] / jp.maximum(jp.linalg.norm(qpos[3:7]), 1e-8)
        )
        qpos = qpos.at[:2].set(jp.zeros(2))
        if self._config.get("random_heading_init", False):
            yaw = jax.random.uniform(heading_key, minval=-jp.pi, maxval=jp.pi)
            qpos, qvel = self._apply_random_heading(qpos, qvel, yaw)
        qpos = self._apply_initial_pose_noise(qpos, pose_key)
        return qpos, qvel

    def _apply_initial_pose_noise(
        self,
        qpos: jax.Array,
        pose_key: jax.Array,
    ) -> jax.Array:
        """Apply the existing actuator-space reset noise to a candidate qpos."""
        pose_noise = (
            jax.random.uniform(
                pose_key,
                shape=(self.action_size,),
                minval=-1.0,
                maxval=1.0,
            )
            * self._init_actuator_noise
            * float(self._config.get("state_perturbation_scale", 0.01))
            / 0.01
        )
        return qpos.at[self._actuator_qpos_indices].add(pose_noise)

    def _apply_random_heading(
        self,
        qpos: jax.Array,
        qvel: jax.Array,
        yaw: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Rotate a reset state by world yaw while keeping qpos/qvel coherent."""
        qpos = qpos.at[3:7].set(self._apply_heading(qpos[3:7], yaw))
        c, s = jp.cos(yaw), jp.sin(yaw)
        world_linear = qvel[:3]
        rotated_linear = jp.array(
            [
                c * world_linear[0] - s * world_linear[1],
                s * world_linear[0] + c * world_linear[1],
                world_linear[2],
            ]
        )
        world_angular = qvel[3:6]
        rotated_angular = jp.array(
            [
                c * world_angular[0] - s * world_angular[1],
                s * world_angular[0] + c * world_angular[1],
                world_angular[2],
            ]
        )
        qvel = qvel.at[:3].set(rotated_linear)
        qvel = qvel.at[3:6].set(rotated_angular)
        return qpos, qvel

    @staticmethod
    def _apply_heading(quaternion: jax.Array, yaw: jax.Array) -> jax.Array:
        """Left-multiply a MuJoCo [w, x, y, z] quaternion by world yaw."""
        half = 0.5 * yaw
        yaw_quat = jp.array([jp.cos(half), 0.0, 0.0, jp.sin(half)])
        w1, x1, y1, z1 = yaw_quat
        w2, x2, y2, z2 = quaternion
        result = jp.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
        )
        return result / jp.maximum(jp.linalg.norm(result), 1e-8)

    def _root_yaw(self, data: mjx.Data) -> jax.Array:
        w, x, y, z = data.qpos[3:7]
        return jp.arctan2(
            2.0 * (w * z + x * y),
            1.0 - 2.0 * (y * y + z * z),
        )

    def _initialize_curriculum_info(self, info: dict, rng: jax.Array) -> None:
        level = jp.array(
            int(self._config.get("curriculum_start_level", 0)),
            dtype=jp.int32,
        )
        info.update(
            {
                "curriculum_level": level,
                "curriculum_success_ema": jp.array(0.0),
                "curriculum_episodes_at_level": jp.array(0, dtype=jp.int32),
                "curriculum_success_count": jp.array(0, dtype=jp.int32),
                "curriculum_failure_count": jp.array(0, dtype=jp.int32),
                "curriculum_promotion_count": jp.array(0, dtype=jp.int32),
                "curriculum_demotion_count": jp.array(0, dtype=jp.int32),
                "command_hold_counter": jp.array(0, dtype=jp.int32),
                "last_amp_style": jp.array(0.0),
            }
        )
        if self._config.get("curriculum_enabled", False):
            info["command"] = command_for_level(
                rng,
                level[None],
                self._curriculum_config,
            )[0]

    def _initialize_goal_info(
        self,
        info: dict,
        data: mjx.Data,
        rng: jax.Array,
    ) -> None:
        goal_level = jp.array(
            int(self._config.get("goal_start_level", 0)),
            dtype=jp.int32,
        )
        goal_state = init_goal_state(
            rng,
            data.qpos[:2][None, :],
            self._root_yaw(data)[None],
            goal_level[None],
            self._goal_config,
        )
        self._store_goal_state(info, goal_state)
        info.update(
            {
                "goal_level": goal_level,
                "goal_success_ema": jp.array(0.0),
                "goals_at_level": jp.array(0, dtype=jp.int32),
                "goal_promotion_count": jp.array(0, dtype=jp.int32),
            }
        )
        info["command"] = goal_command(
            goal_state,
            data.qpos[:2][None, :],
            self._root_yaw(data)[None],
            self._goal_config,
        )[0]

    @staticmethod
    def _goal_state_from_info(info: dict) -> GoalState:
        return GoalState(
            target_xy=info["target_position"][None, :],
            final_yaw=info["target_final_yaw"][None],
            phase=info["goal_phase"][None],
            dwell_counter=info["dwell_counter"][None],
            previous_distance=info["previous_target_distance"][None],
            connected_goals_count=info["connected_goals_count"][None],
        )

    @staticmethod
    def _store_goal_state(info: dict, state: GoalState) -> None:
        info["target_position"] = state.target_xy[0]
        info["target_final_yaw"] = state.final_yaw[0]
        info["goal_phase"] = state.phase[0]
        info["dwell_counter"] = state.dwell_counter[0]
        info["previous_target_distance"] = state.previous_distance[0]
        info["connected_goals_count"] = state.connected_goals_count[0]

    def _curriculum_state_from_info(self, info: dict) -> CurriculumState:
        return CurriculumState(
            level=info["curriculum_level"][None],
            success_ema=info["curriculum_success_ema"][None],
            episodes_at_level=info["curriculum_episodes_at_level"][None],
            episode_success_count=info["curriculum_success_count"][None],
            episode_failure_count=info["curriculum_failure_count"][None],
            promotion_count=info["curriculum_promotion_count"][None],
            demotion_count=info["curriculum_demotion_count"][None],
        )

    @staticmethod
    def _store_curriculum_state(info: dict, state: CurriculumState) -> None:
        info["curriculum_level"] = state.level[0]
        info["curriculum_success_ema"] = state.success_ema[0]
        info["curriculum_episodes_at_level"] = state.episodes_at_level[0]
        info["curriculum_success_count"] = state.episode_success_count[0]
        info["curriculum_failure_count"] = state.episode_failure_count[0]
        info["curriculum_promotion_count"] = state.promotion_count[0]
        info["curriculum_demotion_count"] = state.demotion_count[0]

    @staticmethod
    def _select_curriculum_state(
        condition: jax.Array,
        candidate: CurriculumState,
        current: CurriculumState,
    ) -> CurriculumState:
        choose = lambda new, old: jp.where(condition, new, old)
        return CurriculumState(
            level=choose(candidate.level, current.level),
            success_ema=choose(candidate.success_ema, current.success_ema),
            episodes_at_level=choose(
                candidate.episodes_at_level,
                current.episodes_at_level,
            ),
            episode_success_count=choose(
                candidate.episode_success_count,
                current.episode_success_count,
            ),
            episode_failure_count=choose(
                candidate.episode_failure_count,
                current.episode_failure_count,
            ),
            promotion_count=choose(
                candidate.promotion_count,
                current.promotion_count,
            ),
            demotion_count=choose(
                candidate.demotion_count,
                current.demotion_count,
            ),
        )

    def _advance_curriculum(
        self,
        info: dict,
        data: mjx.Data,
        rng: jax.Array,
    ) -> dict[str, jax.Array]:
        """Update one env's curriculum at a stable command-window boundary."""
        level = info["curriculum_level"]
        hold_steps = command_hold_steps_for_level(
            level,
            self._curriculum_config,
        )
        should_resample = info["command_hold_counter"] + 1 >= hold_steps
        measured = self._measured_command(data)
        linear_error = jp.sum(jp.square(info["command"][:2] - measured[:2]))
        yaw_error = jp.square(info["command"][2] - measured[2])
        linear_tracking = jp.exp(-linear_error / self._config.tracking_sigma)
        yaw_tracking = jp.exp(-yaw_error / self._config.tracking_sigma)
        upright = jp.clip(self._torso_up(data), 0.0, 1.0)
        stop_requested = jp.linalg.norm(info["command"]) < 0.05
        stop_success = jp.where(
            stop_requested,
            (jp.linalg.norm(measured) < 0.15).astype(jp.float32),
            jp.array(1.0),
        )
        style_quality = jp.clip(info["last_amp_style"] / 0.2, 0.0, 1.0)
        survived = (~self._get_done(data)).astype(jp.float32)
        score = curriculum_performance_score(
            survived=survived,
            linear_tracking=linear_tracking,
            yaw_tracking=yaw_tracking,
            upright=upright,
            style_quality=style_quality,
            stop_success=stop_success,
            config=self._curriculum_config,
        )
        current = self._curriculum_state_from_info(info)
        candidate = update_curriculum_state(
            current,
            success=(score >= 0.75)[None],
            failure=((score < 0.35) | self._get_done(data))[None],
            config=self._curriculum_config,
        )
        updated = self._select_curriculum_state(
            should_resample,
            candidate,
            current,
        )
        self._store_curriculum_state(info, updated)
        sampled_command = command_for_level(
            rng,
            updated.level,
            self._curriculum_config,
        )[0]
        info["command"] = jp.where(
            should_resample,
            sampled_command,
            info["command"],
        )
        info["command_hold_counter"] = jp.where(
            should_resample,
            0,
            info["command_hold_counter"] + 1,
        )
        return {
            "curriculum/score": score,
            "curriculum/linear_tracking": linear_tracking,
            "curriculum/yaw_tracking": yaw_tracking,
            "curriculum/stop_success": stop_success,
        }

    def _advance_goal(
        self,
        info: dict,
        data: mjx.Data,
        rng: jax.Array,
    ) -> tuple[GoalState, GoalState, dict[str, jax.Array]]:
        old_state = self._goal_state_from_info(info)
        root_xy = data.qpos[:2][None, :]
        root_yaw = self._root_yaw(data)[None]
        speed = jp.linalg.norm(data.qvel[:2])[None]
        new_state, goal_metrics = update_goal_state(
            rng,
            old_state,
            root_xy,
            root_yaw,
            speed,
            info["goal_level"][None],
            self._goal_config,
            upright=self._torso_up(data)[None],
        )
        self._store_goal_state(info, new_state)
        success = goal_metrics["goal/success"][0] > 0.5
        goals_at_level = info["goals_at_level"] + success.astype(jp.int32)
        success_ema = jp.where(
            success,
            0.8 * info["goal_success_ema"] + 0.2,
            info["goal_success_ema"],
        )
        promote = (
            success
            & (goals_at_level >= 3)
            & (success_ema >= 0.45)
            & (info["goal_level"] < 6)
        )
        info["goal_level"] = jp.where(
            promote,
            info["goal_level"] + 1,
            info["goal_level"],
        )
        info["goals_at_level"] = jp.where(promote, 0, goals_at_level)
        info["goal_success_ema"] = jp.where(promote, 0.0, success_ema)
        info["goal_promotion_count"] += promote.astype(jp.int32)
        if self._config.get("curriculum_enabled", False):
            current = self._curriculum_state_from_info(info)
            candidate = update_curriculum_state(
                current,
                success=success[None],
                failure=jp.array([False]),
                config=self._curriculum_config,
            )
            updated = self._select_curriculum_state(
                success,
                candidate,
                current,
            )
            self._store_curriculum_state(info, updated)
        info["command"] = goal_command(
            new_state,
            root_xy,
            root_yaw,
            self._goal_config,
        )[0]
        return old_state, new_state, {
            key: value[0] for key, value in goal_metrics.items()
        }

    def _get_goal_reward_breakdown(
        self,
        data: mjx.Data,
        action: jax.Array,
        previous_action: jax.Array,
        info: dict,
        old_goal_state: GoalState,
        new_goal_state: GoalState,
    ) -> tuple[dict[str, jax.Array], dict[str, jax.Array]]:
        """Compose the production goal task with shared physical costs."""
        task_total, goal_terms = goal_reward(
            old_goal_state,
            new_goal_state,
            data.qpos[:2][None, :],
            self._root_yaw(data)[None],
            jp.linalg.norm(data.qvel[:2])[None],
            jp.zeros((1,)),
            self._goal_config,
        )
        task_total = task_total[0]
        goal_terms = {key: value[0] for key, value in goal_terms.items()}
        shared = self._get_reward_breakdown(data, action, previous_action, info)
        components = {
            "goal/progress": goal_terms["reward/goal_progress"],
            "goal/braking": goal_terms["reward/braking"],
            "goal/approach_orientation": goal_terms["reward/approach_orientation"],
            "goal/final_orientation": goal_terms["reward/final_orientation"],
            "goal/dwell": goal_terms["reward/dwell"],
            "goal/success_bonus": goal_terms["reward/success_bonus"],
            "style/amp": jp.array(0.0),
            "stability/shared": shared["group/stability"],
            "regularization/contact": shared["group/contact"],
            "regularization/action": shared["group/regularization"],
        }
        pre_override_total = sum(components.values())
        clipped_total = jp.clip(pre_override_total, self.REWARD_MIN, self.REWARD_MAX)
        final_total = jp.where(self._get_done(data), self.FALL_REWARD, clipped_total)
        termination = final_total - clipped_total
        grouped = {
            "task": task_total,
            "style_reference": jp.array(0.0),
            "stability": shared["group/stability"],
            "contact": shared["group/contact"],
            "regularization": shared["group/regularization"],
            "termination": termination,
        }
        total_abs = sum(jp.abs(value) for value in components.values()) + jp.abs(termination) + 1e-6
        breakdown = {
            "pre_override_total": pre_override_total,
            "clipped_total": clipped_total,
            "final_total": final_total,
            "termination/terminal_override": termination,
            "total_abs_weighted": total_abs,
            **{f"component/{key}": value for key, value in components.items()},
            **{f"group/{key}": value for key, value in grouped.items()},
        }
        return breakdown, goal_terms

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        """Izvrsi jedan locomotion korak za zadatu akciju politike."""
        info = dict(state.info)
        info["rng"], rfi_key, command_key, goal_key = jax.random.split(
            info["rng"],
            4,
        )

        action = jp.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)
        policy_action = jp.clip(action, -1.0, 1.0)
        previous_action = info["last_action"]
        smoothed_action = (
            self._config.action_smoothing * policy_action
            + (1.0 - self._config.action_smoothing) * previous_action
        ) # proveri da li ovo da radis
        motor_targets = self._default_ctrl + (smoothed_action * self._action_scale)
        data = self.step_with_joint_torque_injection(
            state.data,
            motor_targets,
            rfi_key,
            info["episode_torque_offset"],
            info["use_rfi"],
        )

        curriculum_metrics: dict[str, jax.Array] = {}
        goal_metrics: dict[str, jax.Array] = {}
        old_goal_state = None
        new_goal_state = None
        should_resample = info["step"] > self._config.command_resample_steps
        if self._config.get("goal_conditioned", False):
            old_goal_state, new_goal_state, goal_metrics = self._advance_goal(
                info,
                data,
                goal_key,
            )
            should_resample = jp.array(False)
        elif self._config.get("curriculum_enabled", False):
            curriculum_metrics = self._advance_curriculum(info, data, command_key)
            should_resample = jp.array(False)
        else:
            info["command"] = jp.where(
                should_resample,
                self.sample_command(command_key),
                info["command"],
            )
        info["last_action"] = smoothed_action
        info["step"] = jp.where(should_resample, 0, info["step"] + 1)
        info["gait_step"] = jp.mod(
            info["gait_step"] + jp.array(1, dtype=info["gait_step"].dtype),
            self.GAIT_PERIOD_STEPS,
        )

        obs = self._get_obs(data, info)

        goal_reward_metrics: dict[str, jax.Array] = {}
        if self._config.get("goal_conditioned", False):
            reward_breakdown, goal_reward_metrics = self._get_goal_reward_breakdown(
                data,
                smoothed_action,
                previous_action,
                info,
                old_goal_state,
                new_goal_state,
            )
        else:
            reward_breakdown = self._get_reward_breakdown(
                data,
                smoothed_action,
                previous_action,
                info,
            )
        reward = reward_breakdown["final_total"]
        done = self._get_done(data)
        done_low_height, done_tipped, done_invalid = self._get_done_reasons(data)
        termination_reason = self._get_termination_reason(data)
        terminated = done
        info["terminated"] = terminated
        info["truncated"] = jp.array(False)
        info["termination_reason"] = termination_reason
        foot_slip = self._get_foot_slip_cost(data, info)
        swing_drag = self._get_swing_foot_drag_cost(data, info)
        swing_clearance = self._get_swing_clearance(data, info)
        swing_clearance_deficit = self._get_swing_clearance_deficit_cost(data, info)
        base_height = self._get_base_height_reward(data)
        variable_posture = self._get_variable_posture_reward(data, info)
        gait_reward = self._get_gait_reward(data, info)
        reference_gait = self._get_reference_gait_reward(data, info)
        reference_velocity = self._get_reference_velocity_reward(data, info)
        contact_force = self._get_contact_force_cost(data)
        metrics = dict(state.metrics)
        metrics["reward"] = reward
        metrics["tracking_lin_vel"] = self._get_tracking_reward(data, info)
        metrics["forward_vel"] = self._local_root_linvel(data)[0]
        metrics["command_norm"] = jp.linalg.norm(info["command"])
        metrics["command_progress"] = self._get_command_progress(data, info)
        metrics["torso_up"] = self._torso_up(data)
        metrics["head_up"] = self._head_up(data)
        metrics["height"] = data.qpos[2]
        metrics["foot_slip"] = foot_slip
        metrics["swing_drag"] = swing_drag
        metrics["swing_clearance"] = swing_clearance
        metrics["swing_clearance_deficit"] = swing_clearance_deficit
        metrics["base_height"] = base_height
        metrics["variable_posture"] = variable_posture
        metrics["gait_reward"] = gait_reward
        metrics["reference_gait"] = reference_gait
        metrics["reference_velocity"] = reference_velocity
        metrics["contact_force"] = contact_force
        metrics["done_low_height"] = done_low_height.astype(reward.dtype)
        metrics["done_tipped"] = done_tipped.astype(reward.dtype)
        metrics["done_invalid"] = done_invalid.astype(reward.dtype)
        metrics["done"] = done.astype(reward.dtype)
        metrics["terminated"] = terminated.astype(reward.dtype)
        metrics["truncated"] = jp.array(0.0, dtype=reward.dtype)
        metrics["termination_reason"] = termination_reason.astype(reward.dtype)
        metrics.update(curriculum_metrics)
        metrics.update(goal_metrics)
        metrics.update(goal_reward_metrics)
        metrics["curriculum/level"] = info["curriculum_level"].astype(reward.dtype)
        metrics["curriculum/success_ema"] = info["curriculum_success_ema"]
        if self._config.get("goal_conditioned", False):
            metrics["goal/level"] = info["goal_level"].astype(reward.dtype)
        for reason_code, reason_name in TERMINATION_REASON_NAMES.items():
            metrics[f"termination/{reason_name}"] = (
                (termination_reason == reason_code) & done
            ).astype(reward.dtype)
        self._add_reward_metrics(metrics, reward_breakdown)
        info["last_foot_xy"] = self._foot_xy(data)

        return state.replace(
            data=data,
            obs=obs,
            reward=reward,
            done=done.astype(reward.dtype),
            metrics=metrics,
            info=info,
        )

    def sample_command(self, rng: jax.Array) -> jax.Array:
        """Uzorkuje ciljnu brzinu: napred/nazad, levo/desno, yaw."""
        if self._config.command_profile in ("forward_slow", "forward", "walk"):
            x_key, zero_key = jax.random.split(rng, 2)
            command_range = (
                self.FORWARD_SLOW_COMMAND_RANGE
                if self._config.command_profile == "forward_slow"
                else self.FORWARD_COMMAND_RANGE
            )
            zero_probability = (
                self.FORWARD_SLOW_ZERO_COMMAND_PROBABILITY
                if self._config.command_profile == "forward_slow"
                else self.ZERO_COMMAND_PROBABILITY
            )
            command = jp.array([
                jax.random.uniform(
                    x_key,
                    minval=command_range[0],
                    maxval=command_range[1],
                ),
                0.0,
                0.0,
            ])
            return jp.where(
                jax.random.bernoulli(zero_key, p=zero_probability),
                jp.zeros(3),
                command,
            )

        command_ranges = {
            "steer": (
                self.STEER_X_COMMAND_RANGE,
                self.STEER_Y_COMMAND_RANGE,
                self.STEER_YAW_COMMAND_RANGE,
                self.STEER_ZERO_COMMAND_PROBABILITY,
            ),
            "standard_easy": (
                self.STANDARD_EASY_X_COMMAND_RANGE,
                self.STANDARD_EASY_Y_COMMAND_RANGE,
                self.STANDARD_EASY_YAW_COMMAND_RANGE,
                self.STANDARD_EASY_ZERO_COMMAND_PROBABILITY,
            ),
            "standard": (
                self.STANDARD_X_COMMAND_RANGE,
                self.STANDARD_Y_COMMAND_RANGE,
                self.STANDARD_YAW_COMMAND_RANGE,
                self.STANDARD_ZERO_COMMAND_PROBABILITY,
            ),
        }
        if self._config.command_profile not in command_ranges:
            raise ValueError(
                "command_profile mora biti 'forward_slow', 'forward', 'walk', "
                "'steer', 'standard_easy' ili 'standard'."
            )

        x_range, y_range, yaw_range, zero_probability = command_ranges[
            self._config.command_profile
        ]
        x_key, y_key, yaw_key, zero_key = jax.random.split(rng, 4)
        command = jp.array([
            jax.random.uniform(
                x_key,
                minval=x_range[0],
                maxval=x_range[1],
            ),
            jax.random.uniform(
                y_key,
                minval=y_range[0],
                maxval=y_range[1],
            ),
            jax.random.uniform(
                yaw_key,
                minval=yaw_range[0],
                maxval=yaw_range[1],
            ),
        ])
        return jp.where(
            jax.random.bernoulli(zero_key, p=zero_probability),
            jp.zeros(3),
            command,
        )

    def sample_episode_torque_offset(self, rng: jax.Array) -> jax.Array:
        """Uzorkuje RAO: konstantan torque offset za celu epizodu."""
        return jax.random.uniform(
            rng,
            shape=(self.action_size,),
            minval=-self._config.rao_torque_limit,
            maxval=self._config.rao_torque_limit,
        )

    def sample_erfi_torque(
        self,
        rng: jax.Array,
        episode_offset: jax.Array,
        use_rfi: jax.Array,
    ) -> jax.Array:
        """Implementira ERFI-50: pola epizoda RFI, pola RAO."""
        if not self._config.enable_erfi:
            return jp.zeros(self.action_size)

        rfi_torque = jax.random.uniform(
            rng,
            shape=(self.action_size,),
            minval=-self._config.rfi_torque_limit,
            maxval=self._config.rfi_torque_limit,
        )
        return jp.where(use_rfi, rfi_torque, episode_offset) * (
            self._torque_injection_scale
        )

    def apply_joint_torque_injection(
        self,
        data: mjx.Data,
        joint_torque: jax.Array,
    ) -> mjx.Data:
        """Upise RFI/RAO torques u qfrc_applied na kontrolisane DoF-ove."""
        qfrc_applied = jp.zeros_like(data.qfrc_applied)
        qfrc_applied = qfrc_applied.at[self._actuator_dof_indices].set(joint_torque)
        return data.replace(qfrc_applied=qfrc_applied)

    def step_with_joint_torque_injection(
        self,
        data: mjx.Data,
        motor_targets: jax.Array,
        rng: jax.Array,
        episode_offset: jax.Array,
        use_rfi: jax.Array,
    ) -> mjx.Data:
        """Korak fizike uz RFI uzorkovanje na svakom impedance substep-u."""
        substep_keys = jax.random.split(rng, self._n_substeps)

        def single_step(current_data, substep_key):
            erfi_torque = self.sample_erfi_torque(
                substep_key,
                episode_offset,
                use_rfi,
            )
            current_data = self.apply_joint_torque_injection(
                current_data,
                erfi_torque,
            )
            current_data = current_data.replace(ctrl=motor_targets)
            current_data = mjx.step(self._mjx_model, current_data)
            return current_data, None

        return jax.lax.scan(single_step, data, substep_keys)[0]

    def _get_obs(
        self,
        data: mjx.Data,
        info: dict,
    ) -> dict[str, jax.Array] | jax.Array:
        """Sastavi policy i privileged critic observation."""
        local_linvel = self._local_root_linvel(data)
        local_angvel = self._local_root_angvel(data)
        projected_gravity = self._projected_gravity(data)
        joint_pos = data.qpos[7:] - self._default_qpos
        joint_vel = data.qvel[6:]
        task_observation = info["command"]
        if self._config.get("goal_conditioned", False):
            task_observation = goal_observation(
                self._goal_state_from_info(info),
                data.qpos[:2][None, :],
                self._root_yaw(data)[None],
                include_phase=bool(self._config.get("goal_include_phase", False)),
            )[0]
        state_parts = [
            local_linvel,
            local_angvel,
            projected_gravity,
            task_observation,
            joint_pos,
            joint_vel,
            info["last_action"],
        ]
        optional_parts = []
        if self._include_gait_phase_observation:
            optional_parts.append(self._get_gait_phase_obs(info))
        if self._include_reference_target_observation:
            optional_parts.append(self._get_reference_target_delta(info))
        state_parts[4:4] = optional_parts
        state_obs = jp.concatenate(state_parts)
        state_obs = jp.nan_to_num(state_obs, nan=0.0, posinf=10.0, neginf=-10.0)
        if not self._config.get("policy_observation_dict", True):
            return state_obs

        privileged_parts = [
            state_obs,
            data.qpos[:3],
            data.qvel[:6],
            self._gymnasium_privileged_obs(data),
            data.qfrc_actuator[self._actuator_dof_indices],
            self._foot_positions(data).reshape(-1),
            self._foot_contact(data, info),
            self._action_scale,
        ]
        if self._config.get("goal_conditioned", False):
            privileged_parts.append(
                jp.concatenate(
                    [
                        data.qpos[:2],
                        info["target_position"],
                        jp.array([info["target_final_yaw"]]),
                        jp.array([info["goal_phase"]], dtype=jp.float32),
                        jp.array([info["curriculum_level"]], dtype=jp.float32),
                        jp.array(
                            [
                                info["dwell_counter"]
                                / float(self._goal_config.dwell_steps)
                            ],
                            dtype=jp.float32,
                        ),
                    ]
                )
            )
        privileged_obs = jp.concatenate(privileged_parts)
        privileged_obs = jp.nan_to_num(
            privileged_obs,
            nan=0.0,
            posinf=10.0,
            neginf=-10.0,
        )
        return {
            "state": state_obs,
            "privileged_state": privileged_obs,
        }

    def _gymnasium_privileged_obs(self, data: mjx.Data) -> jax.Array:
        """Gymnasium Humanoid-style physical signals for the critic only."""
        return jp.concatenate([
            self._bounded_obs(data.cinert.reshape(-1), scale=0.01),
            self._bounded_obs(data.cvel.reshape(-1), scale=0.1),
            self._bounded_obs(data.cfrc_ext.reshape(-1), scale=0.01),
        ])

    def _bounded_obs(
        self,
        values: jax.Array,
        scale: float = 1.0,
        limit: float = 10.0,
    ) -> jax.Array:
        """Skaliraj i ogranici velike physics vrednosti pre critic inputa."""
        values = jp.nan_to_num(values * scale, nan=0.0, posinf=limit, neginf=-limit)
        return jp.clip(values, -limit, limit)

    def _get_gait_phase_obs(self, info: dict) -> jax.Array:
        """Dodaje clock signal politici za lakse uskladjivanje nogu."""
        phase_angle = self._get_gait_phase_angle(info)
        return jp.array([jp.sin(phase_angle), jp.cos(phase_angle)])

    def _get_reference_target_delta(self, info: dict) -> jax.Array:
        """Policy vidi trenutni reference target, inace uci skriveni zadatak."""
        if self._config.get("reference_gait", "none") == "none":
            return jp.zeros(self.action_size)
        target_qpos = self._get_reference_gait_target(info)
        return jp.where(
            self._reference_gait_mask,
            target_qpos - self._default_ctrl,
            0.0,
        )

    def _get_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        previous_action: jax.Array,
        info: dict,
    ) -> jax.Array:
        """Nagrada za joystick hod: prati command vektor, stabilnost je uslov."""
        return self._get_reward_breakdown(
            data,
            action,
            previous_action,
            info,
        )["final_total"]

    def _get_reward_breakdown(
        self,
        data: mjx.Data,
        action: jax.Array,
        previous_action: jax.Array,
        info: dict,
    ) -> dict[str, jax.Array]:
        """Return weighted reward components without changing the formula."""
        local_linvel = self._local_root_linvel(data)
        local_angvel = self._local_root_angvel(data)
        measured_command = self._measured_command(data)
        command_norm = jp.linalg.norm(info["command"])
        measured_norm = jp.linalg.norm(measured_command)
        command_active = command_norm > self.STUCK_COMMAND_THRESHOLD
        tracking = self._get_tracking_reward(data, info)
        command_progress = self._get_command_progress(data, info)
        overspeed_denominator = jp.maximum(command_norm, 0.05)
        overspeed = jp.maximum(measured_norm - 1.25 * command_norm, 0.0)
        overspeed_cost = self.OVERSPEED_COST_SCALE * jp.square(
            overspeed / overspeed_denominator
        )
        idle_motion_cost = jp.where(
            command_active,
            0.0,
            0.25 * jp.square(measured_norm),
        )
        commanded_axis = info["command"] / jp.maximum(command_norm, 1e-6)
        velocity_along_command = jp.dot(measured_command, commanded_axis)
        stuck_penalty = jp.where(
            command_active & (velocity_along_command < self.STUCK_VELOCITY_THRESHOLD),
            self.STUCK_PENALTY,
            0.0,
        )
        upright = jp.clip(self._torso_up(data), 0.0, 1.0)
        head_up = jp.clip(self._head_up(data), 0.0, 1.0)
        low_height = jp.maximum(
            0.0,
            self.HEIGHT_PENALTY_START_RATIO * self._standing_height()
            - data.qpos[2],
        )
        action_cost = self.ACTION_COST_SCALE * jp.sum(jp.square(action))
        action_rate_cost = self.ACTION_RATE_COST_SCALE * jp.sum(
            jp.square(action - previous_action)
        )
        vertical_velocity_cost = (
            self.VERTICAL_VELOCITY_COST_SCALE * jp.square(data.qvel[2])
        )
        angular_velocity_cost = self.ANGULAR_VELOCITY_COST_SCALE * (
            jp.square(local_angvel[0]) + jp.square(local_angvel[2])
        )
        actuator_position_error = (
            data.qpos[self._actuator_qpos_indices] - self._default_ctrl
        )
        posture_error = jp.mean(jp.square(actuator_position_error))
        posture_reward = self.POSTURE_REWARD_SCALE * jp.exp(-posture_error)
        variable_posture_error = self._get_variable_posture_error(data, info)
        variable_posture_reward = (
            self.VARIABLE_POSTURE_REWARD_SCALE
            * jp.exp(-0.5 * variable_posture_error)
        )
        variable_posture_cost = (
            self.VARIABLE_POSTURE_COST_SCALE
            * jp.maximum(variable_posture_error - 1.0, 0.0)
        )
        if self._config.get("legacy_action_prior", False):
            variable_posture_reward = jp.array(0.0)
            variable_posture_cost = jp.array(0.0)
        trunk_error = jp.sum(
            jp.square(jp.where(self._trunk_actuator_mask, actuator_position_error, 0.0))
        )
        trunk_posture_cost = self.TRUNK_POSTURE_COST_SCALE * trunk_error
        base_height_reward = self.BASE_HEIGHT_REWARD_SCALE * (
            self._get_base_height_reward(data)
        )
        gait_reward = self._get_gait_reward(data, info)
        swing_clearance_deficit_cost = (
            self.SWING_CLEARANCE_DEFICIT_COST_SCALE
            * self._get_swing_clearance_deficit_cost(data, info)
        )
        reference_gait_reward = (
            self.REFERENCE_GAIT_REWARD_SCALE
            * self._get_reference_gait_reward(data, info)
        )
        reference_velocity_reward = (
            self.REFERENCE_VELOCITY_REWARD_SCALE
            * self._get_reference_velocity_reward(data, info)
        )
        contact_force_cost = self._get_contact_force_cost(data)
        foot_slip_cost = self.FOOT_SLIP_COST_SCALE * self._get_foot_slip_cost(
            data,
            info,
        )
        swing_drag_cost = (
            self.SWING_FOOT_DRAG_COST_SCALE
            * self._get_swing_foot_drag_cost(data, info)
        )
        velocity_tracking_scale = self.VELOCITY_TRACKING_REWARD_SCALE
        forward_progress_scale = self.FORWARD_PROGRESS_REWARD_SCALE
        if self._config.command_profile == "forward_slow":
            velocity_tracking_scale = 0.8
            forward_progress_scale = 0.25
        height_cost = self.LOW_HEIGHT_COST_SCALE * jp.square(low_height)
        components = {
            "task/alive": jp.array(self.ALIVE_REWARD_SCALE),
            "task/velocity_tracking": velocity_tracking_scale * tracking,
            "task/command_progress": forward_progress_scale * command_progress,
            "task/stuck_penalty": -stuck_penalty,
            "style_reference/gait": gait_reward,
            "style_reference/reference_gait": reference_gait_reward,
            "style_reference/reference_velocity": reference_velocity_reward,
            "stability/upright": self.UPRIGHT_REWARD_SCALE * upright,
            "stability/head_up": self.HEAD_UP_REWARD_SCALE * head_up,
            "stability/base_height": base_height_reward,
            "stability/posture": posture_reward,
            "stability/variable_posture": variable_posture_reward,
            "stability/height_cost": -height_cost,
            "contact/contact_force": -contact_force_cost,
            "contact/foot_slip": -foot_slip_cost,
            "contact/swing_drag": -swing_drag_cost,
            "contact/swing_clearance_deficit": -swing_clearance_deficit_cost,
            "regularization/action": -action_cost,
            "regularization/action_rate": -action_rate_cost,
            "regularization/trunk_posture": -trunk_posture_cost,
            "regularization/variable_posture_cost": -variable_posture_cost,
            "regularization/overspeed": -overspeed_cost,
            "regularization/idle_motion": -idle_motion_cost,
            "regularization/vertical_velocity": -vertical_velocity_cost,
            "regularization/angular_velocity": -angular_velocity_cost,
        }
        pre_override_total = sum(components.values())
        clipped_total = jp.clip(pre_override_total, self.REWARD_MIN, self.REWARD_MAX)
        clipped_total = jp.nan_to_num(
            clipped_total,
            nan=0.0,
            posinf=self.REWARD_MAX,
            neginf=self.REWARD_MIN,
        )
        final_total = jp.where(self._get_done(data), self.FALL_REWARD, clipped_total)
        terminal_override = final_total - clipped_total
        grouped = {
            "task": sum(
                value for key, value in components.items() if key.startswith("task/")
            ),
            "style_reference": sum(
                value
                for key, value in components.items()
                if key.startswith("style_reference/")
            ),
            "stability": sum(
                value
                for key, value in components.items()
                if key.startswith("stability/")
            ),
            "contact": sum(
                value for key, value in components.items() if key.startswith("contact/")
            ),
            "regularization": sum(
                value
                for key, value in components.items()
                if key.startswith("regularization/")
            ),
            "termination": terminal_override,
        }
        total_abs = sum(jp.abs(value) for value in components.values()) + jp.abs(
            terminal_override
        )
        total_abs = total_abs + 1e-6
        breakdown = {
            "pre_override_total": pre_override_total,
            "clipped_total": clipped_total,
            "final_total": final_total,
            "termination/terminal_override": terminal_override,
            "total_abs_weighted": total_abs,
        }
        breakdown.update({f"component/{key}": value for key, value in components.items()})
        breakdown.update({f"group/{key}": value for key, value in grouped.items()})
        return breakdown

    def _add_reward_metrics(
        self,
        metrics: dict[str, jax.Array],
        reward_breakdown: dict[str, jax.Array],
    ) -> None:
        """Expose reward decomposition diagnostics as opt-in training metrics."""
        total_abs = reward_breakdown["total_abs_weighted"]
        metrics["reward/pre_override_total"] = reward_breakdown["pre_override_total"]
        metrics["reward/final_total"] = reward_breakdown["final_total"]
        for key, value in reward_breakdown.items():
            if key.startswith("component/") or key.startswith("group/"):
                metric_key = f"reward/{key}"
                metrics[metric_key] = value
                metrics[f"{metric_key}/abs_weighted_contribution"] = jp.abs(value)
                metrics[f"{metric_key}/abs_share"] = jp.abs(value) / total_abs
                metrics[f"{metric_key}/raw"] = value
                metrics[f"{metric_key}/weighted"] = value
                metrics[f"{metric_key}/std"] = jp.zeros_like(value)
                metrics[f"{metric_key}/min"] = value
                metrics[f"{metric_key}/max"] = value

    def _get_done(self, data: mjx.Data) -> jax.Array:
        """Zavrsi epizodu ako human padne ili numerika ode u NaN."""
        too_low, tipped_over, invalid = self._get_done_reasons(data)
        return too_low | tipped_over | invalid

    def _get_termination_reason(self, data: mjx.Data) -> jax.Array:
        """Return stable integer termination reason with no strings in JIT."""
        too_low, tipped_over, invalid = self._get_done_reasons(data)
        reason = jp.array(TERMINATION_REASON.NONE, dtype=jp.int32)
        reason = jp.where(tipped_over, TERMINATION_REASON.FALL_TORSO_TIP, reason)
        reason = jp.where(too_low, TERMINATION_REASON.FALL_LOW_ROOT, reason)
        reason = jp.where(invalid, TERMINATION_REASON.NUMERICAL_FAILURE, reason)
        return reason

    def _get_done_reasons(
        self,
        data: mjx.Data,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Vrati pojedinacne termination razloge za debug logove."""
        too_low = (
            data.qpos[2] < self.MIN_STANDING_HEIGHT_RATIO * self._standing_height()
        )
        tipped_over = self._torso_up(data) < 0.25
        invalid = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any()
        return too_low, tipped_over, invalid

    def _get_gait_phase_angle(self, info: dict) -> jax.Array:
        """Periodican signal koji govori politici koja noga treba da bude swing."""
        if self._config.get("reference_gait", "none") == "bvh":
            return self._get_bvh_reference_phase_angle(info)
        phase = jp.mod(
            info["gait_step"].astype(jp.float32),
            self.GAIT_PERIOD_STEPS,
        ) / self.GAIT_PERIOD_STEPS
        return 2.0 * jp.pi * phase

    def _get_bvh_reference_phase_angle(self, info: dict) -> jax.Array:
        """Phase signal izveden iz aktivnog BVH clip-a."""
        clip_id = info["bvh_reference_clip_id"].astype(jp.int32)
        frame_count = self._bvh_reference_frame_counts[clip_id]
        frame_time = self._bvh_reference_frame_times[clip_id]
        frame_float = (
            info["step"].astype(jp.float32)
            * jp.array(self.dt, dtype=jp.float32)
            / frame_time
        )
        phase = jp.mod(frame_float, frame_count.astype(jp.float32)) / (
            frame_count.astype(jp.float32)
        )
        return 2.0 * jp.pi * phase

    def _get_gait_reward(
        self,
        data: mjx.Data,
        info: dict,
    ) -> jax.Array:
        """Nagradi swing clearance i stance contact u fazi koraka."""
        left_swing = self._is_left_swing(info)
        foot_heights = self._foot_heights(data)
        foot_contact = self._foot_contact(data, info)
        stance_contact = jp.where(left_swing, foot_contact[1], foot_contact[0])
        relative_clearance = self._get_swing_clearance(data, info)
        clearance_reward = jp.clip(
            relative_clearance / self.FOOT_CLEARANCE_TARGET,
            0.0,
            1.0,
        )
        command_active = jp.linalg.norm(info["command"]) > self.STUCK_COMMAND_THRESHOLD
        return jp.where(
            command_active,
            self.FOOT_CLEARANCE_REWARD_SCALE * clearance_reward
            + self.STANCE_CONTACT_REWARD_SCALE * stance_contact,
            0.0,
        )

    def _get_swing_foot_drag_cost(self, data: mjx.Data, info: dict) -> jax.Array:
        """Kazni kada swing noga ostane zalepljena za pod umesto da se podigne."""
        left_swing = self._is_left_swing(info)
        foot_contact = self._foot_contact(data, info)
        swing_contact = jp.where(left_swing, foot_contact[0], foot_contact[1])
        command_active = jp.linalg.norm(info["command"]) > self.STUCK_COMMAND_THRESHOLD
        return jp.where(command_active, swing_contact, 0.0)

    def _get_swing_clearance_deficit_cost(
        self,
        data: mjx.Data,
        info: dict,
    ) -> jax.Array:
        """Kazni swing fazu ako stopalo nije stvarno odignuto od stance noge."""
        clearance = self._get_swing_clearance(data, info)
        deficit = jp.maximum(self.FOOT_CLEARANCE_TARGET - clearance, 0.0)
        normalized_deficit = deficit / self.FOOT_CLEARANCE_TARGET
        command_active = jp.linalg.norm(info["command"]) > self.STUCK_COMMAND_THRESHOLD
        return jp.where(command_active, jp.square(normalized_deficit), 0.0)

    def _get_swing_clearance(self, data: mjx.Data, info: dict) -> jax.Array:
        """Relativna visina swing stopala iznad stance stopala."""
        left_swing = self._is_left_swing(info)
        foot_heights = self._foot_heights(data)
        swing_foot_z = jp.where(left_swing, foot_heights[0], foot_heights[1])
        stance_foot_z = jp.where(left_swing, foot_heights[1], foot_heights[0])
        return swing_foot_z - stance_foot_z

    def _is_left_swing(self, info: dict) -> jax.Array:
        """Za BVH koristi referentnu fleksiju kolena, ne nezavisni sine clock."""
        if self._config.get("reference_gait", "none") == "bvh":
            target_qpos = self._get_bvh_reference_gait_target(info)
            left_knee = target_qpos[self._left_knee_actuator_index]
            right_knee = target_qpos[self._right_knee_actuator_index]
            return left_knee < right_knee
        phase_angle = self._get_gait_phase_angle(info)
        return jp.sin(phase_angle) > 0.0

    def _get_reference_gait_reward(
        self,
        data: mjx.Data,
        info: dict,
    ) -> jax.Array:
        """Nagradi blizinu rucno dizajniranoj sinusoidalnoj gait putanji."""
        reference_gait = self._config.get("reference_gait", "none")
        if reference_gait == "none":
            return jp.array(0.0)
        if reference_gait not in ("sine", "bvh"):
            raise ValueError("reference_gait mora biti 'none', 'sine' ili 'bvh'.")

        target_qpos = self._get_reference_gait_target(info)
        current_qpos = data.qpos[self._actuator_qpos_indices]
        qpos_error = jp.where(
            self._reference_gait_mask,
            current_qpos - target_qpos,
            0.0,
        )
        active_joint_count = jp.maximum(jp.sum(self._reference_gait_mask), 1.0)
        pose_error = jp.sum(jp.square(qpos_error)) / active_joint_count
        pose_reward = jp.exp(-self.REFERENCE_GAIT_ERROR_SCALE * pose_error)
        command_active = jp.linalg.norm(info["command"]) > self.STUCK_COMMAND_THRESHOLD
        return jp.where(command_active, pose_reward, 0.0)

    def _get_reference_velocity_reward(
        self,
        data: mjx.Data,
        info: dict,
    ) -> jax.Array:
        """Nagradi BVH-like joint brzine, ne samo staticku pozu."""
        if self._config.get("reference_gait", "none") != "bvh":
            return jp.array(0.0)
        target_qvel = self._get_bvh_reference_velocity_target(info)
        current_qvel = data.qvel[self._actuator_dof_indices]
        qvel_error = jp.where(
            self._reference_gait_mask,
            current_qvel - target_qvel,
            0.0,
        )
        active_joint_count = jp.maximum(jp.sum(self._reference_gait_mask), 1.0)
        velocity_error = jp.sum(jp.square(qvel_error)) / active_joint_count
        velocity_reward = jp.exp(
            -self.REFERENCE_VELOCITY_ERROR_SCALE * velocity_error
        )
        command_active = jp.linalg.norm(info["command"]) > self.STUCK_COMMAND_THRESHOLD
        return jp.where(command_active, velocity_reward, 0.0)

    def _get_reference_gait_target(self, info: dict) -> jax.Array:
        """Vrati target pozu za aktivni reference gait izvor."""
        if self._config.get("reference_gait", "none") == "bvh":
            return self._get_bvh_reference_gait_target(info)
        return self._get_sine_reference_gait_target(info)

    def _get_sine_reference_gait_target(self, info: dict) -> jax.Array:
        """Vrati ciljnu cyclic pozu nogu za trenutnu gait fazu."""
        phase_angle = self._get_gait_phase_angle(info)
        sin_phase = jp.sin(phase_angle)
        offset = (
            self._reference_gait_sin_offsets * sin_phase
            + self._reference_gait_pos_sin_offsets * jp.maximum(sin_phase, 0.0)
            + self._reference_gait_neg_sin_offsets * jp.maximum(-sin_phase, 0.0)
        )
        target_qpos = self._default_ctrl + offset
        return jp.clip(
            target_qpos,
            self._actuator_qpos_lower_limits,
            self._actuator_qpos_upper_limits,
        )

    def _get_bvh_reference_gait_target(self, info: dict) -> jax.Array:
        """Vrati retargetovanu BVH pozu najblizu trenutnom env vremenu."""
        clip_id, frame_index = self._get_bvh_reference_frame(info)
        return self._bvh_reference_qpos_targets[clip_id, frame_index]

    def _get_bvh_reference_velocity_target(self, info: dict) -> jax.Array:
        """Vrati retargetovanu BVH joint brzinu za trenutni frame."""
        clip_id, frame_index = self._get_bvh_reference_frame(info)
        return self._bvh_reference_qvel_targets[clip_id, frame_index]

    def _get_bvh_reference_frame(self, info: dict) -> tuple[jax.Array, jax.Array]:
        """Vrati aktivni BVH clip i frame indeks."""
        clip_id = info["bvh_reference_clip_id"].astype(jp.int32)
        frame_count = self._bvh_reference_frame_counts[clip_id]
        frame_time = self._bvh_reference_frame_times[clip_id]
        frame_float = (
            info["step"].astype(jp.float32)
            * jp.array(self.dt, dtype=jp.float32)
            / frame_time
        )
        frame_index = jp.mod(jp.floor(frame_float).astype(jp.int32), frame_count)
        return clip_id, frame_index

    def _get_variable_posture_reward(
        self,
        data: mjx.Data,
        info: dict,
    ) -> jax.Array:
        """Reward za Unitree-style pose prior sa tolerancijom koja zavisi od hoda."""
        return jp.exp(-0.5 * self._get_variable_posture_error(data, info))

    def _get_variable_posture_error(
        self,
        data: mjx.Data,
        info: dict,
    ) -> jax.Array:
        """Normalizovana greska poze: kruto dok stoji, labavije dok hoda."""
        actuator_position_error = (
            data.qpos[self._actuator_qpos_indices] - self._default_ctrl
        )
        posture_std = self._get_variable_posture_std(info)
        normalized_error = actuator_position_error / jp.maximum(posture_std, 1e-6)
        return jp.mean(jp.square(normalized_error))

    def _get_variable_posture_std(self, info: dict) -> jax.Array:
        """Interpolira standing/walking joint tolerancije iz trenutnog command-a."""
        command_speed = (
            jp.linalg.norm(info["command"][:2])
            + 0.25 * jp.abs(info["command"][2])
        )
        walking_alpha = jp.clip((command_speed - 0.05) / 0.35, 0.0, 1.0)
        return (
            (1.0 - walking_alpha) * self._posture_std_standing
            + walking_alpha * self._posture_std_walking
        )

    def _get_base_height_reward(self, data: mjx.Data) -> jax.Array:
        """Mala gusta nagrada za drzanje root visine blizu pocetne stojece poze."""
        height_error = (data.qpos[2] - self._standing_height()) / 0.15
        return jp.exp(-jp.square(height_error))

    def _standing_height(self) -> jax.Array:
        """Root height for the active MJX model, including size randomization."""
        return self._mjx_model.qpos0[2]

    def _foot_positions(self, data: mjx.Data) -> jax.Array:
        """World pozicije oba djona, redosled: levo, desno."""
        return data.geom_xpos[self._foot_geom_ids]

    def _foot_xy(self, data: mjx.Data) -> jax.Array:
        """World XY pozicije oba djona za slip procenu."""
        return self._foot_positions(data)[:, :2]

    def _foot_heights(self, data: mjx.Data) -> jax.Array:
        """World Z visine centara oba foot-sole geom-a."""
        return self._foot_positions(data)[:, 2]

    def _foot_contact(self, data: mjx.Data, info: dict) -> jax.Array:
        """Kontakt stopala sa podom iz MuJoCo contact parova, ne samo iz visine."""
        if self._physics_backend == "mjx_warp":
            # Integrated MJX-Warp keeps contact arrays on its implementation
            # object. worldid is required because naconmax spans every world.
            warp_data = data._impl
            contact_geom = warp_data.contact__geom
            contact_distance = warp_data.contact__dist
            contact_world = warp_data.contact__worldid
            world_id = info.get("warp_world_id", jp.array(0, dtype=jp.int32))
            valid_world = contact_world == world_id
        else:
            contact_geom = data.contact.geom
            contact_distance = data.contact.dist
            valid_world = jp.ones(contact_distance.shape, dtype=bool)
        geom_a = contact_geom[:, 0]
        geom_b = contact_geom[:, 1]
        valid_contact = (
            (contact_distance <= self.FOOT_CONTACT_DISTANCE) & valid_world
        )

        def touches_floor(foot_geom_id: int) -> jax.Array:
            foot_floor = (
                ((geom_a == foot_geom_id) & (geom_b == self._floor_geom_id))
                | ((geom_b == foot_geom_id) & (geom_a == self._floor_geom_id))
            )
            return jp.any(foot_floor & valid_contact).astype(jp.float32)

        return jp.array([
            touches_floor(self._left_foot_sole_geom_id),
            touches_floor(self._right_foot_sole_geom_id),
        ])

    def _get_foot_slip_cost(self, data: mjx.Data, info: dict) -> jax.Array:
        """Kazni horizontalno klizanje stopala dok je stopalo u kontaktu."""
        foot_velocity_xy = (self._foot_xy(data) - info["last_foot_xy"]) / self.dt
        slip_speed = jp.linalg.norm(foot_velocity_xy, axis=1)
        slip_speed = jp.maximum(slip_speed - self.FOOT_SLIP_FREE_SPEED, 0.0)
        return jp.sum(jp.square(slip_speed) * self._foot_contact(data, info))

    def _get_contact_force_cost(self, data: mjx.Data) -> jax.Array:
        """Gymnasium-style mala kazna za prevelike spoljne kontakt sile."""
        force_cost = jp.sum(jp.square(data.cfrc_ext))
        force_cost = jp.clip(force_cost, 0.0, self.CONTACT_FORCE_COST_CLIP)
        return self.CONTACT_FORCE_COST_SCALE * force_cost

    def _body_xmat(self, data: mjx.Data) -> jax.Array:
        """Vraca 3x3 rotaciju toraksa iz body-local u world frame."""
        return data.xmat[self._torso_body_id].reshape((3, 3))

    def _head_xmat(self, data: mjx.Data) -> jax.Array:
        """Vraca 3x3 rotaciju glave iz body-local u world frame."""
        return data.xmat[self._head_body_id].reshape((3, 3))

    def _local_root_linvel(self, data: mjx.Data) -> jax.Array:
        """Root linearna brzina izrazena u lokalnom frame-u toraksa."""
        return self._body_xmat(data).T @ data.qvel[:3]

    def _local_root_angvel(self, data: mjx.Data) -> jax.Array:
        """Root angularna brzina izrazena u lokalnom frame-u toraksa."""
        return self._body_xmat(data).T @ data.qvel[3:6]

    def _projected_gravity(self, data: mjx.Data) -> jax.Array:
        """Gravitacija u lokalnom frame-u; policy iz toga vidi nagib tela."""
        return self._body_xmat(data).T @ self.WORLD_GRAVITY

    def _torso_up(self, data: mjx.Data) -> jax.Array:
        """Koliko je anatomska vertikalna osa toraksa poravnata sa world Z."""
        return self._body_xmat(data)[2, 1]

    def _head_up(self, data: mjx.Data) -> jax.Array:
        """Koliko je glava uspravna u odnosu na world Z."""
        return self._head_xmat(data)[2, 1]

    def _get_tracking_reward(self, data: mjx.Data, info: dict) -> jax.Array:
        """Prati joystick u anatomskim osama: X napred, Z lateralno, Y yaw."""
        error = jp.sum(jp.square(info["command"] - self._measured_command(data)))
        return jp.exp(-error / self._config.tracking_sigma)

    def _measured_command(self, data: mjx.Data) -> jax.Array:
        """Izmeri trenutnu brzinu u istim osama kao joystick command."""
        local_linvel = self._local_root_linvel(data)
        local_angvel = self._local_root_angvel(data)
        return jp.array([
            local_linvel[0],
            local_linvel[2],
            local_angvel[1],
        ])

    def _get_command_progress(self, data: mjx.Data, info: dict) -> jax.Array:
        """Nagradi napredak duz trazenog joystick vektora, za sve smerove."""
        command = info["command"]
        command_norm_sq = jp.sum(jp.square(command))
        command_active = command_norm_sq > self.STUCK_COMMAND_THRESHOLD**2
        alignment = jp.dot(self._measured_command(data), command) / jp.maximum(
            command_norm_sq,
            1e-6,
        )
        return jp.where(
            command_active,
            jp.clip(alignment, 0.0, 1.0) * self._get_tracking_reward(data, info),
            0.0,
        )

    @property
    def xml_path(self) -> str:
        return str(self._xml_path)

    @property
    def goal_obs_dim(self) -> int:
        if not self._config.get("goal_conditioned", False):
            return 0
        return 6 if self._config.get("goal_include_phase", False) else 5

    @property
    def actor_observation_layout(self) -> list[dict[str, int | str]]:
        """Machine-readable actor field layout in concatenation order."""
        task_name = "goal_local" if self.goal_obs_dim else "command"
        task_size = self.goal_obs_dim or 3
        fields: list[tuple[str, int]] = [
            ("local_linear_velocity", 3),
            ("local_angular_velocity", 3),
            ("projected_gravity", 3),
            (task_name, task_size),
        ]
        if self._include_gait_phase_observation:
            fields.append(("gait_clock_sin_cos", 2))
        if self._include_reference_target_observation:
            fields.append(("reference_joint_target_delta", self.action_size))
        fields.extend(
            [
                ("joint_position_offset", self._mj_model.nq - 7),
                ("joint_velocity", self._mj_model.nv - 6),
                ("previous_action", self.action_size),
            ]
        )
        layout = []
        offset = 0
        for name, size in fields:
            layout.append({"name": name, "start": offset, "end": offset + size})
            offset += size
        return layout

    def observation_dim_sizes(self) -> dict[str, int]:
        """Actor/critic widths from model layout without calling reset/forward.

        Needed so MJX-Warp startup metadata can avoid an eager physics reset
        that poisons process-global Warp FFI before the first jit(vmap(reset)).
        """
        actor_size = int(self.actor_observation_layout[-1]["end"])
        nbody = int(self._mj_model.nbody)
        critic_only = (
            3  # root xyz
            + 6  # root velocity
            + nbody * 10  # cinert
            + nbody * 6  # cvel
            + nbody * 6  # cfrc_ext
            + self.action_size  # actuator forces
            + 6  # foot positions
            + 2  # foot contacts
            + self.action_size  # action scale
        )
        if self._config.get("goal_conditioned", False):
            critic_only += 8
        return {
            "actor_observation_size": actor_size,
            "critic_observation_size": actor_size + critic_only,
        }

    @property
    def critic_only_observation_layout(self) -> list[str]:
        fields = [
            "root_position_xyz",
            "root_velocity_6d",
            "body_inertias_velocities_external_forces",
            "actuator_forces",
            "foot_positions",
            "foot_contacts",
            "action_scale",
        ]
        if self._config.get("goal_conditioned", False):
            fields.extend(
                [
                    "global_robot_xy",
                    "global_target_xy",
                    "exact_target_yaw",
                    "goal_phase",
                    "curriculum_level",
                    "dwell_progress",
                ]
            )
        return fields

    @property
    def action_size(self) -> int:
        return self._mjx_model.nu

    @property
    def n_substeps(self) -> int:
        return self._n_substeps

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model


def randomize_single_model(model, key):
    """Randomizuje numericke parametre za jedan paralelni env."""
    height_key, mass_key, friction_key = jax.random.split(key, 3)

    height_scale = jax.random.uniform(
        height_key,
        minval=1.55 / 1.80,
        maxval=1.95 / 1.80,
    )
    mass_scale = jax.random.uniform(
        mass_key,
        minval=55.0 / 75.0,
        maxval=95.0 / 75.0,
    )

    body_pos = model.body_pos.at[1:].set(model.body_pos[1:] * height_scale)
    body_geom_mask = model.geom_bodyid > 0
    geom_pos = jp.where(
        body_geom_mask[:, None],
        model.geom_pos * height_scale,
        model.geom_pos,
    )
    geom_size = jp.where(
        body_geom_mask[:, None],
        model.geom_size * height_scale,
        model.geom_size,
    )
    site_pos = model.site_pos.at[:].set(model.site_pos * height_scale)
    qpos0 = model.qpos0.at[2].set(model.qpos0[2] * height_scale)

    body_mass = model.body_mass.at[1:].set(model.body_mass[1:] * mass_scale)
    body_inertia = model.body_inertia.at[1:].set(
        model.body_inertia[1:] * mass_scale * height_scale**2
    )
    geom_friction = model.geom_friction.at[0, 0].set(
        jax.random.uniform(friction_key, minval=0.5, maxval=1.1)
    )
    return (
        body_pos,
        geom_pos,
        geom_size,
        site_pos,
        qpos0,
        body_mass,
        body_inertia,
        geom_friction,
    )


# Pre-jit vmap za domain randomization.
_randomize_vmap = jax.jit(jax.vmap(randomize_single_model, in_axes=(None, 0)))


def domain_randomize(model, rng):
    """Randomizuje velicinu i masu direktno u MJX model arrays.

    Ovo je deo koji sprecava generisanje novog XML-a po epizodi: topologija
    ostaje ista, a Brax/MJX dobija razlicite numericke modele po env-u.
    """
    randomized = _randomize_vmap(model, rng)
    in_axes = jax.tree_util.tree_map(lambda _: None, model)
    in_axes = in_axes.tree_replace({
        "body_pos": 0,
        "geom_pos": 0,
        "geom_size": 0,
        "site_pos": 0,
        "qpos0": 0,
        "body_mass": 0,
        "body_inertia": 0,
        "geom_friction": 0,
    })

    randomized_model = model.tree_replace({
        "body_pos": randomized[0],
        "geom_pos": randomized[1],
        "geom_size": randomized[2],
        "site_pos": randomized[3],
        "qpos0": randomized[4],
        "body_mass": randomized[5],
        "body_inertia": randomized[6],
        "geom_friction": randomized[7],
    })
    return randomized_model, in_axes
