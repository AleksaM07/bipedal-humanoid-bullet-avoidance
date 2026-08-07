"""Phase 1 and legacy-v16 training presets."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any


V16_XML = "generated_models/human_male_180cm_75kg_standard_trainfast_v16.xml"
DEBUG_BVH_LIST = "BVH_walking_animation/tier1_debug_10.txt"

PRESET_NOT_IMPLEMENTED_MESSAGE = (
    "Preset exists, but AMP/goal functionality is not implemented until later "
    "minibatches."
)

PRESETS: dict[str, dict[str, Any]] = {
    "legacy_forward_bvh_v16": {
        "env": {
            "env_version": "standard",
            "command_profile": "forward",
            "reference_gait": "bvh",
            "reference_gait_list": [DEBUG_BVH_LIST],
            "xml_path": V16_XML,
            "legacy_action_prior": True,
            "action_smoothing": 0.5,
            "accurate_physics": True,
        },
        "train": {
            "training_mode": "legacy_ppo",
            "num_envs": 1024,
            "num_eval_envs": 16,
            "batch_size": 512,
            "with_erfi": False,
            "with_domain_randomization": False,
        },
        "implemented": True,
    },
    "legacy_standard_bvh_v16": {
        "env": {
            "env_version": "standard",
            "command_profile": "standard",
            "reference_gait": "bvh",
            "reference_gait_list": [DEBUG_BVH_LIST],
            "xml_path": V16_XML,
            "legacy_action_prior": True,
            "action_smoothing": 0.5,
            "accurate_physics": True,
        },
        "train": {
            "training_mode": "legacy_ppo",
            "num_envs": 512,
            "num_eval_envs": 16,
            "batch_size": 256,
            "with_erfi": False,
            "with_domain_randomization": False,
        },
        "implemented": True,
    },
    "legacy_standard_bvh_erfi_dr_v16": {
        "env": {
            "env_version": "standard",
            "command_profile": "standard",
            "reference_gait": "bvh",
            "reference_gait_list": [DEBUG_BVH_LIST],
            "xml_path": V16_XML,
            "legacy_action_prior": True,
            "action_smoothing": 0.5,
            "accurate_physics": True,
        },
        "train": {
            "training_mode": "legacy_ppo",
            "num_envs": 512,
            "num_eval_envs": 16,
            "batch_size": 256,
            "with_erfi": True,
            "with_domain_randomization": True,
        },
        "implemented": True,
    },
    "phase1_infrastructure_v16": {
        "env": {
            "physics_backend": "mjx_jax",
            "env_version": "standard",
            "command_profile": "standard",
            "reference_gait": "none",
            "reference_gait_list": [],
            "xml_path": V16_XML,
            "legacy_action_prior": False,
            "action_smoothing": 0.5,
            "accurate_physics": True,
        },
        "train": {
            "training_mode": "legacy_ppo",
            "num_envs": 512,
            "num_eval_envs": 16,
            "batch_size": 256,
            "with_erfi": False,
            "with_domain_randomization": False,
        },
        "implemented": True,
    },
    "phase1_amp_bootstrap_v16": {
        "env": {
            "physics_backend": "mjx_jax",
            "env_version": "standard",
            "command_profile": "forward_slow",
            "reference_gait": "none",
            "reference_gait_list": [],
            "xml_path": V16_XML,
            "legacy_action_prior": False,
            "action_smoothing": 0.5,
            "accurate_physics": True,
            "random_motion_init": True,
            "random_heading_init": True,
        },
        "train": {
            "training_mode": "phase1_amp_ppo",
            "num_envs": 128,
            "num_eval_envs": 16,
            "batch_size": 128,
            "with_erfi": False,
            "with_domain_randomization": False,
            "amp_enabled": True,
            "amp_dataset": "artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz",
            "amp_task": "simple_forward_walking",
        },
        "implemented": True,
    },
    "phase1_goal_locomotion_v16": {
        "env": {
            "physics_backend": "mjx_jax",
            "env_version": "standard",
            "command_profile": "standard",
            "reference_gait": "none",
            "reference_gait_list": [],
            "xml_path": V16_XML,
            "legacy_action_prior": False,
            "action_smoothing": 0.5,
            "accurate_physics": True,
            "random_motion_init": True,
            "random_heading_init": True,
            "goal_start_level": 0,
        },
        "train": {
            "training_mode": "phase1_amp_goal",
            "num_envs": 128,
            "num_eval_envs": 16,
            "batch_size": 128,
            "with_erfi": False,
            "with_domain_randomization": False,
            "amp_enabled": True,
            "goal_enabled": True,
            "amp_dataset": "artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz",
        },
        "implemented": True,
    },
    "phase1_locomotion_curriculum_v16": {
        "env": {
            "physics_backend": "mjx_jax",
            "env_version": "standard",
            "command_profile": "forward_slow",
            "reference_gait": "none",
            "reference_gait_list": [],
            "xml_path": V16_XML,
            "legacy_action_prior": False,
            "action_smoothing": 0.5,
            "accurate_physics": True,
            "random_motion_init": True,
            "random_heading_init": True,
            "curriculum_start_level": 0,
        },
        "train": {
            "training_mode": "phase1_amp_curriculum",
            "num_envs": 128,
            "num_eval_envs": 16,
            "batch_size": 128,
            "with_erfi": False,
            "with_domain_randomization": False,
            "amp_enabled": True,
            "curriculum_enabled": True,
            "amp_dataset": "artifacts/motion/cmu_walk_amp_initial_v1/processed_dataset.npz",
        },
        "implemented": True,
    },
}


def available_presets() -> tuple[str, ...]:
    """Return stable preset names for argparse/tests."""
    return tuple(PRESETS)


def get_preset(name: str | None) -> dict[str, Any]:
    """Return a defensive copy of one preset."""
    if name is None:
        return {}
    if name not in PRESETS:
        raise ValueError(f"Unknown preset: {name}")
    preset = deepcopy(PRESETS[name])
    if not preset.get("implemented", False):
        raise NotImplementedError(PRESET_NOT_IMPLEMENTED_MESSAGE)
    return preset


def preset_paths(paths: list[str]) -> list[Path]:
    """Convert preset string paths to Path objects for existing list expansion."""
    return [Path(path) for path in paths]
