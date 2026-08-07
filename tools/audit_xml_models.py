"""Compare two MuJoCo XML humanoid models for Phase 1 audit.

This script is read-only with respect to model files. It writes a machine
readable JSON report and a compact Markdown summary under ``artifacts/audits``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import mujoco


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V16 = (
    PROJECT_ROOT
    / "generated_models"
    / "human_male_180cm_75kg_standard_trainfast_v16.xml"
)
DEFAULT_V19 = (
    PROJECT_ROOT
    / "generated_models"
    / "human_male_180cm_75kg_standard_trainfast_v19.xml"
)
DEFAULT_CHECKPOINT_METADATA = (
    PROJECT_ROOT
    / "runs"
    / "successful"
    / "biomechanics_noerfi_nodr_ref_bvh_v10_standard_resume3_from_29286400_100m_accurate_ppo_BiomechanicsHumanJoystickStandard_20260625_0018_100m_seed7_rew_758p4744_best_1029p5856_s"
    / "checkpoints"
    / "000087040000"
    / "ppo_network_config.json"
)
DEFAULT_JSON = PROJECT_ROOT / "artifacts" / "audits" / "xml_v16_vs_v19.json"
DEFAULT_MD = PROJECT_ROOT / "artifacts" / "audits" / "xml_v16_vs_v19.md"

ACTOR_BASE_SIZE = 12
GAIT_PHASE_SIZE = 2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_float_list(raw: str | None) -> list[float] | None:
    if raw is None:
        return None
    values: list[float] = []
    for item in raw.split():
        try:
            values.append(float(item))
        except ValueError:
            return None
    return values


def attrs(element: ET.Element, keys: tuple[str, ...]) -> dict[str, str | None]:
    return {key: element.get(key) for key in keys}


def element_name(element: ET.Element, fallback: str) -> str:
    return element.get("name") or fallback


def walk_bodies(body: ET.Element, prefix: str = "") -> list[dict[str, Any]]:
    name = element_name(body, "unnamed_body")
    path = f"{prefix}/{name}" if prefix else name
    item = {
        "name": name,
        "path": path,
        "pos": body.get("pos"),
        "euler": body.get("euler"),
        "joint_names": [joint.get("name") for joint in body.findall("joint")],
        "geom_names": [geom.get("name") for geom in body.findall("geom")],
        "mass": None,
        "fullinertia": None,
    }
    inertial = body.find("inertial")
    if inertial is not None:
        item["mass"] = inertial.get("mass")
        item["fullinertia"] = inertial.get("fullinertia")

    result = [item]
    for child in body.findall("body"):
        result.extend(walk_bodies(child, path))
    return result


def collect_named(root: ET.Element, tag: str, keys: tuple[str, ...]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for index, element in enumerate(root.iter(tag)):
        name = element.get("name") or f"__unnamed_{tag}_{index}"
        result[name] = attrs(element, keys)
    return result


def collect_keyframes(root: ET.Element) -> list[dict[str, Any]]:
    keyframe = root.find("keyframe")
    if keyframe is None:
        return []
    keys = []
    for index, key in enumerate(keyframe.findall("key")):
        qpos = parse_float_list(key.get("qpos"))
        qvel = parse_float_list(key.get("qvel"))
        ctrl = parse_float_list(key.get("ctrl"))
        keys.append(
            {
                "name": key.get("name") or f"__key_{index}",
                "qpos_length": None if qpos is None else len(qpos),
                "qvel_length": None if qvel is None else len(qvel),
                "ctrl_length": None if ctrl is None else len(ctrl),
            }
        )
    return keys


def summarize_xml(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    model = mujoco.MjModel.from_xml_path(str(path))

    worldbody = root.find("worldbody")
    body_tree: list[dict[str, Any]] = []
    if worldbody is not None:
        for body in worldbody.findall("body"):
            body_tree.extend(walk_bodies(body))

    actuators = collect_named(
        root,
        "position",
        ("joint", "kp", "ctrlrange", "forcerange", "ctrllimited", "forcelimited"),
    )
    joints = collect_named(
        root,
        "joint",
        (
            "type",
            "axis",
            "pos",
            "range",
            "limited",
            "damping",
            "stiffness",
            "frictionloss",
            "armature",
            "springref",
        ),
    )
    geoms = collect_named(
        root,
        "geom",
        (
            "type",
            "size",
            "pos",
            "euler",
            "mass",
            "contype",
            "conaffinity",
            "condim",
            "friction",
            "solref",
            "solimp",
        ),
    )
    contact = root.find("contact")
    excludes = []
    if contact is not None:
        excludes = [
            {
                "body1": exclude.get("body1"),
                "body2": exclude.get("body2"),
            }
            for exclude in contact.findall("exclude")
        ]
    option = root.find("option")
    option_attrs = dict(option.attrib) if option is not None else {}

    actuator_joints = {value["joint"] for value in actuators.values()}
    head_arm_joints = [
        name
        for name in joints
        if any(
            token in name
            for token in (
                "head",
                "shoulder",
                "elbow",
                "wrist",
            )
        )
    ]
    head_arm_without_position_actuator = [
        name for name in head_arm_joints if name not in actuator_joints
    ]
    foot_geoms = {
        name: value
        for name, value in geoms.items()
        if "foot" in name.lower() or "sole" in name.lower()
    }
    collision_masks = Counter(
        (
            value.get("contype"),
            value.get("conaffinity"),
        )
        for value in geoms.values()
    )

    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "sha256": sha256_file(path),
        "mujoco_counts": {
            "nq": int(model.nq),
            "nv": int(model.nv),
            "nu": int(model.nu),
            "nbody": int(model.nbody),
            "njnt": int(model.njnt),
            "ngeom": int(model.ngeom),
            "nsite": int(model.nsite),
            "nkey": int(model.nkey),
        },
        "option": option_attrs,
        "body_tree": body_tree,
        "body_names": [item["name"] for item in body_tree],
        "joints": joints,
        "geoms": geoms,
        "foot_geoms": foot_geoms,
        "contact_excludes": excludes,
        "collision_mask_counts": {
            f"contype={key[0]} conaffinity={key[1]}": count
            for key, count in sorted(
                collision_masks.items(),
                key=lambda item: (str(item[0][0]), str(item[0][1])),
            )
        },
        "actuators": actuators,
        "actuator_joints": sorted(actuator_joints),
        "head_arm_joints": sorted(head_arm_joints),
        "head_arm_without_position_actuator": sorted(
            head_arm_without_position_actuator
        ),
        "keyframes": collect_keyframes(root),
        "total_body_mass_from_xml": sum(
            float(item["mass"])
            for item in body_tree
            if item["mass"] is not None and math.isfinite(float(item["mass"]))
        ),
    }


def diff_named(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    left_names = set(left)
    right_names = set(right)
    common = sorted(left_names & right_names)
    changed = {
        name: {"left": left[name], "right": right[name]}
        for name in common
        if left[name] != right[name]
    }
    return {
        "only_left": sorted(left_names - right_names),
        "only_right": sorted(right_names - left_names),
        "changed": changed,
    }


def expected_actor_observation_size(
    summary: dict[str, Any],
    include_gait_phase: bool,
    include_reference_target: bool,
) -> int:
    counts = summary["mujoco_counts"]
    action_size = counts["nu"]
    size = (
        ACTOR_BASE_SIZE
        + (counts["nq"] - 7)
        + (counts["nv"] - 6)
        + action_size
    )
    if include_gait_phase:
        size += GAIT_PHASE_SIZE
    if include_reference_target:
        size += action_size
    return int(size)


def load_checkpoint_metadata(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint_compatibility(
    summary: dict[str, Any],
    checkpoint_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    expected = expected_actor_observation_size(
        summary,
        include_gait_phase=True,
        include_reference_target=True,
    )
    result: dict[str, Any] = {
        "expected_actor_observation_size_with_bvh_target": expected,
        "expected_action_size": summary["mujoco_counts"]["nu"],
        "checkpoint_metadata_available": checkpoint_metadata is not None,
    }
    if checkpoint_metadata is None:
        result["compatible_with_checkpoint"] = "UNCONFIRMED"
        return result

    obs_size = checkpoint_metadata.get("observation_size", {})
    state_shape = obs_size.get("state", {}).get("shape")
    action_size = checkpoint_metadata.get("action_size")
    result["checkpoint_actor_observation_size"] = (
        None if not state_shape else int(state_shape[0])
    )
    result["checkpoint_action_size"] = (
        None if action_size is None else int(action_size)
    )
    result["compatible_with_checkpoint"] = (
        result["checkpoint_actor_observation_size"] == expected
        and result["checkpoint_action_size"] == summary["mujoco_counts"]["nu"]
    )
    return result


def make_report(
    left_path: Path,
    right_path: Path,
    checkpoint_metadata_path: Path | None,
) -> dict[str, Any]:
    left = summarize_xml(left_path)
    right = summarize_xml(right_path)
    checkpoint_metadata = load_checkpoint_metadata(checkpoint_metadata_path)
    return {
        "left": left,
        "right": right,
        "diff": {
            "counts": {
                key: {
                    "left": left["mujoco_counts"][key],
                    "right": right["mujoco_counts"][key],
                }
                for key in left["mujoco_counts"]
                if left["mujoco_counts"][key] != right["mujoco_counts"][key]
            },
            "option": {
                "left": left["option"],
                "right": right["option"],
                "changed": left["option"] != right["option"],
            },
            "body_names": {
                "only_left": sorted(set(left["body_names"]) - set(right["body_names"])),
                "only_right": sorted(
                    set(right["body_names"]) - set(left["body_names"])
                ),
                "same_order": left["body_names"] == right["body_names"],
            },
            "joints": diff_named(left["joints"], right["joints"]),
            "geoms": diff_named(left["geoms"], right["geoms"]),
            "actuators": diff_named(left["actuators"], right["actuators"]),
            "contact_excludes_changed": (
                left["contact_excludes"] != right["contact_excludes"]
            ),
            "keyframes_changed": left["keyframes"] != right["keyframes"],
        },
        "checkpoint_compatibility": {
            "metadata_path": (
                None
                if checkpoint_metadata_path is None
                else str(checkpoint_metadata_path.relative_to(PROJECT_ROOT))
            ),
            "left": checkpoint_compatibility(left, checkpoint_metadata),
            "right": checkpoint_compatibility(right, checkpoint_metadata),
        },
        "phase1_notes": {
            "v19_has_head_arm_joints_without_position_actuators": bool(
                right["head_arm_without_position_actuator"]
            ),
            "v19_head_arm_joints_without_position_actuators": right[
                "head_arm_without_position_actuator"
            ],
            "projectile_hitboxes_cannot_reuse_ground_masks_only": any(
                "contype=0" in key or "contype=1" in key
                for key in right["collision_mask_counts"]
            ),
            "projectile_hitbox_note": (
                "Current masks are tuned for floor/foot/illegal-contact training "
                "contacts, not a future projectile collision layer."
            ),
        },
    }


def write_markdown(report: dict[str, Any], output_path: Path) -> None:
    left = report["left"]
    right = report["right"]
    diff = report["diff"]
    lines = [
        "# XML Audit: v16 vs v19",
        "",
        "Generated by `python tools/audit_xml_models.py`.",
        "",
        "## Inputs",
        "",
        f"- Left: `{left['path']}`",
        f"- Right: `{right['path']}`",
        f"- Left SHA256: `{left['sha256']}`",
        f"- Right SHA256: `{right['sha256']}`",
        "",
        "## MuJoCo Counts",
        "",
        "| Field | v16 | v19 |",
        "| --- | ---: | ---: |",
    ]
    for key in ("nq", "nv", "nu", "nbody", "njnt", "ngeom", "nsite", "nkey"):
        lines.append(
            f"| {key} | {left['mujoco_counts'][key]} | "
            f"{right['mujoco_counts'][key]} |"
        )

    lines.extend(
        [
            "",
            "## Structural Diff",
            "",
            f"- Body order identical: `{diff['body_names']['same_order']}`",
            f"- Bodies only in v16: `{diff['body_names']['only_left']}`",
            f"- Bodies only in v19: `{diff['body_names']['only_right']}`",
            f"- Changed joints: `{len(diff['joints']['changed'])}`",
            f"- Changed geoms: `{len(diff['geoms']['changed'])}`",
            f"- Changed actuators: `{len(diff['actuators']['changed'])}`",
            f"- Contact excludes changed: `{diff['contact_excludes_changed']}`",
            f"- Keyframes changed: `{diff['keyframes_changed']}`",
            "",
            "## Contact Masks",
            "",
            "### v16",
        ]
    )
    lines.extend(f"- {key}: {value}" for key, value in left["collision_mask_counts"].items())
    lines.append("")
    lines.append("### v19")
    lines.extend(
        f"- {key}: {value}" for key, value in right["collision_mask_counts"].items()
    )

    compatibility = report["checkpoint_compatibility"]
    lines.extend(
        [
            "",
            "## Checkpoint Compatibility",
            "",
            f"- Metadata: `{compatibility['metadata_path']}`",
            f"- v16 expected actor obs: `{compatibility['left']['expected_actor_observation_size_with_bvh_target']}`",
            f"- v19 expected actor obs: `{compatibility['right']['expected_actor_observation_size_with_bvh_target']}`",
            f"- checkpoint actor obs: `{compatibility['left'].get('checkpoint_actor_observation_size')}`",
            f"- checkpoint action size: `{compatibility['left'].get('checkpoint_action_size')}`",
            f"- v16 compatible: `{compatibility['left']['compatible_with_checkpoint']}`",
            f"- v19 compatible: `{compatibility['right']['compatible_with_checkpoint']}`",
            "",
            "## Phase 1 Checks",
            "",
            f"- v19 head/arm joints without position actuators: `{report['phase1_notes']['v19_has_head_arm_joints_without_position_actuators']}`",
            f"- affected joints: `{report['phase1_notes']['v19_head_arm_joints_without_position_actuators']}`",
            f"- projectile collision note: {report['phase1_notes']['projectile_hitbox_note']}",
            "",
            "## Files With Full Detail",
            "",
            "- `artifacts/audits/xml_v16_vs_v19.json`",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, default=DEFAULT_V16)
    parser.add_argument("--right", type=Path, default=DEFAULT_V19)
    parser.add_argument(
        "--checkpoint-metadata",
        type=Path,
        default=DEFAULT_CHECKPOINT_METADATA,
    )
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = make_report(
        args.left.resolve(),
        args.right.resolve(),
        args.checkpoint_metadata.resolve()
        if args.checkpoint_metadata is not None
        else None,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, args.md_out)
    print(f"wrote {args.json_out}")
    print(f"wrote {args.md_out}")


if __name__ == "__main__":
    main()
