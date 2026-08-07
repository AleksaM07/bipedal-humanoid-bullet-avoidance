"""Phase 1 MJX backend selection, validation, and Warp sizing."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
from dataclasses import asdict, dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
from mujoco import mjx


PhysicsBackend = Literal["mjx_jax", "mjx_warp"]
WarpGraphModeName = Literal["warp", "warp_staged", "warp_staged_ex"]

OFFICIAL_MJX_VERSION = "3.10.0"
OFFICIAL_WARP_INSTALL_COMMAND = (
    'python -m pip install "mujoco==3.10.0" '
    '"mujoco-mjx[warp]==3.10.0"'
)

# ENGINEERING_DEFAULT: matches the official Playground humanoid allocation of
# eight contact slots per world. The v16 model has two feet on flat terrain.
DEFAULT_WARP_CONTACTS_PER_WORLD = 8
# ENGINEERING_DEFAULT: comfortably covers 18 actuated joints plus contact rows.
DEFAULT_WARP_NJMAX_PER_WORLD = 64


@dataclass(frozen=True)
class WarpCapacityPlan:
    """Resolved MJX-Warp capacities and their provenance."""

    num_worlds: int
    naconmax: int
    njmax: int
    contacts_per_world: int
    naconmax_source: str
    njmax_source: str

    def to_dict(self) -> dict[str, int | str]:
        """Return a JSON-safe representation."""
        return asdict(self)


def resolve_warp_capacities(
    num_worlds: int,
    warp_naconmax: int | None = None,
    warp_njmax: int | None = None,
) -> WarpCapacityPlan:
    """Resolve official Warp capacity semantics for a batched environment.

    ``naconmax`` is the total contact capacity across all worlds, while
    ``njmax`` is the constraint capacity for each world.
    """
    if num_worlds < 1:
        raise ValueError("num_worlds must be at least 1")
    if warp_naconmax is not None and warp_naconmax < num_worlds:
        raise ValueError(
            "warp_naconmax is total capacity across all worlds and must be "
            f">= num_worlds ({num_worlds}); got {warp_naconmax}."
        )
    if warp_njmax is not None and warp_njmax < 1:
        raise ValueError("warp_njmax must be at least 1")

    naconmax = (
        warp_naconmax
        if warp_naconmax is not None
        else DEFAULT_WARP_CONTACTS_PER_WORLD * num_worlds
    )
    njmax = warp_njmax or DEFAULT_WARP_NJMAX_PER_WORLD
    return WarpCapacityPlan(
        num_worlds=num_worlds,
        naconmax=naconmax,
        njmax=njmax,
        contacts_per_world=max(1, naconmax // num_worlds),
        naconmax_source=(
            "USER_OVERRIDE"
            if warp_naconmax is not None
            else "ENGINEERING_DEFAULT_8_CONTACTS_PER_WORLD"
        ),
        njmax_source=(
            "USER_OVERRIDE"
            if warp_njmax is not None
            else "ENGINEERING_DEFAULT_64_CONSTRAINTS_PER_WORLD"
        ),
    )


def package_version(name: str) -> str | None:
    """Return an installed distribution version without raising."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def backend_dependency_report() -> dict[str, str | None]:
    """Return the packages relevant to the integrated MJX-Warp backend."""
    return {
        name: package_version(name)
        for name in (
            "mujoco",
            "mujoco-mjx",
            "warp-lang",
            "mujoco-warp",
            "jax",
            "jaxlib",
        )
    }


def validate_backend_available(backend: PhysicsBackend) -> None:
    """Fail early with an actionable error when a backend is unavailable."""
    if backend == "mjx_jax":
        return

    versions = backend_dependency_report()
    errors: list[str] = []
    if versions["mujoco-mjx"] is None:
        errors.append("the mujoco-mjx distribution is not installed")
    if versions["warp-lang"] is None:
        errors.append("the warp-lang dependency is not installed")
    if versions["mujoco"] != versions["mujoco-mjx"]:
        errors.append(
            "mujoco and mujoco-mjx versions do not match "
            f"({versions['mujoco']} != {versions['mujoco-mjx']})"
        )
    if "impl" not in inspect.signature(mjx.put_model).parameters:
        errors.append("installed mjx.put_model does not support impl='warp'")
    try:
        importlib.import_module("mujoco.mjx.warp")
    except ImportError as exc:
        errors.append(f"mujoco.mjx.warp cannot be imported: {exc}")

    if errors:
        detail = "; ".join(errors)
        raise RuntimeError(
            "Requested physics backend: mjx_warp\n"
            "MJX-Warp availability: FAILED\n"
            f"Reason: {detail}\n"
            "No backend fallback was attempted.\n"
            f"Required action: {OFFICIAL_WARP_INSTALL_COMMAND}"
        )


def warp_graph_mode_enum() -> tuple[Any, str]:
    """Return the installed Warp GraphMode enum and the module that exports it."""
    errors: list[str] = []
    for module_name in ("mujoco.mjx.warp", "warp._src.jax_experimental.ffi"):
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            errors.append(f"{module_name}: import failed ({exc})")
            continue
        graph_mode = getattr(module, "GraphMode", None)
        if graph_mode is None:
            errors.append(f"{module_name}: GraphMode not exported")
            continue
        required = ("WARP", "WARP_STAGED", "WARP_STAGED_EX")
        missing = [mode for mode in required if not hasattr(graph_mode, mode)]
        if missing:
            errors.append(
                f"{module_name}: GraphMode missing {', '.join(missing)}"
            )
            continue
        return graph_mode, module_name

    detail = "; ".join(errors) if errors else "no candidate module was checked"
    raise RuntimeError(
        "Installed mujoco-mjx/warp-lang does not expose the required Warp "
        f"GraphMode enum ({detail}). Install the supported packages with: "
        f"{OFFICIAL_WARP_INSTALL_COMMAND}"
    )


def available_warp_graph_modes() -> list[str]:
    """Return Warp graph modes exposed by the installed package."""
    graph_mode, _ = warp_graph_mode_enum()
    return [name for name in graph_mode.__members__ if name.startswith("WARP")]


def resolve_warp_graph_mode(name: WarpGraphModeName) -> Any:
    """Resolve an opt-in graph mode using the installed integrated API."""
    graph_mode, _ = warp_graph_mode_enum()
    return {
        "warp": graph_mode.WARP,
        "warp_staged": graph_mode.WARP_STAGED,
        "warp_staged_ex": graph_mode.WARP_STAGED_EX,
    }[name]


def put_model_for_backend(
    host_model: Any,
    backend: PhysicsBackend,
    graph_mode: WarpGraphModeName = "warp",
) -> mjx.Model:
    """Convert a host model to the requested backend without fallback."""
    validate_backend_available(backend)
    if backend == "mjx_warp":
        return mjx.put_model(
            host_model,
            impl="warp",
            graph_mode=resolve_warp_graph_mode(graph_mode),
        )
    return mjx.put_model(host_model, impl="jax")


def make_data_kwargs(
    backend: PhysicsBackend,
    naconmax: int | None,
    njmax: int | None,
) -> dict[str, int | str]:
    """Build backend-specific arguments for Playground's data helper."""
    if backend == "mjx_jax":
        return {"impl": "jax"}
    if naconmax is None or njmax is None:
        raise ValueError("MJX-Warp requires resolved naconmax and njmax values")
    return {"impl": "warp", "naconmax": naconmax, "njmax": njmax}


def select_data(
    current: mjx.Data,
    condition: jax.Array,
    replacement: mjx.Data,
    backend: PhysicsBackend,
) -> mjx.Data:
    """Select reset data with Warp's unified batched ``Data.where`` API."""
    if backend == "mjx_warp":
        where = getattr(current, "where", None)
        if where is not None:
            return where(condition, replacement)
        return _select_data_tree(
            current,
            condition,
            replacement,
            skip_warp_non_vmap=True,
        )

    return _select_data_tree(
        current,
        condition,
        replacement,
        skip_warp_non_vmap=False,
    )


def _data_path_name(path: jax.tree_util.KeyPath) -> str:
    """Return MJX-Warp's flattened Data field name for a PyTree path."""
    if any(isinstance(part, jax.tree_util.SequenceKey) for part in path):
        sequence_flags = [
            isinstance(part, jax.tree_util.SequenceKey) for part in path
        ]
        path = path[: sequence_flags.index(True)]
    names = [
        part.name
        for part in path
        if isinstance(part, jax.tree_util.GetAttrKey) and part.name != "_impl"
    ]
    return "__".join(names)


def _warp_non_vmap_fields() -> set[str]:
    """Return Warp Data fields that must not be selected per environment."""
    try:
        from mujoco.mjx._src import types as mjx_types

        return set(getattr(mjx_types.mjxw_types, "DATA_NON_VMAP", ()))
    except (AttributeError, ImportError):
        return set()


def _select_data_tree(
    current: Any,
    condition: jax.Array,
    replacement: Any,
    *,
    skip_warp_non_vmap: bool,
) -> Any:
    """PyTree data selection compatible with JAX and packaged MJX-Warp 3.10.0."""
    warp_non_vmap = _warp_non_vmap_fields() if skip_warp_non_vmap else set()

    def select_leaf(new_value: jax.Array, old_value: jax.Array) -> jax.Array:
        if not hasattr(old_value, "shape"):
            return old_value
        mask = condition
        if getattr(mask, "shape", ()):
            if not old_value.shape or old_value.shape[0] != mask.shape[0]:
                return old_value
            mask = jnp.reshape(
                mask,
                [mask.shape[0]] + [1] * (len(old_value.shape) - 1),
            )
        return jnp.where(mask, new_value, old_value)

    if not warp_non_vmap:
        return jax.tree.map(select_leaf, replacement, current)

    def select_leaf_with_path(
        path: jax.tree_util.KeyPath,
        new_value: jax.Array,
        old_value: jax.Array,
    ) -> jax.Array:
        if _data_path_name(path) in warp_non_vmap and getattr(condition, "shape", ()):
            return old_value
        return select_leaf(new_value, old_value)

    return jax.tree_util.tree_map_with_path(
        select_leaf_with_path,
        replacement,
        current,
    )
