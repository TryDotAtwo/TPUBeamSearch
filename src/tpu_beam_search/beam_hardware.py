"""Capabilities of the selected JAX mesh. No generation-name dispatch."""

from collections import defaultdict
from operator import index

import jax


def _ordinal(value):
    try:
        n = index(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return n if n >= 0 else None


def location(device):
    """Keep JAX rank, die and chip distinct. Missing attributes stay unknown."""
    raw = getattr(device, "coords", None)
    try:
        xyz = () if raw is None else tuple(map(_ordinal, raw))
    except TypeError:
        xyz = ()
    local = _ordinal(getattr(device, "core_on_chip", None))
    # Some APIs append a local axis. Only collapse it with independent
    # confirmation, never because the last dimension happens to be small.
    if len(xyz) == 4 and local is not None and xyz[-1] == local:
        xyz = xyz[:-1]
    if None in xyz or len(xyz) != 3:
        xyz = ()
    return _ordinal(getattr(device, "slice_index", None)), xyz, local


def chip_grid(devices):
    """A regular single-slice group of logical devices, or no ICI hypothesis."""
    points = defaultdict(set)
    slices = set()
    for device in devices:
        sl, xyz, local = location(device)
        slices.add(sl)
        if not xyz or local in points[xyz]:
            return None
        points[xyz].add(local)
    if not points or len(slices) != 1:
        return None
    units = next(iter(points.values()))
    if any(group != units for group in points.values()) or (None in units and len(units) > 1):
        return None
    volume = 1
    for axis in zip(*points):
        volume *= max(axis) - min(axis) + 1
    return tuple(points) if volume == len(points) else None


def tensorcore_info(mesh):
    """Per-TensorCore fields, independent of installed accelerator names.

    JAX exposes a device-dependent subset. A missing counter should not
    discard the register tile or silently inherit another backend's target.
    """
    devices = tuple(mesh.devices.flat)
    if not devices or any(d.platform != "tpu" for d in devices):
        return None
    kinds = {(getattr(d, "device_kind", None), getattr(d, "num_cores", None))
             for d in devices}
    if len(kinds) != 1:
        return None
    from jax.experimental.pallas import tpu as pltpu
    try:
        abstract = mesh.abstract_mesh
        if getattr(abstract, "abstract_device", None) is None:
            return None
        with jax.sharding.use_abstract_mesh(abstract):
            info = pltpu.get_tpu_info()
    except (AttributeError, ValueError, TypeError, RuntimeError, NotImplementedError):
        return None

    def field(name):
        return _ordinal(getattr(info, name, None)) or None

    core = {key: field(key) for key in (
        "num_lanes", "num_sublanes", "mxu_column_size", "num_mxus",
        "num_accumulators", "vmem_capacity_bytes", "smem_capacity_bytes",
        "hbm_capacity_bytes", "mem_bw_bytes_per_second", "bf16_ops_per_second")}
    return dict(cores_per_device=field("num_cores"), per_tensorcore=core)


def word_tiles_supported(info):
    """The packed word decoder and register bit mover share this BlockSpec."""
    if info is None:
        return False
    core = info["per_tensorcore"]
    return (core["num_sublanes"], core["num_lanes"]) == (8, 128)
