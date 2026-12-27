"""Single-rank replay of an underfull source ring on a physical TensorCore.

This is outside the search timer. Neither the fixture nor the archived
digests are inputs to planning, inference, hashing or selection.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from tpu_beam_search.beam_k1_table import _distribution
from tpu_beam_search.cube555_inputs import cube_problem, load_model, prepare_inputs


def ordered_groups(states, table, shards):
    """Donor order below cutoff, for one source, owner and logical ring."""
    groups = {}
    coords = np.arange(states.shape[1])
    for i, state in enumerate(states):
        h = np.bitwise_xor.reduce(table[:, coords, state], axis=1)
        lo = int(h[0]) | (int(h[1]) << 32)
        hi = int(h[2]) | (int(h[3]) << 32)
        shard = _distribution(lo, hi, 0x13198a2e03707344) % shards
        groups.setdefault((shard, hi, lo), []).append(i)
    for indices in groups.values():
        if not np.all(states[indices] == states[indices[0]]):
            raise ValueError("Distinct states share a hash in this fixture")
    return [groups[key] for key in sorted(groups)]


def links(depth, ordinals, moves):
    parent, action = np.divmod(np.asarray(ordinals), moves)
    digest = hashlib.sha256(np.array([depth, len(ordinals)], "<u8").tobytes())
    digest.update(parent.astype("<u8").tobytes())
    digest.update(action.astype("<u4").tobytes())
    return digest.hexdigest()


def measure(payload, parents, pitch, window):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from tpu_beam_search.artgor_exact_inference import (
        ArtgorExactConfig, prepare_artgor_exact_inference)
    from tpu_beam_search.beam_score import pallas_score_keys

    device = jax.local_devices(backend="tpu")[0]
    mesh = Mesh(np.array([device]), ("core",))
    with jax.default_device(device):
        config = ArtgorExactConfig(precision="bf16", prefix_bm=ArtgorExactConfig().head_bm)
        engine, weights, _ = prepare_artgor_exact_inference(
            load_model(payload), mesh=mesh, config=config, state_storage_len=parents.shape[1])
        weights = jax.device_put(weights, NamedSharding(mesh, P()))
        # gather_window_local clamps each unused ring to the last live
        # ring. Its dead parent rows are zero within that repeated block.
        count = len(parents)
        block = np.zeros((pitch, parents.shape[1]), np.uint8)
        block[:count] = parents
        states = jax.device_put(np.tile(block, (window, 1)), NamedSharding(mesh, P("core", None)))
        hidden = engine.prefix(states, weights)
        scores = engine.head(hidden, weights)

        @jax.jit
        def quantize(q, n):
            return pallas_score_keys(q[:pitch], n, score_scale=1024, score_max_q=300.,
                                     score_bins=307201)

        keys, errors = quantize(scores, jnp.asarray([count], dtype=jnp.uint32))
        if np.asarray(errors)[0, 0] != 0:
            raise ValueError("Live quantization error")
        q = np.asarray(scores)[:count]
        values = np.asarray(keys)[0, :q.size]
        expected = np.rint(np.clip(q.astype(np.float32), 0, 300) * 1024).astype(np.uint32)
        np.testing.assert_array_equal(values, expected.ravel())
        def digest(a):
            return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        return dict(hidden=digest(np.asarray(hidden)[:count]), scores=digest(q),
                    keys=values.tolist())


def main(directory, output=None):
    spec = json.loads(Path(__file__).with_name("request.json").read_text())["case"]
    ref = spec["score_boundary"]
    payload = prepare_inputs(Path(directory) / "cube555")
    _, moves, goal, tasks = cube_problem(payload, [spec["row"]],
                                        scramble=spec["scramble"], seed=spec["seed"])
    root = np.asarray(tasks[-1][1], np.uint8)
    width = ((len(goal) + 4 + 15) // 16) * 16
    table = np.random.default_rng(0x555E4).integers(
        0, 1 << 32, (4, width, int(goal.max()) + 1), dtype=np.uint32)
    children = root[moves]
    groups = ordered_groups(children, table, ref["shards"])
    order = [g[0] for g in groups]
    if (len(order) != len(moves) or len(order) > ref["parents"] or
            links(1, order, len(moves)) != ref["first"]):
        raise ValueError("First layer does not match the recorded input")
    parents = children[order]
    children = parents[:, moves].reshape(-1, len(goal))
    groups = ordered_groups(children, table, ref["shards"])
    if len(groups) != ref["unique"] or len(groups) >= spec["beam"]:
        raise ValueError("Fixture must be a complete underfilled layer")
    if output is None:
        print("Verified first layer, second layer count and duplicate groups",
              len(order), len(groups), sum(len(g) > 1 for g in groups))
        return
    row = measure(payload, parents, ref["parents"], ref["window"])
    import jax
    from importlib.metadata import version
    from tpu_beam_search.cube555_inputs import CHECKPOINT_SHA
    chips = jax.local_devices(backend="tpu")
    row.update(device=chips[0].device_kind, ranks=len(chips), moves=len(moves),
               versions={p: version(p) for p in ("jax", "jaxlib", "libtpu")},
               checkpoint=CHECKPOINT_SHA)
    keys = row["keys"]
    if len(keys) != len(children):
        raise ValueError("Wrong number of live Q keys")
    winners = [min(group, key=lambda i: (keys[i], i)) for group in groups]
    row.update(input=hashlib.sha256(parents.tobytes()).hexdigest(),
               history=links(2, winners, len(moves)), winners=winners)
    Path(output).write_text(json.dumps(row))


if __name__ == "__main__":
    main(*sys.argv[1:])
