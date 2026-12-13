"""Replay source-pinned native CUDA A/B-union records on the TPU path."""
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_final_resident import pallas_final_resident_view
from tpu_beam_search.beam_final_selection import make_final_selection_call


FIXTURES = (
    Path(__file__).parent / "fixtures/cuda_logical_union/one_rank.json",
    Path(__file__).parent / "fixtures/cuda_logical_union/df696b7_one_rank.json",
)
CAPTURES = tuple(json.loads(path.read_text(encoding="utf-8")) for path in FIXTURES)
CAPACITY = CAPTURES[0]["capacity_per_physical_bank"]
assert all(capture["capacity_per_physical_bank"] == CAPACITY for capture in CAPTURES)
CASES = [
    pytest.param(case, id=f'{capture["donor_commit"][:7]}-{case["name"]}')
    for capture in CAPTURES
    for case in capture["cases"]
]


def records(rows):
    return np.asarray(rows, dtype=np.uint32).reshape(-1, 8)


@pytest.mark.parametrize("case", CASES)
def test_frozen_resident_matches_native_cuda_logical_ab_union(case):
    native = case["cuda"]
    controls = np.zeros((1, 8, 128), dtype=np.uint32)
    banks = []
    for index, name in enumerate(("a", "b")):
        values = records(native[name])
        bank = np.full((1, 8, CAPACITY), 91 + index, dtype=np.uint32)
        bank[:, 6, :] = np.uint32(0xFFFFFFFF)
        bank[0, :, : len(values)] = values.T
        controls[0, index, 0] = len(values)
        banks.append(bank)

    meta, clean, error = jax.device_get(
        pallas_final_resident_view(
            jnp.asarray(banks[0]),
            jnp.asarray(banks[1]),
            jnp.asarray(controls),
            jnp.zeros((1, 128), dtype=jnp.uint32),
            interpret=True,
        )
    )

    assert int(error[0, 0]) == 0
    np.testing.assert_array_equal(clean[0, :2], native["union_counts"])
    assert not clean[0, 2:].any()
    expected = records(native["union"])
    actual = np.concatenate(
        [meta[index, :, :count].T for index, count in enumerate(native["union_counts"])]
    )
    np.testing.assert_array_equal(actual, expected)

    beam = np.zeros((2, 128), dtype=np.uint32)
    beam[0, 0] = np.uint32(case["beam"])
    packed, keep, selection_error, phase_counts = jax.device_get(
        make_final_selection_call(SimpleNamespace(size=1), interpret=True)(
            jnp.asarray(banks[0]),
            jnp.asarray(banks[1]),
            jnp.asarray(controls),
            jnp.asarray([native["threshold"]], dtype=jnp.uint32),
            jnp.asarray(beam),
            jnp.zeros((1, 128), dtype=jnp.uint32),
        )
    )
    assert not selection_error.any()
    np.testing.assert_array_equal(phase_counts[:, 0], native["phase_counts"])
    selected = records(native["selected"])
    selected_count = len(selected)
    np.testing.assert_array_equal(keep[:, 0], [selected_count, 0])
    np.testing.assert_array_equal(packed[:8, :selected_count].T, selected)
    # The global rank/shard traversal assigns the same local target indices.
    np.testing.assert_array_equal(
        packed[8, :selected_count], np.arange(selected_count, dtype=np.uint32)
    )
    assert not packed[9, :selected_count].any()
    np.testing.assert_array_equal(
        packed[10, :selected_count], np.ones((selected_count,), dtype=np.uint32)
    )
    assert not packed[:, selected_count:].any()
