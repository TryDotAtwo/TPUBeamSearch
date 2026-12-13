"""Replay native sm86 metadata through the one-rank Pallas interpreter."""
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
CASES = [pytest.param(case, id=f'{capture["donor_commit"][:7]}-{case["name"]}')
         for capture in CAPTURES for case in capture["cases"]]


@pytest.fixture(scope="module")
def replay():
    select = make_final_selection_call(SimpleNamespace(size=1), return_threshold=True, interpret=True)

    @jax.jit
    def run(a, b, controls, online, beam):
        error = jnp.zeros((1, 128), dtype=jnp.uint32)
        merged, counts, merge_error = pallas_final_resident_view(a, b, controls, error, interpret=True)
        selection = select(a, b, controls, online, beam, error)
        return merged, counts, merge_error, selection

    return run


def records(rows):
    return np.asarray(rows, dtype=np.uint32).reshape(-1, 8)


@pytest.mark.parametrize("case", CASES)
def test_final_matches_full_native_cuda_records(case, replay):
    native = case["cuda"]
    controls = np.zeros((1, 8, 128), dtype=np.uint32)
    banks = []
    for i, name in enumerate(("a", "b")):
        values = records(native[name])
        # Valid-looking padding exposes any read beyond the physical clean count.
        bank = np.full((1, 8, CAPACITY), 91 + i, dtype=np.uint32)
        bank[:, 6, :] = 0
        bank[0, :, :len(values)] = values.T
        controls[0, i, 0] = len(values)
        banks.append(bank)
    beam = np.zeros((2, 128), dtype=np.uint32)
    beam[0, 0] = case["beam"]
    online = np.asarray([native["online_threshold"]], dtype=np.uint32)
    meta, clean, merge_error, (packed, keep, error, phases, cutoff) = jax.device_get(
        replay(*banks, controls, online, beam))
    assert not merge_error.any() and not error.any()
    np.testing.assert_array_equal(clean[0, :2], native["union_counts"])
    assert not clean[0, 2:].any()
    union = np.concatenate([meta[i, :, :n].T for i, n in enumerate(native["union_counts"])])
    np.testing.assert_array_equal(union, records(native["union"]))
    assert int(cutoff[0]) == native["threshold"]
    np.testing.assert_array_equal(phases[:, 0], native["phase_counts"])
    assert not phases[:, 1:].any()
    selected = records(native["selected"])
    n = len(selected)
    np.testing.assert_array_equal(keep[:, 0], [n, 0])
    np.testing.assert_array_equal(packed[:8, :n].T, selected)
    np.testing.assert_array_equal(packed[8, :n], np.arange(n, dtype=np.uint32))
    assert not packed[9, :n].any() and (packed[10, :n] == 1).all()
    assert not packed[:, n:].any()
