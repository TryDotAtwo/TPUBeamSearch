"""Compare the Pallas rank-local decisions against measured CUDA outputs."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.beam_collector import pallas_collect
from tpu_beam_search.beam_remote_exchange import _pallas_receive_error
from tpu_beam_search.beam_round_reservation import _round_capacity
from tpu_beam_search.beam_s4_ready import clean_ready_threshold, pallas_claim_ready


FIXTURE = Path(__file__).parent / "fixtures/cuda_pressure/one_rank.json"
CAPTURE = json.loads(FIXTURE.read_text(encoding="utf-8"))
CASES = CAPTURE["cases"]
CAP = CAPTURE["capacity_per_physical_bank"]


def controls(clean, dirty, busy=(0, 0), current=0):
    block = np.zeros((8, 128), dtype=np.uint32)
    block[:7, 0] = [*clean, *dirty, *busy, current]
    return jnp.asarray(block)


@pytest.mark.parametrize("case", CASES["pressure"], ids=lambda c: c["name"])
def test_one_bank_credit_before_and_after_service(case):
    inp, measured = case["input"], case["cuda"]
    before = [len(inp[k]) for k in ("clean_a", "clean_b", "dirty_a", "dirty_b")]
    after = measured["post_counts"]
    # An empty local send still needs the full round credit.
    count = jnp.asarray([0], dtype=jnp.uint32)
    for counts, room in [(before, measured["room_before"][0]), (after, measured["admission"][2])]:
        tile = controls(counts[:2], counts[2:])
        flags = _round_capacity((tile,), count, capacity=CAP, batch=inp["batch"],
                                required=measured["credits"][2], interpret=True)
        np.testing.assert_array_equal(np.asarray(flags)[:, 0], [room, 0, 0])


@pytest.mark.parametrize("case", CASES["queue"], ids=lambda c: c["name"])
def test_ready_queue_respects_same_sibling_credit(case):
    inp, measured = case["input"], case["cuda"]
    before = controls(inp["clean"], inp["dirty"], inp["processing"], inp["current"])
    trigger = clean_ready_threshold(capacity=CAP, logical_shards=1, stream3_batch=inp["batch"])
    updated, job = pallas_claim_ready(before, capacity=CAP, clean_ready_threshold=trigger,
        dirty_trigger=inp["trigger"], receive_reserve=inp["reserve"],
        force_dirty=bool(inp["force_dirty"]), force_clean=bool(inp["force_clean"]), interpret=True)
    expected = np.array(before)
    expected[4:6, 0], expected[6, 0] = measured["processing"], measured["writer"][0]
    np.testing.assert_array_equal(updated, expected)
    ready = measured["ready"]
    np.testing.assert_array_equal(np.asarray(job)[:, 0], [bool(ready), ready[0] if ready else 0])


@pytest.mark.parametrize("case", CASES["collect"], ids=lambda c: c["name"])
def test_receive_group_acceptance_and_byte_writes(case):
    inp, measured = case["input"], case["cuda"]
    before = controls(inp["clean"], inp["dirty"], inp["processing"], inp["current"])[None]
    words = np.zeros((8, 128), dtype=np.uint32)
    words[:, :inp["incoming"]] = np.asarray(measured["incoming_rows"], dtype=np.uint32).T
    count = jnp.zeros((1, 128), dtype=jnp.uint32).at[0, 0].set(inp["incoming"])
    banks = jnp.zeros((1, 8, CAP), dtype=jnp.uint32)
    a, b, ctl, flag = pallas_collect(banks, banks, jnp.asarray(words), before, count, interpret=True)
    failed = measured["fatal"][0] != 0
    assert bool(flag[0, 0]) == bool(ctl[0, 7, 0]) == failed
    np.testing.assert_array_equal(np.asarray(ctl)[0, 2:4, 0], measured["dirty"])
    np.testing.assert_array_equal(np.asarray(ctl)[0, :2, 0], inp["clean"])
    np.testing.assert_array_equal(np.asarray(ctl)[0, 4:6, 0], inp["processing"])
    # On failure CUDA stores the attempted writer in its diagnostic control.
    expected_writer = inp["current"] if failed else measured["writer"][0]
    assert int(ctl[0, 6, 0]) == expected_writer
    flattened = np.concatenate((np.asarray(a)[0].T, np.asarray(b)[0].T))
    np.testing.assert_array_equal(np.flatnonzero(flattened.any(axis=1)), measured["changed_slots"])
    for i, (name, bank) in enumerate((("new_a_rows", a), ("new_b_rows", b))):
        start = inp["clean"][i] + inp["dirty"][i]
        expected = np.asarray(measured[name], dtype=np.uint32).reshape(-1, 8)
        np.testing.assert_array_equal(np.asarray(bank)[0, :, start:start + len(expected)].T, expected)


@pytest.mark.parametrize("case", CASES["bounds"], ids=lambda c: c["name"])
def test_transport_count_rejection_at_native_slot_limits(case):
    inp, measured = case["input"], case["cuda"]
    peers = inp["received"][1:]  # Rank zero has no remote payload for itself.
    received = np.zeros((len(peers), 128), dtype=np.uint32)
    received[:, 0] = peers
    error = _pallas_receive_error(jnp.asarray(received), jnp.asarray([inp["sent"]], dtype=jnp.uint32),
        capacity=measured["credits"][0], recv_slot_capacity=measured["credits"][1], interpret=True)
    assert bool(error[0, 0]) == (measured["status"][0] != 0)
    assert not np.asarray(error)[0, 1:].any()
