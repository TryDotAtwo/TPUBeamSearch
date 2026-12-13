import jax.numpy as jnp
import numpy as np
import pytest


def test_s2_checker_uses_move_field_before_s3_packs_owner_route():
    from benchmarks.beam_cube555_multi_ring_fixed_key_physical_gate import (
        _s2_record_matches,
    )
    from tpu_beam_search.beam_candidate_metadata import pallas_candidate_metadata

    hashes = jnp.zeros((4, 128), dtype=jnp.uint32)
    hashes = hashes.at[:, 0].set(jnp.asarray([11, 22, 33, 44], jnp.uint32))
    scores = jnp.full((1, 128), 0xFFFFFFFF, dtype=jnp.uint32)
    scores = scores.at[0, 0].set(jnp.uint32(512))
    valid = jnp.zeros((1, 128), dtype=jnp.uint32).at[0, 0].set(1)
    words, payload, count, error = pallas_candidate_metadata(
        hashes,
        scores,
        valid,
        jnp.asarray([1], jnp.uint32),
        jnp.asarray([0, 0], jnp.uint32),
        jnp.asarray([0], jnp.uint32),
        move_count=1,
        interpret=True,
    )
    assert int(count[0]) == 1 and int(error[0, 0]) == 0
    observed = (
        tuple(map(int, np.asarray(words)[:4, 0])),
        int(words[4, 0]),
        int(words[5, 0]),
        int(words[6, 0]),
        int(words[7, 0]),
        int(payload[0, 0]),
        1,
    )
    record = {
        "hash128": (11, 22, 33, 44),
        "parent_idx": 0,
        "score_key": 512,
        "move": 0,
        "candidate_id": 0,
        "source_rank": 0,
        "owner": 2,
    }
    # S2 stores move 0 in word 7; S3 will later pack source 0 / owner 2 / move 0 as 512.
    assert observed[4] == 0
    assert _s2_record_matches(observed, record)


def test_s2_ring_error_check_accepts_no_error_sentinel_and_rejects_count():
    from benchmarks.beam_cube555_multi_ring_fixed_key_physical_gate import (
        _assert_s2_ring_error_free,
    )

    clean = np.zeros((4, 2, 128), dtype=np.uint32)
    clean[:, 1, 0] = np.uint32(0xFFFFFFFF)
    _assert_s2_ring_error_free(
        {"batch_error": clean, "ring_error": clean.copy()}, epoch=0)

    failed = clean.copy()
    failed[2, 0, 0] = np.uint32(1)
    with pytest.raises(AssertionError, match="ring 0.*batch_error"):
        _assert_s2_ring_error_free(
            {"batch_error": failed, "ring_error": clean}, epoch=0)


def test_main_persists_post_execution_validation_failure(tmp_path):
    from benchmarks.beam_cube555_multi_ring_fixed_key_physical_gate import (
        _mark_failed_report,
        _save_multi_ring_report,
    )

    _save_multi_ring_report(
        {"status": "running", "exact": False,
         "stage": "device_publication_captured"}, tmp_path)
    _mark_failed_report(
        tmp_path, AssertionError("bad A/B audit"),
        traceback_text="AssertionError: bad A/B audit\n")
    import json
    report = json.loads(
        (tmp_path / "beam_cube555_multi_ring_fixed_key_physical_gate.json")
        .read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["stage"] == "device_publication_captured"
    assert report["failure"] == {
        "stage": "device_publication_captured",
        "type": "AssertionError",
        "reason": "bad A/B audit",
        "traceback": "AssertionError: bad A/B audit\n",
    }


def test_final_ab_union_deduplicates_cross_buffer_hashes_before_threshold():
    from benchmarks.beam_cube555_multi_ring_fixed_key_physical_gate import (
        _final_ab_union_by_pair,
    )

    hash_words = (480699410, 3711530540, 3527327275, 272842012)
    earlier = (*hash_words, 299, 0, 24435, 196616)
    later = (*hash_words, 656, 0, 27561, 196615)
    union = _final_ab_union_by_pair(
        {(0, 0, 0): [earlier], (0, 0, 1): [later]}, threshold=27561)
    assert union == {(0, 0): [earlier]}
