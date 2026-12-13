"""Keep synthetic large-frontier fixtures within the native state contract."""
import numpy as np
import pytest


@pytest.mark.parametrize('fixture_name', ['wide', 'scalar', 'collect', 'layernorm'])
def test_synthetic_tpu_frontiers_have_valid_multisets(fixture_name):
    from tpu_beam_search.beam_search_api import validate_search_inputs

    if fixture_name == 'wide':
        from validation.tpu_v5e4_wide_search import fixture
        arch, parents, generators, goal, _, children = fixture(32)
        counts = np.full(4, 32, np.uint32)
        assert len(children) == 256
    elif fixture_name == 'scalar':
        from validation.tpu_v5e4_scalar_search import fixture
        arch, parents, generators, goal, _, children, scores = fixture(32, 128)
        counts = np.full(4, 32, np.uint32)
        assert len(children) == 256 and len(scores) == 128
    elif fixture_name == 'collect':
        from validation.tpu_v5e4_collect_search import fixture
        arch, parents, generators, goal, _, children = fixture(32, 64)
        counts = np.full(4, 32, np.uint32)
        assert bytes(goal) in children
        for rank in range(4):
            assert np.array_equal(parents[rank, 0, generators[1]], goal)
        assert not np.any(np.all(parents[:, 1:32, 2:16] == goal[2:16], axis=2))
    else:
        from validation.tpu_v5e4_native_layernorm import fixture
        arch, parents, counts, generators, goal, _, children = fixture(16)
        assert len(children) == 128
    zobrist = np.zeros((4, arch.STATE_STORAGE_LEN * arch.NUM_CLASSES), np.uint32)
    validate_search_inputs(parents, counts, generators, goal, zobrist, arch,
        parent_batch=16, bank_capacity=128, beam_width=4, max_depth=2)


@pytest.mark.parametrize('case', ['one_parent_three_empty_ranks', 'full_frontier'])
def test_two_depth_search_fixture_retains_target_and_valid_roots(case):
    from validation.tpu_v5e4_model_depth import independent_scores, make_fixture
    from validation.tpu_v5e4_search_api import make_case
    from tpu_beam_search.beam_search_api import validate_search_inputs
    from validation.tpu_v5e4_model_depth import ARCH

    values = make_fixture()
    parents, counts, generators, start, goal = make_case(values, case)
    validate_search_inputs(parents, counts, generators, goal, values[4][0], ARCH,
        parent_batch=16, bank_capacity=128, beam_width=80, max_depth=2)
    assert np.array_equal(start[generators[1]][generators[1]], goal)
    if case == 'full_frontier':
        assert len({bytes(p) for rank in parents for p in rank}) == int(counts.sum())
        assert len({bytes(p[move]) for rank in parents for p in rank for move in generators}) == 512
        scores = independent_scores(parents)
        assert scores[2, 0, 0, 1] < scores[0, 0, 0, 0]
