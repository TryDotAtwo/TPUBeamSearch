import pytest

torch = pytest.importorskip("torch")

from tpu_beam_search.torch_beam import TorchBeamConfig, TorchBeamSearch
from tpu_beam_search.torch_resident import empty_resident, ready_banks
from tpu_beam_search.torch_transport import TorchCollectives


def test_claim_does_not_switch_writes_to_a_full_sibling():
    used = torch.tensor([[5], [5]], dtype=torch.int32)
    clean = torch.tensor([[2], [5]], dtype=torch.int32)
    current = torch.tensor([0], dtype=torch.int32)
    ready, next_write = ready_banks(used, clean, current, capacity=5,
                                    dirty_trigger=3, clean_ready=5, receive_reserve=0)
    assert ready.tolist() == [0] and next_write.tolist() == [0]


@pytest.mark.parametrize('write_bank', (0, 1))
def test_equal_full_s4_credits_choose_the_nonwriting_bank(write_bank):
    used = torch.tensor([[5], [5]], dtype=torch.int32)
    clean = torch.tensor([[2], [2]], dtype=torch.int32)
    current = torch.tensor([write_bank], dtype=torch.int32)
    ready, next_write = ready_banks(used, clean, current, capacity=5,
                                    dirty_trigger=3, clean_ready=5, receive_reserve=0)
    assert ready.tolist() == [1 - write_bank]
    assert next_write.tolist() == [write_bank]


def test_s5_uses_committed_histograms_until_the_next_s4_job():
    device = torch.device('cpu')
    config = TorchBeamConfig(3, 1, 1, 4, 0, 1, 4, 1, 2,
                             score_bins=8, score_scale=1, score_max_q=7)
    moves = torch.zeros((1, 1), dtype=torch.int32)
    goal = torch.zeros(1, dtype=torch.uint8)
    zobrist = torch.zeros((1, 1, 4), dtype=torch.int32)
    search = TorchBeamSearch(config, TorchCollectives(0, 1, device), None, moves, goal, zobrist)
    state = empty_resident(1, 4, 8, device)
    cutoff = torch.tensor(7, dtype=torch.int32)
    # The first record in each bank shares its hash. A has an additional
    # committed key at 6 and will receive a dirty record at key 2.
    state.words[[0, 1, 4], 0] = torch.tensor([10, 11, 10], dtype=torch.int32)
    state.words[[0, 1, 4], 6] = torch.tensor([3, 6, 4], dtype=torch.int32)
    state.used[:, 0] = torch.tensor([2, 1], dtype=torch.int32)
    search._clean_jobs(state, cutoff, [(0, 0), (1, 0)])
    assert state.committed_histograms[:, 0].tolist() == [
        [0, 0, 0, 1, 0, 0, 1, 0], [0, 0, 0, 0, 1, 0, 0, 0],
    ]
    state.words[2, 0] = 12
    state.words[2, 6] = 2
    state.used[0, 0] = 3
    assert search._periodic(state).tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    assert search._exact(state, cutoff).tolist() == [0, 0, 1, 1, 0, 0, 1, 0]
    search._clean_jobs(state, torch.tensor(3, dtype=torch.int32), [(0, 0)])
    assert state.committed_histograms[0, 0].tolist() == [0, 0, 1, 1, 0, 0, 0, 0]
    assert search._periodic(state).tolist() == [0, 0, 1, 2, 2, 2, 2, 2]


def test_request2_counts_a_b_duplicate_once_before_pruning():
    device = torch.device("cpu")
    comm = TorchCollectives(0, 1, device)
    moves = torch.tensor([[0, 1, 2, 3], [1, 0, 2, 3]], dtype=torch.int32)
    goal = torch.tensor([0, 1, 2, 3], dtype=torch.uint8)
    rng = torch.Generator().manual_seed(713)
    zobrist = torch.randint(-(1 << 31), 1 << 31, (4, 4, 4), dtype=torch.int32, generator=rng)
    frontier = torch.tensor([
        [2, 1, 0, 3], [2, 0, 1, 3], [2, 1, 0, 3], [3, 2, 1, 0], [3, 1, 2, 0],
    ], dtype=torch.uint8)
    keys = torch.tensor([
        [[1, 30]], [[9, 10]], [[2, 31]], [[12, 13]], [[20, 21]],
    ], dtype=torch.int32)
    config = TorchBeamConfig(3, 1, 1, 5, 0, 5, 5, 100, 2,
                             score_bins=32, score_scale=1, score_max_q=31)
    engine = TorchBeamSearch(config, comm, None, moves, goal, zobrist)

    # The first and third rings contain the same two states, in opposite
    # physical banks. Crediting both low scores (1 and 2) would prune 10.
    result = engine.run_depth(frontier, 5, fixed_keys=keys, stop_on_goal=False)
    assert (result.status, result.rings, result.pressure_requests) == ("published", 5, 1)
    assert int(result.count) == 3
    assert int(result.cutoff) == 10
    routes = result.history_route.tolist()
    parents = result.history_parent.tolist()
    assert set(zip(parents, routes, strict=True)) == {(0, 0), (1, 0), (1, 1)}
    for i, (parent, move) in enumerate(zip(parents, routes, strict=True)):
        assert torch.equal(result.frontier[i], frontier[parent, moves[move].long()])
