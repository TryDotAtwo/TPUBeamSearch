"""Cube555 MLP checkpoint conversion and bounded-search scoring contracts."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def _source_model():
    torch = pytest.importorskip('torch')
    from torch import nn

    class Residual(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.lin1, self.lin2 = nn.Linear(width, width), nn.Linear(width, width)
            self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)

        def forward(self, x):
            branch = torch.relu(self.ln1(self.lin1(x)))
            return torch.relu(x + self.ln2(self.lin2(branch)))

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(150, 3)
            self.input_stack = nn.Sequential(nn.Linear(450, 8), nn.LayerNorm(8), nn.ReLU())
            self.res_blocks = nn.ModuleList([Residual(8), Residual(8)])
            self.q_head, self.v_head = nn.Linear(8, 30), nn.Linear(8, 1)

        def features(self, states):
            h = self.input_stack(self.embedding(states[:, :150].long()).flatten(1))
            for block in self.res_blocks:
                h = block(h)
            return h

    torch.manual_seed(719)
    model = Model().eval()
    for parameter in model.parameters():
        torch.nn.init.uniform_(parameter, -.2, .2)
    return model


def test_cube555_mlp_matches_torch_bf16_body_and_fp32_readout():
    torch = pytest.importorskip('torch')
    from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict, cube555_mlp_logits

    model = _source_model()
    arch, weights = cube555_mlp_from_state_dict(model.state_dict())
    assert (arch.STATE_LEN, arch.STATE_STORAGE_LEN, arch.NUM_CLASSES, arch.MOVE_COUNT) == (150, 256, 150, 30)
    assert weights.output.bias.dtype == jnp.float32
    rng = np.random.default_rng(119)
    states = np.full((16, 256), 255, np.uint8)
    states[:, :150] = np.stack([rng.permutation(150) for _ in range(16)]).astype(np.uint8)
    model = model.half().to(dtype=torch.bfloat16)
    with torch.no_grad():
        features = model.features(torch.from_numpy(states))
        head_bias = torch.from_numpy(np.asarray(weights.output.bias))
        expected = features.float() @ model.q_head.weight.float().T + head_bias
    actual = jax.jit(lambda s: cube555_mlp_logits(s, weights, arch))(jnp.asarray(states))
    np.testing.assert_allclose(np.asarray(actual), expected.numpy(), rtol=.03, atol=.025)


def test_cube555_mlp_score_batch_preserves_move_order_and_fp32_readout():
    from tpu_beam_search.beam_model_depth import prepare_model_score_batches
    from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict, cube555_mlp_logits

    arch, weights = cube555_mlp_from_state_dict(_source_model().state_dict())
    states = jnp.asarray(np.pad(np.array([np.arange(150), np.arange(149, -1, -1)], np.uint8),
                                ((0, 0), (0, 106)), constant_values=255))
    logits = cube555_mlp_logits(states, weights, arch)
    expected = np.rint(np.clip(np.asarray(logits), 0, 300) * 1024).astype(np.uint32).reshape(-1)
    scores = prepare_model_score_batches(states, weights, arch, parent_batch=2, backend='reference')
    np.testing.assert_array_equal(np.asarray(scores[0, 0, :60]), expected)
    assert np.count_nonzero(np.asarray(scores[0, 0, 60:])) == 0


def test_cube555_mlp_rejects_malformed_checkpoint_and_architecture():
    from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict, cube555_mlp_logits
    model = _source_model()
    original = model.state_dict()
    corrupt = dict(original)
    corrupt['res_blocks.0.lin1.weight'] = corrupt['res_blocks.0.lin1.weight'][:-1]
    with pytest.raises(ValueError, match='shape'):
        cube555_mlp_from_state_dict(corrupt)
    corrupt = dict(original)
    corrupt['embedding.weight'] = corrupt['embedding.weight'].clone()
    corrupt['embedding.weight'][0, 0] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        cube555_mlp_from_state_dict(corrupt)
    arch, weights = cube555_mlp_from_state_dict(original)
    with pytest.raises(ValueError, match='Cube555'):
        cube555_mlp_logits(jnp.zeros((1, 256), jnp.uint8), weights, replace(arch, MOVE_COUNT=29))


def test_nonfinite_model_score_marks_only_live_candidate_prefix_as_fatal():
    from collections import namedtuple
    from tpu_beam_search.beam_fixed_score_depth import _mark_invalid_model_scores

    State = namedtuple('State', 'error')
    state = State(jnp.zeros((1, 128), jnp.uint32))
    score = jnp.zeros((1, 128), jnp.uint32).at[0, 30].set(jnp.uint32(0xffffffff))
    assert int(_mark_invalid_model_scores(state, score, jnp.array([1], jnp.uint32), 30).error[0, 0]) == 0
    assert int(_mark_invalid_model_scores(state, score, jnp.array([2], jnp.uint32), 30).error[0, 0]) == 1
    assert int(_mark_invalid_model_scores(state, score, jnp.array([0], jnp.uint32), 30).error[0, 0]) == 0


def test_cube555_depth_selects_strict_score_rejection_only_for_its_model(monkeypatch):
    from types import SimpleNamespace
    import tpu_beam_search.beam_model_depth as model_depth
    from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict
    from test_beam_model_depth import scalar_model

    selected = []
    def fake_depth(mesh, **options):
        del mesh
        strict = options.get('reject_invalid_scores', False)
        return lambda *args, **kwargs: selected.append(strict)
    monkeypatch.setattr(model_depth, 'make_fixed_score_depth_call', fake_depth)
    cube_arch, cube_weights = cube555_mlp_from_state_dict(_source_model().state_dict())
    ordinary_arch, ordinary_weights = scalar_model()
    for arch, weights in ((cube_arch, cube_weights), (ordinary_arch, ordinary_weights)):
        depth = model_depth.make_model_score_depth_call(SimpleNamespace(size=1), arch,
            parent_batch=1, bins=8, period=1, clean_ready_threshold=120,
            dirty_trigger=1, score_scale=1, score_max_q=7, inference_batch=1)
        depth(None, None, None, None, None, weights, None, None, None, None, None, None)
    assert selected == [True, False]


def test_cube555_nonfinite_logits_do_not_become_zero_score(monkeypatch):
    import tpu_beam_search.beam_model_depth as model_depth
    from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict

    arch, weights = cube555_mlp_from_state_dict(_source_model().state_dict())
    def logits(states, weights, architecture):
        del weights, architecture
        return jnp.zeros((states.shape[0], 30), jnp.float32).at[0, :3].set(jnp.array([jnp.nan, jnp.inf, -jnp.inf]))
    monkeypatch.setattr(model_depth, 'cube555_mlp_logits', logits)
    scores = model_depth.prepare_model_score_batches(jnp.zeros((1, 256), jnp.uint8), weights, arch,
                                                      parent_batch=1, backend='reference')
    np.testing.assert_array_equal(np.asarray(scores[0, 0, :4]), [0xffffffff, 0xffffffff, 0xffffffff, 0])


def test_cube555_mlp_depth_zero_passes_host_model_admission():
    from tpu_beam_search.beam_search_api import search_model_frontiers
    from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict
    from tpu_beam_search.native_artifacts import make_zobrist_words

    arch, weights = cube555_mlp_from_state_dict(_source_model().state_dict())
    parents = np.zeros((4, 4, 256), np.uint8)
    parents[0, 0, :150] = np.arange(150)
    goal = parents[0, 0].copy()
    generators = np.broadcast_to(np.arange(256, dtype=np.int32), (30, 256)).copy()
    result = search_model_frontiers(parents=parents, counts=np.array([1, 0, 0, 0], np.uint32),
        generators=generators, central=goal, zobrist=make_zobrist_words(150, 150, seed=3),
        weights=weights, architecture=arch, beam_width=8, max_depth=1, parent_batch=4,
        bank_capacity=512)
    assert result.status == 'solved' and result.depth == 0


def test_cube555_mlp_full_depth_abstractly_lowers_for_four_v5e():
    """Only JAX TPU lowering; no Mosaic compilation or physical execution."""
    from jax.sharding import AbstractDevice, AbstractMesh, NamedSharding, PartitionSpec
    from test_beam_fixed_score_depth import fixed_score_inputs
    from tpu_beam_search.beam_fixed_score_depth import FixedScoreDepthAttempt
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call
    from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict

    arch, weights = cube555_mlp_from_state_dict(_source_model().state_dict())
    inputs = list(fixed_score_inputs())
    inputs[1:5] = [jnp.zeros((2, 256), jnp.uint8),
        jnp.tile(jnp.arange(256, dtype=jnp.int32), (30, 1)),
        jnp.zeros(256, jnp.uint8), jnp.zeros((4, 256 * 150), jnp.uint32)]
    inputs[5] = weights
    inputs[-1] = inputs[-1]._replace(frontier=jnp.zeros((128, 256), jnp.uint8))
    mesh = AbstractMesh((4,), ('core',), abstract_device=AbstractDevice('TPU v5 lite', 1, 'tpu'))
    part = PartitionSpec('core')
    state_specs, weight_specs, final_specs = (jax.tree.map(lambda _: part, inputs[i]) for i in (0, 5, -1))
    result_specs = FixedScoreDepthAttempt(state_specs, final_specs, *(part,) * 6)
    with jax.sharding.use_abstract_mesh(mesh):
        depth = make_model_score_depth_call(mesh, arch, parent_batch=1, bins=32, period=1,
            clean_ready_threshold=120, dirty_trigger=1, stream3_batch_candidates=30,
            recv_slot_capacity=90, score_scale=1, score_max_q=31, inference_batch=2)
        def local(*args):
            args = jax.tree.map(lambda value: value[0], args)
            return jax.tree.map(lambda value: value[None], depth(*args))
        specs = (state_specs, *(part,) * 4, weight_specs, *(part,) * 5, final_specs)
        mapped = jax.jit(jax.shard_map(local, mesh=mesh, in_specs=specs,
                                       out_specs=result_specs, check_vma=False))
        structs = jax.tree.map(lambda value: jax.ShapeDtypeStruct((4, *value.shape), value.dtype,
            sharding=NamedSharding(mesh, part)), tuple(inputs))
        ir = mapped.trace(*structs).lower(lowering_platforms=('tpu',)).as_text()
    assert 'tpu_custom_call' in ir and 'stablehlo.dot_general' in ir


def _check_single_rank_interpreter_depth(arch, weights):
    """Check one model-driven depth and replay its selected states."""
    from types import SimpleNamespace
    from test_beam_candidate_round import fixture
    from tpu_beam_search.beam_final_materialization_round import FinalMaterializationState
    from tpu_beam_search.beam_final_publication import PublishedBeamDepth, commit_final_epoch_states
    from tpu_beam_search.beam_history import RankHistoryStore
    from tpu_beam_search.beam_model_depth import make_model_score_depth_call, prepare_model_score_batches
    state, args = fixture()
    parent = np.zeros(256, np.uint8)
    parent[:150] = np.arange(150)
    parents = np.stack((parent, np.concatenate((np.roll(parent[:150], 50), parent[150:]))))
    generators = np.tile(np.arange(256, dtype=np.int32), (30, 1))
    for move in range(30):
        generators[move, :150] = np.roll(np.arange(150, dtype=np.int32), move + 1)
    goal = np.zeros(256, np.uint8)
    goal[:150] = np.arange(149, -1, -1)
    table = np.random.default_rng(9).integers(0, 2**32, (4, 256 * 150), dtype=np.uint32)
    table[:, 150 * 150:] = 0
    zero = jnp.zeros((1, 128), jnp.uint32)
    beam = jnp.zeros((2, 128), jnp.uint32).at[0, 0].set(8)
    dst = FinalMaterializationState(jnp.zeros((128, 256), jnp.uint8),
        jnp.zeros((1, 5, 128), jnp.uint32), zero, jnp.zeros((2, 128), jnp.uint32),
        zero, jnp.zeros((2, 128), jnp.uint32), zero)
    expected = np.asarray(prepare_model_score_batches(jnp.asarray(parents), weights, arch,
        parent_batch=1, score_scale=16, score_max_q=7, backend='reference'))[:, 0, :30]
    search = jax.jit(make_model_score_depth_call(SimpleNamespace(size=1), arch, parent_batch=1,
        bins=113, period=1, clean_ready_threshold=120, dirty_trigger=1,
        stream3_batch_candidates=30, recv_slot_capacity=90, score_scale=16, score_max_q=7,
        inference_batch=2, interpret=True))
    attempt = search(state, jnp.asarray(parents), jnp.asarray(generators), jnp.asarray(goal),
        jnp.asarray(table), weights, jnp.array([2], jnp.uint32), jnp.array([1], jnp.uint32),
        beam, jnp.array([1], jnp.uint32), args[-1], dst)
    assert not any(np.asarray(flag).any() for flag in (attempt.candidates.error,
        attempt.final.error, attempt.response_error, attempt.history_error))
    current = PublishedBeamDepth(0, (jnp.asarray(parents),), (2,), RankHistoryStore(world_size=1))
    published = commit_final_epoch_states(current, states_by_rank=(attempt.final,),
        target_counts=attempt.target_counts, move_count=30, interpret=True)
    assert published.depth == 1 and published.counts == (8,)
    observed = []
    for row_index in range(8):
        entry = published.history.read_entry(0, 0, row_index)
        row = np.asarray(published.frontiers[0][row_index])
        np.testing.assert_array_equal(row, parents[entry.parent_idx][generators[entry.route_packed]])
        observed.append(expected[entry.parent_idx, entry.route_packed])
    np.testing.assert_array_equal(np.sort(observed), np.sort(expected.ravel())[:8])


def test_cube555_mlp_single_rank_interpreter_selects_and_publishes():
    """One synthetic model-driven depth; no multi-rank or physical TPU claim."""
    from tpu_beam_search.cube555_mlp import cube555_mlp_from_state_dict

    torch = pytest.importorskip('torch')
    model = _source_model()
    with torch.no_grad():
        model.q_head.bias.fill_(2.)
    _check_single_rank_interpreter_depth(*cube555_mlp_from_state_dict(model.state_dict()))
