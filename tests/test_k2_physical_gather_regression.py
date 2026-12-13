"""K2 must not feed unsupported source shapes to TPU dynamic gathers."""
import jax.numpy as jnp
import numpy as np

from tpu_beam_search.beam_suffix_table import prepare_k2_suffix_table


def checked_gathers(monkeypatch):
    original = jnp.take_along_axis

    def checked(source, indices, axis, **kwargs):
        assert source.ndim >= 2, 'TPU Mosaic cannot lower this rank-one gather'
        if axis == 1:
            assert source.shape[1] <= 128, 'TPU gather exceeds one source register'
        return original(source, indices, axis=axis, **kwargs)

    monkeypatch.setattr(jnp, 'take_along_axis', checked)


def test_suffix_projection_avoids_rank_one_gather_and_preserves_order(monkeypatch):
    from tpu_beam_search.beam_suffix_projection import pallas_suffix_projection
    checked_gathers(monkeypatch)
    rng = np.random.default_rng(221)
    generators = np.stack([rng.permutation(128) for _ in range(2)]).astype(np.int32)
    table = prepare_k2_suffix_table(move_count=2, radius=1)
    actual = np.asarray(pallas_suffix_projection(jnp.asarray(generators), jnp.asarray(table.words),
                                                count=table.count, interpret=True))
    np.testing.assert_array_equal(actual[:, 0], np.arange(128))
    np.testing.assert_array_equal(actual[:, 1], generators[0])
    np.testing.assert_array_equal(actual[:, 2], generators[1])


def test_immediate_suffix_composition_handles_two_source_registers(monkeypatch):
    from tpu_beam_search.beam_stream2_k2 import pallas_compose_immediate_suffix
    checked_gathers(monkeypatch)
    rng = np.random.default_rng(222)
    generators = np.stack([rng.permutation(256) for _ in range(3)]).astype(np.int32)
    projection = np.stack([rng.permutation(256) for _ in range(128)], axis=1).astype(np.int32)
    actual = pallas_compose_immediate_suffix(jnp.asarray(generators), jnp.asarray(projection),
                                             suffix_id=17, interpret=True)
    np.testing.assert_array_equal(actual, generators[:, projection[:, 17]])
