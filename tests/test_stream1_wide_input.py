"""A 150-byte native model must use TPU-supported state-position gathers."""
import jax.numpy as jnp
import numpy as np
import pytest

from tpu_beam_search.stream1_pallas import pallas_folded_input_linear, pallas_fused_folded_hidden


@pytest.mark.parametrize('fused', [False, True])
def test_wide_folded_input_never_gathers_more_than_128_lanes(monkeypatch, fused):
    original = jnp.take_along_axis
    widths = []

    def checked(source, indices, axis, **kwargs):
        if axis == 1:
            widths.append(source.shape[1])
            assert source.shape[1] <= 128, 'Mosaic cannot gather across source registers'
        return original(source, indices, axis=axis, **kwargs)

    monkeypatch.setattr(jnp, 'take_along_axis', checked)
    length, classes = 150, 3
    positions = np.arange(length)
    states = np.full((2, 256), 255, np.uint8)
    states[0, :length] = positions % classes
    states[1, :length] = (positions + 1) % classes
    weights = np.zeros((length * classes, 2), np.float32)
    weights[:, 0] = np.repeat((positions % 2 == 0).astype(np.float32), classes)
    weights[:, 1] = np.tile(np.arange(classes) == 1, length)
    bias = np.array([0, 0], np.float32)
    selected = positions[None, :] * classes + states[:, :length]
    expected = weights[selected].sum(axis=1)
    common = dict(STATE_LEN=length, NUM_CLASSES=classes, bm=2, interpret=True)
    if fused:
        actual = pallas_fused_folded_hidden(jnp.asarray(states), jnp.asarray(weights, dtype=jnp.bfloat16),
            jnp.asarray(bias, dtype=jnp.bfloat16), jnp.eye(2, dtype=jnp.bfloat16),
            jnp.zeros(2, dtype=jnp.bfloat16), bk_input=128, bn_input=2,
            bk_hidden=2, bn_hidden=2, **common)
    else:
        actual = pallas_folded_input_linear(jnp.asarray(states), jnp.asarray(weights, dtype=jnp.bfloat16),
            jnp.asarray(bias, dtype=jnp.bfloat16), bk=128, bn=2, **common)
    np.testing.assert_array_equal(np.asarray(actual, np.float32), expected)
    if not fused:
        assert widths and max(widths) <= 128
