"""The explicit FP32-to-FP16 rounding candidate has an independent oracle."""
import jax
import jax.numpy as jnp
import numpy as np


def test_explicit_fp16_rounding_matches_numpy_for_normals_subnormals_and_ties():
    from tpu_beam_search.fp16_rounding import round_fp16_to_float32
    rng = np.random.default_rng(20261115)
    normal = rng.uniform(-65550, 65550, 50000).astype(np.float32)
    small = rng.uniform(-0.000075, 0.000075, 50000).astype(np.float32)
    # Halfway cases across normal and subnormal magnitudes, with neighbors.
    half = np.array([0, 1, 2, 3, 511, 512, 1022, 1023, 1024, 15359, 31742], np.uint16)
    lower = half.view(np.float16).astype(np.float32)
    upper = (half + 1).view(np.float16).astype(np.float32)
    ties = (lower + upper) / np.float32(2)
    neighbors = np.concatenate([ties, np.nextafter(ties, np.float32(-np.inf)),
                                np.nextafter(ties, np.float32(np.inf)), -ties])
    special = np.array([0., -0., np.inf, -np.inf, np.nan, 65504., 65519., 65520.,
                        -65520., 2**-24, 2**-25, 2**-14], np.float32)
    values = np.concatenate([normal, small, neighbors, special])
    with np.errstate(over='ignore', invalid='ignore'):
        expected = values.astype(np.float16).astype(np.float32)
    actual = np.asarray(jax.jit(round_fp16_to_float32)(jnp.asarray(values)))
    assert np.array_equal(np.isnan(actual), np.isnan(expected))
    good = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[good].view(np.uint32), expected[good].view(np.uint32))
