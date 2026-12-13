import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize('pairs,count,required,expected', [
    ([(2, 4, 0, 0, 0, 0)], 0, 126, (1, 0, 0)),   # exactly one bank fits
    ([(3, 3, 0, 0, 0, 0)], 0, 126, (0, 0, 0)),   # aggregate space is insufficient proof
    ([(0, 0, 3, 3, 0, 0)], 42, 126, (0, 0, 0)),
    ([(1, 4, 0, 0, 1, 0)], 0, 126, (0, 0, 1)),   # only roomy bank is busy
    ([(4, 1, 0, 0, 1, 0)], 0, 126, (1, 0, 1)),
    ([(0, 0, 0, 0, 0, 0), (4, 4, 0, 0, 0, 0)], 0, 126, (0, 0, 0)),
    ([(0, 0, 0, 0, 0, 0)], 43, 126, (1, 1, 0)),  # count exceeds configured local ceiling
    ([(0xffffffff, 0, 2, 0, 0, 0)], 0, 126, (1, 1, 0)),
    ([(0, 0, 0, 0, 0, 0)], 0, 0x100000001, (0, 0, 0)),
])
def test_pre_s3_credit_uses_configured_ceiling_for_every_logical_shard(pairs, count, required, expected):
    from tpu_beam_search.beam_round_reservation import _round_capacity
    controls = np.zeros((len(pairs), 8, 128), np.uint32)
    controls[:, :6, 0] = pairs
    flags = _round_capacity(tuple(map(jnp.asarray, controls)), jnp.uint32([count]),
                            capacity=128, batch=42, required=required, interpret=True)
    np.testing.assert_array_equal(np.asarray(flags)[:, 0], expected)
