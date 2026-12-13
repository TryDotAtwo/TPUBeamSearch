import numpy as np
import jax.numpy as jnp


def test_final_validation_uses_full_parent_width_and_masks_padding():
    from tpu_beam_search.beam_final_validation import pallas_validate_final_requests
    requests = np.zeros((4,128),np.uint32)
    requests[2] = np.arange(128,dtype=np.uint32)
    requests[0,:5] = [3,4,0,0,0]
    requests[1,:5] = [1,1,2,0,0]
    requests[2,3] = 9
    requests[3,4] = 24<<16
    reasons = pallas_validate_final_requests(jnp.asarray(requests),
        jnp.array([5],jnp.uint32),jnp.array([4,1],jnp.uint32),
        jnp.array([5],jnp.uint32),move_count=24,require_local_slot=True,interpret=True)
    want = np.zeros((1,128),np.uint32)
    want[0,:5] = [0,1,1,2|8,4]
    np.testing.assert_array_equal(reasons,want)


def test_routed_validation_uses_destination_bounds_and_masks_poisoned_tail():
    from tpu_beam_search.beam_final_validation import pallas_validate_final_requests
    requests = np.full((4,128),np.uint32(0xffffffff),np.uint32)
    requests[:,:6] = 0
    requests[2,:6] = [1,1,0,0,0,0]
    requests[3,:6] = [0,1,2,3,65535,1 << 24]
    reasons = pallas_validate_final_requests(jnp.asarray(requests),
        jnp.array([6],jnp.uint32),jnp.array([1,0],jnp.uint32),
        jnp.array([99],jnp.uint32),move_count=24,
        return_counts=jnp.array([2,1,0],jnp.uint32),interpret=True)
    want = np.zeros((1,128),np.uint32)
    want[0,:6] = [0,2,2,32,32,64]
    np.testing.assert_array_equal(reasons,want)


def test_routed_validation_uses_the_full_move_byte():
    from tpu_beam_search.beam_final_validation import pallas_validate_final_requests

    requests = np.zeros((4, 128), np.uint32)
    requests[3, :3] = [32 << 16, 255 << 16, (255 << 16) | (1 << 24)]
    for move_count, last_move_reason in ((255, 4), (256, 0)):
        reasons = pallas_validate_final_requests(
            jnp.asarray(requests), jnp.array([3], jnp.uint32), jnp.array([1, 0], jnp.uint32),
            jnp.array([1], jnp.uint32), move_count=move_count,
            return_counts=jnp.array([1], jnp.uint32), interpret=True)
        expected = np.zeros((1, 128), np.uint32)
        expected[0, :3] = [0, last_move_reason, last_move_reason | 64]
        np.testing.assert_array_equal(reasons, expected)
