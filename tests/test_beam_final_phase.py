import numpy as np
import jax
import jax.numpy as jnp


def test_phase_masks_exclude_dirty_padding_and_preserve_high_score_keys():
    from tpu_beam_search.beam_final_phase import pallas_final_phase_masks
    scores = np.full((2,256),0x80000001,np.uint32)
    scores[0,:4] = [0x80000000,0x80000001,0xffffffff,0]
    scores[1,127:130] = [0x80000000,0x80000001,0xffffffff]
    clean = np.zeros((1,128),np.uint32)
    clean[0,:2] = [3,130]
    for threshold in (0,0x80000001,0xffffffff):
        masks = pallas_final_phase_masks(jnp.asarray(scores),jnp.asarray(clean),
            jnp.array([threshold],jnp.uint32),interpret=True)
        valid = np.arange(256)[None,:] < clean[0,:2,None]
        expected = np.stack((valid & (scores<threshold),valid & (scores==threshold))).astype(np.uint32)
        np.testing.assert_array_equal(masks,expected)


def test_phase_mask_uses_xla_without_a_mosaic_kernel():
    from tpu_beam_search.beam_final_phase import pallas_final_phase_masks
    traced = jax.make_jaxpr(
        lambda scores,clean,threshold: pallas_final_phase_masks(
            scores,clean,threshold,interpret=True))(
                jnp.zeros((64,128),jnp.uint32),
                jnp.zeros((1,128),jnp.uint32),
                jnp.zeros((1,),jnp.uint32))
    assert not any(eq.primitive.name == 'pallas_call' for eq in traced.jaxpr.eqns)


def test_phase_masks_match_clean_counts_across_shard_groups():
    from tpu_beam_search.beam_final_phase import pallas_final_phase_masks
    scores = np.broadcast_to(np.arange(128,dtype=np.uint32),(256,128)).copy()
    clean = np.zeros((1,256),np.uint32)
    clean[0,[0,127,128,255]] = [1,127,64,128]
    threshold = np.array([64],np.uint32)
    masks = pallas_final_phase_masks(jnp.asarray(scores),jnp.asarray(clean),
        jnp.asarray(threshold),interpret=True)
    valid = np.arange(128)[None,:] < clean[0,:,None]
    expected = np.stack((valid & (scores<threshold[0]),
                         valid & (scores==threshold[0]))).astype(np.uint32)
    np.testing.assert_array_equal(masks,expected)
