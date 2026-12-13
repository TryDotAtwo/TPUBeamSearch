import importlib.util
import jax
import numpy as np
import jax.numpy as jnp
import pytest


@pytest.mark.parametrize('beam_lo,beam_hi,old,initialized,want,new_init',[
    (1,1,0xffffffff,0,130,1),(1,1,7,1,7,1),
    (3,1,0xffffffff,0,0xffffffff,0),(3,1,7,1,7,1),
])
def test_periodic_threshold_carry_and_no_relaxation(beam_lo,beam_hi,old,initialized,want,new_init):
    assert importlib.util.find_spec('tpu_beam_search.beam_threshold') is not None
    from tpu_beam_search.beam_threshold import pallas_periodic_threshold
    hist = np.zeros((2,256),np.uint32)
    hist[0,0],hist[0,130] = 0xffffffff,2
    beam,prior = np.zeros((2,128),np.uint32),np.zeros((2,128),np.uint32)
    beam[:,0],prior[:,0] = (beam_lo,beam_hi),(old,initialized)
    actual = pallas_periodic_threshold(*map(jnp.asarray,(hist,beam,prior)),bins=131,interpret=True)
    expected = np.zeros((2,128),np.uint32)
    expected[:,0] = (want,new_init)
    np.testing.assert_array_equal(actual,expected)


@pytest.mark.parametrize('ranks', [1, 4])
def test_distributed_exact_threshold_matches_global_numpy_prefix(ranks):
    from jax.sharding import Mesh, PartitionSpec as P
    from tpu_beam_search.beam_threshold import distributed_exact_threshold

    bins, width = 773, 896
    histograms = np.zeros((4, 2, width), np.uint32)
    histograms[0, 0, [3, 223, 256, 447, 512, 671, 768, bins - 1]] = [2, 1, 4, 2, 1, 1, 3, 7]
    histograms[1, 0, [3, 224, 255, 447, 448, 511, 672, 767, bins - 1]] = [3, 2, 1, 2, 1, 2, 1, 2, 3]
    histograms[3, 0, [256, 448, 511, 512, 672, 768, bins - 1]] = [2, 1, 1, 4, 3, 2, 1]
    # Padding does not contribute to any admissible key.
    histograms[[0, 2], 0, bins] = [9, 6]
    global_bins = histograms[:, 0, :bins].sum(axis=0, dtype=np.uint64)
    cumulative = global_bins.cumsum()

    def run_local(histogram, beam, prior):
        return distributed_exact_threshold(
            histogram[0], beam, prior, bins=bins, ranks=ranks)[None]

    if ranks == 4:
        devices = jax.devices('cpu')[:ranks]
        if len(devices) != ranks:
            pytest.skip('requires four CPU devices to exercise the threshold collectives')
        mesh = Mesh(np.asarray(devices), ('core',))
        run_local = jax.shard_map(run_local, mesh=mesh, in_specs=(P('core'), P(), P()),
                                  out_specs=P('core'), check_vma=False)
    else:
        histograms = histograms.sum(axis=0, dtype=np.uint32, keepdims=True)
    run = jax.jit(run_local)

    sentinel = 0xffffffff
    total = int(cumulative[-1])
    # Exercise exact cumulative boundaries and the first hit in each new bin,
    # including both sides of a collective slice boundary and the last bin.
    populated = np.flatnonzero(global_bins)
    cases = [(int(k), sentinel, False) for k in
             np.unique(np.r_[0, cumulative[populated - 1] + 1, cumulative[populated]])]
    cases.extend(((total + 1, sentinel, False), (total + 1, 17, True),
                  (total, 17, True), (sentinel, sentinel, False),
                  (1 << 32, sentinel, False)))
    for wanted, old, initialized in cases:
        beam = np.full((2, 128), sentinel, np.uint32)
        prior = beam.copy()
        beam[:, 0] = (wanted & sentinel, wanted >> 32)
        prior[:, 0] = (old, initialized)
        hits = np.flatnonzero(cumulative >= wanted)
        chosen = min(old if initialized else sentinel, int(hits[0]) if hits.size else sentinel)
        expected = np.zeros((ranks, 2, 128), np.uint32)
        expected[:, :, 0] = (chosen, initialized or bool(hits.size))
        np.testing.assert_array_equal(run(histograms, beam, prior), expected)
