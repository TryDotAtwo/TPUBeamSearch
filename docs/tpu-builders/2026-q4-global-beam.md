# One million states, four TPU chips, one global beam

*Ivan Litvak  ·  TPU Builders Program  ·  Q4 2026*

[Read the two-page PDF](./2026-q4-global-beam.pdf)

[TPUBeamSearch](https://github.com/TryDotAtwo/TPUBeamSearch/tree/db104f1ea412b9570241c3735ad33f7b91be8547) scored **31,457,280 moves** and published all 1,048,576 survivors with their parent links in **716.265 ms** on four Google Cloud TPU v5e chips. The biggest savings we could trace came from work repeated hundreds of times per layer.

Our test was a 5×5×5 Rubik’s Cube. Each chip started with 262,144 parents. One BF16 network scored all 30 moves per parent. Different moves can lead to the same child. Our goal was to keep the best 1,048,576 distinct child identities globally and retain a path to each one.

## Two comparisons on four v5e chips

| Test | Implementation | Ready layer (ms) | Throughput ratio for the pair |
|:---|:---|---:|---:|
| Early | Native TorchTPU | 30,400.923 | |
| Early | [TPUBeamSearch with JAX and Pallas](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/docs/TPU_PORT_LEDGER.md#L5333-L5379) | 2,960.493 | **10.27×** |
| Later | [JAX solver by kamilla1158](https://www.kaggle.com/code/kamilla1158/cayleypy-cube555-tpu-beam-q) | 1,650.641 | |
| Later | [TPUBeamSearch with JAX and Pallas](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/docs/TPU_PORT_LEDGER.md#L9717-L9747) | 716.265 | **2.3045×** |

Median of three warm calls on the same frozen frontier and Artgor checkpoint. Timing includes synchronization, the next device frontier and host history. Each pair ran on one VM. The two pairs used different VMs on different dates.

**The first win still left us behind.** Native TorchTPU and the early JAX/Pallas build both used a global cutoff and 128-bit hashes for duplicate detection. Even after a 10.27× gain, the early build took longer than an archived 1.650 s run of another solver. Startup mattered too. Including compilation, TorchTPU finished its first call in 104.923 s and JAX/Pallas in 245.332 s.

**We paired the later build with that solver.** The JAX implementation by kamilla1158 applies a quota per destination before exchanging states. Receivers deduplicate 64-bit hashes and select locally. A crowded bucket can lose a candidate that would survive a global cutoff. The 2.3045× ratio compares complete solvers with different selection and history rules. We used JAX for sharding and control flow, with Pallas kernels inside JAX for operations where tile layout and transfers mattered.

## A cutoff that survives duplicates

We route each child to a shard by its hash, so copies of the same child meet there. Each shard holds two buffers. At a given cost threshold, suppose they contain a and b distinct child identities at or below the threshold. The smaller set could lie entirely inside the larger one. The guaranteed count is **max(a, b)**. [Sum that bound across disjoint shards](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/src/tpu_beam_search/beam_histogram_snapshot.py#L130-L214). Once it reaches the beam width, discard strictly worse scores and keep ties. Under memory pressure, merge duplicates across the buffers and recheck space before writing.

On a captured layer of width 4,097, adding the two counts would have discarded 46 winners. The bound retained all of them. In a [separate four-chip test](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/docs/TPU_PORT_LEDGER.md#L5649-L5657) with fixed integer scores, TorchTPU matched all 4,097 ordered states, parents and routes against the reference.

## What did Pallas change in the model?

On eight v5e chips we isolated [Artgor’s JAX scoring function](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/test_results/artgor_exact_speed_proof_v1/artgor_exact_speed_proof/artgor_exact_speed_proof.json). We used Pallas for embedding lookup and the output head, keeping the residual blocks in JAX. Compiling the head separately preserved the order of BF16 operations at that boundary. At 32,768 parents per chip the hybrid achieved **1.5836× to 1.6148× the throughput** across six input sets, with bitwise identical BF16 outputs on each. We timed 21 pairs per set. At half that batch size an [all-Pallas rewrite](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/test_results/artgor_pallas_exact_diagnostic_v9/artgor_pallas_exact_diagnostic/artgor_pallas_exact_diagnostic.json) ran slower and changed outputs on all six sets. None of these timings includes search.

## Where the time went

In the four-chip traces, processing repeated batches of candidates accounted for **78.1% of the time saved** between two builds. Of the 2,231 ms saved, 1,742 ms came from those batches and 484 ms from finalization. The last traced build had a 736.952 ms warm median. The 716.265 ms build was timed separately.

### Move repeated decisions onto the device

At 448 parents per batch, each chip handled 586 batches, called rings. The native TorchTPU loop read the admission request, status and cleanup list in Python once per ring. That gives 1,758 dependencies per chip. Some reads could finish immediately. We put the cutoff, buffer state and stop decision in a compiled JAX loop inside `shard_map`, keeping collective decisions per ring. [Doubling the window](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/docs/TPU_PORT_LEDGER.md#L8752-L8796) from 8 to 16 rings reduced the window count from 74 to 37 and the layer median from 840.787 to 812.330 ms.

### Measure who arrives late

A trace on chip 0 showed 384 copies of entire buffer arrays. A branch that needed one shard was returning all 64. Slicing out the required shard before choosing a buffer eliminated those copies. [Sending shard counts](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/docs/TPU_PORT_LEDGER.md#L5386-L5510) with each sorted batch also removed 2,930 calls that rebuilt the partitions at the receiver. That change cut the consumer’s time on chip 0 by 279.82 ms even as the exchange interval grew slightly.

In a [separate test](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/docs/TPU_PORT_LEDGER.md#L7865-L7925), reusing one staging region instead of reserving four for compatible cleanup jobs cut the layer median from 1,672.999 to 1,436.863 ms. The trace showed why a collective can look expensive.

**586 collective calls · chip 0 · summed time in ms**

| Interval | Four staging regions | One staging region |
|:---|---:|---:|
| Waiting for the last arrival | 120.27 | 87.35 |
| Last arrival to last exit | 2.216 | 2.218 |

Earlier arrivals spent less time waiting for slower chips. Once all chips had arrived, elapsed time barely changed.

### Reuse the parent, then write only the winners

Each move changes only 20 or 44 of 150 positions. We computed each parent’s hash and mismatch count once. For each moved symbol we removed its old contribution and added the new one. A zero mismatch count still checks the entire goal independently of the hash. Including padding, the number of positions processed fell from 30 × 160 = 4,800 to 160 + 18 × 24 + 12 × 48 = 1,168 per parent. [Enabling just this change](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/docs/TPU_PORT_LEDGER.md#L7995-L8013) cut assembly from about 141 to 45 ms and the full layer from 1,409.425 to 1,314.277 ms. All 30 actions still received scores.

Of the 1,048,576 winners, 1,044,011 stayed on the chip holding their parent. Only 4,565 full states moved for balance. That count excludes metadata traffic. [A Pallas kernel](https://github.com/TryDotAtwo/TPUBeamSearch/blob/db104f1ea412b9570241c3735ad33f7b91be8547/docs/TPU_PORT_LEDGER.md#L8094-L8177) read the checked parent links, fetched up to eight local parents into on-chip memory and preserved rows delivered by peers. In isolation, throughput was **13.10×** that of a wide gather. Full-layer throughput improved **1.319×** against that gather and **1.029×** against our stronger existing writer.

**The check that mattered was the next layer’s input.** All 16 comparable JAX/Pallas reports matched both ordered digests, one for the state bytes and one for the decoded parent links and routes. For a similar port, check both before accepting a faster kernel. Matching the state bytes alone can hide a broken path.

[Project source](https://github.com/TryDotAtwo/TPUBeamSearch/tree/db104f1ea412b9570241c3735ad33f7b91be8547) · [Benchmark records](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results) · [Example notebook](https://github.com/TryDotAtwo/TPUBeamSearch/blob/521c18c4c4603a99190f9bac9c2382c8531953e5/notebooks/cube555_portable.ipynb)

*Based on Ivan Litvak, Streaming Global Beam Selection with Bounded Memory on TPUs, §§5 and 8. Prepared with OpenAI Codex using existing experiment records.*
