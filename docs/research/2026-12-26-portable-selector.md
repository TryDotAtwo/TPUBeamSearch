# Portable selector and ready-layer performance

Measurements on Google Cloud, 26 December 2026. All times below come from the installed single-host CLI on physical TPUs. Each public report records the source, runtime, device order, model, input, and chosen geometry.

## Run and compare

The [one-command launcher](https://github.com/TryDotAtwo/TPUBeamSearch/blob/8e42f77717201f1dfe621cd1ac0bd08edf90db19/tpubeam.py) pins the inputs and implementation used by the ordinary reader test. On a Linux TPU VM with uv, run

```sh
uv run https://raw.githubusercontent.com/TryDotAtwo/TPUBeamSearch/8e42f77717201f1dfe621cd1ac0bd08edf90db19/tpubeam.py cube555 \
  --row 40 --scramble 20 --seed 20261122 --beam 1048576 --max-steps 9 \
  --timings --verify-frontier --output result.json
```

This seed fixes a comparison input. It has no role in layout selection. Use `--trace-dir` together with `--trace-depth 9` to profile the last depth separately. Ordinary solves can omit replay of the entire frontier, per-depth timing, and profiling. Returned solutions always undergo independent replay.

Each run first solved row 40 with `f1,-f3,f0,d0`. The table gives the median milliseconds for depths 6–8 of the subsequent scramble. Each input and output contained 1,048,576 states. The timer includes publication and history readiness. The diagnostic depth 9 and CPU frontier verification are outside the medians. Values link to the public measurement files.

| Implementation | v5e-4 | v5e-8 |
| --- | ---: | ---: |
| [Earlier reader and sort](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51991507039) | [1,087.799](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/b43f2ed1b460c3419ccefb64924f51858350154f/cube555/portable/51991507039/v5e4) | [412.356](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/325c772a6982ee2b9412b7d497dd4f8f08ae84b0/cube555/portable/51991507039/v5e8) |
| [Projected sibling sort](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51994514809) | [722.459](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/76527999bcdeea718fb37c4346bda959cc4b312a/cube555/portable/51994514809/v5e4) | [411.285](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/c3caa863097df5697de9bccd8e93756115eaedc8/cube555/portable/51994514809/v5e8) |
| [Calibrated aligned gather](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51997479399) | [664.357](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/9204c2f1e20920623603e5c2c5524e7a4c9f2841/cube555/portable/51997479399/v5e4) | [380.784](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/d108c73c74b5c3e6add8925811cbcacfc24b16fb/cube555/portable/51997479399/v5e8) |
| [Automatic reader, no calibration](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/52000927378) | — | [385.872](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/d956a6199d096ac295e1933708892db75dce91ce/cube555/portable/52000927378/v5e8) |

All nine accepted layers agreed in count, number of surplus moves and canonical parent/route digest across versions **at the same rank count**. Each run checked 5,690,049 links. CPU reconstruction from the start and the original generators matched every logical byte in all 1,048,576 final states. This checks publication and replay. Comparing the selected states to CUDA requires matched integer keys and rank count.

The four-chip plan used 448 parents per rank per ring, 32 shards, 65,536 slots per sibling and 37 windows. The eight-chip plan used 512 parents, 16 shards, 131,072 slots and 16 windows. Both used 16 rings per window. These timings include the effect of geometry as well as device count.

The [archived participant run](../TPU_PORT_LEDGER.md#2026-12-14--ordinary-paged96-k1m-matched-eight-v5e-speed-paired-phase-complete) of [kamilla1158's TPU solver](https://www.kaggle.com/code/kamilla1158/cayleypy-cube555-tpu-beam-q) took 858.408 ms on eight v5e chips. The ratio is 2.225× for the automatic reader and 2.254× for the calibrated run. The same width, model, scramble and accelerator class were measured on separate dates. The participant uses per-peer quotas, a different hash and a different history scheme.

## From fields to the critical rank

1. **Integer ordering.** S4 derives the field widths from the score bins, parent domain, ranks, moves and source ordinal. A projected key preserves the complete tie order for equal hashes. Every live record must fit. An adjacent inversion in the reconstructed complete Hash128 sequence triggers a full comparison. With no inversion, equal full hashes are contiguous and the first row is the true winner. The ordinal determines the gather lane. Padded entries cannot win. The [four-chip trace](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51994514809/job/160760556512) reduced ordinary S4 on rank zero from 333.72 to 47.57 ms. The eight-chip version saw little change at this width.
2. **State and arithmetic.** The [graph analysis](../../src/tpu_beam_search/beam_graph_structure.py) derives position orbits, fixed labels, simultaneously equal positions and equivalent moves. A fold needs preservation by all generators and a compatible start. The Hamming scorer can reuse inverse-goal rows. Learned Q still sees the full original logical row and all action positions. S2 can reuse a parent hash and exact corrections, restoring labelled order. On the automatic run the position counts per full window were 39,321,600 dense and 9,568,256 with corrections. They are counts of positions, not times.
3. **Hardware and memory.** The [score layout](../../src/tpu_beam_search/beam_score_layout.py) accounts for model-specific padded rows and live prefix/head arrays. The runtime exposes VPU shape, matrix geometry and memory capacity via [JAX TPU information](https://github.com/jax-ml/jax/blob/jax-v0.10.2/jax/_src/pallas/mosaic/tpu_info.py). On these v5e chips, a TensorCore has 8 sublanes, 128 lanes and four 128-column MXUs. XProf attributed up to 125 distinct registers to an embedding module and 115–116 to S2 action modules. These are static identifiers. Simultaneous liveness, spill stalls, scheduling and peak accumulator demand remain unmeasured. The selector does not infer a register budget from that count.
4. **Transfer and reuse.** The [reader](../../src/tpu_beam_search/beam_paged_word_gather.py) checks the intermediate storage before choosing an aligned load. The optional paired trial compared 28,672 or 65,536 decoded rows, including padding. A single measured reader improvement times the full-window count predicted about 63 ms on four chips and 30 ms on eight. Observed median changes were 58.1 and 30.5 ms. Calibration cost 0.888 and 1.069 s, which the short job could not recover. The default automatic path incurred no such trial.
5. **Device timeline.** All eight device tracks covered all 16 windows and paged finalization in the [automatic trace](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/52000927378/job/160781204303). On rank zero, producer modules occupied 102.78 ms, consumer modules 153.78 ms, and the union left 0.94 ms between first and last. Producer/consumer intersection was zero on all ranks. Rank 0's 6.14 ms of identified S3 exchange is inside the consumer. Rank-local totals, nested scopes and host waits cannot be added to wall time. The ordinary median corresponds to 134.18 useful dense TFLOP/s including the rest of the search, or 8.51% of the eight-chip BF16 peak. This uses the model's 49,377,280 dense FLOP per parent. It is not a hardware utilization counter.

## What changes a decision

[Geometry](../../src/tpu_beam_search/beam_search_geometry.py) first rejects incompatible ring, histogram, selection, storage and reserve combinations. Structural work counts give an ordering when timings are absent. They cannot establish the fastest shape. S3 still validates real skew before appending. The exact A/B union for request 2, threshold ties, commit sequence, surplus-only movement and history remain required.

[Paired comparisons](../../src/tpu_beam_search/beam_decision.py) treat each matched case as one observation. For gains on the observed support, a Bayesian bootstrap has posterior mean equal to the paired mean and posterior variance equal to population variance divided by n+1. A singleton has unknown dispersion. Unseen devices or workloads receive no invented odds. For unknown full-layer exposure, require a nonnegative expected gain at both ends of the feasible interval, charging a new build or load once. The endpoint test follows from affine cost.

[Installed evidence](../../src/tpu_beam_search/beam_delivery_evidence.py) is scoped by program, runtime, graph, model, mesh and settings. The selector can reuse comparable verified chunk measurements on the next launch. Explicit reader calibration can contribute a separate projection at the first full input. A mismatch in outcome, order, budget or case coverage blocks the comparison. Automatic choice across arbitrary ring lengths and shard counts would also require proving unchanged score keys, stop behavior and tie traversal.

## Capacity and host storage

The [uneven four-chip run](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/fa904371c79e834e532ed7169db5461f0b7f1096/cube555/portable/52000933366/v5e4) reached 8,388,609 inputs and outputs on depths 6–9, with a median of 11.152 s. It checked 42,390,214 links and all final rows. The cold row-40 task took 370.961 s, including compilation. The static phase maximum was 902,103,280 bytes per chip. The largest observed allocator high-water mark was 2,195,072,512 bytes. On eight chips at K=1,048,576 the corresponding values were 264,675,052 and 1,838,152,192 bytes. These differences include runtime and compilation effects. A constant multiplier would not transfer reliably.

Use the [newer launcher](https://github.com/TryDotAtwo/TPUBeamSearch/blob/3e3a671d3b5818d9a4cee7d641f7e01f0515cf1f/tpubeam.py) for sizing. In a checkout containing the [capacity API](https://github.com/TryDotAtwo/TPUBeamSearch/commit/39ac7d81bffa1626dc47e269b798795182d02a88), run

```sh
uv run https://raw.githubusercontent.com/TryDotAtwo/TPUBeamSearch/3e3a671d3b5818d9a4cee7d641f7e01f0515cf1f/tpubeam.py cube555 --row 40 --beam max --max-steps 111 --plan
```

The [Linux launcher check](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/52004873602) illustrates the distinction. Under an explicit hypothetical 1 GiB budget it found room for 4,276,224 entries on a tiny permutation graph. The orbit bound was four states and the full-input upper bound was zero layers. No search was attempted by this query.

This optional sizing query uses live per-rank limits after loading the weights. Pass `--hbm-budget-bytes` for a tighter cap or an explicit host-side estimate. `estimate_permutation_capacity` shares the actual preparation path up to geometry selection. It returns before creating search calls or allocating a frontier. The report includes `status=estimated`, `hardware_verified=false`, an upper bound on full input layers and the host history budget. It optimizes the represented device-array bound. Neither the host disk capacity nor the time budget is baked into this number.

Use a numeric beam for execution. The planner reports the full resident, local and incoming reserve. An additional estimate covers history in RAM or on the chosen filesystem. The graph's orbit bound and action growth can rule out a full input even for a memory-feasible shape. A positive growth bound cannot prove a particular frontier will fill.

The [shipped notebook](../../notebooks/cube555_tpu_beam_q.ipynb) has its own source and compiled cache. New CLI runs must use compatible cache entries or compile on first use. Neither GCP speed nor a successful queue submission establishes speed on another runtime.
