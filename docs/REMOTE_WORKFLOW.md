# TPUBeamSearch remote work

Use [GitHub](https://github.com/TryDotAtwo/TPUBeamSearch/tree/codex/tpu-remote-20261226) for code, tests, notebooks and documentation. Run builds, tests and measurements in remote environments. Publish shareable measurement data from those environments directly to [Hugging Face](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results). Use a personal computer as a CLI or SSH control terminal only. Pre-existing, shareable files can be migrated directly to the project repositories. Do not use the computer as a transfer route or staging area for new work. Keep credentials, personal data, restricted inputs and raw administration logs private.

The [historical measurements](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/0c6996e1b016081b87a69785be024576a984967f/historical) include public metrics from 304 earlier reports. The [previous archive](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/992b647cc8ba0c8072df69742ec0291fe5419397) contains profiles and numerical captures. The records include interrupted runs and repeated inputs. Eight [historical producer profiles](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/6935f6677a7659ac9111897b26aa9c3465a6ef80/historical/r8-dec26/analysis) preserve per-rank module, leaf and HLO operation records from the December 26 working directory. The exact execution has not been established. Keep those profiles separate from timed comparisons.

## 26 December 2026 migration

[Measured source](https://github.com/TryDotAtwo/TPUBeamSearch/commit/e411a14533af999fb104a301ecb5f81749bcc098) derives from the December 15 pressure checkpoint. The [four result records](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/655c77680beb96bc25087e24eff560f3032797cd/cube555/r8-20261226) cover three finished arms and one interrupted control. Use the ordinary comparison command in [the eight-chip plan](TPU_R8_COMPLETION.md). Set `TPUBS_EXPERIMENTAL_WORD_FEATURES=1` for the measured producer. Set the two flags below before constructing the session.

| Run | TPUBS_EXPERIMENTAL_S3_RANK11 | TPUBS_EXPERIMENTAL_R8_DRAIN | Ready median on depths 6–8, ms |
| --- | ---: | ---: | ---: |
| combined | 1 | 1 | 488.933 |
| s4 | 0 | 1 | 482.895 |
| s3 | 1 | 0 | 467.057 |
| baseline | 0 | 0 | Interrupted for migration |

All three finished arms used the same Cube555 checkpoint on eight v5e chips at global K = 1,048,576. They matched four ordered input digests and eight sampled history paths. The fourth digest covers output depth 8. The diagnostic depth 9 stays outside the timing median. The unmodified control did not finish. The measurements do not establish a speedup over a simultaneous control.

## Staged work at migration

The subsequent commit also preserves aligned paged reads, block retirement, a common score histogram and one-word paged history. These experiments passed focused host checks. At migration they still needed physical verification and were disabled by default. The archived experiment switches are `TPUBS_EXPERIMENTAL_R8_GATHER`, `TPUBS_EXPERIMENTAL_R8_RETIRE`, `TPUBS_EXPERIMENTAL_R8_UNION` and `TPUBS_EXPERIMENTAL_R8_HISTORY`. Keep an exact general implementation and use observed device costs, representation bounds, live ranges and topology for future dispatch decisions.

## Current paged search

The public parent-Q adapter uses logical 150-byte inputs when the Cube555 codec can express the exact orbit mapping arithmetically and the window supports the word reader. Other codecs use the existing decoder. Use `TPUBS_EXPERIMENTAL_WORD_FEATURES=0` to compare the padded reader. Set process switches before constructing a session.

* Paged history uses one 32-bit word if the parent, both ranks, move and validity bit fit. The local parent capacity limit is 2²² for up to four ranks, 2²⁰ for five to eight ranks, with at most 32 moves. Unsupported layouts use three words. `TPUBS_EXPERIMENTAL_R8_HISTORY=0` forces the wide control. At full K = 1,048,576 the logical payload changes from 12 MiB to 4 MiB. The 128-byte peer response stays wide. A nonempty partial rank can transfer its entire allocated capacity.
* Packed surplus responses can fill peer slots directly when the balance intervals and variable-tile exchange support the layout. The default packs absolute parent slots and retires blocks when the chunk can cover multiple 128-row pages, the move table fits and every combined slot/move descriptor fits signed 32 bits. Other layouts retain the page writer. `TPUBS_EXPERIMENTAL_R8_RETIRE=0` forces page retirement. `1` requests blocks without bypassing the representation checks. The last block can contain fewer pages. Old storage remains live through each required read.
* On a compatible TPU block layout the default uses the source-line move reader for local retirement and direct surplus responses. Set `TPUBS_EXPERIMENTAL_LINE_MOVES=0` to recover separate alignment. Incompatible arena and table dimensions retain the original path.
* Compact histograms use the [exact pressure cutoff from staged winners](#exact-threshold-from-staged-winners). A/B prefixes must be sorted. A common vote checks whether every raw pair fits its staging row before any rank enters the search. If a single pair is too long, all ranks use dense histograms. Invalid prefixes still fail. The periodic threshold keeps its original rule. Set `TPUBS_EXPERIMENTAL_PRESSURE_CDF=0` to use rank-local score histograms and `TPUBS_EXPERIMENTAL_R8_UNION=0` to disable staged scores entirely. Explicit HBM consumers keep the histogram ABI.

### Geometry and ordinary search costs

The [planner](../src/tpu_beam_search/beam_search_geometry.py) enumerates aligned parent counts and legal shard counts. It derives bank capacity from balanced resident occupancy, a full local ring and all possible incoming rings. Runtime admission still proves the actual reserve under skew, including request 2. The unmeasured order estimates padded lanes, routing passes, directory and readiness work, merge spans and final scans. These are work estimates. A device budget rejects oversize named arrays and phase peaks. Compiler scratch and high-water usage require separate measurements. The live planner subtracts current allocations outside the model from each chip limit. It credits only weights already resident in the requested replicated placement. The smallest remaining budget governs a homogeneous plan. Reserved allocator capacity and high-water marks do not measure current consumption.

The [ordinary entry](../src/tpu_beam_search/beam_permutation_search.py) has separate interfaces for fresh requests, synchronized layers and installed CLI evidence. The [selection audit](research/2026-12-27-selection-audit.md) follows the graph and hardware choices from individual fields through publication.

* With no timing arguments, the [observer](../src/tpu_beam_search/beam_search_observations.py) prices a fresh preparation through its first ordinary search, including the compile or cache load it incurred, verified solutions and the last accepted history transfer. It ignores the user's idle time between preparing and searching. It never launches a probe. It keeps weak references to in-memory result histories and the loaded scorer and weights. Only searches with at least one accepted K → K move are useful. Discarding either history can remove the comparison. This Python observer is process-local. The installed CLI has its own persistent evidence store.
* When comparing different, already executed layouts, retain both results through the next preparation. The structural reference and an eligible alternative must cover the same start, graph, scorer and weights, device mesh, settings, depth limit, result and paths. Group repeats of the same start before estimating the expected wall-time benefit on matched inputs. The reference wins ties. A different case set makes the two alternatives incomparable. Any surviving alternative must match all ordered parent and route links, compared in bounded host chunks. The comparison adds no device transfer. The next start is unknown at preparation, so the selected shape reflects the observed requests. Pin the axes for reproducibility on a different start or tie distribution.
* For explicit warmed evidence, pass `geometry_timings` with the reference first, bound to `session.geometry_timing_target`. Use matched synchronized full layers, identical live keys and verified outputs. Include startup costs for the next use, including compilation, loading, calibration and ramp. With an explicit `expected_full_layers`, the planner caps exposure by attainable growth and the forward budget. Otherwise a change must survive both immediate stop and the longest feasible horizon. This model remains separate from elapsed fresh-request costs.

[Hosted selection test](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51965100387/job/160666915419) exercises the ordinary preparation and search entry with a deterministic clock and injected search driver. A faster search with a more expensive preparation loses. A changed parent link in an earlier layer, a different input and a pinned axis prevent replacement. The comparison disappears with the released result. The 33 CPU cases establish software behavior. The eight-chip measurements below pin the dimensions.

### Reusing measurements across CLI processes

A normal installed command can consume earlier verified results from
`delivery.sqlite` in its private cache directory. The
[delivery selector](../src/tpu_beam_search/beam_delivery_evidence.py)
keeps costs, peak bytes and digests, with no state rows or executable objects.
It matches installed code, graph and model, runtime, flags, target hardware,
order of devices, search limits, history storage and all upstream dimensions.
An unidentifiable install, profiler, incompatible storage or missing evidence
leaves the structural proposal in place. A cache failure never blocks a solve.

A solve with `--verify-frontier` establishes the ordered outcome for an
executable and its exact starts. Later ordinary runs on that same plan
can update its cost when the status, paths, replay, depth, counts and
available ring statistics agree. This never certifies a new plan, clears
an allocation failure or adds an audit timing. A changed terminal summary
disqualifies the old comparison. A
controlled alternative can pin `--final-chunk` and `--s3-peers`.
The built-in Hamming and ordered adjacency paths can also compare
`--rings-per-consume` for the same logical ring and scoring contract.
An opaque model can depend on batching, so its window stays fixed.
The next unpinned call compares complete choices on identical ordered
starts and links. It prices preparation through delivered history including compilation
or loading. Model acquisition before planning and the offline frontier audit
are separate.

Average repeats within each request. The Bayesian bootstrap assigns one
unit of posterior mass to each observed request. A feasible challenger must
beat the control in every matched cache regime and when the fastest observed
control is paired with the slowest observed challenger for each request.
A singleton has no dispersion estimate. If the device failed to allocate
the control at an equal or larger budget, an already verified alternative
can rescue the request even when its earlier time was slower. A host error
does not censor the control. A verified retry at the same or smaller budget
on the same ordered inputs clears the failure. At startup the structural plan stands unless compatible data justify
a different choice. The search does not run a sweep of alternatives.

### Reader calibration

Use `choice = session.tune_paged_gather(result.published)` on a live full result from the same session before its next search. For an ordinary scale run, add `--tune-paged-gather` to the [comparison command](TPU_R8_COMPLETION.md#reproduce-the-ordinary-comparison). Leave `TPUBS_EXPERIMENTAL_R8_GATHER` unset to allow calibration. Setting it to `0` fixes word gathers. Setting it to `1` requests aligned reads for supported pages.

The first complete window uses the same physical locator and parent rows for both readers. Calibration checks every decoded label and ring control on device. The two readers run in AB and BA order after compilation and warmup. Pair latencies within each round. A positive expected saving chooses the aligned reader for the session. A tie retains the word reader. The report separates build times and the total price already paid. Its gross payback counts windows at the observed mean saving including both builds and the correctness check. Validate end-to-end effects on synchronized full layers.

The ordinary CLI can choose one comparison at the first full input.
It requires terminal counts of useful complete windows for this start,
measured gains from distinct verified starts, room for the measured peak,
and prices for both activation and full calibration. An early stop can
reduce the remaining useful work to zero. The single-layer timer excludes
this comparison. A disagreement or relevant allocation failure vetoes reuse.

The [one-step decision](../src/tpu_beam_search/beam_decision.py) uses
the empirical predictive distribution of gains under a Bayesian bootstrap.
For each applicable cache regime the best immediate gain is
`max(0, windows * mean(gain) - activation)`. Recompute the posterior
mean after each possible observed gain and activate the other reader only
when all regimes favour it. The comparison covers both builds, warmup,
label and control checks and timed runs. Charge that whole cost once.
Buy only when the expected net saving strictly exceeds the direct choice
in every regime. No prior price or no cold support means no buy.
The device count and rate are fixed during this decision. All elapsed
comparison time consumes the same allocation as useful work.

The selector estimates time on the reader. End-to-end delivery remains
the performance criterion. Only a completed, verified request can teach
another request its paired reader timing. A checked window from an automatic
comparison can update the same start after its previous terminal result is
reproduced, even without a full audit. A different terminal result rejects
this observation. Other inputs never see these local timings.

Changing only the depth horizon leaves the same read program. Once the
current horizon has its own accepted workload and a known device budget,
the selector can reuse verified per-window costs from other horizons at
the same first full depth. It recomputes activation and remaining benefit
for the current run. Previous terminal work never crosses this boundary.

### Hosted checks

[The paged search suite](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51947196701) passed 18 tests on [ad982691](https://github.com/TryDotAtwo/TPUBeamSearch/commit/ad982691f5f2f47c87bf8283b8acb4244da78e84), including compact and wide delivery, a partial last block, cross-rank reconstruction, calibration and layout selection. [The pressure suite](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51946205436) passed three tests on [eebff9a6](https://github.com/TryDotAtwo/TPUBeamSearch/commit/eebff9a63c6e1f66049713ab1b49f3288e37e5d4), including the 256/257 raw boundary with a shared Hash128. Both used JAX CPU on hosted Linux. The paged suite exposed eight logical CPU devices. TPU lowering, high-water memory and end-to-end speed remain open on this revision.

The [pressure checks](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51966061821) exercise admission to the bounded drain path using the reserve headroom and representable record range. They distinguish 32,767 from 32,768 free slots on a four-rank, three-shard configuration. Actual live counts and the full-width fallback remain authoritative under skew.

### Hosted execution

[TPUBeamSearch remote](../.github/workflows/tpu-remote.yml) runs from `codex/tpu-remote-20261226`. Source and job control stay on GitHub. The worker fetches the notebook release by its pinned URL and checks the model, puzzle and loader. A private Google Cloud Storage bucket temporarily holds driver reports. The [results dataset](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results) receives filtered measurements. A portable release can also include the exact executable seed verified in a clean notebook process. No personal computer, SSH key or service-account key file is required.

#### Reproducing a release

The [public notebook](../notebooks/cube555_portable.ipynb) pins the loader and the source it installs. The [selection audit](research/2026-12-27-selection-audit.md) links the actual programs, target scopes, history comparisons and capacity limits. The [Kaggle manifest](../notebooks/kernel-metadata.json) configures a TPU kernel. A Google Cloud run and a submission to Kaggle have separate status.

For the release check the worker runs the ordinary command first. It includes a known four-move solve and a distinct scramble through one complete full-input layer. The full-history audit occurs after timing. The [notebook worker](../ops/tpu/run_release_notebook.py) then executes the notebook cells in order, with a different install root, empty writable cache and the candidate archive passed as a local file. The independent [publisher](../.github/workflows/tpu-remote.yml) uploads verified output and checks anonymous retrieval. The released settings replace the local archive path with the immutable Hub URL. Clean-process wall time therefore excludes the remote seed download. The notebook timer includes it if needed.

A mismatch of target, versions or compiler flags can make a seed unusable. The [loader](../src/tpu_beam_search/beam_cache_seed.py) checks the profile before download and the archive digest before installation. JAX checks individual keys. A missing program still compiles. Compare the keys used in that invocation, not the size of the archive or the number of backend callbacks. The latter include executable loading.

For a model-free test the same `search` workflow accepts a `case` with `star_positions`, `beam`, `depth` and `verify_frontier`. For example, [this request](https://github.com/TryDotAtwo/TPUBeamSearch/blob/464bfd1458a01299a77f0e75c953ca7a60dda6f8/ops/tpu/request.json) uses 256 positions, K = 64,771, three moves and complete verification. The [generator](../examples/star_transpositions.py) also works with the public `tpubeam solve` command. Each distinct ordered pair of different star transpositions gives a different 3-cycle. A repeated swap returns to the input, so the second beam should contain 1 + m(m−1) states for m actions. The start changes three distinct leaves. The unique shortest inverse visits them in reverse order. These checks concern this input only and do not enter the selector. Successful public measurements use `permutations/portable/<run>/<target>` for this workflow and `cube555/portable/<run>/<target>` for the trained model.

#### Current access

[The hosted access check on 26 December](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51955065769) verified the GitHub identity with Google and the Hub. The controller listed TPU nodes, queued resources and objects in the private bucket. The Hub exchanged the workflow identity for a short-lived credential scoped to the results dataset. No static credential is required in GitHub. Run `check` through this workflow when the trusted branch, publisher or provider changes. An older `tpu-access.yml` check for repository variables cannot detect this setup.

#### First complete control and history discrepancy

The [first Flex-start comparison](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51955207590) ran on eight v5e chips. The wide-history control published 1,048,576 rows on each full depth, with a ready median of **470.525 ms** on depths 6–8. The candidate matched all ordered input bytes to depth 6. Its history differed, so the comparison failed. Google reported both the queued resource and the node absent after cleanup. [Archive recovery](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51957906004) wrote the [control only](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/09f25759fa4246a3832d44d0413663e298c846ab/cube555/r8-github/51955207590) and verified public readback without allocating another node.

[Independent CPU enumeration](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51958608796) located the discrepancy at depth 1. The control matched all 30 ordered links from the scramble. The candidate published the same rank counts but a different canonical link digest. To isolate this boundary, use `verify_root: true` on a search with an underfilled first depth that fits one request epoch. The [root check](../ops/tpu/root_history.py) first checks both host history layouts, then sends independently constructed winner requests through the actual TPU stage, balance, publication and readback. It checks both the raw destination order and the logical child bytes before the large search. The full comparison checks every depth including the ramp.

On [the isolated eight-chip delivery](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51960554533/job/160652705606), the 30 child states matched the CPU. Four local records, all parent indices and both rank fields were correct. Remote moves 6, 2, 7, 1, 3 and 4 decoded as zero. In the first bad word the device produced `0x82000000` instead of `0x82600000`. The device result produced the identical wrong history digest seen in the full comparison. Both host layouts had passed the same links. This isolates the symptom to TPU delivery with compact history without attributing it to an undocumented instruction.

#### Word packing and the first full-output attempt

[The repaired writer](https://github.com/TryDotAtwo/TPUBeamSearch/commit/1b0483c4df74c90f8477e7dcbf80f3fd3604fc2c) concatenates valid, source, owner and move into one unsigned header before shifting it above the parent field. It retains the bit layout, the wide transport and the existing target scatter. The [physical root check](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51961027345/job/160654404369) matched the 30 child states and 30 ordered links. The [wide control](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/21c29093469e4e67352b32a60a2ad065c1279284/cube555/r8-github/51961027345) measured 519.035, 474.424 and 452.012 ms. Its first depth, including compilation, took 477.082 s.

The [combined candidate](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51963785955/job/160662893258) committed 30, 736, 17,790 and 428,613 rows. The driver accepted their ordered link checks. Depth 5 raised a common error and kept the fourth published count. The earlier summary indexed a failed attempt by its unchanged published depth, hiding depth 4 from the archive comparison. Index attempts by attempted depth. This run cannot support a paired speed claim. The original queue and VM were removed and the archived control passed anonymous readback.

#### Isolating the depth 5 rejection

[Changing only the history format](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51964136236) reproduced the rejection with the word reader pinned, standard retirement and the standard histogram on both arms. [Recovery evidence](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51966306465/job/160670818048) shows equal ordered links and counts at depths 1–4. Selection, birth routing and staging completed. The first common error appeared in the paged apply step at depth 5. Recovery returned the accepted depth 4 with 428,613 rows. The [wide control](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/36d19e92d7b610de160dca87c05be7666e2ca270/cube555/r8-github/51964136236) took 519.170, 476.486 and 452.444 ms through history readiness at depths 6–8.

[The next change](https://github.com/TryDotAtwo/TPUBeamSearch/commit/c891d98744e3a2e97fd3f7a9616a765df3fddf15) packs the link at the parent rank and uses the spare word at bytes 112–115 of the 128-byte balance response. The receiver checks validity, parent and route against the independent provenance fields at words 25–27 before scattering the transmitted word. Both the byte carrier and the direct word path retain the original target at word 24. The packet size stays fixed. Any failure still requires a common rejection.

[The hosted delivery checks](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51966911619/job/160672680481) passed 34 CPU cases. The [fixed-reader comparison on eight v5e chips](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51966948006/job/160672982250) then passed both arms on [7295d127](https://github.com/TryDotAtwo/TPUBeamSearch/commit/7295d1272b04c6006c3ba563b333b0e2b573944d). The [two public reports](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/d558f1c6820f1c605a2fbb52c2a87f79bbc2509f/cube555/r8-github/51966948006) passed unauthenticated readback. Google returned `NOT_FOUND` for the queue and the node.

| Paged history | Logical bytes per full depth | Depth 6 ms | Depth 7 ms | Depth 8 ms | Median ms | Largest observed rank peak B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three words | 12,582,912 | 522.101 | 474.774 | 453.436 | 474.774 | 1,843,102,720 |
| One word | 4,194,304 | 507.927 | 464.642 | 444.561 | 464.642 | 1,838,922,240 |

Both runs committed 30, 736, 17,790, 428,613 and then 1,048,576 states at each of depths 5–9. Ordered digests cover all 5,690,049 parent and route links per arm. The full input comparisons cover four depths. Cross-rank path replay is sampled. The first depths took 478.989 s and 159.528 s respectively, with observed backend compile times of 342.242 s and 22.196 s. The second process reused the first process's compilation cache. These two startup times cannot measure the cold compilation benefit of a smaller history.

The compact writer cut the ready median by 10.132 ms (2.13%). History wait on depth 7 fell from 4.754 to 0.146 ms. The separate depth 9 diagnostic took 437.283 ms for compact history, including 311.613 ms for S1–S5 and 58.100 ms for materialization and readiness. At the retained participant median of 858.408 ms the compact run gives 1.847×, with 35.438 ms remaining to the [eight-chip target](TPU_R8_COMPLETION.md). The participant uses different filtering and history.

#### Page retirement and pressure on the compact layout

The [paired test on 845c3138](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51969935349/job/160682469851) held the four-byte history, scorer and geometry fixed. Both arms passed the nine-depth link comparison, four full-input comparisons and sampled replays. The host queried the same layout function used by the compiled writer. [Both reports](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/895ed1d9cfd1c46b85982abfa13d418fc6bd87ab/cube555/r8-github/51969935349) were read back publicly. Google confirmed removal of both resources.

| Local write | Depth 6 ms | Depth 7 ms | Depth 8 ms | Median ms | First depth s | Observed compile s | Largest rank peak B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Page | 509.697 | 465.122 | 447.415 | 465.122 | 469.508 | 333.128 | 1,838,922,240 |
| 4,096-row blocks | 496.267 | 458.973 | 436.475 | 458.973 | 160.636 | 22.490 | 1,840,235,520 |

Every warm pair favored the block writer. The median improved by 6.149 ms at an extra 1,313,280 allocator bytes on the busiest rank. The second process reused a compilation cache. On this request 858.408 / 458.973 gives 1.870× with 29.769 ms left to reach the 2× target. The earlier 458.854 ms sampled result lies very close. Only the two rows in this table isolate the changed layout.

The depth 9 control trace covered all 16 windows and all 256 rings on each of eight devices with zero compilation events. Every device executed pressure retries on rings 18, 42, 93 and 194. Rank 0 recorded 136.395 ms of producers and 172.357 ms of consumers for a 308.752 ms module union. Inside the consumer, S3 ICI exchange accounted for 6.141 ms. Four pressure paths took 56.924 ms with 10.788 ms dirty drain, 33.092 ms exact union, 12.677 ms publish and clean, 0.008 ms reservation retry and 0.359 ms agreement. These intervals can contain waits. The block writer's separate diagnostic measured 52.790 ms for materialization and readiness. The 49.807 s profiler wall time on the control stays outside all speed estimates.

#### Exact score accumulation and measured balance work

The [eight-chip comparison on c22f62e1](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51973229258/job/160692867186) held the 4-byte links, 96-byte paged frontier, 4,096-row retirement blocks and model fixed. It used the same device allocation for both arms. Every paired full input, sampled replay and ordered history digest matched, covering 5,690,049 accepted parent and route records across depths 1–9. [Both public reports](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/2a38364c7f0f5d13fef8f1c691cdc235be7a1c1e/cube555/r8-github/51973229258) were read back. The queue and node both reached NOT_FOUND.

| Accumulation | Depth 6 ms | Depth 7 ms | Depth 8 ms | Median ms | First depth s | Observed compile s | Largest rank peak B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate histograms | 495.209 | 458.025 | 437.396 | 458.025 | 479.125 | 340.835 | 1,840,235,520 |
| Shared scatter after exact merges | 494.577 | 456.090 | 433.890 | 456.090 | 373.385 | 235.639 | 1,841,793,024 |

The 1.936 ms median saving is small. It cost an extra 1,557,504 allocator bytes on the busiest rank. Both processes used the same persistent cache, so the second startup cannot estimate a fresh compile. The 858.408 ms participant reference gives 1.882× with 26.886 ms remaining to 2×. The pressure trace on the separate ninth depth covered every device and all four retries without compilation. Rank 0 spent 56.198 ms on request 2 including 32.353 ms on exact union. The nested score and histogram scopes covered 14.364 and 15.879 ms. They include device waits.

The control's separate ninth depth measured 52.426 ms through materialization readiness. XPlane covered the full module on all eight chips with no compile events. The busiest rank took 50.444 ms in that module. Its balance interval took 31.604 ms, local retirement 16.727 ms and deferred append 0.623 ms. The balance scope includes request handling, generating remote children, transfer, checks and waits. The [captured tables](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51975466776/job/160699832035) showed 42,958 excess children in three rounds, out of 1,048,576 accepted. The busiest birth rank had 25,961 excess children. This amounts to 203–205 batches at 128 rows or 7–9 at 4,096. It does not estimate the speed ratio.

#### One source-line reader for local and surplus children

The [pair on 75063c12](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51976165362/job/160702124770) used the same rank-wide accumulation, input, model, 16-ring windows, compact history and surplus routing. The control aligned 24 words first and generated outgoing children in 128-row batches. The candidate combined row offset and move lookup in the same Pallas register tile and used the existing 4,096-row block for outgoing children. This comparison measures the bundle of both changes. A 24-word parent starting at word 112 or 120 wraps into a second line within the same page. The locator is resolved before any birth rank retires storage needed for those reads.

| Reader | Depth 6 ms | Depth 7 ms | Depth 8 ms | Median ms | First depth s | Observed compile s | Largest rank peak B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate alignment | 500.851 | 462.404 | 440.232 | 462.404 | 474.246 | 334.680 | 1,841,793,024 |
| Original line | 463.813 | 437.777 | 425.933 | 437.777 | 155.007 | 16.691 | 1,841,971,712 |

All three comparisons favored the new reader. This saved 24.627 ms at the median and added 178,688 allocator bytes on the busiest rank. It processed 71.86 million live move scores per second through ready history. Startup of the second process benefited from a shared cache. The 858.408 ms reference gives 1.961×, short of the target by 8.573 ms. The fastest sample alone would give a misleading result.

Both arms agreed on every published parent and route digest, rank counts, all four ordered input snapshots and sampled replay. Both ninth-depth tables showed the same 42,958 surplus records in three epochs. The apply and readiness interval fell from 52.949 to 40.483 ms on this diagnostic input. The new device module took at most 38.834 ms over all eight ranks, with zero compile events. Rank 0 spent 21.011 ms inside balance and 15.656 ms on local retirement. The [two public reports](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/500d2d1939274cc4c80ed938213bad78eebc5540/cube555/r8-github/51976165362) were read back. Google confirmed the queue and VM were gone.

#### Exact threshold from staged winners

[The eight-chip comparison on 2672e31b](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51978475654/job/160709451455) changed only `TPUBS_EXPERIMENTAL_PRESSURE_CDF`. Both arms used compact history, block retirement and the original-line reader. The ordinary driver advanced a real trained Cube555 search from the root. Each measured input and output contained 1,048,576 states. The interval includes ready history. Compilation, input capture, sampled CPU replay and the separate ninth-depth trace are outside the three samples.

| Exact pressure method | Depth 6 ms | Depth 7 ms | Depth 8 ms | Median ms | First depth s | Observed compile s | Largest rank peak B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Per-rank score histogram | 470.124 | 438.897 | 428.355 | 438.897 | 475.319 | 336.060 | 1,841,971,712 |
| Prefix counts over staged winners | 448.861 | 420.529 | 408.451 | **420.529** | 363.684 | 226.734 | 1,841,774,592 |

The new method saved 18.368 ms at the median (4.19%) and won all three pairs. It processed 31,457,280 live move scores in 33,554,432 padded S2 slots per complete layer, or 74.80 million/s. At 49,377,280 useful dense scorer FLOPs per parent this is 123.12 useful TFLOP/s across eight chips **over the whole layer**. That quantity excludes padding and other work from its numerator. MXU hardware counters were unavailable. The first depth includes cold work. The second process shared the first process's compilation cache.

Both arms published 30, 736, 17,790, 428,613 and then five layers of 1,048,576 states. Their ordered parent and route digests matched for all 5,690,049 links. Ordered logical and padded inputs at depths 6–9 and sampled cross-rank replay also matched. [The cross-run comparison](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51981563715/job/160719010974) checked the same history and timed inputs against the previous original-line reader. Both [public reports](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/a03745a3fd8fb09f7038eb43989d5fb2d7c7a00b/cube555/r8-github/51978475654) passed anonymous readback. The controller confirmed both the TPU node and the queued resource were absent at Google.

For each prefix boundary p the merged rows count one contribution per winning Hash128 with score below p. A common integer search finds the largest p that still has fewer than K winners. A boundary at the number of bins means the remaining set is too small. Prior-threshold, invalid-input and tie rules remain in force. Before choosing the collective sequence the mesh checks that every raw A/B pair fits. A single oversized pair forces the dense path everywhere. This preserves the reservation retry and the order of physical records.

[The default policy](https://github.com/TryDotAtwo/TPUBeamSearch/commit/d995f367c476bb42f2146573c9f3364866053730) selects this path for compact histogram scratch unless an explicit HBM output is required. [Seven CPU checks](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51981823525/job/160719814927) covered the default two-rank preflight, the four-rank boundary between exact fits and a single excess record, duplicate hashes, ties, invalid order and insufficient winners.

The diagnostic depth covered all 16 windows on each of eight ranks, with no compile events. All ranks observed request 2 at rings 18, 42, 93 and 194. On rank 0 these requests took 40.697 ms together, including 16.468 ms for exact union. The score-prefix scope took 0.565 ms within the requests. The control's separate phase measurement recorded 6.203 ms at driver entry, 5.926 ms for reset dispatch, 6.657 ms at candidate exit including a memory sample and 5.352 ms at driver return. These intervals include waits. Only a separate dispatch comparison could establish how much of that interval can be saved.

The [December 14 participant benchmark](TPU_PORT_LEDGER.md#2026-12-14--ordinary-paged96-k1m-matched-eight-v5e-speed-paired-phase-complete) measured 858.408185 ms with the same checkpoint, width and scramble. The ratio to 420.528844 ms is **2.041×**, with 8.675 ms of margin to the median target. The participant uses Hash64, peer quotas, local selection and rolling history. Its original run used the captured inputs of that day's control. The [published historical metrics](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51979673516/job/160712992998) omit those input digests. Only the two TPUBeamSearch arms were timed together in this comparison.

#### First connection

Open [the regular project terminal](https://shell.cloud.google.com/?project=tpubeamsearch&show=terminal) as the owner. For both connections in one session, review the [installer](https://github.com/TryDotAtwo/TPUBeamSearch/blob/4309ba9dc3bae455b4d72aa403af268ccb99ba6e/ops/tpu/connect.py) and run it in that terminal.

```bash
setup=$(curl -fsSL https://raw.githubusercontent.com/TryDotAtwo/TPUBeamSearch/4309ba9dc3bae455b4d72aa403af268ccb99ba6e/ops/tpu/connect.py) && python3 -c "$setup"
```

Confirm access with Google, then follow the [Hugging Face CLI browser login](https://huggingface.co/docs/huggingface_hub/v1.20.1/en/guides/cli) in the same private session. Login details stay out of Actions. The installer uses an isolated temporary Hub profile and removes it on exit. The [HF setup](../ops/tpu/bootstrap_hf.py) registers the repository, ref, push event and workflow against just this dataset. It leaves unrelated publishers intact. The Google script prints the project number for the workflow. Neither setup requests a TPU. [Hosted preparation](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51953478588) verified the pinned downloads and CLI installation without account access.

#### Connecting the providers separately

1. Open [Google Cloud Shell](https://shell.cloud.google.com/?project=tpubeamsearch&show=terminal) normally as the owner of `tpubeamsearch`. Importing a third-party GitHub repository through the [Open in Cloud Shell link](https://docs.cloud.google.com/shell/docs/open-in-cloud-shell) starts an isolated session without the owner's credentials. Review [the pinned setup script](https://github.com/TryDotAtwo/TPUBeamSearch/blob/afbda9b317e97193efb73527e021ba0321432ff8/ops/tpu/bootstrap.sh). In the standard project terminal, run the following and accept Google's authorization prompt if shown.

   ```bash
   setup=$(curl -fsSL https://raw.githubusercontent.com/TryDotAtwo/TPUBeamSearch/afbda9b317e97193efb73527e021ba0321432ff8/ops/tpu/bootstrap.sh) && bash -c "$setup"
   ```

   Record the numeric project identifier printed as `TPUBS_PROJECT_NUMBER`. It can be set as a [GitHub Actions variable](https://github.com/TryDotAtwo/TPUBeamSearch/settings/variables/actions) or given in the launch request. The script creates a dedicated Workload Identity Federation provider and two service accounts. Its trust condition checks numeric repository and owner IDs, branch, workflow and push event. The controller can manage TPUs and attach the dedicated worker account. The worker can only create objects in the private results bucket. Its `actions/` objects qualify for lifecycle deletion after one day. Treat write access to the trusted branch as privileged. See [Google Cloud federation with GitHub](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-deployment-pipelines).
2. In [dataset settings](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/settings), select Trusted Publishers → Add trusted publisher → GitHub Actions. Set repository to `TryDotAtwo/TPUBeamSearch`, branch to `codex/tpu-remote-20261226` and workflow to `tpu-remote.yml`. Leave Read-only unchecked. [HF trusted publishers](https://huggingface.co/docs/hub/trusted-publishers) exchange GitHub identity for short-lived access scoped to the dataset. A successful exchange alone does not prove that an upload will succeed.

#### One run

Change [request.json](../ops/tpu/request.json) by pushing to the trusted branch. The workflow also runs on changes to its own source. The settings keep retries separate from allocation.

| Mode | Behavior |
|---|---|
| `prepare` | Run the startup renderer, offline recovery checks, the pinned model loader and real CLI argument parsing on GitHub Linux. Provider jobs are skipped. |
| `check` | Exchange a GitHub ID for Hub access. If the Google project number is present, test federated login, TPU inventory and access to the results bucket independently. No allocation. |
| `compare` | Compare published inputs and ordered history from two completed runs on GitHub Linux. Google and Hugging Face credentials are not used. |
| `inspect` | Supply the numeric `run_id` of a submitted search and the Google project number. Read the queue and VM states and check for startup, root, control and terminal objects during or after the run. With `show_root: true` and the original `source` revision, inspect the root words and numeric timings in a completed control or terminal report. This mode never submits or deletes resources. Use `show_timings: true` with `source` for timings without the root diagnostic. The presence of a terminal object alone does not indicate success. |
| `archive` | While the private report still exists, supply `run_id` and the original `source` commit for a comparison stopped in its candidate. Publish only its completed control with an explicit unpaired label. The failed job stays failed. No TPU is allocated. |
| `stop` | Delete a named run's queued resource and TPU node and verify their absence. Set `previous_commit` to the branch tip before pushing, and map each selected target to the original numeric run in `stop_runs`. Use only for the authorized run. |
| `search` | Supply a Google project number and `previous_commit` equal to the branch tip **before** this push. Only the first attempt of that push can submit the request. Check available grant and quota before submission. |

For `compare`, set `reference` and `measurement` to `<dataset commit>:cube555/r8-github/<run_id>/<variant>.json` in the [results dataset](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results). Set `depths` to the timed output depths, for example `[6, 7, 8]`. The comparison checks the complete ordered input digests before those depths and history digests and rank counts across the two runs. Matching those fields alone cannot establish equivalent scoring, hardware or timing conditions.

The [controller](../ops/tpu/controller.py) uses the selected targets. Each TPU API target has a name of the form `tpubs-gh-<run_id>-1-<target>`. Omit the target suffix for a legacy default run. The request window defaults to 10 minutes and can be set to 1–30 minutes with `queue_minutes`. The active controller deadline is 56 minutes. [Flex-start](https://docs.cloud.google.com/tpu/docs/request-using-flex-start) also sets a one-hour provider limit. The Spot request uses `--spot` and relies on the controller and cleanup. These are time bounds. Grant coverage must be considered separately. The workflow checks the queue and node for each submitted target at Google. After an interruption, inspect both resources for the exact run before another allocation. A completed search, uploaded report or a completed cleanup request alone does not establish that the provider has released the device.

#### Keeping related searches on one allocation

For a managed `portable` search, put the first workload in `case` and additional parameter dictionaries in the ordered `followups` array of the same request. Each selected target runs the series independently. The [worker](../ops/tpu/worker.py) installs the pinned wheel once and shares the model inputs, compatible JAX executables and observation database. Each search uses a separate CLI process and output directory. Graph-only series skip Torch. A later model task installs that dependency once. When the initial search prepares a portable cache, later jobs inherit its JAX source-location and persistent-cache settings. Only the initial job can export the archive. Each JAX process still tests executable compatibility. The controller's original 56-minute active limit covers the entire series.

To add a task during a running search, commit `ops/tpu/queue/<launch>/<index>.json` on the trusted branch before the current task finishes. The first case is 0 and the index continues after all predeclared cases. For example, the first addition to a single-case run looks like this.

```json
{
  "launch": "tpubs-gh-<run_id>-1-<target>",
  "source": "<original launch commit, 40 lowercase hexadecimal digits>",
  "index": 1,
  "case": {"star_positions": 256, "star_copies": 2, "beam": 64771, "depth": 3, "verify_frontier": true}
}
```

A queue file cannot trigger another allocation. Keep `source` pinned to the launching commit throughout the session. By default each case uses the currently installed package. Add `"sync": true` at the top level of the queue entry to use the commit that added or changed that entry. The worker locates the change on the trusted branch, verifies ancestry and reads the file again at the immutable revision. Only a compatible build contract and runtime may replace the wheel. A private sparse Git checkout reuses objects, with an archive path for images without Git. The environment, inputs, observation store and writable XLA cache survive package changes subject to their own compatibility checks. Each result records the actual installed source. The launch revision still owns cleanup.

Only the [worker's validated case options](../ops/tpu/worker.py) are accepted. Changing the TPU type, image or dependencies requires another deployment. A bad envelope, failed update, failed task or deadline ends the session. Check `queue_end` when available. The legacy pair, score-only diagnostics and externally managed observers keep their existing lifetimes.

Before another search or a paid wait, the completed result goes into the private outbox. One terminal result releases the controller. The verifier checks every case independently and keeps the verified prefix on interruption. Public output uses the first workload's existing path, with `followups`, `case_index`, `environment_reused`, per-case elapsed time, session offsets and `session_complete`. Cache hits are reported separately. [Hosted verification](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/52441021626/job/162223825596) exercised a real model-free package install and plan. The mixed-workload failure case simulated cloud calls and CLI results. Actual multi-case TPU startup savings remain unmeasured.

#### Pricing a gap

[Google's queued-resources API](https://docs.cloud.google.com/tpu/docs/managing-tpus-tpu-vm?hl=en#stop_cloud_tpu_resources) cannot stop a TPU while retaining the machine. Its feasible choices are to keep running or release. No retained disk is created. The launcher makes no lifecycle change to a Compute Engine observer. No job can extend the session deadline or start a second lease. Reconcile actual grant usage before any later allocation.

The [lease policy](../ops/tpu/lease.py) consumes ready work first. A search request can reserve `max_idle_seconds` from its authorized active budget. The default is zero. The same allowance covers every empty-queue decision and the extra lookups, including after a code sync. Speculative waiting is disabled when the Spot return price and availability are unknown.

For a bounded Flex gap the controller reads the existing short-lived private outbox before provisioning. It matches the target, image, provisioning model and dependency contract. A later compatible submission is evidence of potential demand assuming the operator will route it to a live host. An observed continuation supplies its detection time. Fully observed windows without returns count too. Unfinished windows supply neither successes nor failures. Missing history or a single observation gives a conditional break-even time only.

Bayesian bootstrap predictive mass is uniform over observed opportunities. An empty recheck removes earlier arrivals and retains nonreturns. Each possible wake is priced against immediate release, including delayed detection, the extra read and idle time on misses. Only the original idle allowance and retirement time constrain every outcome. Queue delay affects elapsed time only. Actual XLA hits remain a separate measurement.

A failed return earns no setup credit. Charge its measured unsuccessful attempt up to the remaining lifetime. If a replay of a previous task would exceed that lifetime, charge the remaining time to that outcome. Missing work has a range from spending the remaining lifetime without a result to avoiding the shared setup. Missing queue time earns zero credit at the lower end and has no measured upper bound. The controller records the expected ranges over all observed opportunities and waits only if the lower bounds save both paid and wall seconds. This prices risk on observed support. A future request can still differ.

For a replacement host, use only a verified compatible cache. In the [eight-chip release](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/cd07af0f3282fe3d77712fbbfc64148eb709fbed/cube555/portable/52428063179/v5e8), cold row search took 469.47 s and a fresh process with a local archive took 120.97 s. The difference of 348.50 s is a conservative transfer allowance for those measurements, before additional costs and uncertainty. The 865,531,315-byte download alone would need about 2.48 MB/s. The two intervals differ in scope. Do not infer a cache benefit for another shape or assume a network rate. A host lacking applicable transfer evidence continues with local compilation unless the release was explicitly requested.

In the [offline request](https://github.com/TryDotAtwo/TPUBeamSearch/blob/1311e0bfc6a1b90f20a7bb2b525cad462c9ea0da/ops/tpu/request.json), use `"mode": "prepare", "scope": "controller", "workload": "portable"` to test lease and recovery changes on hosted Linux without installing the TPU stack. [The conditional demand test](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/52443291286/job/162231374248) covers observed returns, no return, censoring, budget exhaustion and a real sparse Git update. The test uses controlled times and local commits. A [later hosted check](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/52445141005/job/162237486806) exercised the worker on two simulated model searches. Both inherited the same compiler settings and writable cache path even after the first archive export failed. The second search did not rerun the export. This checks orchestration, with hardware cache hits left to the actual deployment.

#### Existing paired comparisons

[The two commands](../ops/tpu/paired.py) share one VM and persistent JAX cache. The original history comparison uses word reads and a wide-history control. Set `comparison` to `history` for a fixed-reader pair that changes only the final history writer. The `combined` experiment also enables the bounded rank histogram, block retirement and reader calibration. Each keeps the [same eight-chip workload](TPU_R8_COMPLETION.md#reproduce-the-ordinary-comparison). The driver compares ordered inputs and sampled cross-rank replay. The paired run additionally compares a canonical digest over every accepted parent and route for every published depth. The digest uses depth and rank counts as little-endian u64, then per rank the live u64 parents followed by the live u32 routes. It runs after the ready-layer clock stops. Timing uses three ordinary, compilation-free saturated layers. The fourth layer carries phase diagnostics. Reported history bytes are logical payload, and the allocator high-water mark is reported separately for each device.

To compare page retirement, use `comparison: retirement` with `verify_root: false` on a search. Both arms keep compact history, word gathers and the default per-shard union. Only the second uses absolute parent slots and block retirement. The report reads the actual static block length from the writer and rejects a fallback to the ordinary layout in the second arm. Both arms check the same four full inputs and all ordered links. Depth 9 records the control's 16 candidate windows in a native trace and the candidate's host phase boundaries. Neither belongs to the three-layer median.

Use `candidate_timelines` only when device coverage is verified. For pressure attribution also require `request2_coverage_verified`, no compile events and the expected range on all ranks. The analyzer matches each exchange with its surrounding votes and requires the same pressure rings on every rank. Per-rank module unions can include waits. Nested stages and different ranks cannot be added together. The raw trace, paths and trace metadata stay private.

Use `comparison: pressure` to keep compact links and block retirement in both arms. The second arm collects score indices from the same verified Hash128 merge on each shard. When all combined raw counts fit their staging rows, one rank-wide scatter replaces the per-shard histogram updates. Otherwise the original path runs. The first arm profiles final materialization at depth 9, the second profiles candidate windows. Check module coverage separately from available inner operation timings. A missing scope time is unknown. Both traces stay outside the timing samples.

Use `comparison: line_moves` to read original 128-word source lines for both local retirement and remote children in the second arm. Both searches use the same rank-wide histogram path and block writer. The control and candidate use ordinary phase timings at depth 9, with the final device trace on the candidate only. Compare the same three unprofiled inputs first.

Use `comparison: score_cdf` to isolate the selection of the integer threshold after the verified A/B merge. Both arms use the line reader. With `TPUBS_EXPERIMENTAL_PRESSURE_CDF=1` every peer first checks the full raw lengths. A single oversized shard selects dense histograms for all ranks. On the short path, each rank counts scores below the same proposed boundary, then sums across the mesh. The largest boundary still short of K is the exact Kth score. A boundary equal to the number of bins means too few winners. A failed validation on any rank prevents publication.

The public GitHub artifact `cube555-pair` holds filtered measurements. If the candidate fails after a successful control, only the control is retained and the comparison fails. On success the publisher uploads both files under `cube555/r8-github/<run_id>/` and reads them back at the returned HF revision without credentials. A failure limited to publication can be retried with **Re-run failed jobs** on that run without submitting a new TPU request. Models, input snapshots and private diagnostics stay out of public artifacts. Only portable requests with `export_cache` can publish an executable seed. On a fresh install the notebook must use that archive, replay the returned path, and hit every required key with zero recorded misses. The publisher checks the archive against the tested bytes before upload and reads it back anonymously. A valid search with a partial cache remains a search result only.
