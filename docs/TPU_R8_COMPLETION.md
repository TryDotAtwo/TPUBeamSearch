# Eight-chip Cube555 completion plan · 15 December 2026

The ready layer target at K=1,048,576 is **429.204 ms** for eight v5e.
The retained participant median is 858.408 ms. The starting P512 version
measured 531.814 ms. Direct input features measured 520.264 ms, leaving
91.060 ms to remove. The older four-chip result uses a different frontier
layout. It cannot isolate strong scaling.

**15 December outcome.** The best accepted variant measured **458.854 ms**, a
13.7% reduction from 531.814 ms and **1.871×** the participant throughput.
The 2× goal remains open by **29.650 ms**. The diagnostic ninth depth
reached 428.278 ms, outside the three paired inputs used for acceptance.

## 26 December 2026 update

[The complete link comparison](REMOTE_WORKFLOW.md#isolating-the-depth-5-rejection) passed on a fresh eight-chip allocation with the fixed word reader. It covers all ordered parent and route links at depths 1–9, full input bytes at depths 6–9 and sampled replay. The new compact writer reduced the paired median from 474.774 to 464.642 ms. Its comparison to the retained participant gives 1.847×. The earlier 458.854 ms record used sampled history. Keep the two records separate.

[The subsequent paired test](REMOTE_WORKFLOW.md#page-retirement-and-pressure-on-the-compact-layout) reduced the median from 465.122 to 458.973 ms using absolute slot descriptors and block retirement. On all eight ranks the depth 9 trace found four pressure retries with 56.924 ms total duration, including about 33.1 ms in exact A/B union. [Changing only score accumulation after the exact per-shard merge](REMOTE_WORKFLOW.md#exact-score-accumulation-and-measured-balance-work) then reduced the median from 458.025 to 456.090 ms. This leaves 26.886 ms to remove at eight chips. Each resident record retains its eight words. Each published history link retains one packed word.

[Reading local and remote moves from the original TPU lines](REMOTE_WORKFLOW.md#one-source-line-reader-for-local-and-surplus-children) saved another 24.627 ms against the paired control, from 462.404 to 437.777 ms. The reference ratio is 1.961×. The 425.933 ms depth 8 alone does not qualify as 2×. [Selecting the exact threshold from merged scores](REMOTE_WORKFLOW.md#exact-threshold-from-staged-winners) reduced 438.897 ms to **420.529 ms** on the same TPU, with all three sampled layers faster. This clears 429.204 ms by 8.675 ms. The 2.041× ratio uses the December 14 participant timing. The public archive lacks its original input digests, so exact cross-run verification covers the two recent TPUBeamSearch builds. The [comparison of the two public runs](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51981563715/job/160719010974) matched the inputs of depths 6–8 and 5,690,049 parent and route entries across depths 1–9.

## Comparison contract

Use the same initial scramble (20261122, 20 moves), checkpoint, action
order, BF16 policy, rank count and three captured full inputs. Reference
files come from the paired baseline in the [ledger](TPU_PORT_LEDGER.md).
Compare the logical rank-major bytes before each depth and sampled
cross-rank paths to the reference after publication. Require exact
backpointers and full replay on the changed local contract, including ties,
empty peers, spill, padding and failed writes. The three samples measure
depths 6–8 through ready history. Exclude snapshots, compile and the
diagnostic depth 9. Record the number of live and padded candidates.
Keep W16 as the reference unless an alternative reproduces the inputs.
Reject wrong counts, any mismatched reference input or replay, fatal
publication, an unverified trace, and timing with compilation. A failed
diagnostic cannot be used for a speed claim.

The participant evaluates 131,072 parents per rank in 16,384-row Dense
batches. It keeps up to 32,768 for each of eight destinations locally,
transfers states with scores and provenance, then reduces 262,144 slots
per rank using a 64-bit hash and selects 131,072. It retains four rolling
layers and four-byte host links. Fixed per-peer quotas before dedup can
remove global winners. Preserve the donor's exact Hash128, source-ring
priority, A/B winner, cutoff ties and surplus-only state balancing. The
participant timings describe a different search contract.

## Initial hypotheses

The savings below are hypotheses for deciding which code to keep. They
overlap and cannot be summed. The P448 reference was taken before the
ordinal optimizations, so the first measurement is a full P512 XPlane.

| Work | Expected opportunity | Evidence required to keep the change |
| --- | --- | --- |
| Reduce S4 variance | Target tens of ms if the last rank still sorts long clean prefixes. Prior P448 had 107 ms of S4 inside the arrival spread. | Measure each rank's S4 on P512. Reuse ordered runs and sort deltas. Compare full A/B, versions, histogram, threshold and committed order. Retain the full-width fallback on skew. Do not change the S5 epoch count. |
| Batch transfers and retire pages | At most the exposed portion of the 62 ms materializer. P448 showed only 12.69 ms of S3 exchange including waits on rank 0. | Scatter packed responses into the already scheduled peer intervals. Check all 32 words, lengths, ready/ACK, destination, local survivor and remote history. Never retire a page while any sender can still read it. |
| Separate scorer and transport | Potentially a few ms in dispatch. First isolate the nine changed winners at W32. | Evaluate W32 and W16×2 on identical depth-5 parents. Compare valid keys, payloads and provenance, then consume the fixed-size scorer batches through W32. Keep the guard on any divergence. |
| Exact local pruning and grouping | Target 10–30 ms by replacing wide S3 sort comparisons at P512. | Keep the committed threshold and accept all ties. Certify shortcut grouping with full hashes and fall back on prefix alias or field overflow. Check every word of winner, destination and padding in all three live-size branches. |

For a new local cutoff, a score must be strictly worse than a bound
supported by K **distinct** full hashes. A source has only 15,360 live
slots per ring, and even 16 full rings on one source have only 245,760.
Neither frontier can certify a local K1M threshold. Use committed global
evidence and preserve the exact request 2 and reserve retry before any
writes. Precomputing independent scores across epochs is safe. Moving
threshold decisions, admission or publication across them is not.

Scale-up claims require an identical build, state representation,
model, completed history and controlled geometry on both chip counts.
A second comparison may then tune each configuration. No such scaling
claim is needed for the eight-chip latency target.

## Decisions from the paired measurements

* **Input decoding and response delivery.** Direct logical labels and
  stable per-peer response slots passed the paired input and cross-rank
  replay checks. The reply change saved 2.78 ms in the isolated
  materialization phase. Keep the common DMA schedule and do not reuse
  surplus parents until their last remote child has been read.
* **Wider launches.** A 16,384-row inference call changed 839 keys among
  12,858,390 live moves. Two 8,192-row calls in a 32-ring consumer restored
  the paired results. The warm median was 517.449 ms. Keep 16 for both
  production boundaries since the measured reduction is small relative
  to control variation. Increasing inference to 32,768 would first require
  a numerically equivalent 16,384 implementation.
* **S3.** The checked route/prefix shortcut lost time on all three inputs.
  Reject it. Do not combine multiple physical admissions if that moves a
  threshold decision. S3 exchange already took only 6.09 ms on rank 0.
* **S4.** P512 changed the diagnosis. The final regular vote's arrival
  spread was 9.81 ms, down from 131.46 under the earlier P448 build.
  Direct measurements on that earlier family also showed that performing
  a separate dirty sort and then the existing merge can cost more than
  the whole-sibling ordinal sort. Retain the clean-run filter and avoid
  another identical merge experiment.
* **Pressure.** Four request-2 paths took 119.46 ms of the 227.28 ms
  consumer interval. The first change operates on 16K/32K live sibling
  spans with the original admission and retry order. The second batches
  the 16 Hash128 unions and histogram updates. Oversized banks,
  unsupported controls or ambiguous short keys need the general path.
  Accept only identical ordered bytes, replay and ready history with
  improvement on the same three inputs. The
  [ledger](TPU_PORT_LEDGER.md#2026-12-15--eight-rank-p512-profile-and-paired-changes)
  records timing, bounds and observed failures.

## Historical decisions before the December 26 comparisons

Retain direct input features, stable response slots and the bounded S4
drain. The drain reduced all three layers by 56.92–58.34 ms against
the direct response build. Keep the per-shard exact A/B histogram.
Batching the 16 unions preserved the paired input bytes and eight
sampled route chains but cost another 18.22–20.79 ms on every timed
input. The [paired result](TPU_PORT_LEDGER.md#2026-12-15--paired-batched-pressure-histogram)
includes setup and compile time. Full history equality for every one of
the million records remains outside the sampled comparison.

The earlier 119.46 ms pressure timeline predates the bounded drain.
For the next speed change, capture its remaining dirty, union, clean and
retry intervals on the retained build. Count live rows per sibling and
the wide fallbacks. If the repeated histogram updates still dominate,
measure accumulating the scores of the existing exact per-shard merge
into one bounded scatter, retaining the same merge and overflow handling.
Reject a change that moves a threshold epoch, changes ordered states or
backpointers, breaks replay, or fails to improve the three paired layers.
If pressure no longer accounts for the gap, split the measured 59.79 ms
materialization interval into local page retirement and remote transfers
before changing their schedule.

## Reproduce the ordinary comparison

Use an eight-chip, single-host v5e and the same Cube555 checkpoint,
generator order and scramble. Set `REFERENCE` to the earlier successful
scale JSON with its paired input digests and sampled paths. Use an empty
output directory and a separate writable trusted compiler cache.

```sh
PYTHONPATH=src:. python -B -m benchmarks.beam_cube555_scale_physical_gate \
  --dataset "$DATASET" --artgor-source "$ARTGOR" --output "$OUT" \
  --chips 8 --beam 1048576 --shards 16 --rings 16 --parents 512 \
  --final-chunk 4096 --s3-peer-batch-size 4 --reuse-frontier \
  --packed-frontier-moves --scramble-seed 20261122 --scramble-depth 20 \
  --warmup-limit 32 --full-layers 4 --deadline-seconds 1600 \
  --paired-reference "$REFERENCE" --paired-frontier-directory "$CAPTURE" \
  --profile-paged-phases
```

To collect the pressure timeline on depth 9, replace
`--profile-paged-phases` with
`--candidate-trace-after-full-layers 3 --candidate-trace-windows 16`.
Require `device_coverage_verified` and `request2_coverage_verified` before
using the per-rank `request2.stage_seconds`. The estimate includes waits
inside each stage. A missing or unfamiliar vote sequence leaves pressure
coverage unverified even if all producer and consumer modules are present.
