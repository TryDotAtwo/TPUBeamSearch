# Prepared v5e-4 validation suite

No TPU resource is created by this plan. The current approved total series
limit is $10. Before any next launch, reconcile the remaining allowance and
obtain a higher limit if necessary. The most recent conservative TPU-only
catalog estimate for all six previous runs is $9.834843; actual billing and
credit application are not established. The Dallas v5e Spot catalog snapshot
at `test_results/v5e4-depth-20261114/tpu-catalog-us-south1.json` showed
$0.791572 per chip-hour ($3.166288 per four-chip-hour) on 2026-11-14. Prices
must be refreshed before a new request. The existing estimate excludes small
storage/task charges and taxes.

The prepared workload uses one v5e-4 instance for all stages, installs the
runtime once, and executes each stage in a separate process. A process crash,
including a native compiler abort, does not skip subsequent stages:

1. Scalar child scoring loaded from a native BF16 artifact with
   `inference_batch=128`: 32,640 candidate slots, beam 16,320, including a
   short final inference group; replay every returned frontier row and compare
   score keys to an independent oracle. This would be the first physical check
   of bounded scoring and the new BF16 loader.
2. Collection: 8,192 candidate slots at the first depth, four source ranks,
   an extra depth after the first hit and independent replay of every result.
3. Eight isolated K2 probes: the original and tiled projection, original
   immediate/suffix composition and merge, the original K2-only and K1+K2
   scans, and the two loop/tiled scans at radius three (15 suffixes). These
   pinpoint compiler stages; isolated probes are not full-search acceptance.
4. Two separate complete model-search cases, K2-only and K1+K2 with the
   experimental loop/tiled implementation: 1,024 parents on each rank, 8,192
   immediate candidates, 15 suffixes and a 4,096-wide beam. A host oracle has
   checked the fixtures and the device result must replay to the goal. These
   are prepared tests, not evidence that TPU compilation or execution passed.
5. Reflection: original and reflected two-depth searches from one root,
   each with a unique known path and independent replay in both frames. This
   small semantic check complements the large cases above; it is not a
   large-frontier performance or stress test.
6. Two native folded-input LayerNorm cases, one per-move and one scalar head:
   1,024 live parents per rank and 8,192 distinct children apiece. Each compares
   all score keys with an independent NumPy oracle, then replays every row of a
   complete one-depth frontier and compares the full candidate set. The
   synthetic score gate allows an absolute difference of 128/1024 score units
   and requires at least 96 of the same best 128 candidates. The scalar case
   scores children with the native +3 offset; the per-move case scores parents.
   Both fixtures and score comparisons ran on CPU; neither has run on TPU.
7. Native unnormalized Hamming: 4,096 parents per rank, 32,768 distinct
   candidates, beam 16,384 and bounded inference groups of 128 parents. The
   one-depth result must replay all 16,384 unique rows and have exactly the
   independently computed best-score multiset. The fixture artifact is
   byte-for-byte identical to the pinned MultiGPU exporter output. CPU scores
   match all 32,768 expected keys; the physical case has not run.
8. Wide-state Hamming: 150 distinct labels, 30 synthetic permutations crossing
   the 128-byte boundary, 4,096 parents per rank, 491,520 distinct candidate
   slots and beam 16,384. All output rows must replay and their score multiset
   must equal an independent Hamming oracle. It is a synthetic geometry/search
   stress case, not acceptance of Cube555's trained model families or graph.
   The full fixture and oracle were prepared on CPU; it has not run on TPU.
9. Wide-state synthetic ResMLP: the same four ranks, 4,096 parents per rank,
   491,520 unique candidate slots and beam 16,384. Its model uses the Cube555
   embedding, LayerNorm, residual and 30-output structure with deliberately
   simple weights whose score keys follow an exact independent parity formula.
   A physical run must first match 3,840 probe scores, then replay every output
   and match the global top-score multiset. The full fixture was prepared on
   CPU; it is not a trained checkpoint, the real graph, or a TPU result. The
   fixture is now exported by the pinned upstream Cube555 exporter and loaded
   through the portable converter. The suite checks its graph binding and each
   converted tensor against the exact fixture before using it.

`validation/tpu_v5e4_suite.py` saves per-case logs and reports, checks the
reported result as well as the process return code, and writes partial suite
status atomically. Each of the two search stages has a 600-second timeout;
each K2 stage has a 75-second timeout. K2 probe artifacts are copied to the
top-level result directory so that the prior upload supervisor can synchronize
them. Each of the two additional complete-search cases also has a 600-second
timeout. The reflection search also has a 600-second timeout. Each native
LayerNorm case and the Hamming case have a 900-second timeout. Both wide-state
cases have a 1,200-second timeout each. The 18 timeouts
sum to 145 minutes, before installation, startup and cleanup. A test checks
that a timed-out subprocess is actually terminated.

`validation/tpu_v5e4_suite_runner.sh` verifies the source manifest, installs
the pinned runtime and runs the suite. The new archive is
`.local/tpubeam-v5e4-suite-wide-state-v4-20261114.tar.gz`, SHA-256
`1fb35ec6c7f0ea0afd8f0541a2f8da41fb76a7a483fb7108eed8af5dad7c4256`.
Its 133 source digests and runner digest are recorded in
`test_results/v5e4-suite-wide-state-package-v4-20261114.json` and independently
verified by `test_results/v5e4-suite-wide-state-package-v4-check-20261114.json`.
The eighteen-case `test_results/v5e4-suite-wide-state-preparation-v4-20261114/suite.json`
is plan-only. The older Hamming archive is a historical snapshot. Make a new
archive and receipt whenever packaged source or the runner changes.
The runner forwards arguments to the suite, so `--only wide_state cube555_mlp`
selects the two large cases on one installed instance. Its 40-minute combined
case-timeout plan is `test_results/v5e4-suite-large-priority-preparation-20261114/suite.json`;
it excludes startup, installation, synchronization and teardown. Runner argument
forwarding and this priority plan have not been executed on a physical VM.

The current package after connecting the portable Cube555 loader is
`.local/tpubeam-v5e4-suite-wide-state-v5-20261114.tar.gz`, SHA-256
`8678d1225480b73e65088c03f0a9882a284dcd52e8b3845e2c3b9c60ab5d87ec`.
Its 137 files, including the synthetic converted model, match the worktree in
`test_results/v5e4-suite-wide-state-package-v5-check-20261114.json`. Current
full and two-priority-case plans use the `-v5-20261114` suffix. The limits,
budget conditions and lack of physical execution above remain unchanged.

For a possible $15 total-series cap, one conservative planning example is a
40-minute request-to-delete deadline with local, VM-side and independent
Cloud Tasks guards, plus five minutes of deletion allowance. At the recorded
Dallas catalog rate, 45 minutes of four-chip TPU time adds about $2.375, for
about $12.21 TPU-only across the series. That older example covered fewer
cases and is not a sufficient deadline for the expanded suite. Even a $15
total-series cap would leave under 98 minutes at the recorded rate after the
conservative previous-run estimate, less than the 145 minutes of case
timeouts alone. This is a
planning estimate, not a guaranteed bill: prices, provisioning, deletion
latency, taxes and other charges remain variable. Recalculate at launch, stage the archive and both
remote safeguards before requesting the node, sync results continuously, and
delete the node and queue after completion or at the earliest deadline.
Prior guards and receipts are in `test_results/v5e4-touch2-20261114/`.

## Prepared trained-model precision follow-up

`validation/tpu_v5e4_megaminx_wide_precision.py` compares 98,304 scores from
4,096 replayed Megaminx parents on four physical v5e chips against recorded
native CUDA FP16/BF16 and JAX CPU BF16 results. It checks fixture hashes and
paths before running and records numerical drift without calling it search
acceptance. The separate package is
`.local/tpubeam-v5e4-megaminx-wide-precision-v2-20261114.tar.gz`, with manifest
`test_results/v5e4-megaminx-wide-precision-package-v2-20261114.json` and
independent verification receipt ending `-v2-check-20261114.json`.

This package is **not** included in the suite runner above. If scheduled on the
same reused node, stage it separately, recalculate the full deadline/cost with
enough time for its TPU compilation, and preserve its results independently.
The earlier 40-minute example covers the prior suite only and does not prove
that this additional workload fits its allowance. No physical result exists yet.

## Historical v6 suite: synthetic Transformer and ResMLP ensemble

The v6 package supersedes v5 and adds `cube555_ensemble`. The pinned upstream
exporter produced both synthetic member bundles; the portable loaders validate
their graph, ordered moves, source and artifact hashes. A Transformer plus
ResMLP with coefficients 0.5 and 0.5 scores four times 4,096 parents with 30
moves. The planned physical gate checks 3,840 score keys, then replays all
16,384 selected states from 491,520 unique candidates and compares their score
multiset to an independent exact formula. These are synthetic weights and a
random graph; they are not a trained Cube555 result. Full preparation is in
`test_results/v5e4-cube555-ensemble-preparation-20261114.json`.

The archive `.local/tpubeam-v5e4-suite-ensemble-v6-20261114.tar.gz` has
SHA-256 `3dee053117003a48b72db4d34a3f5e3f487c2ef7484b1a6c7e05245152944eac`.
Its 144 source files and runner were checked against the worktree in
`test_results/v5e4-suite-ensemble-package-v6-check-20261114.json`. The full
19-case plan `test_results/v5e4-suite-ensemble-preparation-v6-20261114/suite.json`
has 165 minutes of case timeouts before startup, installation and cleanup.
`--only wide_state cube555_ensemble` selects the two large cases on one reused
instance; their combined case timeouts are 40 minutes, also excluding setup and
cleanup. Its plan is
`test_results/v5e4-suite-large-priority-ensemble-preparation-v6-20261114/suite.json`.
Neither plan has run on a TPU. Rebuild and reverify the package if any included
source changes, and recalculate the deadline and cost before provisioning.

The existing $10 total-series cap does not fund a useful new launch under the
conservative estimate of $9.834843 TPU-only already used. This is not a billed
cost or credit reconciliation; other charges could increase the total. The
earlier $15 planning example is hypothetical, not an authorization.

## Current v7 suite: two resident shards on each rank

The suite's large `cube555_ensemble` case now requests two resident shards per
rank, and its acceptance gate rejects a receipt that does not report exactly
two. The four ranks still expand 491,520 synthetic unique candidate slots and
must replay 16,384 output rows against the same independent score oracle. The
new preparation receipt is
`test_results/v5e4-cube555-ensemble-multishard-preparation-20261114.json`.
Preparation does not execute any depth. In particular, no full two-shard
search has yet passed on CPU or TPU. The prior v6 archive does not contain the
current API or this updated case and is a historical source snapshot.

The v7 archive `.local/tpubeam-v5e4-suite-multishard-v7-20261114.tar.gz` has
SHA-256 `668aa64150ca91e8e85757276095a7db31a8a74c5c41d431fb137bd1865ed6f3`.
Its 144 source files and runner match the worktree according to
`test_results/v5e4-suite-multishard-package-v7-check-20261114.json`. The full
19-case plan is `test_results/v5e4-suite-multishard-preparation-v7-20261114/suite.json`;
the `--only wide_state cube555_ensemble` plan is
`test_results/v5e4-suite-multishard-priority-preparation-v7-20261114/suite.json`.
Their total case timeouts remain 165 and 40 minutes, respectively, before
setup and teardown. Neither plan has been executed on TPU.

For the ensemble case, two 16,384-slot A/B banks per shard occupy 2 MiB of
resident metadata per rank; the two histogram publication versions occupy
9,834,496 bytes per rank for 307,328 padded bins. This subtotal excludes all
sort scratch, model inference, frontier/history, exchanges and compiler or
runtime memory. It is not a TPU memory-fit estimate. The approved budget is
unchanged; refresh resource, price and cost evidence before any future launch.
