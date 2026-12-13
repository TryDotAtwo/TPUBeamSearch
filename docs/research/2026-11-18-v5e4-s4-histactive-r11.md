# R11 strict S4 selector parity rerun

- Date: 2026-11-18
- Hardware: four-chip v5e-4 Flex-start, `us-west4-a`
- Node: `tpu-s2ready3-20261117-01`
- Runtime: JAX/JAXLIB 0.10.2, libtpu 0.0.42.1
- Result: **strict comparison failed**

## Workload and checks

R11 reran pressure-off/on and the oversubscribed denied fixture with
`experimental_s4_during_peer_dma` off/on, using the same TPU node. The denied
case held 524,288 candidate slots and 18,975 candidates tied at the cutoff.
Both mode-specific runners exited successfully, each rank recorded three
pressure updates, and both final frontiers were empty. The strict comparison
failed only on `all_array_fingerprints` for the denied case.

The output contains 27 array fingerprints. The `hist_active` fingerprint
(shape `[4,1,128]`) differs; all other 26 fingerprints match, including both
histogram banks. Decoding the first selector pair from the fingerprints gives:

| Rank | S4 outside peer DMA | S4 during peer DMA |
| ---: | ---: | ---: |
| 0 | `(1,0)` | `(0,0)` |
| 1 | `(1,0)` | `(1,0)` |
| 2 | `(1,0)` | `(0,0)` |
| 3 | `(1,1)` | `(1,1)` |

Thus lane 0 differs on ranks 0 and 2. This refutes the earlier inference that
the R10 post-commit rollback probe established selector rollback: R10 checked
the A/B histogram rows, not `hist_active`.

## Interpretation and next evidence

The root cause is unresolved. The current `beam_ring_round.py` snapshots the
packed histogram selector after reservation and conditionally restores it on
rejection. R12 adds diagnostic output for the saved selector, the value before
restore, and the restore flag. It has not been run yet. No production fix is
accepted from the R11 result; S4-during-peer-DMA remains disabled by default.

The local regression in `tests/test_beam_ring_round.py` now calls the production
`_pack_histogram_versions` and `_pack_ring_histograms` through the Pallas
interpreter with race detection. It still mocks reservation, S4, collection
and transport, so it checks software branch selection and actual selector
packing but cannot reproduce Pallas HBM aliasing or TPU scheduling. Its focused
local run passed both the post-collection refusal and reservation-refusal
cases. R11's physical comparison still controls the selector-restoration
claim. The Python tuple layout maps the appended restore flag to index 4
without `work_fn` and index 5 with it; R12's captured flag is needed to
establish which value the compiled TPU branch actually observes.

## Raw evidence

Local artifacts are in
[`test_results/tpu_v5e4_s4_rollback_pressure_20261118_r11/`](../../test_results/tpu_v5e4_s4_rollback_pressure_20261118_r11/).
The exact runner, comparator and launch wrapper are:

- `validation/tpu_v5e4_s4_rollback_pressure_runner_r11.sh`
- `validation/compare_v5e4_s4_rollback_pressure_r11.py`
- `validation/launch_v5e4_s4_rollback_pressure_r11.py`

The GCS output prefix is
`gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/s4-peer-dma-rollback-pressure-20261118-r11/outputs/`.

R11 used source `beam_ring_round.py` SHA-256
`320c842acdf073ae110070c2467706a528d86a16b9f676fb065c076aff409a5f`.
It is a four-chip physical selector comparison, not full CUDA dispatcher or
whole-search parity.

## R12 preparation and spend boundary

The R12 diagnostic has **not** run on TPU. A deterministic source overlay was
built locally from the R11 report's 143 pinned paths; every local path matched
its R11 SHA-256. The prior `a6d2f04c` archive is unsuitable for reusing this
diagnostic: six of those files differ from R11, including `beam_ring_round.py`
and the S2 pressure probe. The new overlay is
`test_results/tpu_v5e4_s4_histactive_diag_20261118_r12/r12-source-overlay.tar.gz`
with SHA-256
`61100427f3c80bc014fdabf9d506b97d929326690980e77d3e0cc7a4e1c60c63`; all 148
entries in its `SHA256SUMS` were checked. The saved/raw selector lanes and
restore flag are included in the generated R12 diagnostic source.

The live Cloud read on 2026-11-18 found no TPU VMs in `us-central1-a`,
`us-south1-a`, or `us-west4-a`. Exact queued-resource describe reports
`SUSPENDED`, `maxRunDuration` of 36,000 seconds and node
`terminationTimestamp` `2026-11-18T04:07:33.748699080Z`; the queue was created
at `2026-11-17T18:07:02.605342921Z`. The associated `tpu-vm list` is empty.
The node therefore reached its full ten-hour maximum run. At Google's listed
us-west4 Flex-start price of `$0.60` per chip-hour, that is approximately
`$24.00` for four TPU chips, before ancillary charges. The previous run
manifest's TPU-only series estimate was `$105.63`, so the rate-based total is
about `$129.63` of the `$130` ceiling before storage, VM, network, or task
charges. This is not an invoice; actual billing and credit attribution remain
unverified. There is no safe margin for another v5e-4 run, so the R12 overlay
has not been uploaded or launched. Google lists TPU prices per chip-hour and
says charges accrue while the node is READY:
[Cloud TPU pricing](https://cloud.google.com/tpu/pricing).

The preserved `validation/launch_v5e4_s4_histactive_diag_r12.py` wrapper is
also stale: it hardcodes the deleted node name and the previous VM work path.
The source archive is locally hash-verified, but it is not a ready-to-run
package for a fresh Spot VM. A future single-instance session must stage that
exact overlay and environment once, then reuse the same v5e-4 through R12,
the isolated fix, and the strict refusal/pressure rerun.

To resume physical debugging, first reconcile the actual billing export or
increase the authorized series ceiling. The next physical run should reuse one
Spot v5e-4 for R12, the resulting fix, and the strict pressure/refusal rerun;
the R11 comparator must then be updated to the exact fixed-source hash.
