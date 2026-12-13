# S4 service during an in-flight TPU peer DMA

## Goal

Add an opt-in TPU-native S4 service window to the whole-ring S3 transaction.
When split peer exchange and local overlap are enabled, start the first remote
DMA, service records that were already S4-ready, then admit this ring's local
S3 records and wait for the DMA before admitting incoming records. Keep the
existing post-S3 S4 service so newly admitted records are still handled in the
same ring. This is independent of the existing independent-pair S4 option.

## Ownership and ordering

- Before the first peer start, S3 owns only its private local/wire plans; the
  peer future owns the wire source, remote destination and DMA semaphores.
- During the future, the S4 callback exclusively owns resident A/B, controls,
  histograms and the completed-job epoch. It does not inspect the wire or the
  pending destination.
- A barrier retains both callback outputs and the peer future. Only after S4
  completes may local S3 admission read/write A/B and controls. Incoming S3
  admission still follows `done` and the normal collective preflight.
- The same threshold captured after reservation governs this ring's S3
  candidate cutoff. S4's own capture reads the unchanged reserved threshold
  slots. Request-2 pressure remains the preceding serialized reservation step.
- Preserve successful pre-S3 S4 commits and their histogram/epoch state if a
  later S3 admission fails; discard only provisional S3 writes. Fold both
  service errors into the rank-wide result. Return post-S3 job descriptors on
  success and pre-S3 descriptors on an S3 failure, matching the existing
  last-transport-epoch diagnostic contract.

## Implementation sequence

1. Add a red abstract-lowering test proving the callback is wired only into
   split-peer plus local-overlap mode, and validate incompatible options.
2. Add a `pre_collect_fn` hook after the first peer `start` and before local
   `pallas_collect`; preserve legacy return shape when the hook is absent.
3. In the ring round, call the existing serial/independent S4 service in that
   window, retain its committed pairs/epoch/error/jobs, then run the normal S3
   collector and existing post-S3 service. Keep error rollback transactionally
   correct.
4. Plumb `experimental_s4_during_peer_dma` through the fixed/model/search/CLI
   APIs; require ring, tiled split-peer transport and local-overlap mode.
5. Run focused tests, TPU lowering, then compare serial versus the option on a
   single v5e-4 lease with realistic multi-pair candidate and pressure cases.
   The option stays experimental until physical result parity and overflow
   behavior pass; lowering alone is not runtime or overlap acceptance.

## Acceptance boundary

Source and abstract lowering establish graph structure only. Physical TPU
comparison must establish counts, frontier/history hashes, solution replay,
pressure/overflow behavior and timings. No CUDA-equivalence or simultaneous
engine activity claim follows from the flag or HLO alone.

## Physical outcome (2026-11-17)

- Four-v5e trace evidence found 74 long peer-start-to-done windows per rank;
  S4 kernels intersected every window. This confirms device-side overlap for
  this component path.
- Collect and pressure fixtures matched. The matched benchmark had identical
  inputs and 27 output fingerprints, but the S4-window variant was 2.2362%
  slower (three measured runs per variant after one warmup).
- Both oversubscribed tied-score probes passed their individual fatal/empty
  final-state assertions. The strict cross-variant comparator failed because
  `hist_active` differs in one array; `hist_a` and `hist_b` and all other array
  fingerprints match. Do not report full internal-state parity until this
  selector transition is justified or the acceptance contract is revised.
- Keep `experimental_s4_during_peer_dma` opt-in and disabled by default.
  This remains component-level evidence, not full MultiGPUBeamSearch parity or
  an end-to-end throughput result.

Detailed metrics and artifact hashes are in
`docs/research/2026-11-17-s4-peer-dma-physical-results.md`.
