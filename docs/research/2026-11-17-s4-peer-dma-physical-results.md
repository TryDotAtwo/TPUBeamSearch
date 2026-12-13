# Physical v5e-4 results: S4 inside peer DMA

- Date: 2026-11-17
- Cloud TPU: `v5litepod-4`, four TPU v5e chips, `us-west4-a`
- Run: `codex-flex-261117-a6d2f04c` / `q-codex-flex-261117-a6d2f04c`

## Scope and provenance

This run compared the existing ring S3/S4 path against the opt-in
`experimental_s4_during_peer_dma` path. The source package used the 2026-11-17
upstream refresh, pinned to MultiGPUBeamSearch `f83b5b658358c5df5067f03dfbb970b2e7551e4e`.
The packaged overlay SHA-256 was
`63e3b8477c0cc76d313736a8136e131d2aa4098013091f55d117bc79e91def36`; the TPU
runner SHA-256 was
`be8644df75273622d4f66a4a1a367fefa36098f23e6688b72f4fe9946039e730`.

The four-device reports identify TPU backend JAX/JAXLIB `0.10.2` and libtpu
`0.0.42.1`. All 42 locally downloaded manifest objects passed SHA-256 checks;
the package archive and profiler bundle also matched their recorded hashes.
The profiler bundle SHA-256 is
`2189d73af1bc4e36e9e85c90d25307736a0c459e4b35f07ebb146909504c7e2d`.

## Results

| Fixture | Workload | Result |
| --- | ---: | --- |
| Collect | 262,144 candidate slots per branch; 262,138 replay winners | Both probe runs passed; frontier and history fingerprints match exactly. |
| Pressure | 2,185 equal-score ties; four pressure cases | Both passed; compared event fields match, excluding elapsed time. |
| Oversubscribed tied-score pressure | 524,288 candidate slots; 18,975 tied candidates | Each branch passed its probe assertions, including fatal termination and empty final frontier/history. The strict branch comparator failed on one internal array fingerprint. |
| Matched benchmark | 393,216 candidate slots; 16,384 replay winners; one warmup plus three timed runs | All 27 output fingerprints and all input hashes match. The median with the S4 window was 0.560420 s versus 0.548162 s without it, a 2.2362% slowdown on this workload. |

The denied-case comparator mismatch is precise. Fingerprint index 5, shape
`[4, 1, 128]`, differs; the other 26 fingerprints match. By the report's
`jax.tree.leaves(result)` order and `StreamRoundState` field order, index 5 is
`hist_active`. The histogram contents (`hist_a` and `hist_b`, indices 3 and 4)
are byte-identical. Decoding the selector fingerprint using the source's
two-lane-per-pair packing gives these committed-version lanes for ranks 0–3:

| Branch | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
| --- | --- | --- | --- | --- |
| S4 after S3 | `(1, 0)` | `(1, 0)` | `(1, 0)` | `(1, 1)` |
| S4 during peer DMA | `(0, 0)` | `(1, 0)` | `(0, 0)` | `(1, 1)` |

Thus the exact mismatch is the active-version bit in lane 0 on ranks 0 and 2.
It is consistent with an internal selector-parity change at the fatal boundary;
it is not strict bit-for-bit state parity. The fixture itself describes its
scope as oversubscribed tied-score pressure, not proof of one specific internal
denial branch. Keep the comparator result as a failure until the selector
transition is separately justified or the acceptance contract is revised.

## Physical overlap evidence

The captured TPU trace contains peer start/done markers for all four chips.
For each chip, 74 long `beam_split_peer_start.12` to
`beam_split_peer_done.12` windows were found, and every such window intersected
S4 kernels. Their median durations were 776.545, 776.564, 776.655, and
777.852 microseconds for trace PIDs 3, 9, 15, and 21; the largest observed
window was 1,359.559 microseconds. These are trace-window measurements, not a
claim of end-to-end speedup. The source starts an asynchronous Pallas
`make_async_remote_copy` before the resident S4 callback and waits for the peer
future afterward.

This establishes that S4 device kernels ran while the asynchronous peer-copy
future was outstanding on all four v5e ranks. The matched benchmark nevertheless
ran 2.24% slower with the option enabled. `experimental_s4_during_peer_dma`
therefore remains opt-in and disabled by default. These probes establish
four-rank component behavior only; they do not establish full CUDA/MultiGPUBeamSearch
equivalence or end-to-end beam-search throughput.

## Cloud funding and resource semantics

The [TPU Builders award email](https://mail.google.com/mail/u/0/#inbox/FMfcgzQjgzlQGHJGdXfmjpWTMdQSmBrR)
states that `$1,000` of Google Cloud credit was applied for 365 days beginning
2026-11-16. This is the award amount, not a live billing-balance check. The
series limit authorized in chat is `$130`;
the run manifest's conservative TPU-only planning estimate is `$105.63` and is
not an invoice or a total-charge guarantee.

The [TPU Builders Getting Started Guide](https://docs.google.com/document/d/1u2W79sxupb1Nm53zONbsnjyHzwcjuu-76urThl-MhRs)
describes a shared Flex-start capacity pool. Google's current [Cloud TPU
Flex-start documentation](https://docs.cloud.google.com/tpu/docs/request-using-flex-start)
says v5e Flex-start uses queued resources in `us-west4-a`, can run for up to
seven days after allocation, and is deleted after the requested run duration;
deleting the queued resource also releases its quota. Flex-start cannot be
paused and resumed as the same VM. This run used one node for the full suite
and profile rather than recreating a node for each fixture.

After artifact verification, the queued resource was deleted. Fresh Cloud TPU
`describe` requests returned `NOT_FOUND` for both the queue and node, so this
Flex-start lease is no longer active.

## Artifacts

- Raw reports, checksum manifest, and profiler bundle:
  `test_results/v5e4-flex-a6d2f04c/`
- Frozen package metadata: `test_results/v5e4-flex-package-a6d2f04c.json`
- Frozen comparator: `validation/compare_v5e4_s4_peer_dma.py`
- Probe: `validation/tpu_v5e4_s4_peer_dma_probe.py`

## Local follow-up after the physical run

The `hist_active` difference was traced to the common-error branch in
`src/tpu_beam_search/beam_ring_round.py`: it returned the pre-S3 S4 result even
when S3 admission failed. The pre-S3 S4 service and speculative next-ring S2
work are now discarded on a common error; the state after collective
reservation remains private and is returned with the fatal flag.

`tests/test_beam_ring_round.py::test_s4_during_peer_dma_rolls_back_private_state_when_s3_fails`
failed before the change on the mutated histogram selector and passes afterward.
This is a CPU regression of the rollback branch with stubbed stage services; it
does not exercise TPU DMA. The physical receipt, mismatch and timing above all
belong to the pre-fix source. A strict four-chip rerun remains required before
the experimental option can be considered for enabling.

