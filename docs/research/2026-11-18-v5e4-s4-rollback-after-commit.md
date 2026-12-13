# S4 histogram rows after a post-commit S3 refusal

- Date: 2026-11-18
- TPU: existing v5e-4 Flex node `tpu-s2ready3-20261117-01`, `us-west4-a`
- Runtime: JAX/JAXLIB 0.10.2, libtpu 0.0.42.1, four physical v5e chips

## Probe

The large tied-score pressure fixture used parent capacity 65,536 per rank,
parent batch 16, bank capacity 2,048, beam width 1,024, and 524,288 candidate
slots. The prepared fixture has 18,975 candidates tied at the cutoff.

The wrapper snapshots packed histogram A/B rows, runs the real pre-S3 S4
service, and then injects a common S3 refusal only after a previous S4 service
and a new service commit are both visible. It injects error 1 when the source
rows remain byte-identical and error 2 if they changed. The existing denied
probe requires error 1 on all four ranks, a stopped candidate result, and an
empty final frontier/history.

## Result

The clean-source run passed. Rank 3 reached
`prior=True committed=True rows_unchanged=True inject=True`; the injected error
was propagated through the four-rank refusal path, and all probe assertions
passed. Each rank recorded one pressure update. Compilation took 48.40 s,
execution 1.16 s, and the runner's case wall time was 70 s.

An earlier control run used the saved source without the proposed extra
histogram-row clone and produced the same rollback observation. The clone was
therefore removed to avoid an unneeded full-row copy in this experimental
overlap path. The committed-selector snapshot/restore in
`beam_ring_round.py` remains in place. This result covers one forced refusal
after a real pre-S3 S4 commit on this v5e-4 runtime; it is not full
MultiGPUBeamSearch equivalence, a general proof for every compiler/backend, or
a performance comparison.

## Provenance

The clean run passed the runner's SHA-256 checks for the ring, fixed-depth,
API, fixture and probe sources. The principal hashes are:

| File | SHA-256 |
| --- | --- |
| `src/tpu_beam_search/beam_ring_round.py` | `320c842acdf073ae110070c2467706a528d86a16b9f676fb065c076aff409a5f` |
| `src/tpu_beam_search/beam_fixed_score_depth.py` | `20d3467a7f68991a448da9508ee73a8a5b59213cfbf8cd43d273b772540312cf` |
| `validation/tpu_v5e4_s4_after_commit_rollback_probe.py` | `0c09667c0de1c65509461720485e9fcc4694a573b4b5f140bfbfcac11b01d412` |
| `validation/tpu_v5e4_s4_after_commit_rollback_runner_r10.sh` | `119dd111bf28107ec7d2a2233528a15b8930e5215d487cdcb4d6e12bc2e75125` |
| `report.json` | `c3b2928ca08a797faf23fc9d45c346ca914bb581199a5e516960f97b1be7d528` |
| `run.log` | `0e03d31f87b6ea85ec235474850a8514132d351f4ffa1b96f91871c865129f15` |

Raw artifacts and the exact runner are in
[`test_results/tpu_v5e4_s4_after_commit_rollback_20261118/`](../../test_results/tpu_v5e4_s4_after_commit_rollback_20261118/).
The uploaded run package is at
`gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/s4-peer-dma-after-commit-rollback-20261118-r10/`.
