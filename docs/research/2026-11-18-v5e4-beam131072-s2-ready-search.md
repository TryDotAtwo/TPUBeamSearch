# Full trained Megaminx search at beam 131,072

## Scope

Two sequential full searches ran on the same reused four-chip TPU v5e-4
Flex-start VM, from the same source and model bundles. Both used the same
20-move Megaminx scramble, beam width 131,072, parent capacity 32,768 per
rank, bank capacity 16,384, two resident shards per rank, parent batch 4,
inference batch 128 and `fp16_precise` scoring. The only search setting changed
was the experimental S2-ready queue count: one versus four.

The source archive SHA-256 is
`0d6e61e41e55b973fa4bd9d6d6294ca81f1132df8bf9fdb8c6257dfaea5eb816`, the
model archive SHA-256 is
`07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4`, and the
graph SHA-256 is
`1780a8368d504fd75f448d25e5bede9adb498b35db6a3251e920bbc8524adfca`.

## Result

Both searches solved at depth 20, returned 32,768 final states per rank, had
no solved-record overflow and passed independent CPU replay. They returned the
same path:

`DL F R BL L FR -FL B U -BL -DL -L -BR -R -FR -F -DR -U -B -D`

The comparator passed: every report field matched except
`experimental_s2_ready_rings`. Whole-process wall times were 206 seconds for
one ready queue and 216 seconds for four. These include compilation and are
single observations, not warmed throughput measurements; they show no speedup
from increasing this queue count in this run.

The comparison receipt records report hashes
`3a9697ed3eb7ad37ab12bd78b73a0dbbf490db48f4c2e13b66884596e502d36e` and
`10daf57a2fb5b7311a167baa58ab4cad8b880880927e0b5a6cf32ef5a356a1e1`.

## Evidence and limits

The compact reports, logs, per-run exit codes, comparator and runner status
are preserved in:

`gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/full-search-beam131072-20261118/`

The runner and comparator SHA-256 values are
`e734aaf3903a913fa6de241ec3ad95748c509fb60128104b1bc6e4135e0750b5` and
`36263c0d16a303d41ed77fa61a9421f7105a5dd4f5af90a1ee6b978a28e0a32d`.
Both search exit codes and the runner exit code are zero; the GCS stage is
`complete`.

This establishes a successful trained search at twice the prior 65,536 beam
width, on four physical v5e chips. It does not establish per-depth identity
against CUDA, full MultiGPUBeamSearch dispatcher parity, physical overlap, or a
performance benefit from the S2-ready queue. That queue is not CUDA's reusable
outer `ring_count` pool; see `docs/research/2026-11-16-tpu-ring-ownership.md`.
