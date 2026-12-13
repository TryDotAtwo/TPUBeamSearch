# Full trained Megaminx search at beam 65,536

## Scope

Two separate full searches ran on the same four-chip v5e-4 TPU VM from the
same source and model bundles. They used the same 20-move Megaminx scramble,
beam width 65,536, two resident shards per rank, bank capacity 8,192, parent
batch 4, inference batch 128, and fp16_precise scoring. The only search
setting changed between runs was the experimental S2-ready queue count: one
versus four.

The Flex-start instance was reused; no TPU was recreated between these runs.
The source archive SHA-256 is
0d6e61e41e55b973fa4bd9d6d6294ca81f1132df8bf9fdb8c6257dfaea5eb816, the
model archive SHA-256 is
07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4, and the
graph SHA-256 is
1780a8368d504fd75f448d25e5bede9adb498b35db6a3251e920bbc8524adfca.

## Result

Both configurations solved at depth 20, returned 16,384 final states per
rank, reported no solved-record overflow, and passed independent CPU replay of
the solution. They returned the same path:

DL F R BL L FR -FL B U -BL -DL -L -BR -R -FR -F -DR -U -B -D

The comparator passed. Every report field matched except
experimental_s2_ready_rings. Run wall times were 150 seconds for one queue
and 155 seconds for four queues. These are single end-to-end measurements,
including compilation; they are not a warmed throughput comparison and do not
show a speedup.

The comparison receipt records report hashes
33f411b8b170b3ebd9bf3228d4827aba645ff0cccee90c05543f4ed764bab440 and
af7633343d1adbe41ce053134c5670ff602504973090bced8be685d33dc754cb.

## Evidence and limits

The compact reports, logs, per-run exit codes and comparison receipt are
preserved in:

gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/full-search-beam65536-20261118/

The runner and comparator SHA-256 values are
2ef125469b03b49fa7cf9a06c77521e09a83b9a7575ed87f1d9ffe30301418b2 and
7225823d839865c8b446d5ce382d2c6746b851cf51570670fb669a1574616861.
The GCS runner status is complete, and both searches and the comparator
exited zero.

This establishes a successful trained 20-move search at four times the
previous beam width, with equal search outputs for the two S2-ready queue
settings. It does not establish per-depth identity against CUDA, full
MultiGPUBeamSearch dispatcher parity, or physical overlap between peer
transport and S2 work. The S2-ready count is not the CUDA outer ring_count;
see docs/research/2026-11-16-tpu-ring-ownership.md.

