# Full trained Megaminx search at beam 262,144

## Scope

Two sequential full searches ran on the same reused four-chip TPU v5e-4
Flex-start VM, with the same source, model and graph bundles. Both used the
same trained 20-move Megaminx scramble, beam width 262,144, parent capacity
65,536 per rank, bank capacity 16,384, four resident shards per rank,
inference batch 128 and `fp16_precise` scoring. The only search setting that
changed was the experimental S2-ready queue count: one versus four.

The base source archive SHA-256 is
`0d6e61e41e55b973fa4bd9d6d6294ca81f1132df8bf9fdb8c6257dfaea5eb816`; both
runs used the exception-reporting-only `beam_search_api.py` overlay with SHA-256
`350ee86ad263db2ffc86d960b963a8a051754f0f271906e59dc5b26d262093b0`. The
model archive SHA-256 is
`07d89f7bf4c7dc368603a9b3852932046655de0d04253d56c1cd4934080bfeb4`, and the
graph SHA-256 is
`1780a8368d504fd75f448d25e5bede9adb498b35db6a3251e920bbc8524adfca`.

## Result

Both searches solved at depth 20, returned 65,536 final states per rank, had
no solved-record overflow and passed independent CPU replay. The strict
comparator passed: all report fields matched except
`experimental_s2_ready_rings`. Whole-process wall times were 382 seconds for
one ready queue and 388 seconds for four. These include compilation and are
single observations; they show no speedup from increasing this queue count in
this run.

The comparison receipt records report hashes
`8a8c5d7aaf08a68be332eb891a9b09665ba681d43f762b47c6e67f9d9ef900fa` and
`fca3692fd947f5d4ebf89b22552338569aa09ce1808809106cc8b313a46d7c2d`.

## Capacity boundary

An earlier attempt at the same beam with two resident shards per rank was
rejected at depth 5 by the explicit buffer-admission check. It did not report
an HBM overflow. The diagnostic repeat showed rank 2, shard 0 with A/B clean
counts 15,481/14,900 out of 16,384 per bank and no dirty or claimed entries.
The whole-ring batch was 384 and the three incoming batches reserved 1,152,
so the required per-bank reserve was 1,536. Free capacity was 903 in A and
1,484 in B; B was short by 52. The common device error was set on all ranks.
This is fail-closed backpressure at the tested capacity boundary. Four shards
provide sufficient headroom for this workload; two do not under the tested
frontier distribution.

## Evidence and limits

The completed runner and comparator passed with zero exit status. Their
SHA-256 values are
`a936bca3fdc9db8eada79226fad359e31a7ab9144fd5048f6c47c64cbcfd8116` and
`ec8195ce4e89a01db8aae837c63f432acc7b3371b509b5dcf2ed4c5663bcdc59`.
The full reports, logs, per-run exit codes and comparison receipt are in:

`gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/full-search-beam262144-20261118/shards4/`

The two-shard admission diagnostic and logs are in:

`gs://tpubeam-four-464602775770-7d74bf55/flex-s2-ready3-20261117-02/full-search-beam262144-20261118/diagnostic/`

This establishes a successful trained full search at beam 262,144 on four
physical v5e chips, with adequate shard headroom for the observed frontier. It
does not establish per-depth identity against CUDA, full MultiGPUBeamSearch
dispatcher parity, physical overlap, warmed throughput, or a performance
benefit from the S2-ready queue. That queue is not CUDA's reusable outer
`ring_count` pool; see `docs/research/2026-11-16-tpu-ring-ownership.md`.
