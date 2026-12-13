# TPU port: four-device depth integration

The goal is the MultiGPUBeamSearch port, not just a pressure microbenchmark.
The earlier local reference was CUDA commit
`0eafb19369262a7d254058a0b4839bea7dfa3334`; on 2026-11-14 the remote head
was fetched as `c6d2d92b1f6c60ef75f0103e28271495be4c4c0c`. See the subsequent
`2026-11-14-current-multigpu-reference.md` audit. The 2026-11-13 four-chip run
established S3/collector/S4/S5 and overflow behavior, not a complete depth.

The next implementation connects the existing bounded fixed-score candidate
round to a serialized depth: every rank follows the same static batch schedule,
derives live parent counts on device, completes the existing collectives,
drains both dirty sibling buffers with S4, and then calls the existing exact
final selection/materialization. The old frontier remains live until the
separate publication boundary accepts the private frontier and history. Input
count overflow must become a common fatal error before admission. This first
caller is an integration baseline, with fixed score keys, bounded 128-lane S3,
one host and existing sort-capacity limits; it does not claim full-port parity.

Validate first with a CPU interpreter against independently replayed parents,
moves, duplicates and history, then with four physical v5e devices on one Spot
VM. The VM must be reused for its associated tests, and all runs, installation
and idle time remain within the previously authorized $10 series budget.
Preserve device identity, compiler/runtime, source hashes, inputs and results.
After fixed-score depth integration, the full goal still includes actual model
scores, multi-depth/solution replay, K1/K2 and source-equivalent modes, scalable
memory/communication, and a real end-to-end comparison against the current
CUDA implementation.
