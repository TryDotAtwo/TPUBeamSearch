# TPUBeamSearch remote work

Use [GitHub](https://github.com/TryDotAtwo/TPUBeamSearch/tree/codex/tpu-remote-20261226) for code, tests, notebooks and documentation. Run builds, tests and measurements in remote environments. Publish shareable measurement data from those environments directly to [Hugging Face](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results). Do not use a personal computer to store, process or relay project files. Keep credentials, personal data, restricted inputs and raw administration logs private.

The [historical measurements](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/0c6996e1b016081b87a69785be024576a984967f/historical) include public metrics from 304 earlier reports. The [previous archive](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/992b647cc8ba0c8072df69742ec0291fe5419397) contains profiles and numerical captures. The records include interrupted runs and repeated inputs.

## 26 December 2026 migration

[Measured source](https://github.com/TryDotAtwo/TPUBeamSearch/commit/e411a14533af999fb104a301ecb5f81749bcc098) derives from the December 15 pressure checkpoint. The [four result records](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/655c77680beb96bc25087e24eff560f3032797cd/cube555/r8-20261226) cover three finished arms and one interrupted control. Use the ordinary comparison command in [the eight-chip plan](TPU_R8_COMPLETION.md). Set `TPUBS_EXPERIMENTAL_WORD_FEATURES=1` for the measured producer. Set the two flags below before constructing the session.

| Run | TPUBS_EXPERIMENTAL_S3_RANK11 | TPUBS_EXPERIMENTAL_R8_DRAIN | Ready median on depths 6–8, ms |
| --- | ---: | ---: | ---: |
| combined | 1 | 1 | 488.933 |
| s4 | 0 | 1 | 482.895 |
| s3 | 1 | 0 | 467.057 |
| baseline | 0 | 0 | Interrupted for migration |

All three finished arms used the same Cube555 checkpoint on eight v5e chips at global K = 1,048,576. They matched four ordered input digests and eight sampled history paths. The fourth digest covers output depth 8. The diagnostic depth 9 stays outside the timing median. The unmodified control did not finish. The measurements do not establish a speedup over a simultaneous control.

## Staged work at migration

The subsequent commit also preserves aligned paged reads, block retirement, a common score histogram and one-word paged history. These experiments passed focused host checks. At migration they still needed physical verification and were disabled by default. The archived experiment switches are `TPUBS_EXPERIMENTAL_R8_GATHER`, `TPUBS_EXPERIMENTAL_R8_RETIRE`, `TPUBS_EXPERIMENTAL_R8_UNION` and `TPUBS_EXPERIMENTAL_R8_HISTORY`. Keep an exact general implementation and use observed device costs, representation bounds, live ranges and topology for future dispatch decisions.

## Current paged search

The public parent-Q adapter uses logical 150-byte inputs when the Cube555 codec can express the exact orbit mapping arithmetically and the window supports the word reader. Other codecs use the existing decoder. Use `TPUBS_EXPERIMENTAL_WORD_FEATURES=0` to compare the padded reader. Set process switches before constructing a session.

* Paged history uses one 32-bit word if the parent, both ranks, move and validity bit fit. The local parent capacity limit is 2²² for up to four ranks, 2²⁰ for five to eight ranks, with at most 32 moves. Unsupported layouts use three words. `TPUBS_EXPERIMENTAL_R8_HISTORY=0` forces the wide control. At full K = 1,048,576 the logical payload changes from 12 MiB to 4 MiB. The 128-byte peer response stays wide. A nonempty partial rank can transfer its entire allocated capacity.
* Packed surplus responses can fill peer slots directly when the balance intervals and variable-tile exchange support the layout. `TPUBS_EXPERIMENTAL_R8_RETIRE=1` separately enables block retirement when physical slots, move descriptors and 128-row pages fit. The last block can contain fewer pages. Old storage remains live through each required read.
* `TPUBS_EXPERIMENTAL_R8_UNION=1` stages winning score indices on a rank with strictly sorted A/B prefixes. The staging limit uses bank and histogram dimensions. A single shard over its combined raw input limit selects the full per-shard computation on that rank before deduplication. Unsorted prefixes in strict mode still fail.
* The planner considers wider rings at unchanged pitch when they need fewer windows and no more padded scorer rows. For bulk layouts, headroom for a second unpruned wave guides widening inside a selected bank. A manual width only needs the actual reserve. The bank and shard ranking still uses measurements from earlier runs. The layout estimate excludes compiler scratch.

### Reader calibration

Use `choice = session.tune_paged_gather(result.published)` on a live full result from the same session before its next search. For an ordinary scale run, add `--tune-paged-gather` to the [comparison command](TPU_R8_COMPLETION.md#reproduce-the-ordinary-comparison). Leave `TPUBS_EXPERIMENTAL_R8_GATHER` unset to allow calibration. Setting it to `0` fixes word gathers. Setting it to `1` requests aligned reads for supported pages.

The first complete window uses the same physical locator and parent rows for both readers. Calibration checks every decoded label and ring control on device. Only reads are timed in alternating order after compilation and warmup. The aligned reader wins when its slowest sample beats the fastest word gather. Overlap keeps the reference. The decision stays in the prepared session. The report separates calibration time from layer samples and charges it once in projected wall time. Compare synchronized full layers before drawing a throughput conclusion.

### Hosted checks

[The paged search suite](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51947196701) passed 18 tests on [ad982691](https://github.com/TryDotAtwo/TPUBeamSearch/commit/ad982691f5f2f47c87bf8283b8acb4244da78e84), including compact and wide delivery, a partial last block, cross-rank reconstruction, calibration and layout selection. [The pressure suite](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51946205436) passed three tests on [eebff9a6](https://github.com/TryDotAtwo/TPUBeamSearch/commit/eebff9a63c6e1f66049713ab1b49f3288e37e5d4), including the 256/257 raw boundary with a shared Hash128. Both used JAX CPU on hosted Linux. The paged suite exposed eight logical CPU devices. TPU lowering, high-water memory and end-to-end speed remain open on this revision.

### Hosted execution

The [read-only access check](https://github.com/TryDotAtwo/TPUBeamSearch/actions/runs/51946037989) found no configured federation provider or upload credential under the checked names. The workflow accepts a GitHub variable `GCP_WORKLOAD_IDENTITY_PROVIDER` and optional `GCP_SERVICE_ACCOUNT` for Google Cloud. A publisher needs a separately authorized path to the results dataset. No TPU is allocated by the access check. Keep the paired input, competition files and credentials on authorized remote services only.
