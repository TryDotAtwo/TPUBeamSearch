# Three-depth CUDA/Pallas comparison

The initial CUDA reference was the checked archive at
`df696b736099330a83e5c2802a7e9bb959cdf3ff`. During this comparison upstream
`main` advanced to `4fad51d7a9dfccb5938ca1a1249f3d6e2b95f494`. New adapters
were built from its checked archive with the default Stream 4 path; on the
same inputs they exactly reproduced all three CUDA stages and the four virtual
rank routing cases. The new `BEAM_EXPERIMENTAL_DIRTY_MERGE` was disabled. The
fixture and `latest-4fad51/latest-head-parity.json` record the respective
archives, sources, adapters and binary hashes. A newer upstream revision must
be checked again before extending that statement.

The adapters run unchanged native CUDA Stream 2, Stream 3, Stream 4, final
selection and final materialization on one RTX 3070 Laptop GPU. A host driver
passes records between these stages; it assigns the first and second batches
to A and B for the CUDA union and explicitly carries the selected frontier to
the next depth. This does not run the CUDA dispatcher, its asynchronous overlap,
NCCL, or the complete MultiGPUBeamSearch executable.

The fixture has 120 logical bytes in 128-byte state storage, two permutations,
eight initial parents, two parent batches per depth and a beam width of six.
Scores are fixed and identical on both sides, so the comparison does not cover
model inference or FP16/BF16 numerical differences. It runs three consecutive
depths with 16, 12 and 12 actual child hashes. There are duplicate hashes
between A and B and a cutoff through an equal-score group in depths 2 and 3.
No request-2 pressure or overflow is induced in this small corpus.

On the TPU-code side, `pallas-replay-resident.json` records a CPU-interpreted
Pallas run. All 40 hashes match CUDA, as do the complete deduplicated logical
unions, cutoffs, selected parent/route records, generated frontier bytes and
replayed histories at every depth. The physical A/B placement need not be the
same: the comparison checks the union and its winning metadata. All private
candidate, materialization, response and history error flags are clear.

`cuda-pallas-routing.json` adds 24 comparisons: two batches across three
depths for each of four virtual source-rank values. The native four-owner
Stream 3 kernel and the CPU-interpreted Pallas routing/split agree on every
local and remote record, owner-grouped order, count and offset. This is still
one GPU and one CPU: rank values are replayed serially, with no actual
cross-device transfer, semaphore, remote DMA, or TPU execution.

Evidence: `test_results/cuda-multidepth-20261115/fixture.json`,
`pallas-replay-resident.json`, `cuda-pallas-routing.json`, and
`latest-4fad51/latest-head-parity.json` in the same directory. The latter
receipts bind the fixture SHA-256 and the relevant Pallas source hashes.
Individual CUDA input/response files are also checksummed.

The capture is produced by `validation/cuda_multidepth/capture.py` after
`build.cmd` and `build_final.cmd`; routing uses `build_route.cmd` and
`compare_routing.py`; the one-rank depth replay uses `replay_pallas.py`.
The new-source rebuild uses `build_latest.cmd` and `compare_latest.py`.
These scripts refuse to replace their existing evidence files. They require
the pinned source archive, a CUDA compiler, an NVIDIA GPU and JAX CPU support.

The physical four-v5e pressure and first-stop checks are separate receipts
described in `2026-11-15-upstream-tpu-parity-review.md`. None of the results
above is a four-rank end-to-end CUDA-versus-TPU comparison or a performance
acceptance test. Large-beam HBM limits, model ranking differences, complete
multi-rank history and real communication still require their own tests.

The local logical-union, pressure, hash, source-routing and native-artifact
regression selection finished with 55 passed and one skipped; the skipped
standalone C++ routing oracle was not configured. The first attempt placed
pytest temporary files in the Windows sandbox Temp directory, where output-file
renames were denied; all nine resulting CLI failures disappeared when the
same selection was rerun with a fresh temporary directory inside the project.
The separate CUDA/Pallas virtual-rank routing comparison described above did
execute successfully.
