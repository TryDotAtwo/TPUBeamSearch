# Grouped final-parent DMA probe

The current correctness path `pallas_materialize_final` validates a request
batch, then performs a parent load, wait, permutation and response store for
each request. The parent arena is kept in HBM and each output record owns a
separate position. Its source-rank requests already carry the parent index,
move and return destination.

The isolated probe groups eight requests in one Pallas program. It keeps the
parent arena live, starts one DMA into each private VMEM slot, waits on each
slot's own semaphore before reading it, and completes each independent output
store before the slots can be reused. Padding and any batch with validation
errors yield zero response records. It uses the same pre-DMA request checks as
the current path and does not alter production scheduling or publication.

The comparison will use identical requests on four physical v5e chips and
compare every output byte and error with the existing path and a separate
host oracle. It covers repeated and out-of-order parents, moves, partial and
empty batches, invalid high parent words and logical bounds. A warmed,
synchronized component benchmark may identify whether grouping is useful on
the selected workload; it is not a full-search throughput claim, a DMA-engine
occupancy measurement, or evidence of CUDA dispatcher parity.

## Observed on four v5e chips

The source-pinned run used 512 requests and 4,096 allocated parents per rank.
The current kernel and the eight-request prototype matched each other and an
independent NumPy oracle for every wire byte and reported error in four cases:
full, asymmetric/empty, invalid, and boundary requests. The source archive,
remote source-check log, runtime and downloaded results are checked by
`validation/verify_v5e4_grouped_dma.py`.

After one warmup, seven synchronized component timings had medians of
0.496810 ms for the existing path and 0.522770 ms for grouping by eight.
This workload does not show an improvement; the prototype is not integrated
into the search. These numbers do not measure complete-search throughput or
prove overlap of actual DMA engines.
