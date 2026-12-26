# TPUBeamSearch acceptance by profile

The [public entry](../src/tpu_beam_search/beam_permutation_search.py) is
`prepare_permutation_search(...).search(start)`. It requires a single-host
JAX mesh with one axis named `core`. The rows below refer to specific
fixtures and builds recorded in the [port ledger](TPU_PORT_LEDGER.md).
One, two, four and eight local ranks have distinct coverage. No multi-host
search, CNOT backend or general combination of the rows is certified here.

## Scoring and search

| Mode | Evidence | Scope |
| --- | --- | --- |
| Scalar, folded BatchNorm | [1 v5e](TPU_PORT_LEDGER.md?plain=1#L9623) | A fitted toy model produced exact keys and two byte-exact solutions with explicit buffers and caller-expanded children. |
| Public `score_mode="scalar_children"` | [CPU](TPU_PORT_LEDGER.md?plain=1#L10223) | The adapter expands moves, accepts one scalar per child and restores the Q tile. Folded BN gave keys `[6,5,3,15]`, exact top two on both layers and both replay paths. Physical acceptance of this adapter is open. |
| Parent Q, direct goal | [4 v5e](TPU_PORT_LEDGER.md?plain=1#L9446) | One public Cube555 ResMLPQ session, K=1,000, solved row 40 then row 36 in four and two moves. CPU replay checked all 1,000 and 30 final backpointers. |
| Hamming, dense K1 | [2 v5e](TPU_PORT_LEDGER.md?plain=1#L8959) and [4 v5e](TPU_PORT_LEDGER.md?plain=1#L9436) | Two ranks published two layers and replayed six solutions. Four ranks reused one session across two starts with cross-rank history and six three-move paths per start. Both used radius one and a total budget of three. |
| Trained Q, dense K1 | [4 v5e](TPU_PORT_LEDGER.md?plain=1#L9299) | Cube555 row 40, radius two, four total moves. All six paths with two forward and two suffix moves reached the 150-byte goal. |
| Explicit K2 then K1 | [2 v5e](TPU_PORT_LEDGER.md?plain=1#L9252) | Rank 1 hit, both ranks stopped and `(3,2,1,0)` replayed over 160 storage bytes. This uses the low-level `max_depth` entry with a K2 table. Public `max_steps` supports immediate goals and K1 only. |
| Compact history and exact pressure | [8 v5e](REMOTE_WORKFLOW.md#exact-threshold-from-staged-winners) | Trained K=1,048,576. Four request-2 events in the diagnostic depth. All 5,690,049 ordered parent and route links matched the histogram control. Full input bytes and sampled cross-rank replay agreed. |
| Paged Cube555, packed96 | [8 v5e](TPU_PORT_LEDGER.md?plain=1#L9629) | Full history and bytes checked for a 100M → 100M layer. The [521,142,272 → 521,142,272 run](TPU_PORT_LEDGER.md?plain=1#L11481) checked one sampled eight-link path. It establishes a working width for that build only. |

With [public K1](../README.md?plain=1#L343) the effective radius is
`min(touch_bfs_radius, max_steps - 1)`. Positive radius supports at most 32
moves and requires the full inverse tree to fit the configured entry limit.

## Termination, retry and publication

| Contract | Evidence | Observed outcome |
| --- | --- | --- |
| Legacy `solution_mode=None` | [2 and 4 v5e](TPU_PORT_LEDGER.md?plain=1#L9248) | `stop_on_found` retains its ring policy and can return several paths. Full-budget collection remains available. |
| Explicit `first` | [CPU tests](../tests/test_beam_permutation_search.py?plain=1#L357) and [2 TPU ranks](../benchmarks/beam_cube555_trained_quality_panel.py) | Single-rank K1 replay chose the shorter path. A two-rank driver test injected competing drained hits, selected the remote lower parent and returned no rejected path on fatal or raw overflow. Multi-rank mode drains the hit depth before choosing one winner. The two-TPU panel returned one replayed result per start. It did not instrument competing raw hits. |
| Explicit `collect` | [2 v5e](TPU_PORT_LEDGER.md?plain=1#L10105) | One Hamming/K1 session returned two paths at `collection_window` and three at `collection_capacity`, including a remote hit. Both runs retained the preceding layer and freed every slot. Raw overflow and the unique path limit are separate conditions. |
| Late fatal with solved hits | [4 v5e](TPU_PORT_LEDGER.md?plain=1#L4193) | 6,144 incoming against a 6,143 limit preserved an earlier hit and discarded the fatal-ring hit. No final publication occurred. These are diagnostic hit markers. |
| Request 2, overflow and retry | [4 v5e](TPU_PORT_LEDGER.md?plain=1#L9628) and [8 v5e](../benchmarks/beam_owned_pressure_physical_gate.py) | On eight chips, four active and four empty sources shared the collective schedule. Exact A/B cutoff 2 preceded rejection at 384 > 383. Both sibling snapshots and previous publication survived. Retry at 383 completed all 18 rings and published parent 2053 from sources 1 and 3 via owner 2 to destinations 0 and 4. |
| Paged recovery after donation | [CPU](TPU_PORT_LEDGER.md?plain=1#L10735) | Two-rank RAM/disk and compact/wide history cases recovered after disk failure. Interruption deferred recovery until explicitly requested, followed by same-session retry. |

The retained eight-rank pressure result is
`.tmp/v5e8-speed-20261215/r8-pressure-wide/pressure-result/owned-pressure.json`.
It exercises the wide frontier with fixed inputs. The paged trained path
and the solved-hit rollback test have separate evidence.

## CUDA, TorchTPU and notebook controls

* [Matched fixed keys](TPU_PORT_LEDGER.md?plain=1#L11467) on two T4 and
  two TPU ranks agreed on 4,097 ordered states, hashes, keys, parents and
  routes with one-transition replay. Owner placement used `dfa62e9` and
  birth placement used `3afd74a`, moving only 44 surplus states. No
  intermediate cutoff was requested. The [four-chip TorchTPU control](TPU_PORT_LEDGER.md?plain=1#L5649)
  separately matched all 4,097 ordered states and backpointers over five rings.
* [Trained native LibTorch/NCCL](TPU_PORT_LEDGER.md?plain=1#L11515) and
  archived TPU builds each solved Cube555 rows 36/37/40 in 2/3/4 moves
  with goal replay. Three cases give no broad solve-rate estimate.
* On 15 December a [separate panel](../benchmarks/beam_cube555_trained_quality_panel.py)
  used the same 12 starts on two T4 and two local v5e ranks. The native
  LibTorch/NCCL runner used FP16 with FP32 readout, the TPU used BF16.
  Both used K=1,000, 256 parents, 64 shards, a nine-move cap, explicit
  `first` and no K1/K2. Bank capacities were 32,768 on CUDA and 16,384
  on TPU. Rows 41–43 were original inputs. Rows 44–52 were advanced by
  predeclared move prefixes. Both engines solved 12/12 with exact replay.
  Lengths were 7, 6, 9, 5, 6, 7, 8, 9, 5, 6, 7 and 8 in row order.
  Move sequences differed on rows 47, 48, 49 and 52. This comparison
  measures shallow solve outcomes. It cannot establish key equality or
  general puzzle quality. See `.tmp/trained-quality-20261215/comparison.json`.
* [Actual Kaggle](TPU_PORT_LEDGER.md?plain=1#L11596) used eight v5e, K100M,
  S64 and 77/77 fresh-process cache hits. Row 40 replayed to goal with
  17,790 states at depth 3. The [GCP AOT kit](../README.md?plain=1#L17)
  used S32 and 72/72 hits. Neither shallow run tests saturated K100M
  notebook speed or cache interchangeability.

## First S1 difference on the shared Cube555 input

[Captured keys](TPU_PORT_LEDGER.md?plain=1#L11541) for global parent 0,
move `f0`, were 23,628 on two T4 with native FP16, 23,680 on four v5e
with production BF16 and 23,614 in the TPU FP16-boundary reference.
On the same 514-parent subset, projecting those keys through the same
two-rank cutoff oracle offline gave 3,923/4,097 common winners for BF16
and 4,092/4,097 for the reference. The [full-corpus flat top-K](TPU_PORT_LEDGER.md?plain=1#L10522)
has different selection rules.

The [CPU replay](../benchmarks/beam_cube555_embedding_replay.py) uses
the retained parent, the common FP32 checkpoint and a local native FP16
export. The exported embedding exactly equals FP16 rounding of that
checkpoint. Parent 0 contains each of the 150 sticker IDs once and
exercises every channel of the 150 × 24 table. **3,162 of 3,600 weights
already differ after conversion** and exactly that many lookup outputs
differ before the first Dense. At position 0, sticker 99, channel 0,
the FP32 coefficient `0.20777277648448944` becomes `0.207763671875`
in FP16 and `0.2080078125` in BF16. Maximum absolute difference is
`0.00390625`.

Pallas interpret reproduced the BF16 table lookup exactly. With FP16
rounding and FP32 storage the same lookup matched the Torch export on
all 3,600 outputs. This isolates a precision boundary on CPU. Device
intermediate activations were not captured, and the fraction of the
final key difference attributable to embedding alone remains unknown.

Reproduce with the retained local inputs from the repository root.

```sh
PYTHONPATH=src python -B benchmarks/beam_cube555_embedding_replay.py \
  --fixture-dir .tmp/offline-native-cutoff-20261214 \
  --native-input .tmp/native-cuda-trained-panel-20261214/cpu-input
```
