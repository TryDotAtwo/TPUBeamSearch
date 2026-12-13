# TPU Builders grant and S4 selector follow-up

- Date checked: 2026-11-18
- Scope: read the TPU Builders award email and linked getting-started guide; audit the R11 selector failure; prepare a deterministic physical diagnostic.
- No Cloud resource was created or started in this follow-up.

## Award email and TPU pool

The email from GCP Awards dated 2026-11-16 says a `$1,000` Google Cloud credit was applied to the billing account and is usable for 365 days from that date. It asks Ivan to confirm receipt; no reply was sent. The email also says credits apply to Google Cloud services and selected SKUs, exclude Marketplace transactions, and require an upgraded paid billing account with a valid payment method. The email reports the credit deposit, but the live credit balance and invoice attribution were not checked.

The linked TPU Builders Getting Started Guide (last updated 2026-07-24) says the program has a Flex-start TPU pool shared among builders in listed zones. For v5e in `us-west4-a`, it documents the legacy queued-resource API. The guide says Spot can use the same capacity pool for less money, with arbitrary preemption. The installed Cloud CLI help confirms `--max-run-duration` is documented for Flex-start and `--spot` is available; a Spot request therefore needs a separate timeout/watchdog if bounded runtime is required.

Google's current TPU price page lists v5e Flex-start in `us-west4` at `$0.60` per chip-hour. A v5e-4 capped at four hours is therefore about `$9.60` in TPU charges, before any ancillary charges. Budget alerts are notifications only; they are not a shutdown control. The prior run ledger estimates about `$129.63` TPU-only against the `$130` series ceiling, so this follow-up did not consume more paid capacity. The grant does not by itself change the user's authorized usage ceiling.

## R11 source audit

R11's large tied-score case ended with a final error and empty frontiers, but its report explicitly says it does not prove which internal admission path failed. Strict comparison found that only `hist_active` differed: lane 0 on ranks 0 and 2; the other 26 array fingerprints matched.

The R11 mode enables split-peer score overlap. In that path, fixed-score depth passes `prepare_next` as `work_fn` on every ring call. The collector appends `pre_collect_value` after the optional work value, and the ring-round result appends the restore flag after that, so both indices are 5 when R11's `work_fn` is present. The tuple offsets in `beam_ring_exchange.py` and `beam_ring_round.py` are therefore consistent with the exercised path. This does not prove the compiled TPU selected the restore branch or that the snapshot held the expected lanes.

R10 injected a common refusal only after observing a real pre-S3 S4 commit and verified that the A/B rows stayed unchanged. It did not compare the active selector. R11's selector mismatch alone is not enough to call this a rollback bug because its final error may have arisen outside that specific ring refusal.

## R13 diagnostic package

R13 keeps the 143 R11 source files pinned by their recorded SHA-256 values, then uses the R10 wrapper to inject a common S3 refusal only after a real pre-S3 S4 commit. Its temporary ring-round overlay captures:

1. lanes 0-1: final selector after the restore conditional;
2. lanes 2-3: saved post-reservation rollback snapshot;
3. lanes 4-5: selector before restore;
4. lane 6: restore flag.

The package is `test_results/tpu_v5e4_s4_histactive_forced_rollback_20261118_r13/r13-source-overlay.tar.gz`, SHA-256 `7dbfa5e79a8f5797e41de93a51c956fb60f1fd39d891d412c7166f7e912ade0f`. It contains 151 files; all 150 manifest checksum entries verified with no failures. The archived production `beam_ring_round.py` still matches R11 SHA-256 `320c842acdf073ae110070c2467706a528d86a16b9f676fb065c076aff409a5f`.

R13 has not run on TPU. No production selector fix is accepted yet. The next physical step is to run this forced-refusal diagnostic, then—if its captured lanes demonstrate a real failure—make the smallest source fix and run the strict refusal and pressure comparison on the same v5e-4 instance.

## R13 lane-safety audit and current Cloud state

The R11 `all_array_fingerprints` records rank-major A/B storage with shape `[4,1,8,2048]`: four ranks and one local shard per rank. In that exact geometry, `hist_active` lanes 0-1 hold the live local A/B version selectors. `_resident_pairs` reads only those two lanes, and `pallas_conservative_union_histogram` reads only the first `physical=2` lanes. Therefore R13's debug payload in lanes 2-6 does not replace a live selector for the R11 case. This safety is geometry-specific; at two local shards lanes 2-3 are live selectors.

R14 packages the same R11-pinned source and refusal wrapper, adds a runtime guard that rejects any local-shard count other than one, and validates the returned `hist_active` shape before saving it. It does not change production code. The archive contains 151 files, including all 143 R11-pinned TPU sources; its SHA-256 is `31eba3da121ababbeae4a4ee3c0477dd076417e6cf389a260f43be64f71ad01a`. All 150 `SHA256SUMS` entries verified, and both new Python scripts parsed successfully. R14 has not run on TPU.

A read-only Cloud recheck on 2026-11-18 found no TPU VM in `us-west4-a`. The only queued resource is `tpu-s2ready3-20261117-01`, a `v5litepod-4` Flex-start resource in `SUSPENDED` state with its queue validity expired on 2026-11-17 and its termination timestamp on 2026-11-18. It is not a reusable running instance. No Cloud resource was started in this recheck. The prior ledger estimate is still about `$129.63` TPU-only against the authorized `$130` series ceiling; this is not invoice reconciliation, so another paid run was not started.

## Sources

- [TPU Builders award email](https://mail.google.com/mail/u/0/#all/1a1e4f6d4a4968ff)
- [TPU Builders Getting Started Guide](https://docs.google.com/document/d/1u2W79sxupb1Nm53zONbsnjyHzwcjuu-76urThl-MhRs/edit)
- [Google Cloud TPU pricing](https://cloud.google.com/tpu/pricing)
- [Google Cloud Credits Program terms](https://cloud.google.com/terms/open-source-software-tos)
- [R11 physical selector comparison](../../test_results/tpu_v5e4_s4_rollback_pressure_20261118_r11/)
- [R13 package manifest](../../test_results/tpu_v5e4_s4_histactive_forced_rollback_20261118_r13/r13-source-overlay.manifest.json)
