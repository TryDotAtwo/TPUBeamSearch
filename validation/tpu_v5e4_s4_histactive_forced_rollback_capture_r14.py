"""Capture R14's guarded one-local-shard selector rollback lanes."""
import json
from pathlib import Path
import sys

import jax
import numpy as np

from validation import tpu_v5e4_s4_after_commit_rollback_probe as probe


if len(sys.argv) != 3:
    raise ValueError("expected report and selector-capture paths")
report_path = Path(sys.argv[1])
capture_path = Path(sys.argv[2])
original_device_get = jax.device_get
captured = False


def capture_device_get(value, *args, **kwargs):
    global captured
    result = original_device_get(value, *args, **kwargs)
    streams = getattr(getattr(getattr(result, "candidates", None), "streams", None),
                      "hist_active", None)
    if streams is not None and not captured:
        array = np.asarray(streams, dtype=np.uint32)
        if array.ndim != 3 or array.shape[1:] != (1, 128):
            raise RuntimeError(f"R14 requires one local shard per rank, got {array.shape}")
        capture_path.write_text(json.dumps({
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "lanes_by_rank": array[:, 0, :8].astype(int).tolist(),
            "local_shards_per_rank": int(array.shape[1]),
            "live_selector_lane_count": 2,
            "lane_meaning": [
                "final_active_selector_0", "final_active_selector_1",
                "rollback_snapshot_selector_0", "rollback_snapshot_selector_1",
                "pre_restore_selector_0", "pre_restore_selector_1",
                "restore_flag", "unused_debug_lane",
            ],
        }, indent=2) + "\n", encoding="utf-8")
        captured = True
    return result


jax.device_get = capture_device_get
sys.argv = [sys.argv[0], str(report_path)]
probe.main()
if not captured or not capture_path.exists():
    raise RuntimeError("did not capture the TPU result's packed histogram selector")
