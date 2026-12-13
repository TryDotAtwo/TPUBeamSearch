"""Capture packed selector lanes from the large denied-ring TPU fixture."""
import json
from pathlib import Path
import sys

import jax
import numpy as np

from validation import tpu_v5e4_s4_peer_dma_probe as probe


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
        capture_path.write_text(json.dumps({
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "first_eight_lanes_by_rank": array[:, 0, :8].astype(int).tolist(),
        }, indent=2) + "\n", encoding="utf-8")
        captured = True
    return result


jax.device_get = capture_device_get
sys.argv = [sys.argv[0], "denied", str(report_path)]
probe.main()
if not captured or not capture_path.exists():
    raise RuntimeError("did not capture the TPU result's packed histogram selector")
