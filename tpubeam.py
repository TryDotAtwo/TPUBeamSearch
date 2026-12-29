# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "tpu-beam-search[tpu,cube555] @ https://github.com/TryDotAtwo/TPUBeamSearch/archive/9213a3a5374a538cf425d511ea27b06d83495f6d.tar.gz",
#     "torch==2.8.0+cpu",
#     "numpy==2.5.5",
# ]
# [tool.uv.sources]
# torch = { index = "torch-cpu" }
# [[tool.uv.index]]
# name = "torch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Run the packaged TPU search on a Linux host with uv and no checkout."""
import os
import sys


if "--cache-seed" in sys.argv:
    # Pallas embeds nested source locations in the TPU program. Match the
    # portable release from different installation roots. Honor user overrides.
    for name, value in {
        "JAX_ENABLE_X64": "0",
        "JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS": "1",
        "JAX_TRACEBACK_IN_LOCATIONS_LIMIT": "0",
        "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
        "JAX_COMPILATION_CACHE_MAX_SIZE": "-1",
    }.items():
        os.environ.setdefault(name, value)

from tpu_beam_search.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
