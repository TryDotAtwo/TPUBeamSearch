# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "tpu-beam-search[tpu,cube555] @ https://github.com/TryDotAtwo/TPUBeamSearch/archive/2b12cdbfbee3f7e418884431896189c0af5dbd76.tar.gz",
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
from tpu_beam_search.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
