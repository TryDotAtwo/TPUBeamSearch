"""Publish only the two reports produced by this Actions run, without a key file."""
import os
from pathlib import Path
from urllib.request import urlopen
import json
import time

from huggingface_hub import HfApi

from hf_identity import DATASET, HUB, exchange


def publish():
    directory = Path(os.environ["RUNNER_TEMP"]) / "public"
    revision = os.environ["GITHUB_SHA"]
    run_id = os.environ["GITHUB_RUN_ID"]
    paths = [directory / f"{arm}.json" for arm in ("control", "candidate")]
    for path in paths:
        doc = json.loads(path.read_bytes())
        if (doc["source"] != revision or doc["variant"] != path.stem
                or doc["run"] != "tpubs-gh-" + run_id + "-1"):
            raise ValueError("Artifact and Actions run differ")

    prefix = "cube555/r8-github/" + run_id
    api = HfApi(token=exchange())
    commit = api.upload_folder(
        repo_id=DATASET, repo_type="dataset", folder_path=directory, path_in_repo=prefix,
        allow_patterns=[p.name for p in paths],
        commit_message="Cube555 paired eight-chip measurements at " + revision[:12])
    print(f"{HUB}/datasets/{DATASET}/tree/{commit.oid}/{prefix}", flush=True)
    for path in paths:
        url = f"{HUB}/datasets/{DATASET}/resolve/{commit.oid}/{prefix}/{path.name}"
        for delay in (0, 2, 6):
            time.sleep(delay)
            try:
                with urlopen(url, timeout=30) as response:
                    if response.read() != path.read_bytes():
                        raise ValueError("Different published content for " + path.name)
                    break
            except OSError:
                if delay == 6:
                    raise
    print("Verified anonymous retrieval of both reports at the published revision")


if __name__ == "__main__":
    publish()
