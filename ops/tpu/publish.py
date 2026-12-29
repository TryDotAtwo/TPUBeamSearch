"""Publish only the validated reports selected for this Actions run, without a key file."""
import hashlib
import os
import re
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
    request = json.loads(Path(__file__).with_name("request.json").read_text())
    archive = request["mode"] == "archive"
    if archive:
        revision, run_id = request["source"], str(request["run_id"])
    arms = ("control",) if archive else ("control", "candidate")
    portable = request.get("workload") == "portable"
    suffix = ""
    if portable:
        target = os.environ["TPUBS_TARGET"]
        if target not in request["targets"]:
            raise ValueError("Wrong TPU target")
        name = "score-boundary" if request.get("case", {}).get("score_only") else "search"
        suffix, arms = "-" + target, (name,)
    paths = [directory / f"{arm}.json" for arm in arms]
    for path in paths:
        doc = json.loads(path.read_bytes())
        if (doc["status"] != "passed" or doc["source"] != revision or doc["variant"] != path.stem
                or (archive and doc.get("comparison") != "unpaired_control_candidate_incomplete")
                or doc["run"] != "tpubs-gh-" + run_id + "-1" + suffix):
            raise ValueError("Artifact and Actions run differ")
        for index, job in enumerate(doc.get("followups", ()), start=1):
            if (not portable or job.get("case_index") != index or job.get("run") != doc["run"]
                    or job.get("status") != "passed" or job.get("variant") != "search"
                    or not re.fullmatch("[0-9a-f]{40}", job.get("source", ""))
                    or (index <= len(request.get("followups", ())) and job["source"] != revision)):
                raise ValueError("Unexpected follow-up result or installed source")

    if portable and request.get("case", {}).get("export_cache") and doc.get("cache_archive"):
        info = doc["cache_archive"]
        cache = directory / "tpubeamsearch-xla-cache.zip"
        if cache.is_symlink() or not cache.is_file() or cache.stat().st_size != info["bytes"]:
            raise ValueError("Missing or invalid TPU seed")
        with cache.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info["sha256"]:
                raise ValueError("TPU seed differs from the verified notebook run")
        paths.append(cache)

    prefix = "cube555/r8-github/" + run_id
    if portable:
        task = ("directed" if "prefix_tree" in request["case"] else
                "permutations" if "star_positions" in request["case"] else "cube555")
        prefix = task + "/portable/" + run_id + "/" + target
    api = HfApi(token=exchange())
    commit = api.upload_folder(
        repo_id=DATASET, repo_type="dataset", folder_path=directory, path_in_repo=prefix,
        allow_patterns=[p.name for p in paths],
        commit_message=(task + " installed search " + target + " at " if portable else
                        "Cube555 unpaired control at " if archive else
                        "Cube555 paired eight-chip measurements at ") + revision[:12])
    print(f"{HUB}/datasets/{DATASET}/tree/{commit.oid}/{prefix}", flush=True)
    for path in paths:
        url = f"{HUB}/datasets/{DATASET}/resolve/{commit.oid}/{prefix}/{path.name}"
        for delay in (0, 2, 6):
            time.sleep(delay)
            try:
                with urlopen(url, timeout=30) as response:
                    same = (response.read() == path.read_bytes() if path.suffix == ".json" else
                            hashlib.file_digest(response, "sha256").hexdigest() == info["sha256"])
                    if not same:
                        raise ValueError("Different published content for " + path.name)
                    break
            except OSError:
                if delay == 6:
                    raise
    print("Verified anonymous retrieval of", len(paths), "file(s) at the published revision")


if __name__ == "__main__":
    publish()
