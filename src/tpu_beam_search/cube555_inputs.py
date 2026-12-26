"""Pinned public Cube555 artifacts shared by the installed entry and cloud jobs."""

import csv
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import types
import urllib.request
import zipfile

import numpy as np


RELEASE_URL = ("https://github.com/TryDotAtwo/MultiGPUBeamSearch/releases/download/"
               "cube555-inputs-20261001/cube555-inputs.zip")
RELEASE_SHA = "49d61a127540cd197db9bf75aacad5712a7ab54d3fbcb39bf2da9ae9bb477286"
ARTGOR_SHA = "93955759e1c36031ab983a41249d10406d77eae52b9daee058421a2cde0e86d6"
CHECKPOINT_SHA = "2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2"
PUZZLE_SHA = "01c616cb943d574d1b63109f350b30c7710656e53e2a5eaebb5d50ed0e495ff0"
TEST_SHA = "c9e4d5f61378af1940be5501c581e9c898a1a29eba040035c3dd50ca75139e9d"

_MODEL = "model/q555_2k_BEST.pt"
_PUZZLE = "model/puzzle_info.json"
_TEST = "competition/test.csv"
_PAYLOAD = {_MODEL: CHECKPOINT_SHA, _PUZZLE: PUZZLE_SHA, _TEST: TEST_SHA}


def _valid(path, digest):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest


def prepare_inputs(root, *, release=None):
    """Download once if needed. Only publish verified individual files."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        missing = {name: sha for name, sha in _PAYLOAD.items()
                   if not _valid(root / name, sha)}
        if missing:
            if release is None:
                release = Path(tmp) / "inputs.zip"
                with urllib.request.urlopen(RELEASE_URL) as response, release.open("wb") as dest:
                    shutil.copyfileobj(response, dest)
            if not _valid(Path(release), RELEASE_SHA):
                raise ValueError("Cube555 release digest mismatch")
            with zipfile.ZipFile(release) as z:
                for name, digest in missing.items():
                    entry, = [item for item in z.infolist()
                              if ("/" + item.filename).endswith("/" + name)]
                    dest = root / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    staged = Path(tmp) / dest.name
                    with z.open(entry) as source, staged.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    if not _valid(staged, digest):
                        raise ValueError(f"Cube555 release member mismatch: {name}")
                    os.replace(staged, dest)
    return root


def loader_source():
    archive = files("tpu_beam_search").joinpath("_data", "wide-artgor.tar.gz")
    with archive.open("rb") as stream, tarfile.open(fileobj=stream, mode="r:gz") as loader:
        item, = [m for m in loader if m.isfile() and Path(m.name).name == "jax_model.py"]
        source = loader.extractfile(item).read()
    if hashlib.sha256(source).hexdigest() != ARTGOR_SHA:
        raise ValueError("Artgor loader digest mismatch")
    return source


def load_model(root):
    """Only execute the checked, bundled loader, never a module from the cache."""
    if not _valid(root / _MODEL, CHECKPOINT_SHA):
        raise ValueError("Cube555 checkpoint digest mismatch")
    name = "tpu_beam_search._pinned_artgor"
    module = types.ModuleType(name)
    module.__file__ = "<bundled jax_model.py>"
    sys.modules[name] = module
    exec(compile(loader_source(), module.__file__, "exec"), module.__dict__)
    return module.load_params_from_pt(root / _MODEL)


def cube_problem(root, rows, *, scramble=None, seed=None):
    """Retain the action order of the graph-bound head. Validate before uint8."""
    puzzle = json.loads((root / _PUZZLE).read_bytes())
    names = tuple(puzzle["generators"])
    moves = np.asarray(list(puzzle["generators"].values()), dtype=np.int32)
    goal = np.asarray(puzzle["central_state"])
    tasks = []
    requested = set(rows)
    with (root / _TEST).open("r", encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            row = int(record["initial_state_id"])
            if row in requested:
                state = [int(x) for x in record["initial_state"].split(",")]
                if not np.array_equal(np.sort(state), np.sort(goal)):
                    raise ValueError(f"invalid labels in row {row}")
                requested.remove(row)
                tasks.append((f"row-{row}", state))
    if requested:
        raise ValueError(f"missing competition rows {sorted(requested)}")
    order = {f"row-{row}": i for i, row in enumerate(rows)}
    tasks.sort(key=lambda task: order[task[0]])
    if scramble is not None:
        if seed is None:
            raise ValueError("supply --seed with --scramble for reproducibility")
        inverse = [names.index(m[1:] if m.startswith("-") else "-" + m) for m in names]
        rng = np.random.default_rng(seed)
        state = goal.copy()
        previous = None
        for _ in range(scramble):
            indices = np.arange(len(names), dtype=np.int32)
            if previous is not None:
                indices = indices[indices != inverse[previous]]
            previous = int(rng.choice(indices))
            state = state[moves[previous]]
        tasks.append((f"scramble-{scramble}-seed-{seed}", state))
    return names, moves, goal, tasks
