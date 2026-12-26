"""Fetch the existing notebook inputs on a hosted runner or TPU worker."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import zipfile

NOTEBOOKS = Path(__file__).resolve().parents[2] / "notebooks"


def fetch(url, path):
    subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "150",
                    "--proto", "=https", "--proto-redir", "=https",
                    "-o", str(path), url], check=True)


def notebook_values():
    cells = json.loads((NOTEBOOKS / "cube555_tpu_beam_q.ipynb").read_text())["cells"]
    code, = ("".join(cell["source"]) for cell in cells
             if cell["cell_type"] == "code" and "RELEASE_URL =" in "".join(cell["source"]))
    keys = {"RELEASE_URL", "RELEASE_SHA", "ARTGOR_SHA", "CHECKPOINT_SHA", "PUZZLE_SHA"}
    return {item.targets[0].id: ast.literal_eval(item.value) for item in ast.parse(code).body
            if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
            and item.targets[0].id in keys}


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Input identity mismatch for " + path.name)


def prepare(work):
    values = notebook_values()
    work.mkdir(parents=True, exist_ok=True)
    archive = work / "release.zip"
    fetch(values["RELEASE_URL"], archive)
    check(archive, values["RELEASE_SHA"])
    model = work / "payload/model"
    model.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name, expected in [("q555_2k_BEST.pt", "CHECKPOINT_SHA"), ("puzzle_info.json", "PUZZLE_SHA")]:
            member, = [s for s in z.namelist() if ("/" + s).endswith("/model/" + name)]
            (model / name).write_bytes(z.read(member))
            check(model / name, values[expected])
    with tarfile.open(NOTEBOOKS / "wide-artgor.tar.gz") as z:
        loader, = [m for m in z if m.isfile() and Path(m.name).name == "jax_model.py"]
        (work / "jax_model.py").write_bytes(z.extractfile(loader).read())
    check(work / "jax_model.py", values["ARTGOR_SHA"])
    print("Notebook checkpoint, puzzle and loader verified", flush=True)


if __name__ == "__main__":
    import sys
    prepare(Path(sys.argv[1]))
