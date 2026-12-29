"""Execute the shipped cells in order on a TPU host with a local release candidate."""
from pathlib import Path
import argparse
import json
import re


def release_settings(repo, revision):
    """Use the new launcher without replacing the last verified public seed."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("expected the immutable launcher revision")
    launcher = (repo / "tpubeam.py").read_text()
    source, = re.findall(r"/TPUBeamSearch/archive/([0-9a-f]{40})\.tar\.gz", launcher)
    return dict(LAUNCHER="https://raw.githubusercontent.com/TryDotAtwo/TPUBeamSearch/"
                + revision + "/tpubeam.py", SOURCE=source)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--revision", help="test this candidate instead of the released launcher")
    parser.add_argument("seed", nargs="*", metavar="SEED")
    args = parser.parse_args()
    if args.seed and len(args.seed) != 3:
        parser.error("supply archive, digest and target together")
    repo = Path(__file__).resolve().parents[2]
    notebook = repo / "notebooks/cube555_portable.ipynb"
    candidate = release_settings(repo, args.revision) if args.revision else {}
    space = {"__name__": "__main__"}
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = compile("".join(cell["source"]), f"{notebook.name}/{cell['id']}", "exec")
        if args.check:
            continue
        exec(code, space)
        if cell["id"] == "settings":
            # Use the same archive locally before publishing its immutable URL.
            space.update(candidate)
            if args.seed or candidate:
                space["SEED"] = tuple(args.seed) or None


if __name__ == "__main__":
    main()
