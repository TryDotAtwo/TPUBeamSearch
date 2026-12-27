"""Execute the shipped cells in order on a TPU host with a local release candidate."""
from pathlib import Path
import json
import sys


def main():
    notebook = Path(__file__).resolve().parents[2] / "notebooks/cube555_portable.ipynb"
    space = {"__name__": "__main__"}
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        code = compile("".join(cell["source"]), f"{notebook.name}/{cell['id']}", "exec")
        if sys.argv[1:] == ["--check"]:
            continue
        exec(code, space)
        if cell["id"] == "settings":
            # Use the same archive locally before publishing its immutable URL.
            if sys.argv[1:]:
                path, sha, target = sys.argv[1:]
                space["SEED"] = (path, sha, target)


if __name__ == "__main__":
    main()
