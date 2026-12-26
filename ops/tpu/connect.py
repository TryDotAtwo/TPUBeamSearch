"""Connect both providers from the owner's ordinary, non-ephemeral Cloud Shell."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen

ORIGIN = ("https://raw.githubusercontent.com/TryDotAtwo/TPUBeamSearch/"
          "3c9f81cd7607590ed0f5bece87aec28fabc988e4/ops/tpu/")


def connect(*, check):
    if os.environ.get("GITHUB_ACTIONS") and not check:
        raise SystemExit("Owner login is not available in the public workflow")
    with tempfile.TemporaryDirectory(prefix="tpubs-owner-") as tmp:
        root = Path(tmp)
        for name in ("bootstrap.sh", "bootstrap_hf.py"):
            with urlopen(ORIGIN + name, timeout=40) as response:
                (root / name).write_bytes(response.read())
        subprocess.run(["bash", "-n", "bootstrap.sh"], cwd=root, check=True)
        subprocess.run([sys.executable, "-m", "venv", str(root / "venv")], check=True)
        bindir = root / "venv/bin"
        python = str(bindir / "python")
        # This login is private to the setup session. Never touch another HF profile.
        env = {key: val for key, val in os.environ.items()
               if not key.startswith(("HF_", "HUGGINGFACE_", "HUGGING_FACE_"))}
        env.update(HF_HOME=str(root / "hub"), HF_HUB_DISABLE_TELEMETRY="1")
        def owner(*args):
            subprocess.run(args, check=True, cwd=root, env=env)

        owner(python, "-m", "pip", "install", "--no-cache-dir", "--quiet",
              "--disable-pip-version-check", "huggingface_hub==1.20.1", "requests")
        if check:
            owner(python, "-c", "import bootstrap_hf, huggingface_hub")
            owner(str(bindir / "hf"), "auth", "login", "--help")
            print("Setup commands available. No logins attempted or roles changed.")
            return

        subprocess.run(["bash", "bootstrap.sh"], cwd=root, check=True)
        owner(str(bindir / "hf"), "auth", "login", "--format", "agent")
        owner(python, "bootstrap_hf.py")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit("Usage: connect.py [--check]")
    connect(check=bool(sys.argv[1:]))
