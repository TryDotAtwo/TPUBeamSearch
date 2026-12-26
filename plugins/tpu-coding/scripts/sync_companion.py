"""Refresh the TPU skill in an existing Compute Platforms source package."""
import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SKILL = Path("skills/code-tpu")


def split_entry(path):
    text = path.read_text(encoding="utf-8")
    header, separator, body = text.partition("\n---\n")
    if not separator or not header.startswith("---\nname: code-tpu\n"):
        raise ValueError(f"Expected code-tpu front matter in {path}")
    return header + separator, body


def sync_companion(target: Path):
    target = target.resolve()
    manifest = json.loads((target / ".codex-plugin/plugin.json").read_text(encoding="utf-8"))
    if manifest["name"] != "compute-platforms":
        raise ValueError("Supply the Compute Platforms plugin root")
    dest = target / SKILL
    header, _ = split_entry(dest / "SKILL.md")
    _, body = split_entry(ROOT / SKILL / "SKILL.md")
    files = [Path("README.md"), Path(".codex-plugin/plugin.json"), SKILL / "SKILL.md",
             Path("scripts/check_package.py"), Path("scripts/sync_companion.py"),
             Path("tests/test_check_package.py")]
    refs = sorted(p.relative_to(ROOT) for p in (ROOT / SKILL / "references").iterdir()
                  if p.suffix in {".md", ".json"})
    archive = BytesIO()
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for rel in files + refs:
            z.write(ROOT / rel, rel.as_posix())
    # The companion embeds the standalone package under assets. Its entry
    # and README have different relative link bases from the source tree.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assets = dest / "assets"
    assets.mkdir(exist_ok=True)
    (assets / "source-plugin.zip").write_bytes(archive.getvalue())
    (assets / "source-plugin-README.md").write_text(
        readme.replace("](skills/code-tpu/", "](../"), encoding="utf-8", newline="\n")
    (dest / "references").mkdir(exist_ok=True)
    for rel in refs:
        text = (ROOT / rel).read_text(encoding="utf-8")
        text = text.replace("](../../../README.md)", "](../assets/source-plugin-README.md)")
        (target / rel).write_text(text, encoding="utf-8", newline="\n")
    (dest / "SKILL.md").write_text(header + body, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compute_platforms", type=Path)
    sync_companion(parser.parse_args().compute_platforms)
