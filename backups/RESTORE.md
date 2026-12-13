# Restore an old deployment package

Download [the deployment-source ZIP](old-deployment-source-only-20261213.zip).
Its `source-only-index.json` lists the original package paths and each regular
member's name, size, SHA-256, mode, and modification time. A `source_blob` points
to `blobs/<sha256>` within the ZIP. A `canonical_local` points to a retained
asset relative to the original TPUBeamSearch worktree root. Keep those local
assets available when restoring a package. Models, datasets, and credentials
are outside this ZIP.

Save the following as `restore_package.py` and use Python 3.11 or newer. Choose
a `packages[].path` from the index. The output path must be new.

```python
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import zipfile

zip_path, root_path, package_path, output_path = sys.argv[1:]
root = Path(root_path).resolve(strict=True)
output = Path(output_path)
mode = "w:gz" if package_path.endswith(".tar.gz") else "w"

with zipfile.ZipFile(zip_path) as source:
    index = json.loads(source.read("source-only-index.json"))
    package = next(p for p in index["packages"] if p["path"] == package_path)
    raw = output.open("xb")
    try:
        with raw, tarfile.open(fileobj=raw, mode=mode) as archive:
            for record in package["members"]:
                if "source_blob" in record:
                    member = "blobs/" + record["source_blob"]
                    size = source.getinfo(member).file_size
                    stream = source.open(member)
                else:
                    local = (root / record["canonical_local"]).resolve(strict=True)
                    local.relative_to(root)
                    size = local.stat().st_size
                    stream = local.open("rb")
                with stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if size != record["size"] or digest != record["sha256"]:
                        raise ValueError(f"Member verification failed: {record['name']}")
                    stream.seek(0)
                    info = tarfile.TarInfo(record["name"])
                    info.size, info.mode, info.mtime = size, record["mode"], record["mtime"]
                    archive.addfile(info, stream)
    except BaseException:
        output.unlink()
        raise
```

```text
python restore_package.py old-deployment-source-only-20261213.zip <worktree-root> .tmp/flexstart-physical-gate/cube555_model_search_v1.tar.gz restored-v1.tar.gz
```

The rebuilt regular members have the verified original bytes. Tar headers and
gzip encoding can differ, so the rebuilt archive can have a different SHA-256
from `original_archive_sha256` in the index.
