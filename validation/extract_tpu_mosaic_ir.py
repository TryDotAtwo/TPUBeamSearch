"""Extract pre-layout Mosaic modules from saved StableHLO custom calls.

This inspects lowerings without access to a TPU.  It does not invoke the native
TPU compiler and cannot establish that a kernel compiles or executes there.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re

# Importing jax first also sets up the Windows jaxlib native library paths.
import jax  # noqa: F401
from jax._src.interpreters import mlir
from jaxlib.mlir import ir, passmanager
from jaxlib.mosaic.python import tpu


BODY = re.compile(r'body\\22: \\22([A-Za-z0-9+/=]+)\\22')
KERNEL = re.compile(r'kernel_name = "([^"]+)"')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract(path, directory):
    source = path.read_bytes()
    lines = source.decode('utf-8').splitlines()
    context = mlir.make_ir_context()
    tpu.register_dialect(context)
    modules = []
    with context, ir.Location.unknown():
        context.allow_unregistered_dialects = True
        for line in lines:
            if '@tpu_custom_call' not in line:
                continue
            body, kernel = BODY.search(line), KERNEL.search(line)
            if body is None or kernel is None:
                raise ValueError(f'could not parse custom call in {path}')
            data = base64.b64decode(body.group(1), validate=True)
            module = ir.Module.parse(data)
            passmanager.PassManager.parse(
                'builtin.module(mosaic-serde{serialize=false})').run(module.operation)
            text = str(module).encode('utf-8')
            name = re.sub(r'[^a-zA-Z0-9_]+', '_', kernel.group(1))
            out = directory / f'{path.stem}-{len(modules):03d}-{name}.mlir'
            out.write_bytes(text)
            modules.append({'kernel': kernel.group(1), 'file': out.name,
                            'serialized_sha256': sha(data), 'text_sha256': sha(text),
                            'dynamic_gather_count': text.count(b'tpu.dynamic_gather')})
    if not modules:
        raise ValueError(f'no TPU custom calls found in {path}')
    return {'input': str(path), 'input_sha256': sha(source), 'modules': modules}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('inputs', nargs='+', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {'scope': 'pre-layout Mosaic IR; no TPU compilation or execution',
              'inputs': [extract(path, args.output) for path in args.inputs]}
    (args.output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n',
                                               encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
