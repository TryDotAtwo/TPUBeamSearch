"""Derive an XProf capture from the source-pinned trained-depth benchmark."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / 'validation/tpu_v5e4_histogram_depth_benchmark.py'
target = root / 'validation/tpu_v5e4_histogram_depth_profile.py'
text = source.read_text(encoding='utf-8')
replacements = [
    ('import statistics\n', 'import statistics\nimport tarfile\n'),
    ('results/histogram-depth-benchmark.json', 'results/histogram-depth-profile.json'),
    ('            result = jax.block_until_ready(executable(*placed))\n            times = []',
     '''            result = jax.block_until_ready(executable(*placed))
            profile_dir = run_root / ('histogram-depth-profile-' + label)
            if profile_dir.exists():
                raise FileExistsError(profile_dir)
            options = jax.profiler.ProfileOptions()
            options.python_tracer_level = 0
            with jax.profiler.trace(profile_dir, profiler_options=options):
                result = jax.block_until_ready(executable(*placed))
            files = [p for p in sorted(profile_dir.rglob('*')) if p.is_file()]
            if not files:
                raise RuntimeError('profile contains no files')
            archive = run_root / 'results' / ('histogram-depth-profile-' + label + '.tar.gz')
            with tarfile.open(archive, 'x:gz') as tar:
                for path in files:
                    tar.add(path, arcname=path.relative_to(profile_dir).as_posix())
            report.setdefault('profiles', {})[label] = {
                'sha256': sha256(archive.read_bytes()).hexdigest(), 'bytes': archive.stat().st_size}
            times = []'''),
]
for before, after in replacements:
    if text.count(before) != 1:
        raise ValueError(f'expected one anchor: {before!r}')
    text = text.replace(before, after, 1)
compile(text, str(target), 'exec')
with target.open('x', encoding='utf-8', newline='\n') as stream:
    stream.write(text)
print('created', target)
