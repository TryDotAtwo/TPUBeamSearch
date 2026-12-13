"""Derive separately labelled staging for the trained-depth profiling run."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
old_names = """names = ('src/tpu_beam_search/beam_collector_resident.py',
         'src/tpu_beam_search/beam_overlap_local_transport.py',
         'validation/tpu_v5e4_overlap_probe.py',
         'validation/tpu_v5e4_overlap_probe_runner.sh')"""
new_names = """names = ('validation/tpu_v5e4_histogram_depth_profile.py',
         'validation/tpu_v5e4_hist_profile_runner.sh')"""
jobs = {
    'package_v5e4_overlap_probe.py': ('package_v5e4_hist_profile.py', {
        old_names: new_names,
        'tpubeam-overlap-74ac03d1.tar.gz': 'tpubeam-hist-profile-74ac03d1.tar.gz',
        'v5e4-overlap-package-74ac03d1.json': 'v5e4-hist-profile-package-74ac03d1.json',
        'OVERLAP-SHA256SUMS': 'HIST-PROFILE-SHA256SUMS',
    }),
    'stage_v5e4_overlap_probe.py': ('stage_v5e4_hist_profile.py', {
        'tpubeam-overlap-74ac03d1.tar.gz': 'tpubeam-hist-profile-74ac03d1.tar.gz',
        'v5e4-overlap-package-74ac03d1.json': 'v5e4-hist-profile-package-74ac03d1.json',
        'v5e4-overlap-stage-74ac03d1.json': 'v5e4-hist-profile-stage-74ac03d1.json',
        'tpubeam-overlap-input.tar.gz': 'tpubeam-hist-profile-input.tar.gz',
    }),
    'launch_v5e4_overlap_probe.py': ('launch_v5e4_hist_profile.py', {
        'v5e4-overlap-package-74ac03d1.json': 'v5e4-hist-profile-package-74ac03d1.json',
        'v5e4-overlap-stage-74ac03d1.json': 'v5e4-hist-profile-stage-74ac03d1.json',
        'codex-flex-261116-74ac03d1-overlap-launch.json': 'codex-flex-261116-74ac03d1-hist-profile-launch.json',
        'validation/tpu_v5e4_overlap_probe_runner.sh': 'validation/tpu_v5e4_hist_profile_runner.sh',
        'overlap-input.tar.gz': 'hist-profile-input.tar.gz',
        'overlap-remote-runner.sh': 'hist-profile-remote-runner.sh',
        'overlap-local-transport-launch.log': 'histogram-depth-profile-launch.log',
        'overlap probe launched': 'histogram depth profile launched',
    }),
}
for source, (target, replacements) in jobs.items():
    text = (root / 'validation' / source).read_text(encoding='utf-8')
    for before, after in replacements.items():
        if before not in text:
            raise ValueError(f'missing {before!r} in {source}')
        text = text.replace(before, after)
    compile(text, target, 'exec')
    with (root / 'validation' / target).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
    print('created', target)
