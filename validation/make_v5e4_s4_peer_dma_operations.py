"""Create a fresh, label-isolated Flex-start operation set from the prior run."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LABEL = 'a6d2f04c'
operations = {
    'package_v5e4_independent_s4.py': 'package_v5e4_s4_peer_dma.py',
    'stage_v5e4_independent_s4.py': 'stage_v5e4_s4_peer_dma.py',
    'prepare_v5e4_independent_s4.py': 'prepare_v5e4_s4_peer_dma.py',
    'arm_v5e4_independent_s4_guards.py': 'arm_v5e4_s4_peer_dma_guards.py',
    'cleanup_v5e4_independent_s4.py': 'cleanup_v5e4_s4_peer_dma.py',
    'status_v5e4_independent_s4_resources.py': 'status_v5e4_s4_peer_dma_resources.py',
    'sync_v5e4_independent_s4_known.py': 'sync_v5e4_s4_peer_dma_known.py',
    'verify_v5e4_independent_s4.py': 'verify_v5e4_s4_peer_dma.py',
}
replacements = (
    ('b4126c90', LABEL),
    ('test_results/v5e4-flex-c17ea904/cloud-cleanup.json',
     'test_results/v5e4-flex-b4126c90/cloud-cleanup.json'),
    ('independent_s4', 's4_peer_dma'),
    ('independent-s4', 's4-peer-dma'),
    ('tpu_v5e4_independent_s4_runner.sh', 'tpu_v5e4_s4_peer_dma_runner.sh'),
)
for source_name, target_name in operations.items():
    source = ROOT / 'validation' / source_name
    target = ROOT / 'validation' / target_name
    if target.exists():
        raise FileExistsError(target)
    text = source.read_text(encoding='utf-8')
    for old, new in replacements:
        text = text.replace(old, new)
    compile(text, target_name, 'exec')
    target.write_text(text, encoding='utf-8', newline='\n')
    print('created', target.relative_to(ROOT).as_posix())
