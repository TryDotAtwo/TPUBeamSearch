"""Create isolated large-pressure and sparse-frontier benchmark drivers."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
diagnostic = (root / 'validation/tpu_v5e4_score_peer_pressure_diagnostic3.py').read_text()
old = 'experimental_live_schedule=True, experimental_depth_stop=True, interpret=interpret)'
new = ('experimental_live_schedule=True, experimental_depth_stop=True,\n'
       "        experimental_bounded_live_loop=os.environ.get('TPU_TEST_BOUNDED_LIVE') == '1',\n"
       '        interpret=interpret)')
assert diagnostic.count(old) == 1
diagnostic = diagnostic.replace(old, new)
bench = (root / 'validation/tpu_v5e4_score_peer_safe_benchmark.py').read_text()
changes = {
    "overlap = os.environ.get('TPU_TEST_SCORE_PEER') == '1'":
        "overlap = False\n    bounded = os.environ.get('TPU_TEST_BOUNDED_LIVE') == '1'",
    "'split_peer_score_overlap': overlap,":
        "'split_peer_score_overlap': overlap, 'bounded_live_loop': bounded,",
    "capacity = 256 if os.environ.get('TPU_TEST_PROFILE_SHORT') == '1' else 4096":
        'capacity = 4096',
    'counts = np.full((4,), capacity, np.uint32)':
        'counts = np.asarray([128, 256, 16, 0], np.uint32)',
    'bank_capacity=8192, beam_width=capacity * 4, depth=1':
        'bank_capacity=8192, beam_width=1024, depth=1',
    'report.update(candidate_slots=int(4 * capacity * architecture.MOVE_COUNT),':
        "report.update(candidate_slots=int(4 * capacity * architecture.MOVE_COUNT),\n"
        "            live_candidate_slots=int(counts.sum() * architecture.MOVE_COUNT),\n"
        "            parent_counts=counts.tolist(),",
    'experimental_live_schedule=True, experimental_tiled_transport=True,':
        'experimental_live_schedule=True, experimental_bounded_live_loop=bounded,\n'
        '                experimental_tiled_transport=True,',
    'assert int(targets[0].sum()) == capacity * 4':
        'assert int(targets[0].sum()) == 1024',
    'and move < architecture.MOVE_COUNT and lo < capacity':
        'and move < architecture.MOVE_COUNT and lo < counts[source]',
}
for old, new in changes.items():
    assert bench.count(old) == 1, old
    bench = bench.replace(old, new)
for name, contents in (('tpu_v5e4_bounded_live_pressure.py', diagnostic),
                       ('tpu_v5e4_bounded_live_benchmark.py', bench)):
    compile(contents, name, 'exec')
    path = root / 'validation' / name
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(contents)
    print('created', path.name)
