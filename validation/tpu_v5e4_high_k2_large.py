"""Larger four-v5e K2 search, based on the same independent fixture oracle."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import traceback

import tpu_v5e4_high_move_k2_search as case
import tpu_beam_search.beam_search_api as api

case.PARENTS = 256
original = api.search_model_frontiers
def with_room(**kwargs):
    kwargs['bank_capacity'] = 16384
    return original(**kwargs)
api.search_model_frontiers = with_room
out = Path('/opt/tpu-beam-run/results/high-k2-large.json')
try:
    result = case.run(*case.fixture())
    result['bank_capacity'] = 16384
    result['driver_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
except Exception:
    result = {'status': 'failed', 'bank_capacity': 16384, 'traceback': traceback.format_exc()}
out.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2), flush=True)
raise SystemExit(0 if result['status'] == 'passed' else 1)
