"""Run solved-arena acceptance with whole-ring exchange enabled."""
import inspect
import os

from validation import tpu_v5e4_solved_capacity as suite

original = suite.search_model_frontiers


def ring_search(**kwargs):
    if os.environ.get('TPU_TEST_USE_API_DEFAULT') == '1':
        expected = kwargs.pop('solved_capacity')
        actual = inspect.signature(original).parameters['solved_capacity'].default
        if expected != 1024 or actual != expected:
            raise AssertionError(f'API default {actual} does not match expected capacity {expected}')
    kwargs.update(experimental_ring_slots=4, experimental_live_schedule=True,
                  experimental_tiled_transport=True)
    return original(**kwargs)


suite.search_model_frontiers = ring_search
suite.main()
