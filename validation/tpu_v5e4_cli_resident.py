"""Run the trained search with both experimental depth options enabled."""
import runpy
from tpu_beam_search import beam_model_depth

original = beam_model_depth.make_fixed_score_depth_call


def make_experimental(*args, **kwargs):
    kwargs['experimental_live_schedule'] = True
    kwargs['experimental_resident_collector'] = True
    return original(*args, **kwargs)


beam_model_depth.make_fixed_score_depth_call = make_experimental
runpy.run_module('tpu_beam_search.cli', run_name='__main__')
