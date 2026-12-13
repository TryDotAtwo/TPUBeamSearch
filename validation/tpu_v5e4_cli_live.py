"""Run the production CLI with the experimental scheduler explicitly enabled."""
import runpy
from tpu_beam_search import beam_model_depth

original = beam_model_depth.make_fixed_score_depth_call


def make_live(*args, **kwargs):
    kwargs['experimental_live_schedule'] = True
    return original(*args, **kwargs)


beam_model_depth.make_fixed_score_depth_call = make_live
runpy.run_module('tpu_beam_search.cli', run_name='__main__')
