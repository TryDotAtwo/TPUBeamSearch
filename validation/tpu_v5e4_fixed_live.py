"""Run the existing source-bound four-chip fixed-depth oracle with live scheduling."""
import tpu_v5e4_fixed_depth as harness

original = harness.make_fixed_score_depth_call


def make_live(*args, **kwargs):
    kwargs['experimental_live_schedule'] = True
    return original(*args, **kwargs)


harness.make_fixed_score_depth_call = make_live
harness.main()
