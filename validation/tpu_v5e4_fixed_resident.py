"""Run the large four-chip score oracle with both experimental paths."""
import tpu_v5e4_fixed_depth as harness

original = harness.make_fixed_score_depth_call


def make_experimental(*args, **kwargs):
    kwargs['experimental_live_schedule'] = True
    kwargs['experimental_resident_collector'] = True
    return original(*args, **kwargs)


harness.make_fixed_score_depth_call = make_experimental
harness.main()
