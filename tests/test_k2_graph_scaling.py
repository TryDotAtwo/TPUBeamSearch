"""The experimental scan must not expand a kernel sequence per suffix."""
from validation.tpu_v5e4_k2_graph_scaling import lower_graph, metrics


def test_loop_keeps_constant_custom_call_count_in_abstract_tpu_graph():
    short = metrics(lower_graph('loop', 3))
    wide = metrics(lower_graph('loop', 156))
    assert short['stablehlo_while'] == wide['stablehlo_while'] == 1
    assert short['tpu_custom_calls'] == wide['tpu_custom_calls']
    assert wide['bytes'] < short['bytes'] * 1.1
