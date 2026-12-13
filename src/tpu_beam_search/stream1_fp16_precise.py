"""FP16-preserving scorer with explicit binary16 rounding on TPU.

The implementation lives in the exact module exercised by the v5e-4 numeric
and search experiments. It retains FP16 source weights as float32, rounds
intermediates with integer operations, and does not promise bitwise equality
with CUDA's matrix multiplication accumulation order.
"""
from .stream1_fp16_bitround import stream1_fp16_precise_logits

__all__ = ['stream1_fp16_precise_logits']
