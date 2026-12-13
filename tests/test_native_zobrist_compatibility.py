"""Compare complete tables to pinned MultiGPU src/hash.cpp compiled as C++."""
from hashlib import sha256

import numpy as np
import pytest


@pytest.mark.parametrize(('length', 'classes', 'seed', 'expected'), [
    (3, 3, 0, 'e6e79cbdd1c6cb4c5270370ac61318fca01469c5b317ab6a177a1534bf134e79'),
    (3, 3, 0xc0dec0de, '8b63b16c94c408184d783b344ad225aeb042d53edcb0f22976ec580d1780ff15'),
    (150, 150, 0, '3cc9673293d71332f99e4b4a92e97a6dbb3eb2e450c6d87023ccbe259e14bfb8'),
    (150, 150, 0xc0dec0de, '6215c29562878c44862acd0da76231fa56c42b8d139585d3f5ae85c0680a6d8e'),
])
def test_native_table_is_byte_exact_against_compiled_multigpu_oracle(length, classes, seed, expected):
    from tpu_beam_search.native_artifacts import make_native_zobrist_words
    table = make_native_zobrist_words(length, classes, seed=seed)
    assert sha256(np.asarray(table, dtype='<u4').tobytes()).hexdigest() == expected


@pytest.mark.parametrize(('length', 'classes', 'seed'), [
    (3, 129, 0), (150, 257, 0), (3, 3, -1), (3, 3, 2**64), (3, 3, True),
])
def test_native_table_rejects_inputs_the_source_abi_cannot_represent(length, classes, seed):
    from tpu_beam_search.native_artifacts import make_native_zobrist_words
    with pytest.raises(ValueError):
        make_native_zobrist_words(length, classes, seed=seed)
