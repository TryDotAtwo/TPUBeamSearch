"""Load bounded-search inputs from MultiGPU's exported FP16 or BF16 MLPs.

Conversion from FP16 to BF16 changes numerical values; BF16 exports are loaded
without conversion. This does not establish GPU/TPU numerical equivalence and
does not support other native model families and execution formats.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import ml_dtypes
import numpy as np

from .stream1_architecture import (DenseWeights, LayerNormDenseWeights, LayerNormResidualWeights,
    LayerNormWeights, NativeLayerNormWeights, NormalizationKind, ResidualWeights,
    Stream1Architecture, Stream1Weights)


@dataclass(frozen=True)
class PuzzleGraph:
    names: tuple[str, ...]
    generators: np.ndarray
    central: np.ndarray
    sha256: str
    state_len: int
    graph_hash: str


def _unique_dict(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON key: ' + key)
        result[key] = value
    return result


def _storage_width(state_len, storage_len):
    """Reserve four trailing bytes for target metadata in a whole TPU tile."""
    if type(state_len) is not int or not 1 <= state_len <= 150:
        raise ValueError('unsupported bounded-search state geometry')
    if storage_len is None:
        storage_len = 128 if state_len <= 124 else 256
    if type(storage_len) is not int or storage_len not in (128, 256) or state_len + 4 > storage_len:
        raise ValueError('unsupported bounded-search storage geometry')
    return storage_len


def load_native_export(folder, *, storage_len=None, preserve_fp16=False):
    """Return architecture, converted weights and content hashes for a native export.

    Each file is read and hashed once; weights are native row-major [in,out].
    FP16 and BF16 unnormalized, folded-BatchNorm or folded-input LayerNorm
    MLPs are loaded. An unnormalized MLP has the same execution stages as an
    MLP with BatchNorm already folded into its weights.
    The puzzle move count must be supplied separately for a one-output model.
    The experimental FP16-preserving path keeps original FP16 values in FP32
    and is restricted to the folded-BN multi-output model.
    """
    root = Path(folder)
    raw_manifest = (root / 'manifest.json').read_bytes()
    manifest = json.loads(raw_manifest, object_pairs_hook=_unique_dict)
    if not isinstance(manifest, dict) or manifest.get('dtype') not in ('fp16', 'bf16'):
        raise ValueError('expected an FP16 or BF16 native MLP export')
    bn_description = 'folded into preceding linear weights'
    ln_embedding = 'folded into position-class input table'
    bn_metadata = manifest.get('batchnorm')
    if 'normalization' not in manifest:
        norm = 'batchnorm_folded' if bn_metadata == bn_description else 'none'
    else:
        norm = manifest['normalization']
    is_ln = norm == 'layernorm'
    if (norm not in ('none', 'batchnorm_folded', 'layernorm')
            or (bn_metadata is not None and (norm != 'batchnorm_folded' or bn_metadata != bn_description))
            or (is_ln and manifest.get('embedding') != ln_embedding)):
        raise ValueError('unsupported or contradictory native normalization metadata')
    source_dtype = manifest['dtype']

    def dimension(primary, alias=None):
        values = [manifest[key] for key in (primary, alias) if key is not None and key in manifest]
        if not values or any(type(value) is not int for value in values):
            raise ValueError('native model dimensions must be integers')
        if len(set(values)) != 1:
            raise ValueError(f'conflicting native dimensions {primary}/{alias}')
        return values[0]

    n = dimension('state_len')
    storage_len = _storage_width(n, storage_len)
    classes = dimension('num_classes')
    h1, h2 = dimension('hidden1', 'hd1'), dimension('hidden2', 'hd2')
    residuals, moves = dimension('residual_count', 'nrd'), dimension('output_dim')
    if type(preserve_fp16) is not bool:
        raise ValueError('preserve_fp16 must be a boolean')
    if preserve_fp16 and (source_dtype != 'fp16' or is_ln or moves == 1):
        raise ValueError('FP16-preserving scoring requires a multi-output folded-BN FP16 model')
    graph_hash = manifest.get('graph_hash')
    if 'graph_hash' in manifest and (not isinstance(graph_hash, str) or len(graph_hash) != 64
                                     or any(c not in '0123456789abcdef' for c in graph_hash)):
        raise ValueError('native graph_hash must be a lowercase SHA-256 hex digest')
    if (not 1 <= classes <= 256 or not 1 <= moves <= 255
            or h1 <= 0 or h2 <= 0 or residuals < 0):
        raise ValueError('unsupported bounded-search model geometry')
    architecture = Stream1Architecture(STATE_LEN=n, STATE_STORAGE_LEN=storage_len,
        NUM_CLASSES=classes, HIDDEN1=h1, HIDDEN2=h2, RESIDUAL_COUNT=residuals, MOVE_COUNT=moves,
        NORMALIZATION=NormalizationKind.LAYER_NORM if is_ln else NormalizationKind.FOLDED_BATCH_NORM,
        EMBED_DIM=16 if is_ln else 0)
    files = {'manifest.json': sha256(raw_manifest).hexdigest()}

    def array(name, shape):
        filename = name + '.' + source_dtype
        raw = (root / filename).read_bytes()
        expected = int(np.prod(shape)) * 2
        if len(raw) != expected:
            raise ValueError(f'{filename} size must be {expected} bytes')
        if source_dtype == 'fp16':
            values = np.frombuffer(raw, dtype='<f2').reshape(shape)
        else:
            # The native exporter writes bfloat16 as little-endian uint16 bits.
            bits = np.frombuffer(raw, dtype='<u2').astype(np.uint16, copy=False)
            values = bits.view(ml_dtypes.bfloat16).reshape(shape)
        if not np.all(np.isfinite(values)):
            raise ValueError(f'{filename} must contain finite weights')
        files[filename] = sha256(raw).hexdigest()
        return values.astype(np.float32 if preserve_fp16 else ml_dtypes.bfloat16)

    def dense(name, rows, cols):
        return DenseWeights(array(name + '_weight_hxk', (rows, cols)),
                            array(name + '_bias', (cols,)))

    if is_ln:
        def norm_dense(name, rows, cols):
            return LayerNormDenseWeights(dense(name, rows, cols),
                LayerNormWeights(array(name + '_ln_gamma', (cols,)),
                                 array(name + '_ln_beta', (cols,))))
        weights = NativeLayerNormWeights(norm_dense('input', n * classes, h1),
            norm_dense('hidden', h1, h2),
            tuple(LayerNormResidualWeights(norm_dense(f'residual{i}_fc1', h2, h2),
                                           norm_dense(f'residual{i}_fc2', h2, h2))
                  for i in range(residuals)), dense('output', h2, moves))
    else:
        weights = Stream1Weights(dense('input', n * classes, h1), dense('hidden', h1, h2),
            tuple(ResidualWeights(dense(f'residual{i}_fc1', h2, h2),
                                  dense(f'residual{i}_fc2', h2, h2)) for i in range(residuals)),
            dense('output', h2, moves))
    target_dtype = 'float32_preserving_fp16' if preserve_fp16 else 'bfloat16'
    return architecture, weights, {'source_dtype': source_dtype, 'target_dtype': target_dtype,
                                  'normalization': norm, 'graph_hash': graph_hash, 'files': files}


def load_puzzle_graph(path, *, classes, storage_len=None):
    """Load the ordered native puzzle-info graph with fixed, zero-padded tail."""
    raw = Path(path).read_bytes()
    data = json.loads(raw, object_pairs_hook=_unique_dict)
    if not isinstance(data, dict):
        raise ValueError('puzzle info must be an object')
    center, mapping = data.get('central_state'), data.get('generators')
    if (not isinstance(center, list) or not 1 <= len(center) <= 150
            or type(classes) is not int or not 1 <= classes <= 256
            or any(type(x) is not int or not 0 <= x < classes for x in center)
            or not isinstance(mapping, dict) or not 1 <= len(mapping) <= 255
            or any(not isinstance(name, str) or not name for name in mapping)):
        raise ValueError('invalid puzzle center or generator list')
    n = len(center)
    storage_len = _storage_width(n, storage_len)
    generator = np.broadcast_to(np.arange(storage_len, dtype=np.int32),
                                (len(mapping), storage_len)).copy()
    for row, permutation in enumerate(mapping.values()):
        if (not isinstance(permutation, list) or len(permutation) != n
                or any(type(v) is not int for v in permutation)
                or sorted(permutation) != list(range(n))):
            raise ValueError('every generator must be a permutation')
        generator[row, :n] = permutation
    central = np.zeros(storage_len, np.uint8)
    central[:n] = center
    contract = {'generators_type': 'PERMUTATION', 'generators': list(mapping.values()),
                'central_state': center}
    graph_hash = sha256(json.dumps(contract, sort_keys=True).encode('utf-8')).hexdigest()
    return PuzzleGraph(tuple(mapping), generator, central, sha256(raw).hexdigest(), n, graph_hash)


def make_zobrist_words(state_len, classes, storage_len=None, *, seed):
    """Make one shared four-word hash table; unused state positions are zero."""
    storage_len = _storage_width(state_len, storage_len)
    if (type(classes) is not int or not 1 <= classes <= 256
            or type(seed) is not int or seed < 0):
        raise ValueError('invalid Zobrist geometry or seed')
    table = np.random.default_rng(seed).integers(0, 2**32,
        (4, storage_len * classes), dtype=np.uint32)
    table[:, state_len * classes:] = 0
    return table


def _mt19937_64(seed):
    """Yield the standardized C++ ``std::mt19937_64`` sequence."""
    mask = (1 << 64) - 1
    state = [seed]
    for index in range(1, 312):
        previous = state[-1]
        state.append((6364136223846793005 * (previous ^ (previous >> 62)) + index) & mask)
    while True:
        for index in range(312):
            bits = (state[index] & 0xffffffff80000000) | (state[(index + 1) % 312] & 0x7fffffff)
            twisted = bits >> 1
            if bits & 1:
                twisted ^= 0xb5026f5aa96619e9
            state[index] = state[(index + 156) % 312] ^ twisted
        for value in state:
            value ^= (value >> 29) & 0x5555555555555555
            value ^= (value << 17) & 0x71d67fffeda60000
            value ^= (value << 37) & 0xfff7eee000000000
            value ^= value >> 43
            yield value & mask


def make_native_zobrist_words(state_len, classes, storage_len=None, *, seed=0xc0dec0de):
    """Reproduce MultiGPU's seeded table in TPU's compact four-plane layout.

    The CUDA table generates two uint64 words for every padded class, even
    when the model has fewer classes. Consume those unused values so the
    following positions match the same source table exactly.
    """
    storage_len = _storage_width(state_len, storage_len)
    value_pad = 256 if state_len > 128 else 128
    if (type(classes) is not int or not 1 <= classes <= value_pad
            or type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError('invalid native Zobrist geometry or seed')
    rng = _mt19937_64(seed)
    table = np.zeros((4, storage_len * classes), dtype=np.uint32)
    for position in range(state_len):
        for value in range(value_pad):
            lo, hi = next(rng), next(rng)
            if value < classes:
                offset = position * classes + value
                table[0, offset] = lo & 0xffffffff
                table[1, offset] = lo >> 32
                table[2, offset] = hi & 0xffffffff
                table[3, offset] = hi >> 32
    return table
