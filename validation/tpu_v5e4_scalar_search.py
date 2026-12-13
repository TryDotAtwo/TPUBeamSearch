"""Large scalar-model search and independent score/history oracle on four v5e."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback

import jax
import ml_dtypes
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'validation'))
from tpu_v5e4_wide_search import fixture as wide_fixture, reconstruct
from tpu_beam_search.beam_search_api import search_model_frontiers
from tpu_beam_search.native_artifacts import load_native_export, make_zobrist_words
from tpu_beam_search.stream1_architecture import DenseWeights, Stream1Weights


def fixture(parents_per_rank, beam):
    if parents_per_rank <= 0 or parents_per_rank % 16 or beam <= 0 or beam > 4 * parents_per_rank:
        raise ValueError('beam must fit a positive four-rank frontier padded to 16 parents')
    arch, parents, generators, goal, _, first_children = wide_fixture(parents_per_rank)
    input_weight = np.zeros((256, 128), np.float32)
    input_weight[:16, 0] = np.arange(16) / 4
    hidden_weight = np.zeros((128, 128), np.float32)
    hidden_weight[0, 0] = 1
    output_weight = np.zeros((128, 1), np.float32)
    output_weight[0, 0] = 1

    def dense(weight):
        return DenseWeights(weight.astype(ml_dtypes.bfloat16),
                            np.zeros(weight.shape[1], dtype=ml_dtypes.bfloat16))

    weights = Stream1Weights(dense(input_weight), dense(hidden_weight), (), dense(output_weight))
    # Model value for any child is byte[0]/4; native scalar mode adds 3.
    candidate_scores = 3072 + 256 * parents[:, :, generators[:, 0]].astype(np.uint32)
    expected = np.sort(candidate_scores.reshape(-1))[:beam]
    return arch, parents, generators, goal, weights, first_children, expected


def roundtrip_native_bf16(arch, weights):
    """Feed the large scalar fixture through the native BF16 artifact loader."""
    with tempfile.TemporaryDirectory(prefix='tpubeam-native-bf16-') as temp:
        root = Path(temp)
        manifest = dict(state_len=arch.STATE_LEN, num_classes=arch.NUM_CLASSES,
            hd1=arch.HIDDEN1, hd2=arch.HIDDEN2, nrd=arch.RESIDUAL_COUNT,
            output_dim=1, dtype='bf16', batchnorm='folded into preceding linear weights')
        (root / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        for prefix, layer in (('input', weights.input), ('hidden', weights.hidden), ('output', weights.output)):
            for suffix, values in (('weight_hxk', layer.weight), ('bias', layer.bias)):
                bits = np.asarray(values).view(np.uint16).astype('<u2', copy=False)
                (root / f'{prefix}_{suffix}.bf16').write_bytes(bits.tobytes())
        loaded_arch, loaded, provenance = load_native_export(root)
        if (loaded_arch.STATE_LEN, loaded_arch.NUM_CLASSES, loaded_arch.MOVE_COUNT) != (
                arch.STATE_LEN, arch.NUM_CLASSES, 1):
            raise AssertionError('native BF16 fixture architecture mismatch')
        for expected, actual in zip(jax.tree.leaves(weights), jax.tree.leaves(loaded)):
            np.testing.assert_array_equal(np.asarray(actual).view(np.uint16), np.asarray(expected).view(np.uint16))
        if provenance['source_dtype'] != 'bf16':
            raise AssertionError('fixture was not loaded as native BF16')
        return loaded, provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    # 4080 is divisible by the parent batch but leaves a 112-parent tail in a
    # 128-parent inference group, exercising both scheduling paths at scale.
    parser.add_argument('--parents-per-rank', type=int, default=4080)
    parser.add_argument('--beam', type=int, default=16320)
    parser.add_argument('--bank-capacity', type=int, default=16384)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    report = {'status': 'initializing'}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        temporary.replace(args.output)

    save()
    try:
        arch, parents, generators, goal, weights, children, expected = fixture(args.parents_per_rank, args.beam)
        weights, provenance = roundtrip_native_bf16(arch, weights)
        tracked = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__).resolve(),
            ROOT / 'validation/tpu_v5e4_wide_search.py']
        report.update(status='prepared', beam=args.beam, parents_per_rank=args.parents_per_rank,
            inference_batch=128, model_source_dtype=provenance['source_dtype'],
            model_files_sha256=provenance['files'],
            candidate_slots=8 * args.parents_per_rank, unique_candidate_states=len(children),
            parents_sha256=sha256(parents.tobytes()).hexdigest(),
            generators_sha256=sha256(generators.tobytes()).hexdigest(),
            expected_scores_sha256=sha256(expected.tobytes()).hexdigest(),
            source_sha256={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in tracked})
        save()
        if args.prepare_only:
            return
        devices = jax.local_devices(backend='tpu')
        if (len(devices) != 4 or len({d.id for d in devices}) != 4
                or any(d.device_kind.lower() not in {'tpu v5 lite', 'tpu v5e'} for d in devices)):
            raise RuntimeError('expected four distinct v5e chips')
        report['runtime'] = {'jax': jax.__version__, 'jaxlib': version('jaxlib'),
            'libtpu': version('libtpu'), 'devices': [{'id': d.id, 'kind': d.device_kind} for d in devices]}
        report['status'] = 'running'
        save()
        start = time.perf_counter()
        result = search_model_frontiers(parents=parents,
            counts=np.full(4, args.parents_per_rank, np.uint32), generators=generators,
            central=goal, zobrist=make_zobrist_words(16, 16, seed=20261117),
            weights=weights, architecture=arch, beam_width=args.beam, max_depth=1,
            parent_batch=16, inference_batch=128, bank_capacity=args.bank_capacity, devices=devices,
            pallas_options=dict(bm=128, bk_input=128, bn_input=256, bk_hidden=128, bn_hidden=256,
                                bk_residual=128, bn_residual=256, bk_output=128, bn_output=256))
        if result.status != 'depth_limit' or result.depth != 1 or sum(result.counts) != args.beam:
            raise AssertionError('search did not publish the complete requested frontier')
        actual = jax.device_get(result.published.frontiers)
        observed, unique = [], set()
        for rank, count in enumerate(result.counts):
            for target in range(count):
                state = reconstruct(result.published.history, rank=rank, target=target,
                    layer=0, initial=parents, generators=generators)
                np.testing.assert_array_equal(state, actual[rank][target])
                key = bytes(state)
                if key not in children:
                    raise AssertionError('published state is not an initial child')
                unique.add(key)
                observed.append(3072 + 256 * int(state[0]))
        if len(unique) != args.beam:
            raise AssertionError('published states are not unique')
        np.testing.assert_array_equal(np.sort(np.asarray(observed, np.uint32)), expected)
        report.update(status='passed', depth=result.depth, final_counts=list(result.counts),
            fully_replayed_final_rows=len(observed), unique_final_states=len(unique),
            top_score_mismatches=0, seconds_with_compile=time.perf_counter() - start)
    except BaseException:
        report['status'] = 'failed'
        report['traceback'] = traceback.format_exc()
        raise
    finally:
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'source_sha256'}), flush=True)


if __name__ == '__main__':
    main()
