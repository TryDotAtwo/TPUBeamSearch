"""Generate a synthetic Cube555 bundle with the checked-out upstream exporter.

This is a CPU fixture, not a trained model or a TPU test.  On Windows, the
upstream TorchScript path API cannot handle some Unicode paths, so only its
save transport is adapted to a Python file object.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stress', action='store_true',
                        help='use the four-v5e exact-score stress graph and parameters')
    parser.add_argument('--rich-layout', action='store_true',
                        help='exercise multiple nontrivial piece types and sticker orbits')
    parser.add_argument('--transformer-width', type=int, default=8)
    parser.add_argument('--transformer-heads', type=int, default=2)
    parser.add_argument('--transformer-layers', type=int, default=1)
    parser.add_argument('--transformer-ff', type=int, default=16)
    parser.add_argument('--positive-head', action='store_true',
                        help='give synthetic heads positive biases for ranking comparisons')
    args = parser.parse_args()
    upstream = args.upstream.resolve()
    root = args.output.resolve()
    if root.exists():
        raise ValueError('fixture output already exists')
    if (args.transformer_width <= 0 or args.transformer_width % 8 or args.transformer_heads <= 0
            or args.transformer_width % args.transformer_heads or args.transformer_layers <= 0
            or args.transformer_ff <= 0):
        raise ValueError('invalid synthetic Transformer geometry')
    if args.stress and (args.transformer_width, args.transformer_heads, args.transformer_layers,
                        args.transformer_ff) != (8, 2, 1, 16):
        raise ValueError('the exact stress oracle requires its default Transformer geometry')
    sys.path[:0] = [str(upstream), str(upstream / 'integrations' / 'cayleypy_native')]
    import torch
    from multigpubeamsearch.contracts import GraphContract
    from tools.cube555.export import export_native_models
    from tools.cube555.models import PieceTransformerQ555, ResMLPQ

    torch.manual_seed(719)
    torch.set_num_threads(1)
    names = tuple(f'move{i:02d}' if args.stress else f'm{i}' for i in range(30))
    center = tuple(range(150))
    if args.stress:
        import numpy as np
        rng = np.random.default_rng(20261129)
        generators = tuple(tuple(map(int, rng.permutation(150))) for _ in range(30))
    else:
        generators = tuple(tuple((j + i + 1) % 150 for j in range(150)) for i in range(30))
    graph_data = dict(generators_type='PERMUTATION', generators=[list(g) for g in generators],
                      central_state=list(center))
    graph_hash = hashlib.sha256(json.dumps(graph_data, sort_keys=True).encode()).hexdigest()
    contract = GraphContract(150, 150, generators, names, center, center, graph_hash)
    layout = dict(state_size=150, num_pieces=98, n_actions=30, head_facelet=list(range(98)),
                  sticker_local=list(range(150)), sticker_orbit=[0]*150, sticker_vocab=150,
                  piece_types=[0]*98, num_piece_types=1, orbit_sizes=[150], _move_names=list(names))
    if args.rich_layout:
        layout.update(head_facelet=[(17*i+13) % 150 for i in range(98)],
                      sticker_local=[(7*i+3) % 50 for i in range(150)],
                      sticker_orbit=[i//50 for i in range(150)], sticker_vocab=50,
                      piece_types=[(3*i+1) % 4 for i in range(98)], num_piece_types=4,
                      orbit_sizes=[50, 50, 50])
    tc = dict(model_class='PieceTransformerQ555', activation='silu', output_dim=30,
              d_model=args.transformer_width, nhead=args.transformer_heads,
              ff_dim=args.transformer_ff, num_layers=args.transformer_layers)
    mc = dict(model_class='ResMLPQ', state_size=150, num_classes=150, output_dim=30,
              encoding='embedding', d_model=8, embed_dim=1 if args.stress else 2, num_res_blocks=1)
    transformer, mlp = PieceTransformerQ555(tc, layout), ResMLPQ(mc)
    for model in (transformer, mlp):
        for parameter in model.parameters():
            torch.nn.init.uniform_(parameter, -.2, .2)
    if args.positive_head:
        with torch.no_grad():
            transformer.q_head.bias.fill_(3.)
            mlp.q_head.bias.fill_(3.)
    if args.stress:
        if args.rich_layout:
            raise ValueError('the stress Transformer parameters require the basic layout')
        from cube555_stress_model import source_parameters, transformer_source_parameters
        state = mlp.state_dict()
        state.update({name: torch.from_numpy(value.copy()) for name, value in source_parameters().items()})
        mlp.load_state_dict(state, strict=True)
        state = transformer.state_dict()
        state.update({name: torch.from_numpy(value.copy()) for name, value in transformer_source_parameters().items()})
        transformer.load_state_dict(state, strict=True)
    root.mkdir(parents=True)
    for name, model, config in [('transformer', transformer, tc), ('mlp', mlp, mc)]:
        torch.save(dict(model_config=config, model=model.state_dict()), root / f'{name}.pt')
    (root / 'layout.json').write_text(json.dumps(layout), encoding='utf-8')
    info = dict(central_state=list(center), generators=dict(zip(names, map(list, generators))))
    (root / 'puzzle_info.json').write_text(json.dumps(info), encoding='utf-8')

    original_save = torch.jit._script.RecursiveScriptModule.save
    def save_as_stream(module, filename, **kwargs):
        with open(filename, 'wb') as stream:
            return torch.jit.save(module, stream, **kwargs)
    torch.jit._script.RecursiveScriptModule.save = save_as_stream
    try:
        members = export_native_models(root / 'transformer.pt', root / 'mlp.pt', root / 'layout.json',
            root / 'puzzle_info.json', root / 'export', contract=contract)
    finally:
        torch.jit._script.RecursiveScriptModule.save = original_save
    with (members[1].weights_dir / 'features.ts').open('rb') as stream:
        features = torch.jit.load(stream, map_location='cpu')
    print(json.dumps(dict(graph_hash=graph_hash, output=str(root),
                          native_families=[m.backend for m in members],
                          mlp_state_keys=list(features.state_dict()))))


if __name__ == '__main__':
    main()
