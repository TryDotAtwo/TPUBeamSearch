"""Prepare and check the pinned single-member Cube555 CUDA probe on CPU."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


CORPUS_SHA = "7031492ef2623496d7a38136444dedb62cacd88486647fe92b86dd4ede84a43a"
CHECKPOINT_SHA = "2b540c3e396f7fb5710ccc44201a698740df1761495ee4059be706374e8e5ac2"
SHAPE = (4, 32768, 160)


def main():
    import numpy as np
    import torch
    from multigpubeamsearch import NativeEnsemble, NativeOptions, load_graph
    from multigpubeamsearch.contracts import GraphContract
    from multigpubeamsearch.cube555_artifacts import file_hash, read_json
    from multigpubeamsearch.models import prepare_model, verify_prepared_model
    from tools.cube555.export import export_native_models
    from tools.cube555.models import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "corpus", "out", "donor"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    assets, corpus, out = (path.resolve() for path in (args.assets, args.corpus, args.out))
    checkpoint = assets / "q555_2k_BEST.pt"
    layout, puzzle = assets / "piece_layout_555.json", assets / "puzzle_info.json"
    if file_hash(checkpoint) != CHECKPOINT_SHA or file_hash(corpus) != CORPUS_SHA:
        raise ValueError("checkpoint or frontier differs from the TPU scorer run")
    if corpus.stat().st_size != int(np.prod(SHAPE)):
        raise ValueError("corpus must contain rank-major uint8 [4,32768,160]")
    parents = np.memmap(corpus, mode="r", shape=SHAPE, dtype=np.uint8)
    if np.any(parents[..., 150:]):
        raise ValueError("all frontier storage padding must be zero")
    expected = np.arange(150, dtype=np.uint8)
    for rank in parents:
        for offset in range(0, len(rank), 4096):
            if not np.all(np.sort(rank[offset:offset + 4096, :150], axis=1) == expected):
                raise ValueError("corpus contains a non-permutation Cube555 row")

    torch.set_num_threads(2)
    graph = load_graph(puzzle, device="cpu")
    contract = GraphContract.from_graph(graph, graph.definition.central_state)
    out.mkdir(parents=True, exist_ok=False)
    # The public exporter accepts both heads. Only ResMLPQ is admitted to this snapshot.
    with TemporaryDirectory(dir=out, prefix="export-stage-") as stage:
        export_path = Path(stage) / "export"
        # TorchScript's filename writer can reject an absolute Windows path
        # with a non-ASCII home directory. Keep a workspace path relative.
        if export_path.is_relative_to(Path.cwd()):
            export_path = export_path.relative_to(Path.cwd())
        _, resmlp = export_native_models(assets / "q555_f1_bell2k.pt", checkpoint,
                                        layout, puzzle, export_path, contract=contract)
        prepared = prepare_model(NativeEnsemble((resmlp,), (1.0,)), contract,
                                 NativeOptions(), out / "native")
    verify_prepared_model(prepared, contract)
    ensemble = read_json(prepared.weights_dir / "ensemble.json")
    entry, = ensemble["models"]
    if (entry["family"], entry["coefficient"]) != ("cube555_mlp", 1.0):
        raise ValueError("expected precisely one ResMLPQ at coefficient 1.0")
    member = prepared.weights_dir / entry["weights_dir"]
    original, model_config = load_model(checkpoint, read_json(layout))
    original = original.half().eval()
    width = int(model_config["d_model"])
    weights = torch.from_numpy(np.fromfile(member / "output_weight.fp16", dtype="<f2").reshape(width, 30))
    bias = torch.from_numpy(np.fromfile(member / "output_bias.fp32", dtype="<f4"))
    torch.testing.assert_close(weights.T, original.q_head.weight, rtol=0, atol=0)
    torch.testing.assert_close(bias, original.q_head.bias.float(), rtol=0, atol=0)
    indices = [rank * SHAPE[1] + offset for rank in range(SHAPE[0]) for offset in (0, SHAPE[1] - 1)]
    states = torch.from_numpy(parents.reshape(-1, 160)[indices].copy())
    with (member / "features.ts").open("rb") as feature_file:
        features = torch.jit.load(feature_file, map_location="cpu").eval()
    with torch.inference_mode():
        compact = states[:, :150].contiguous()
        padded_result = features(states)
        if padded_result.dtype != torch.float16 or padded_result.shape != (len(indices), width):
            raise ValueError("invalid TorchScript feature ABI")
        torch.testing.assert_close(padded_result, features(compact), rtol=0, atol=0)
        torch.testing.assert_close(padded_result, original.features(compact), rtol=0, atol=0)
        raw = padded_result.float() @ weights.float() + bias
        if raw.shape != (len(indices), 30) or not torch.isfinite(raw).all():
            raise ValueError("invalid FP32 CPU readout")
        keys = torch.round(torch.clamp(raw, 0.0, 300.0) * 1024).to(torch.int32)

    # The benchmark resolves weights against its manifest, and opens the corpus against cwd.
    probe = out / "probe"
    probe.mkdir()
    ensemble["models"] = [dict(entry, weights_dir="../native/weights/" + entry["weights_dir"])]
    ensemble.update(generators=[list(move) for move in contract.generators],
                    calibration_frontier_file=corpus.name)
    manifest = probe / "ensemble.json"
    manifest.write_text(json.dumps(ensemble, indent=2) + "\n", encoding="utf-8")
    report = dict(
        status="cpu_export_and_abi_pass", cuda_execution=False,
        donor_ref=subprocess.check_output(["git", "-C", str(args.donor), "rev-parse", "HEAD"], text=True).strip(),
        graph_hash=contract.graph_hash, checkpoint_sha256=CHECKPOINT_SHA,
        corpus_shape=SHAPE, corpus_filename=corpus.name, corpus_sha256=CORPUS_SHA,
        ensemble_artifact_hash=prepared.artifact_hash, model_artifact_hash=entry["artifact_hash"],
        probe_manifest_sha256=file_hash(manifest), torch_version=torch.__version__, feature_dim=width,
        action_names=list(contract.generator_names), sample_row_indices=indices,
        sample_cpu_key_range=[keys.min().item(), keys.max().item()],
    )
    (out / "receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
