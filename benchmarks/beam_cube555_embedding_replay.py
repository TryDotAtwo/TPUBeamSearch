"""Replay the first S1 precision boundary on CPU using the frozen Cube555 parent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

from tpu_beam_search.stream1_embedding_experimental import (
    flat_embedding_prepacked,
    prepare_banked_embedding,
)


def replay(fixture_dir: Path, native_input: Path) -> dict:
    """Compare the exported FP16 table with both logical TPU table formats."""

    identity = json.loads((fixture_dir / "report.json").read_bytes())["input_identity"]
    export = native_input / "weights/member-0/weights"
    manifest = json.loads((export / "manifest.json").read_bytes())
    if (identity["checkpoint"] != manifest["checkpoint_sha256"]
            or identity["puzzle"] != manifest["puzzle_info_sha256"]):
        raise ValueError("Export and frozen parent fixture use different inputs")
    with np.load(fixture_dir / "fixture-and-projections.npz") as data:
        parent = data["parents"][0, 0]
        parent_id = int(data["parent_global_rows"][0, 0])
        fp16_keys = data["native_cuda_fp16_keys"][0, 0]
        bf16_keys = data["tpu_production_bf16_keys"][0, 0]
    np.testing.assert_array_equal(np.sort(parent), np.arange(150))
    move = int(np.flatnonzero(fp16_keys != bf16_keys)[0])

    # The pinned ResMLPQ loader reads this table directly in FP32.
    ckpt = torch.load(native_input / "model/q555_2k_BEST.pt", map_location="cpu",
                      weights_only=True)
    original = ckpt["model"]["embedding.weight"].float()
    with (export / "features.ts").open("rb") as stream:
        fp16 = torch.jit.load(stream, map_location="cpu").state_dict()["model.embedding.weight"]
    torch.testing.assert_close(fp16, original.half(), rtol=0, atol=0)
    native = torch.nn.functional.embedding(torch.from_numpy(parent).long(), fp16).float().numpy()
    table = jnp.asarray(original.numpy())

    def lookup(weights, dtype):
        banks = prepare_banked_embedding(weights, logical_dtype=dtype)
        encoded = flat_embedding_prepacked(
            jnp.asarray(parent[None]), banks, embed_dim=table.shape[1],
            bm=256, output_dtype=dtype, interpret=True,
        )
        return np.asarray(encoded, dtype=np.float32).reshape(native.shape)

    bf16_table = np.asarray(table.astype(jnp.bfloat16), dtype=np.float32)
    production = lookup(table, jnp.bfloat16)
    np.testing.assert_array_equal(production, bf16_table[parent])
    reference = lookup(table.astype(jnp.float16).astype(jnp.float32), jnp.float32)
    np.testing.assert_array_equal(reference, native)
    pos, channel = map(int, np.argwhere(native != production)[0])
    sticker = int(parent[pos])
    return {
        "scope": "CPU Torch and Pallas interpret, one parent, no device activations",
        "parent_global_row": parent_id,
        "captured_first_key_difference": {
            "move": manifest["move_names"][move], "cuda": int(fp16_keys[move]),
            "tpu": int(bf16_keys[move]),
        },
        "table_size": original.numel(),
        "different_table_values": int(np.count_nonzero(fp16.float().numpy() != bf16_table)),
        "different_output_values": int(np.count_nonzero(native != production)),
        "reference_output_matches_fp16": True,
        "max_abs_output_difference": float(np.max(np.abs(native - production))),
        "first_output_difference": {
            "position": pos, "sticker": sticker, "channel": channel,
            "checkpoint": float(original[sticker, channel]),
            "export_fp16": float(native[pos, channel]),
            "pallas_bf16": float(production[pos, channel]),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--native-input", type=Path, required=True)
    args = parser.parse_args()
    jax.config.update("jax_platforms", "cpu")
    print(json.dumps(replay(args.fixture_dir, args.native_input), indent=2))
