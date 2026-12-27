"""Identify source-dependent Pallas cache inputs on hosted CPU, with no TPU allocation."""
from pathlib import Path

import jax
import jax.numpy as jnp
from jax._src import cache_key, config
from tpu_beam_search import beam_score


def lowered(source_path, scale):
    # Compile the installed score kernel with a different Python file origin.
    # The package, dependencies, JIT name and public inputs stay identical.
    scope = {"__name__": beam_score.__name__, "__package__": beam_score.__package__}
    exec(compile(Path(beam_score.__file__).read_bytes(), source_path, "exec"), scope)
    def score(values, counts):
        return scope["pallas_score_keys"](values, counts, score_scale=scale, score_max_q=300.)

    device = jax.sharding.AbstractDevice(device_kind="TPU v5 lite", num_cores=1, platform="tpu")
    with jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh(
            (1,), ("core",), abstract_device=device)):
        call = jax.jit(score).trace(jax.ShapeDtypeStruct((512, 30), jnp.bfloat16),
                                    jax.ShapeDtypeStruct((1,), jnp.uint32))
        module = call.lower(lowering_platforms=("tpu",)).compiler_ir("stablehlo")
        # The installed JAX release's own computation component, read only.
        return cache_key._canonicalize_ir(module, cache_key.IgnoreCallbacks.NO)


def main():
    origins = [p + "/site-packages/tpu_beam_search/beam_score.py"
               for p in ("/venv", "/uv/layout")]
    for frames in (config.traceback_in_locations_limit.value, 0):
        with config.traceback_in_locations_limit(frames):
            a, b = (lowered(name, 1024) for name in origins)
            print("Pallas cache computation", "location frames", frames,
                  "relocation equal", a == b, "bytes", len(a), flush=True)
            if frames == 0:
                assert a == b
                assert b != lowered(origins[1], 512)


if __name__ == "__main__":
    main()
