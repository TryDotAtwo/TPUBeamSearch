# TPU Coding for Codex

Version 0.2.0. A maintained Python/JAX/Pallas technical skill built from primary
TPU documentation, TPUBeamSearch experiments and project-expert review.

Start with [code-tpu](skills/code-tpu/SKILL.md). It routes to hardware/runtime,
individual operations and registers, layout, DMA and ICI, exact specialization,
numerical validation, benchmarking and maintenance.
The [evidence registry](skills/code-tpu/references/evidence.json) records source,
date, scope, status and a regression case for each retained project claim.

This is a skill-only plugin: no MCP server, credentials, daemon, automatic TPU
jobs or inference implementation. It does not require other personal plugins.
English technical references support use across projects; user replies follow
the current conversation language.

## Use and installation

Install the `tpu-coding` package through your configured Codex marketplace.
For a personal local marketplace whose root is your home directory, place this
folder at `~/plugins/tpu-coding`, register only its entry using the available
Codex plugin-creator workflow, then run:

```text
codex plugin add tpu-coding@personal
codex plugin list --marketplace personal --json
```

The first command requires an existing marketplace entry; copying files alone
does not install a plugin. Use a fresh task after installation to discover the
skill. Invoke `tpu-coding:code-tpu` explicitly for the standalone package.
When both plugins are installed, `compute-platforms:code-tpu` handles
ordinary development.

Examples: inspect a Pallas VMEM failure; design a fair full-model JAX/Pallas
A/B; check padding and LayerNorm semantics; update evidence after a completed
TPU experiment. The plugin does not assume Pallas must beat JAX.

## Checks and updates

The canonical technical content lives here. For an existing companion
installation, merge any independent edits first. Run the following from
this package with the path to the Compute Platforms source directory.

~~~text
python scripts/sync_companion.py /path/to/compute-platforms
~~~

This refreshes the `code-tpu` skill body, references and packaged source.
It preserves companion discovery metadata and all other skills. Bump the
companion manifest separately when releasing it. Reinstall each changed
package through its configured marketplace.

From this folder, with Python 3.11 or newer:

```text
python scripts/check_package.py .
python -m unittest discover -s tests -v
```

These standalone checks cover links, evidence metadata and negative fixtures.
They supplement the Codex plugin/skill validators; they do not prove TPU
performance, numerical correctness or that upstream pages remain current.
Follow [maintenance](skills/code-tpu/references/maintenance.md) after new evidence.

The original audit, expert advice, evaluation prompts and release evaluation
are maintained in the [public repository](https://github.com/TryDotAtwo/TPUBeamSearch).
Do not redistribute credentials or third-party checkpoints with this package.
