# TPUBeamSearch remote work

Use [GitHub](https://github.com/TryDotAtwo/TPUBeamSearch/tree/codex/tpu-remote-20261226) for code, tests, notebooks and documentation. Run builds, tests and measurements in remote environments. Publish shareable measurement data from those environments directly to [Hugging Face](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results). Do not use a personal computer to store, process or relay project files. Keep credentials, personal data, restricted inputs and raw administration logs private.

The [historical measurements](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/0c6996e1b016081b87a69785be024576a984967f/historical) include public metrics from 304 earlier reports. The [previous archive](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/992b647cc8ba0c8072df69742ec0291fe5419397) contains profiles and numerical captures. The records include interrupted runs and repeated inputs.

## 26 December 2026 migration

[Measured source](https://github.com/TryDotAtwo/TPUBeamSearch/commit/e411a14533af999fb104a301ecb5f81749bcc098) derives from the December 15 pressure checkpoint. The [four result records](https://huggingface.co/datasets/TryDotAtwo/TPUBeamSearch-results/tree/655c77680beb96bc25087e24eff560f3032797cd/cube555/r8-20261226) cover three finished arms and one interrupted control. Use the ordinary comparison command in [the eight-chip plan](TPU_R8_COMPLETION.md). Set `TPUBS_EXPERIMENTAL_WORD_FEATURES=1` for the measured producer. Set the two flags below before constructing the session.

| Run | TPUBS_EXPERIMENTAL_S3_RANK11 | TPUBS_EXPERIMENTAL_R8_DRAIN | Ready median on depths 6–8, ms |
| --- | ---: | ---: | ---: |
| combined | 1 | 1 | 488.933 |
| s4 | 0 | 1 | 482.895 |
| s3 | 1 | 0 | 467.057 |
| baseline | 0 | 0 | Interrupted for migration |

All three finished arms used the same Cube555 checkpoint on eight v5e chips at global K = 1,048,576. They matched four ordered input digests and eight sampled history paths. The fourth digest covers output depth 8. The diagnostic depth 9 stays outside the timing median. The unmodified control did not finish. The measurements do not establish a speedup over a simultaneous control.

## Staged work

The subsequent commit also preserves aligned paged reads, block retirement, a common score histogram and one-word paged history. These experiments passed focused host checks. They still need physical verification. They are disabled by default. The archived experiment switches are `TPUBS_EXPERIMENTAL_R8_GATHER`, `TPUBS_EXPERIMENTAL_R8_RETIRE`, `TPUBS_EXPERIMENTAL_R8_UNION` and `TPUBS_EXPERIMENTAL_R8_HISTORY`. Keep an exact general implementation and use observed device costs, representation bounds, live ranges and topology for future dispatch decisions.
