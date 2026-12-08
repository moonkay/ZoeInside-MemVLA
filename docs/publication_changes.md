# Clean publication checkout

This repository is a fresh clone of `OpenBMB/SimpleMemVLA`, pinned to the experiment's upstream base `9fce41c1da0ac36b940509e3c9c84e5a4b8cd16e`, on branch `publication/perception-resampling`. The remote is named `upstream`; no publication remote or public push is configured.

## Changes to existing files

Only three model files and the project README differ from the base:

- `configuration_simplememvla.py`: optional Perception configuration, disabled by default.
- `dit_action_head.py`: the recorded visual projection, four normalized/gated cross-attention insertions and optional inputs.
- `modeling_simplememvla.py`: construct the branch when enabled, select current-image hidden features and pass them to the head.
- `README.md`: project method, archived results and usage for this clean layout.

The original training entry, Dataset/Loader, normalization, optimizer groups, action alignment, Flow Matching objective, language loss, evaluation inputs, and all tracked evaluator/simulator files remain unchanged.

## New files

- `train_perception.py`, `scripts/train_perception.sh`, `configs/perception_resampling.json`: independent full-fine-tuning entry and configuration.
- `simplememvla/training/perception_checkpoint.py`: strict model-only initialization before adding new parameters.
- `simplememvla/data/resampling.py`, `scripts/prepare_static_resampling.py`, `data/resampling/`: frozen difficult-example sampling and its reproducible construction.
- `scripts/export_perception_checkpoint.py`: pinned export of the recorded final training artifact for the original evaluator.
- `tests/test_perception_publication.py`, `scripts/verify_publication_source.py`: numerical/gradient tests and protected-source verification.
- Documentation, architecture SVG, licenses, recorded runtime versions, result evidence and preparation checks.

The old research workspace's tracking/progress experiments, residual-RL extensions, dynamic evaluation dispatcher, multi-seed monkeypatches and modified policy loaders are not copied into this checkout. Existing upstream benchmark code is retained as part of the fresh clone.

## Validation

See `release/preparation_checks.json`. The Perception-disabled action head matches the upstream head bitwise in a nonzero-output forward and ten-step sampling test. The zero-gate branch preserves output and the new parameters receive finite gradients. Reconstructed resampling arrays match the recorded arrays byte-for-byte. The original policy loader successfully loads the exported checkpoint without Perception parameters.

Run the source integrity check:

```bash
python scripts/verify_publication_source.py
```

With the recorded dependencies installed, run numerical unit tests:

```bash
python tests/test_perception_publication.py
```

No training or full benchmark rollout is launched by these checks. Historical multi-seed scores and the unchanged evaluator's RNG protocol are distinguished in `docs/evaluation.md`.
