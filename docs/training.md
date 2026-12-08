# Perception training and hard-example resampling

The original `train.py` and `scripts/train.sh` remain unchanged. `train_perception.py` is a separate entry point for this experiment. The only modified upstream model files add the optional visual branch; unrelated tracking, progress-prediction and residual-RL branches are not imported from the research workspace.

## Dataset

Use the original RoboMME LeRobot conversion with `variable_history=false`. The frozen arrays under `data/resampling/` describe 476,857 execution anchors and 635,809 sampled positions, including 158,952 additional copies. `indices.npy` indexes positions in the execution-anchor dataset, not raw LeRobot row numbers.

Every original anchor is retained. Hard episodes, labels beginning with `insert`, `press`, `put`, `place`, or `release`, and tasks with recorded validation success below 90% receive higher selection probability. The selected 13,246 anchors receive 10-24 extra copies each. The sampler is static and validation-driven, not an online adaptive sampler.

The loader checks that the dataset's complete `_anchor_indices` ordering equals `anchors.npy`; it fails instead of silently applying this distribution to a different conversion. The Dataset implementation, original action-time offsets and normalization logic are unchanged.

To reconstruct the historical arrays into a new directory:

```bash
python scripts/prepare_static_resampling.py \
  --dataset-root /absolute/path/to/robomme_lerobot \
  --output-dir /absolute/path/to/new_sampling_output
```

The recorded validation rates are stored in `data/resampling/validation_rates.json`. The exact selected rows and copy counts are in `selection.csv`.

## Model initialization and optimization

`simplememvla/training/perception_checkpoint.py` loads original weights before adding new modules. Missing/unexpected keys are printed. Only an omitted output-weight alias that is confirmed tied can be accepted during the initial load. When adding Perception, only the newly created `perception_*` keys may be missing. A trained Perception checkpoint is resumed with its gates and attention weights intact.

The new modules use the historical parameter names and insertion points. They are trainable under the `action_head` namespace, so the original trainer groups them with the action head's learning rate. The original trainer, optimizer grouping, Flow Matching loss, time/noise sampling and language loss are not changed.

Example launcher:

```bash
INIT_CHECKPOINT=/absolute/path/to/initialization_checkpoint \
ROOT_DIR=/absolute/path/to/robomme_lerobot \
OUTPUT_DIR=/absolute/path/to/new_training_output \
  bash scripts/train_perception.sh
```

The launcher uses four GPUs, batch 4/GPU, accumulation 1, backbone LR 1e-6, action-head LR 1e-5, warmup 200, cosine floor ratio 0.1, BF16, TF32, ZeRO-2 and seed 429. It saves model-only checkpoints and logs all four gate values. `MAX_STEPS` and remaining arguments are explicit runtime options. No training starts simply by importing the files.

For a config-file invocation, edit paths in `configs/perception_resampling.json` and run:

```bash
torchrun --nproc_per_node=4 train_perception.py configs/perception_resampling.json
```

## Exact historical lineage

The original released base weight SHA-256 matches the public file. The chosen initialization for Perception followed static-resampling fine-tuning (10k and a selected 15k continuation). Perception was then trained for 20k and continued from weights with a fresh optimizer/scheduler; the selected second-run 15k checkpoint represents 35k Perception updates. Stage-local labels do not describe total model training effort.

The portable launcher exposes the recipe for a run. A single uninterrupted run is not represented as bitwise equivalent to the historical multi-run optimizer schedule. All initialization weights needed to reproduce the complete history are not bundled in the source repository.

## Export for the original evaluator

The final chosen training file is identified by SHA-256 `1d126604feacc18de2fb2865013974b979a2c51953c70acd45a35c0583aa1f71`. Export it without modifying that file:

```bash
python scripts/export_perception_checkpoint.py \
  --source /absolute/path/to/trained_checkpoint \
  --output /absolute/path/to/new_branch_free_checkpoint
```

This exporter is intentionally pinned to the recorded final artifact. It rejects another source SHA or an output directory already containing weight shards. It removes exactly 27 Perception tensors, checks all 906 retained tensors bitwise, writes four sub-4-GB shards, sets the Perception config off, and copies tokenizer/processor/normalization files. It does not write optimizer state or training pickle files.

Do not use a training checkpoint directly as an upstream batched-evaluation checkpoint; use the exported branch-free model.
