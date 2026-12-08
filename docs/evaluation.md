# Evaluation with the unchanged upstream implementation

All tracked evaluation and simulator files retain their bytes from upstream commit `9fce41c1da0ac36b940509e3c9c84e5a4b8cd16e`. This includes `robomme_sim/`, the original `scripts/eval_robomme.sh`, and the other benchmark evaluation entry points. The protected SHA-256 list is in `release/evaluation_unchanged.json`.

Run from the repository root in the recorded Linux/CUDA environment:

```bash
CHECKPOINT=/absolute/path/to/exported_branch_free_checkpoint \
GPUS=4,5,6,7 NUM_GPUS=4 GROUP_SIZE=10 \
DATASET_SPLIT=test EPISODES_PER_TASK=50 MAX_STEPS=1300 \
RUN_DIR=/absolute/path/to/new_results \
  bash scripts/eval_robomme.sh
```

`GROUP_SIZE=10` is passed through an existing option. The upstream file's default of 17 is not edited. The original task partitioning, model loading and RNG behavior are also preserved. No external dynamic dispatcher, resident-model wrapper, monkeypatch or new model-seed option is included.

## Checkpoint contract

Evaluate the exported branch-free weights, whose config sets `use_perception_attention=false` and whose Safetensors index contains no `action_head.perception_*` tensors. The model architecture then constructs no Perception modules and the original policy does not need new inputs, visual masks or extra forward arguments.

Do not pass an unexported Perception-enabled training checkpoint to the original batched policy: that policy deliberately remains unaware of the additional visual input path.

## Recorded results versus a new original-evaluator run

The results in `release/results/` are historical experiment records. They were produced with task-resident model reuse and model seeds applied after loading, including Torch/NumPy state restoration at task boundaries. Those scheduling/seed wrappers are not copied into this repository.

The unchanged upstream `robomme_sim/eval_success.py` sets Torch and NumPy seeds to 0 at its original location and has no model-seed CLI argument. Therefore the command above is an upstream-protocol evaluation, not a claim to recreate seed 104 or the historical task-level RNG stream. The numerical equivalence check of a disabled Perception head does not establish equivalence between these evaluation protocols.

No new full benchmark score is claimed for this clean checkout until an original-evaluator run has actually completed.

## Integrity check

```bash
python scripts/verify_publication_source.py
```

This read-only command checks every protected file hash and rejects unrelated modifications to tracked upstream files. It neither launches evaluation nor changes evaluator settings.
