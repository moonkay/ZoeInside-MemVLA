# Recorded experiment provenance

`release/results/all_completed_seed_results.json` preserves all nineteen completed model-seed runs of the recorded branch-off protocol. `selected_top3.json` identifies the top-three subset shown on the homepage. They use the same selected checkpoint and benchmark test episodes. The highest three seeds are 104, 0 and 1, selected after completing the runs.

Checkpoint and ablation selection inspected test performance. The selected results are neither an unselected three-run average nor new independent environment samples.

## Training and inference comparisons

| Setting | Recorded successes / 800 |
|---|---:|
| No Perception training, additional 35k | 701 |
| No Perception training, additional 40k | 690 |
| Perception training, all four layers on, seed 0 | 709 |
| Same checkpoint, all off, seed 0 | 713 |
| Same checkpoint, early layers only | 707 |
| Same checkpoint, late layers only | 710 |

These are exploratory comparisons. They do not prove a regularization or teacher-distillation explanation.

## Deployment identity

The final training checkpoint source SHA and exported shard identities are recorded in `release/checkpoint_manifest.json`. The physical-removal seed-0 rollout scored 713/800 and matched the prior branch-off task counts. Exported shards passed retained-tensor equality, strict-compatible loading and a captured action-batch replay, but were not rerun through a separate new full 800-episode evaluation.

Historical full-model verification used a larger research snapshot with inactive auxiliary code. This repository instead ports only the minimal Perception changes onto the pinned upstream base. Its own source, numerical head-parity and gradient checks must be distinguished from the earlier artifact checks. New preparation checks are recorded separately in `release/preparation_checks.json` when completed.

## Original evaluation files

The historical task-resident dynamic scheduling and multi-seed wrappers are deliberately not imported. The original evaluator retains its own seed placement and task execution behavior. The unchanged original evaluator is not claimed to reproduce a historical seed-104 score. See [evaluation protocol](evaluation.md).

No model training, model selection, full benchmark evaluation or public upload is performed by repository preparation.
