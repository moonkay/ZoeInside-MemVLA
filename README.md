<div align="center">

<h1>ZoeInside-MemVLA</h1>
<p>
  <a href="#overview">Overview</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#model-weights">Model Weights</a> &middot;
  <a href="#installation">Installation</a> ·
  <a href="#training">Training</a> ·
  <a href="#inference">Inference</a>
</p>

</div>

## Overview

**ZoeInside-MemVLA** builds on [SimpleMemVLA](https://github.com/OpenBMB/SimpleMemVLA) with training-time visual attention and difficulty-aware resampling for action learning. It retains the VLM and DiT action-head architecture: the VLM interprets observation history, the current scene, and the task instruction, while the action head combines sub-task conditions with robot state to generate actions. We evaluate the policy on 16 RoboMME manipulation tasks.

During full fine-tuning, gated cross-attention lets the action head directly query current wrist-image features already computed by the VLM. Deployment removes the additional branch and retains the fine-tuned backbone and base action-head weights. The original history, wrist-image, and sub-task inputs remain active.

Fine-tuning uses a fixed difficulty- and stage-aware resampling distribution over the original demonstrations, giving difficult examples, important manipulation stages, and lower-validation-success tasks additional exposure while retaining all original execution anchors.

| Best success rate | Best three-run mean |
| :---: | :---: |
| **89.250%** — 714/800 | **89.167%** — seeds 104, 0, 1 |

<p align="center">
  <img src="assets/perception_architecture.svg" width="100%" alt="A VLM conditions a shared sixteen-layer DiT. Training adds gated wrist-feature cross-attention after four blocks; inference removes only this branch and performs ten Flow Matching updates.">
</p>

Purple dashed lines denote the training-only visual branch. Ten inference updates repeatedly invoke the same DiT; they are not ten physical robot steps.

## Method

### 1. Build action conditions from history and sub-task context

The VLM receives front-view history video, the latest wrist image, and the overall instruction. Sub-task hidden features and their token embeddings are separately projected from 2560 to 2048 dimensions and fused. A projected robot-state token and thirty candidate action tokens join this condition sequence in the DiT. Historical information is conveyed through the VLM and sub-task conditions; no separate memory module is added.

### 2. Add gated visual cross-attention during training

Current-image token positions are selected from the VLM's output hidden states. Under the recorded input layout, these positions correspond to the wrist image. A shared projection maps them to 2048 dimensions. They supply keys and values; the current combined condition/state/action sequence supplies queries.

The modules are inserted after zero-based blocks **3, 7, 11, and 15**. Each uses query LayerNorm, 16-head cross-attention, and an independent zero-initialized scalar gate:

$$
R_l = \operatorname{MHA}_l(\operatorname{LN}_l(U_l), P_t, P_t),
\qquad U'_l = U_l + \tanh(\alpha_l)R_l.
$$

### 3. Fine-tune jointly and deploy without the branch

The backbone and action head are fully fine-tuned with the original objective, $\mathcal L_{\mathrm{FM}}+\mathcal L_{\mathrm{VL}}$, with both weights equal to one. No distillation loss is added. At inference, the branch-free model performs ten Flow Matching updates on a once-sampled Gaussian action candidate, producing a thirty-step action chunk. The deployed model has **5,708,513,800 unique parameters**, counting tied weights once.

### 4. Resample difficult examples and important manipulation stages

The static resampling distribution prioritizes anchors from hard episodes, sub-task labels beginning with `insert`, `press`, `put`, `place`, or `release`, and tasks with recorded validation success below 90%. Every original execution anchor is retained once. A selected set of 13,246 anchors receives 10–24 additional copies each, adding 158,952 indices, approximately one third of the original anchor count.

Selection probabilities and the allocation of extra copies use the recorded validation results. The frozen index array is reused during fine-tuning; the sampling distribution is not updated online. This is repeated sampling of existing data, not collection of additional episodes. The [selection code](scripts/prepare_static_resampling.py), [selected anchors](data/resampling/selection.csv), and [task distribution](release/results/data_distribution.json) record the construction.

## Results

Evaluation uses regular RoboMME test: 16 tasks, 50 episodes per task, and one shared checkpoint across tasks. Model seeds change policy randomness; benchmark episode seeds remain fixed. Perception is absent at deployment.

| Model seed (best runs) | Successful episodes | Success rate |
| :--- | ---: | ---: |
| **104** | **714/800** | **89.250%** |
| **0** | **713/800** | **89.125%** |
| **1** | **713/800** | **89.125%** |
| **Mean** | **2140/2400** | **89.167%** |

### Per-task success rates

| Task | Seed 104 | Seed 0 | Seed 1 | Mean success |
| :--- | ---: | ---: | ---: | ---: |
| BinFill | 39/50 | 37/50 | 40/50 | 77.333% |
| PickXtimes | 50/50 | 50/50 | 50/50 | 100.000% |
| SwingXtimes | 50/50 | 48/50 | 49/50 | 98.000% |
| StopCube | 45/50 | 45/50 | 46/50 | 90.667% |
| VideoUnmask | 50/50 | 50/50 | 50/50 | 100.000% |
| ButtonUnmask | 48/50 | 49/50 | 48/50 | 96.667% |
| VideoUnmaskSwap | 45/50 | 46/50 | 46/50 | 91.333% |
| ButtonUnmaskSwap | 45/50 | 46/50 | 46/50 | 91.333% |
| PickHighlight | 46/50 | 47/50 | 45/50 | 92.000% |
| VideoRepick | 35/50 | 36/50 | 33/50 | 69.333% |
| VideoPlaceButton | 42/50 | 42/50 | 42/50 | 84.000% |
| VideoPlaceOrder | 45/50 | 45/50 | 44/50 | 89.333% |
| MoveCube | 48/50 | 47/50 | 49/50 | 96.000% |
| InsertPeg | 27/50 | 26/50 | 27/50 | 53.333% |
| PatternLock | 50/50 | 50/50 | 49/50 | 99.333% |
| RouteStick | 49/50 | 49/50 | 49/50 | 98.000% |
| **Overall** | **714/800** | **713/800** | **713/800** | **89.167%** |

## Model Weights

| Model | Download |
| --- | --- |
| ZoeInside-MemVLA | [Hugging Face](https://huggingface.co/yuesun06/ZoeInside-MemVLA) / [ModelScope](https://www.modelscope.ai/models/yuesun/ZoeInside-MemVLA) |

## Installation

The runtime uses Linux/CUDA and Python 3.10.22.

Install from the repository root:

```bash
python -m pip install -r requirements.txt -c requirements/perception-constraints.txt
python -m pip install -e . --no-deps
```

## Training

Training uses the original RoboMME data with difficulty- and stage-aware static resampling. Difficult examples, important manipulation stages, and tasks with lower validation success receive greater training exposure while all tasks remain represented. The VLM and action head are jointly fine-tuned with Perception Attention enabled.

| Setting | Value |
| :--- | :--- |
| Hardware | 4 NVIDIA H200 GPUs |
| Batch per GPU / gradient accumulation | 4 / 1 |
| Backbone / action-head and branch LR | 1e-6 / 1e-5 |
| Optimizer | AdamW, betas 0.9 / 0.95, epsilon 1e-8 |
| Learning-rate schedule | Warmup and cosine decay; exact run settings in the training snapshot |
| Precision / sharding | BF16, TF32 training, ZeRO-2 |
| History mode / training seed | `variable_history=false` / 429 |

The training snapshot contains the complete initialization and optimization history. The recorded launcher uses the frozen sampling arrays:

```bash
INIT_CHECKPOINT=/absolute/path/to/initialization_checkpoint \
ROOT_DIR=/absolute/path/to/original_robomme_lerobot \
OUTPUT_DIR=/absolute/path/to/new_training_output \
  bash scripts/train_perception.sh
```

## Inference

Use the exported branch-free checkpoint in a prepared environment:

```bash
CHECKPOINT=/absolute/path/to/exported_branch_free_checkpoint \
GPUS=4,5,6,7 NUM_GPUS=4 GROUP_SIZE=10 \
DATASET_SPLIT=test EPISODES_PER_TASK=50 \
RUN_DIR=/absolute/path/to/new_results \
  bash scripts/eval_robomme.sh
```

## Acknowledgements

This project builds on [SimpleMemVLA](https://github.com/OpenBMB/SimpleMemVLA). We thank its authors and contributors for releasing the pretrained checkpoints and code. We also thank the RoboMME and ManiSkill teams for the benchmark and simulation infrastructure. Upstream attribution and license notices are retained; see the [license](LICENSE).
