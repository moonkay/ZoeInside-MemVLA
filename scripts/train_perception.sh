#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
exec torchrun --nproc_per_node="${GPUS_PER_NODE:-4}" \
  --master_port="${MASTER_PORT:-29651}" train_perception.py \
  --benchmark robomme \
  --init_checkpoint "${INIT_CHECKPOINT:?set INIT_CHECKPOINT}" \
  --root "${ROOT_DIR:?set ROOT_DIR}" \
  --output_dir "${OUTPUT_DIR:?set an independent OUTPUT_DIR}" \
  --variable_history false --dtype bfloat16 \
  --per_device_train_batch_size 4 --gradient_accumulation_steps 1 \
  --max_steps "${MAX_STEPS:-20000}" --save_steps 1000 --save_total_limit 20 \
  --save_only_model true --warmup_steps 200 \
  --backbone_lr 1e-6 --action_head_lr 1e-5 \
  --deepspeed configs/zero2.json --bf16 true --tf32 true \
  --gradient_checkpointing true --dataloader_num_workers 4 \
  --logging_steps 10 --seed 429 --report_to none "$@"
