"""Train the visual branch with frozen hard-example resampling; no eval hooks."""
import os
from dataclasses import dataclass, field

import torch
from simplememvla.compat import apply_fla_torch_compat

apply_fla_torch_compat()

from transformers import AutoProcessor, HfArgumentParser, TrainerCallback, set_seed
from configs.sft_params import DataArguments, ModelArguments, SFTTrainingArguments
from simplememvla.data.collator import SimpleMemVLADataCollator
from simplememvla.data.dataset import SimpleMemVLADataset
from simplememvla.data.resampling import load_static_subset
from simplememvla.training.perception_checkpoint import load_for_finetuning
from simplememvla.training.sft_runner import TrainRunner
from train import _dtype_from_string, resolve_benchmark_defaults


@dataclass
class PerceptionModelArguments(ModelArguments):
    init_checkpoint: str = field(default='./checkpoints/initialization')
    perception_layers: list[int] = field(default_factory=lambda: [3, 7, 11, 15])


@dataclass
class ResampledDataArguments(DataArguments):
    anchor_indices_path: str = field(default='data/resampling/anchors.npy')
    sample_indices_path: str = field(default='data/resampling/indices.npy')


class PerceptionLogCallback(TrainerCallback):
    def on_log(self, args, state, control, model=None, **kwargs):
        if args.process_index == 0:
            values = model.action_head.perception_gate.detach().float().cpu().tolist()
            print('PERCEPTION_GATES', state.global_step, values, flush=True)


def train(model_args, data_args, training_args):
    set_seed(training_args.seed)
    spec = resolve_benchmark_defaults(data_args)
    if data_args.benchmark != 'robomme' or data_args.variable_history is not False:
        raise ValueError('The frozen resampling recipe requires RoboMME and variable_history=false')
    if model_args.freeze_backbone:
        raise ValueError('This release uses full fine-tuning of both backbone and action head')
    dtype = _dtype_from_string(model_args.dtype)
    if not isinstance(dtype, torch.dtype):
        raise ValueError('Use an explicit training dtype, for example bfloat16')
    processor = AutoProcessor.from_pretrained(
        model_args.init_checkpoint, trust_remote_code=model_args.trust_remote_code,
        padding_side='right', model_max_length=model_args.model_max_length,
    )
    base_dataset = SimpleMemVLADataset(data_args, spec)
    dataset = load_static_subset(base_dataset, data_args.anchor_indices_path, data_args.sample_indices_path)
    print('TRAIN_SAMPLING', {'anchors': len(base_dataset), 'sampled_indices': len(dataset)}, flush=True)
    model = load_for_finetuning(
        model_args.init_checkpoint, dtype, model_args.attn_implementation, model_args.perception_layers,
    )
    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    training_args.save_only_model = True
    os.makedirs(training_args.output_dir, exist_ok=True)
    runner = TrainRunner(
        model=model, training_args=training_args, train_dataset=dataset,
        data_collator=SimpleMemVLADataCollator(processor, max_length=model_args.model_max_length),
        resume_from_checkpoint=training_args.resume, processor=processor, data_root=data_args.root,
    )
    runner.trainer.add_callback(PerceptionLogCallback())
    runner.train()


if __name__ == '__main__':
    parser = HfArgumentParser((PerceptionModelArguments, ResampledDataArguments, SFTTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    train(model_args, data_args, training_args)
