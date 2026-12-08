"""Strict model-only initialization for Perception fine-tuning."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForImageTextToText

from simplememvla.model import SimpleMemVLAConfig, SimpleMemVLAForActionPrediction
from simplememvla.model.dit_action_head import DiTActionHead


def read_checkpoint(path: str) -> dict[str, torch.Tensor]:
    root = Path(path)
    index = root/'model.safetensors.index.json'
    if not index.exists():
        return load_file(str(root/'model.safetensors'))
    weight_map = json.loads(index.read_text())['weight_map']
    state = {}
    for shard in sorted(set(weight_map.values())):
        values = load_file(str(root/shard))
        if state.keys() & values.keys():
            raise ValueError('Duplicate tensor names across checkpoint shards')
        state.update(values)
    if set(state) != set(weight_map):
        raise ValueError('Checkpoint index does not match the shard tensor names')
    return state


def load_for_finetuning(path, dtype, attn_implementation, perception_layers):
    config = SimpleMemVLAConfig.from_pretrained(path)
    source_has_perception = bool(config.use_perception_attention)
    if source_has_perception and list(config.perception_layers) != list(perception_layers):
        raise ValueError('Cannot change insertion layers when resuming trained Perception weights')
    backbone_config = AutoConfig.for_model(**dict(config.backbone_config))
    kwargs = {'attn_implementation': attn_implementation} if attn_implementation else {}
    backbone = AutoModelForImageTextToText.from_config(backbone_config, **kwargs)
    # Match the recorded loader: preserve fp32 rotary buffers while casting parameters.
    for parameter in backbone.parameters():
        parameter.data = parameter.data.to(dtype=dtype)
    model = SimpleMemVLAForActionPrediction(config=config, backbone=backbone)
    state = read_checkpoint(path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    del state
    print('INITIAL_LOAD missing_keys=', missing, 'unexpected_keys=', unexpected, flush=True)
    # A saved tied output embedding may be omitted only if it truly shares storage.
    if config.backbone_config.get('tie_word_embeddings', False):
        model.backbone.tie_weights()
        if model.backbone.get_input_embeddings().weight is model.backbone.get_output_embeddings().weight:
            missing = [key for key in missing if key.endswith('lm_head.weight') is False]
    if missing or unexpected:
        raise RuntimeError(f'Original checkpoint mismatch: missing={missing}, unexpected={unexpected}')

    if not source_has_perception:
        if config.dit_depth != 16 or list(perception_layers) != [3, 7, 11, 15]:
            raise ValueError('This release reproduces a 16-block head with insertion layers [3,7,11,15]')
        head = DiTActionHead(
            vlm_hidden_size=config.hidden_size, action_dim=config.action_dim,
            action_horizon=config.action_horizon, hidden_size=config.dit_hidden_size,
            depth=config.dit_depth, num_heads=config.dit_num_heads,
            mlp_ratio=config.dit_mlp_ratio, dropout=config.dit_dropout,
            rope_theta=config.dit_rope_theta, mrope_section=config.dit_mrope_section,
            partial_rotary_factor=config.dit_partial_rotary_factor,
            use_proprio=config.use_proprio, state_dim=config.state_dim,
            state_dropout_prob=config.state_dropout_prob,
            perception_dim=config.hidden_size, perception_layers=perception_layers,
        )
        missing, unexpected = head.load_state_dict(model.action_head.state_dict(), strict=False)
        allowed = {name for name in head.state_dict() if name.startswith('perception_')}
        print('NEW_BRANCH missing_keys=', missing, 'unexpected_keys=', unexpected, flush=True)
        if set(missing) != allowed or unexpected:
            raise RuntimeError('Only new Perception keys may be initialized')
        model.action_head = head
        config.use_perception_attention = True
        config.perception_layers = list(perception_layers)
    model.action_head.to(dtype=dtype)
    model.config.freeze_backbone = False
    model.requires_grad_(True)
    return model
