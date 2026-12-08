"""Numerical parity, branch gradients and frozen-sampling checks; no robot eval."""
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simplememvla.model.dit_action_head import DiTActionHead
from simplememvla.data.resampling import load_static_subset

BASE = '9fce41c1da0ac36b940509e3c9c84e5a4b8cd16e'


def original_head():
    source = (ROOT/'tests/fixtures/upstream_dit_action_head.py').read_bytes()
    if hashlib.sha256(source).hexdigest() != '26363883a047d8dea684cfb5a0197374c2d5499708ebcf0bca679d80ed2925eb':
        raise ValueError('Pinned upstream reference file was modified')
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp)/'original_head.py'
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location('original_publication_head', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.DiTActionHead


class PerceptionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(429)
        kwargs = dict(vlm_hidden_size=12, action_dim=8, action_horizon=5, hidden_size=32,
                      depth=4, num_heads=4, mlp_ratio=2, rope_theta=10000,
                      mrope_section=[1, 1, 2], partial_rotary_factor=1, use_proprio=True, state_dim=8)
        self.base = original_head()(**kwargs).eval()
        # Exercise nonzero outputs and updates, not trivial zero-initialized equality.
        with torch.no_grad():
            for p in self.base.parameters():
                nn.init.normal_(p, std=.07)
        self.off = DiTActionHead(**kwargs).eval()
        self.off.load_state_dict(self.base.state_dict(), strict=True)
        self.on = DiTActionHead(**kwargs, perception_dim=12, perception_layers=[0, 1, 2, 3]).eval()
        missing, unexpected = self.on.load_state_dict(self.base.state_dict(), strict=False)
        self.assertEqual(set(missing), {k for k in self.on.state_dict() if k.startswith('perception_')})
        self.assertEqual(unexpected, [])
        self.hidden = torch.randn(2, 4, 12)
        self.kwargs = dict(condition_hidden_states=self.hidden, noisy_actions=torch.randn(2, 5, 8),
                           timesteps=torch.tensor([.9, .3]), condition_position_ids=torch.arange(4).view(1, 1, 4).expand(3, 2, 4),
                           condition_attention_mask=torch.ones(2, 4, dtype=torch.bool),
                           condition_token_embeds=torch.randn(2, 4, 12), state=torch.randn(2, 8))
        self.visual = dict(perception_tokens=torch.randn(2, 3, 12), perception_mask=torch.ones(2, 3, dtype=torch.bool))

    def test_disabled_branch_matches_upstream_forward_and_sampling(self):
        torch.testing.assert_close(self.base(**self.kwargs), self.off(**self.kwargs), rtol=0, atol=0)
        self.assertFalse(any(k.startswith('perception_') for k in self.off.state_dict()))
        kwargs = {k: v for k, v in self.kwargs.items() if k not in ('noisy_actions', 'timesteps')}
        torch.manual_seed(42)
        a = self.base.sample(**kwargs, num_steps=10)
        torch.manual_seed(42)
        b = self.off.sample(**kwargs, num_steps=10)
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_zero_gate_preserves_output_and_gradients_reach_new_parameters(self):
        expected = self.base(**self.kwargs)
        actual = self.on(**self.kwargs, **self.visual)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.square().mean().backward()
        self.assertGreater(float(self.on.perception_gate.grad.abs().sum()), 0)
        self.on.zero_grad()
        with torch.no_grad():
            self.on.perception_gate.fill_(.1)
        self.on(**self.kwargs, **self.visual).square().mean().backward()
        for name, param in self.on.named_parameters():
            if name.startswith('perception_'):
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                self.assertGreater(float(param.grad.abs().sum()), 0, name)

    def test_visual_tokens_exclude_video_and_keep_padding_mask(self):
        from types import SimpleNamespace
        from simplememvla.model.modeling_simplememvla import SimpleMemVLAForActionPrediction
        fake = SimpleNamespace(config=SimpleNamespace(use_perception_attention=True),
                               backbone=SimpleNamespace(config=SimpleNamespace(image_token_id=7)))
        h = torch.randn(2, 5, 12)
        ids = torch.tensor([[8, 7, 7, 2, 3], [8, 8, 7, 2, 3]])
        p, mask = SimpleMemVLAForActionPrediction._current_perception(fake, h, ids)
        self.assertEqual(tuple(p.shape), (2, 2, 12))
        self.assertEqual(mask.tolist(), [[True, True], [True, False]])
        torch.testing.assert_close(p[0], h[0, 1:3], rtol=0, atol=0)

    def test_frozen_sampling_rejects_a_different_anchor_order(self):
        from types import SimpleNamespace
        class Dataset:
            _anchor_indices = np.array([10, 20, 30])
            def __len__(self): return 3
            def __getitem__(self, i): return int(self._anchor_indices[i])
        with tempfile.TemporaryDirectory() as temp:
            a, i = Path(temp)/'a.npy', Path(temp)/'i.npy'
            np.save(a, [10, 20, 30]); np.save(i, [0, 1, 2, 1])
            subset = load_static_subset(Dataset(), str(a), str(i))
            self.assertEqual([subset[k] for k in range(4)], [10, 20, 30, 20])
            np.save(a, [20, 10, 30])
            with self.assertRaises(ValueError): load_static_subset(Dataset(), str(a), str(i))


if __name__ == '__main__':
    unittest.main()
