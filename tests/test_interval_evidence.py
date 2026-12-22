import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model.interval_evidence import IntervalRelationEvidence
from model.model import BLADE
from time_utils import DynamicBehaviorIntensityBias
from helpers import toy_config, toy_inputs, test_workdir


def sample(device='cpu', dtype=torch.float64):
    torch.manual_seed(7)
    q = torch.randn(2, 2, 5, 4, device=device, dtype=dtype)
    k = torch.randn_like(q)
    valid = torch.tensor([[0, 1, 1, 1, 1], [0, 0, 1, 1, 1]], device=device).bool()
    allowed = valid[:, :, None] & valid[:, None, :] & torch.ones(5, 5, device=device).bool().tril()
    mask = (~allowed[:, None]).to(dtype) * -10000
    matching = ((q @ k.transpose(-2, -1)) / 2).tanh()
    return q, k, matching, mask, allowed


def learned(device='cpu', dtype=torch.float64):
    layer = IntervalRelationEvidence(4, 2, rank=2).to(device=device, dtype=dtype)
    with torch.no_grad():
        layer.readout.normal_(std=0.1)
    return layer


class IntervalTests(unittest.TestCase):
    def test_explicit_triple_loop_formula(self):
        q, k, matching, mask, allowed = sample()
        layer = learned()
        actual = layer(q, k, matching, mask)
        expected = torch.zeros_like(actual)
        for b in range(2):
            for h in range(2):
                for i in range(5):
                    for j in range(5):
                        if not allowed[b, i, j]:
                            continue
                        ids = [index for index in range(j + 1, i) if allowed[b, i, index]]
                        if not ids:
                            continue
                        weights = matching[b, h, i, ids].exp()
                        values = ((q[b, h, ids] + k[b, h, ids]) / 2) @ layer.witness_projection[h]
                        context = (weights[:, None] * values).sum(0) / weights.sum()
                        context = context @ layer.readout[h]
                        endpoint = (q[b, h, i] @ layer.query_projection[h]) * (k[b, h, j] @ layer.key_projection[h])
                        expected[b, h, i, j] = (endpoint * context).sum() / math.sqrt(2)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)

    def test_empty_adjacent_diagonal_future_zero(self):
        q, k, matching, mask, allowed = sample()
        actual = learned()(q, k, matching, mask)
        for i in range(5):
            for j in range(5):
                if j >= i - 1:
                    self.assertEqual(actual[:, :, i, j].count_nonzero().item(), 0)
        self.assertEqual(actual.masked_select(~allowed[:, None].expand_as(actual)).count_nonzero().item(), 0)
        mask.fill_(-10000)
        self.assertEqual(learned()(q, k, matching, mask).count_nonzero().item(), 0)

    def test_interval_responds_to_middle_not_earlier_history(self):
        q, k, _, _, _ = sample()
        mask = (~torch.ones(5, 5).bool().tril())[None, None].double() * -10000
        layer = learned()
        result = layer(q, k, ((q @ k.transpose(-2, -1)) / 2).tanh(), mask)
        q2, k2 = q.clone(), k.clone()
        q2[:, :, 2] += 2
        k2[:, :, 2] -= 1
        changed = layer(q2, k2, ((q2 @ k2.transpose(-2, -1)) / 2).tanh(), mask)
        self.assertGreater((result[:, :, 4, 1] - changed[:, :, 4, 1]).abs().sum().item(), 1e-8)
        q2, k2 = q.clone(), k.clone()
        q2[:, :, 0] += 3
        k2[:, :, 0] -= 2
        changed = layer(q2, k2, ((q2 @ k2.transpose(-2, -1)) / 2).tanh(), mask)
        torch.testing.assert_close(result[:, :, 4, 1], changed[:, :, 4, 1], atol=1e-10, rtol=1e-9)

    def test_unrestricted_prefix_is_not_an_interval_variant(self):
        with self.assertRaises(ValueError):
            IntervalRelationEvidence(4, 2, rank=2, variant='prefix')

    def test_not_just_multiplying_original_pair_score(self):
        q = torch.tensor([[[[0., 0.], [1., 0.], [1., 1.]]]])
        k = torch.tensor([[[[1., -1.], [1., 0.], [0., 0.]]]])
        layer = IntervalRelationEvidence(2, 1, rank=2)
        with torch.no_grad():
            layer.readout[0].copy_(torch.eye(2))
        base = (q @ k.transpose(-2, -1)) / math.sqrt(2)
        self.assertEqual(base[0, 0, 2, 0].item(), 0)
        self.assertGreater(layer(q, k, base.tanh())[0, 0, 2, 0].abs().item(), 0)

    def test_no_future_dependence(self):
        q, k, matching, mask, _ = sample()
        layer = learned()
        expected = layer(q, k, matching, mask)
        q2, k2 = q.clone(), k.clone()
        q2[:, :, -1] = 100
        k2[:, :, -1] = -100
        actual = layer(q2, k2, ((q2 @ k2.transpose(-2, -1)) / 2).tanh(), mask)
        torch.testing.assert_close(expected[:, :, :-1], actual[:, :, :-1], rtol=0, atol=0)

    def test_initial_rng_neutral_and_readout_learns(self):
        state = torch.get_rng_state()
        layer = IntervalRelationEvidence(4, 2, rank=2)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        q, k, matching, mask, _ = sample(dtype=torch.float32)
        correction = layer(q, k, matching, mask)
        self.assertEqual(correction.count_nonzero().item(), 0)
        correction.sum().backward()
        self.assertGreater(layer.readout.grad.abs().sum().item(), 0)
        self.assertEqual(layer.query_projection.grad.count_nonzero().item(), 0)

    def test_gradcheck(self):
        q, k, _, mask, _ = sample()
        layer = learned()
        q.requires_grad_()
        k.requires_grad_()
        def function(a, b):
            return layer(a, b, ((a @ b.transpose(-2, -1)) / 2).tanh(), mask)
        self.assertTrue(torch.autograd.gradcheck(function, (q, k), fast_mode=True))

    def test_original_tdbia_integration_order(self):
        torch.manual_seed(9)
        bias = DynamicBehaviorIntensityBias(8, 2, alpha_max=.1, alpha_init=.03, dropout_prob=0.).double()
        bias.interval_evidence = learned()
        x, z = torch.randn(2, 5, 8).double(), torch.randn(2, 5, 8).double()
        _, _, _, mask, allowed = sample()
        context = torch.cat([bias.sequence_norm(x), bias.behavior_norm(z)], -1)
        q = bias.query_proj(context).view(2, 5, 2, 4).permute(0, 2, 1, 3)
        k = bias.key_proj(context).view(2, 5, 2, 4).permute(0, 2, 1, 3)
        raw = (q @ k.transpose(-2, -1)) / 2
        corrected = (raw + bias.interval_evidence(q, k, raw.tanh(), mask)).tanh()
        old_valid = (mask > -1).double()
        mean = (corrected * old_valid).sum(-1, keepdim=True) / old_valid.sum(-1, keepdim=True).clamp_min(1)
        expected = (corrected - mean) * old_valid * (.1 * bias.raw_head_scale.tanh())[None, :, None, None]
        torch.testing.assert_close(bias(x, z, mask), expected, rtol=0, atol=0)

    def test_initial_full_model_weights_output_gradients_rng(self):
        for full in (False, True):
            with test_workdir() as work:
                config = toy_config(work, use_time=full, time_integration_stage='early' if full else 'none',
                                    dropout=.3, transformer_dropout=.3, dynamic_intensity_dropout=.1)
                torch.manual_seed(2023)
                old = BLADE(config)
                rng = torch.get_rng_state()
                torch.manual_seed(2023)
                new = BLADE(dict(config, tdbia_evidence='interval', interval_rank=2))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                for key, value in old.state_dict().items():
                    torch.testing.assert_close(value, new.state_dict()[key], rtol=0, atol=0)
                torch.manual_seed(88)
                expected = old(*toy_inputs())
                rng = torch.get_rng_state()
                expected.square().sum().backward()
                torch.manual_seed(88)
                actual = new(*toy_inputs())
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
                actual.square().sum().backward()
                for key, value in old.named_parameters():
                    other = dict(new.named_parameters())[key]
                    if value.grad is None:
                        self.assertIsNone(other.grad)
                    else:
                        torch.testing.assert_close(value.grad, other.grad, rtol=0, atol=0)

    def test_full_model_future_and_checkpoint(self):
        with test_workdir() as work:
            config = toy_config(work, tdbia_evidence='interval', interval_rank=2)
            model = BLADE(config).eval()
            with torch.no_grad():
                model.dynamic_behavior_intensity.interval_evidence.readout.normal_(std=.1)
            inputs = list(toy_inputs())
            expected = model(*inputs)
            inputs[1], inputs[3] = inputs[1].clone(), inputs[3].clone()
            inputs[1][:, -1], inputs[3][:, -1] = 22, 0
            actual = model(*inputs)
            keep = toy_inputs()[1][:, :-1] > 0
            torch.testing.assert_close(expected[:, :-1][keep], actual[:, :-1][keep], rtol=0, atol=0)
            path = work / 'model.pth'
            torch.save(model.state_dict(), path)
            restored = BLADE(config).eval()
            restored.load_state_dict(torch.load(path, weights_only=True))
            torch.testing.assert_close(expected, restored(*toy_inputs()), rtol=0, atol=0)

    def test_invalid_config(self):
        for kwargs in ({'rank': 0}, {'rank': 5}, {'variant': 'wrong'}):
            with self.assertRaises(ValueError):
                IntervalRelationEvidence(4, 2, **kwargs)
        with test_workdir() as work:
            with self.assertRaises(ValueError):
                BLADE(toy_config(work, tdbia_evidence='interval', interval_rank=2,
                                 use_dynamic_behavior_intensity=False))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_backward(self):
        q, k, matching, mask, _ = sample('cuda', torch.float32)
        layer = learned(device='cuda', dtype=torch.float32)
        layer(q, k, matching, mask).square().sum().backward()
        self.assertTrue(torch.isfinite(layer.readout.grad).all())


if __name__ == '__main__':
    unittest.main()
