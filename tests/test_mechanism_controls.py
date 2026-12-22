import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.business.experiments.controls import MatchedPrefixEvidence, SemanticCapacityControl, reassign_time
from app.business.experiments.mechanism_model import BLADE as ControlledBLADE
from model.model import BLADE
from model.interval_evidence import IntervalRelationEvidence
from time_utils import TemporalBehaviorIntentModulator
from helpers import toy_config, toy_inputs, test_workdir


class ControlTests(unittest.TestCase):
    def test_causal_reassignment_mask_determinism_and_rng(self):
        u = torch.arange(1, 17)
        x = torch.arange(1, 13).expand(16, -1).clone()
        t = torch.arange(12).expand(16, -1).float().clone()
        x[:, :2] = 0
        t[:, :3] = -1
        state = torch.get_rng_state()
        a, donors, eligible = reassign_time(u, x, t, 72023)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(a, reassign_time(u, x, t, 72023)[0]))
        self.assertTrue(torch.equal(a >= 0, t >= 0))
        self.assertTrue((donors <= torch.arange(12)[None]).all())
        self.assertTrue(((t >= 0).gather(1, donors) | ~eligible).all())
        self.assertGreater((a != t).sum().item(), 0)
        self.assertTrue(torch.equal(a[:, :4], t[:, :4]))
        x2, t2 = x.clone(), t.clone()
        x2[:, 8:] = 999
        t2[:, 8:] = 12345
        changed = reassign_time(u, x2, t2, 72023)[0]
        self.assertTrue(torch.equal(a[:, :8], changed[:, :8]))

    def test_semantic_capacity_has_no_numerical_time_input(self):
        torch.manual_seed(4)
        original = TemporalBehaviorIntentModulator(8, 600., dropout_prob=0.)
        target = sum(p.numel() for p in original.parameters())
        before = torch.get_rng_state()
        layer = SemanticCapacityControl(8, target, .1, -1., seed=92023)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertLessEqual(layer.capacity['relative_difference'], .05)
        x, z = torch.randn(2, 5, 8), torch.randn(2, 5, 8)
        t = torch.tensor([[-1., 1., 3., 5., 8.], [-1., 0., 1., 2., 3.]])
        t2 = torch.where(t >= 0, t + 999, t)
        a, b = layer(x, z, t), layer(x, z, t2)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(a[:, 0], z[:, 0]))
        a.square().sum().backward()
        self.assertTrue(all(p.grad is not None for p in layer.parameters()))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in layer.parameters()))

    def sample(self, device='cpu'):
        torch.manual_seed(5)
        q = torch.randn(2, 2, 7, 4, dtype=torch.float64, device=device)
        k = torch.randn_like(q)
        valid = torch.tensor([[0, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]], device=device).bool()
        allowed = valid[:, :, None] & valid[:, None, :] & torch.ones(7, 7, device=device).bool().tril()
        mask = (~allowed[:, None]).double() * -10000
        layer = MatchedPrefixEvidence(4, 2, rank=2, seed=82023).to(device=device, dtype=torch.float64)
        with torch.no_grad():
            layer.readout.normal_(std=.1)
        return q, k, allowed, mask, layer

    def test_matched_prefix_exact_naive_formula(self):
        q, k, allowed, mask, layer = self.sample()
        matching = ((q @ k.transpose(-2, -1)) / 2).tanh()
        actual = layer(q, k, matching, mask)
        _, strict, order, count, _, _ = layer.sampling_layout(allowed)
        expected = torch.zeros_like(actual)
        for b in range(2):
            for i in range(7):
                for j in range(7):
                    if not allowed[b, i, j] or count[b, i, j] == 0:
                        continue
                    ids = [v for v in order[b, i].tolist() if strict[b, i, v] and v != j][:count[b, i, j]]
                    self.assertEqual(len(ids), int(count[b, i, j]))
                    self.assertTrue(all(v < i and v != j for v in ids))
                    for h in range(2):
                        weights = matching[b, h, i, ids].exp()
                        witness = ((q[b, h, ids] + k[b, h, ids]) / 2) @ layer.witness_projection[h]
                        context = ((weights[:, None] * witness).sum(0) / weights.sum()) @ layer.readout[h]
                        endpoint = (q[b, h, i] @ layer.query_projection[h]) * (k[b, h, j] @ layer.key_projection[h])
                        expected[b, h, i, j] = (endpoint * context).sum() / math.sqrt(2)
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
        self.assertEqual(layer.first_selection_audit['count_failures'], 0)
        self.assertEqual(layer.first_selection_audit['invalid_or_endpoint_failures'], 0)
        self.assertGreater(layer.first_selection_audit['different_sets'], 0)

    def test_matched_prefix_future_empty_and_gradients(self):
        q, k, allowed, mask, layer = self.sample()
        q.requires_grad_()
        k.requires_grad_()
        matching = ((q @ k.transpose(-2, -1)) / 2).tanh()
        actual = layer(q, k, matching, mask)
        q2, k2 = q.detach().clone(), k.detach().clone()
        q2[:, :, -1] += 100
        k2[:, :, -1] -= 10
        changed = layer(q2, k2, ((q2 @ k2.transpose(-2, -1)) / 2).tanh(), mask)
        torch.testing.assert_close(actual[:, :, :-1], changed[:, :, :-1], rtol=0, atol=0)
        self.assertEqual(actual.masked_select(~allowed[:, None].expand_as(actual)).count_nonzero().item(), 0)
        for i in range(7):
            self.assertEqual(actual[:, :, i, max(0, i - 1):].count_nonzero().item(), 0)
        actual.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters()))
        self.assertTrue(torch.isfinite(q.grad).all())
        empty = layer(q.detach(), k.detach(), matching.detach(), mask.fill_(-10000))
        self.assertEqual(empty.count_nonzero().item(), 0)

    def test_seeded_sampling_is_causal_and_parameter_matched(self):
        q, k, allowed, _, layer = self.sample()
        users = torch.tensor([1, 2])
        items = torch.arange(7)[None].expand(2, -1).clone()
        layer.set_context(users, items)
        before = torch.get_rng_state()
        first = layer.sampling_layout(allowed)[2]
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        items[:, -1] = 9999
        layer.set_context(users, items)
        second = layer.sampling_layout(allowed)[2]
        self.assertTrue(torch.equal(first[:, :-1], second[:, :-1]))
        reference = IntervalRelationEvidence(4, 2, rank=2)
        self.assertEqual(sum(p.numel() for p in layer.parameters()), sum(p.numel() for p in reference.parameters()))
        self.assertEqual(set(layer.state_dict()), set(reference.state_dict()))

    def test_legacy_none_subclass_is_exact(self):
        with test_workdir() as directory:
            for time_on, evidence in [(False, 'off'), (False, 'interval'), (True, 'off'), (True, 'interval')]:
                c = toy_config(directory, use_time=time_on, time_integration_stage='early' if time_on else 'none',
                               tdbia_evidence=evidence, interval_rank=2, mechanism_control='none')
                torch.manual_seed(2023)
                reference = BLADE(c)
                rng = torch.get_rng_state()
                torch.manual_seed(2023)
                controlled = ControlledBLADE(c)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertEqual(set(reference.state_dict()), set(controlled.state_dict()))
                for key, value in reference.state_dict().items():
                    self.assertTrue(torch.equal(value, controlled.state_dict()[key]), key)
                self.assertTrue(torch.equal(reference(*toy_inputs()), controlled(*toy_inputs())))

    def test_base_relation_only_preserves_endpoint_initialization(self):
        with test_workdir() as directory:
            config = toy_config(directory, tdbia_evidence='off', independent_behavior_relation=True,
                                mechanism_control='base_relation')
            torch.manual_seed(2023)
            reference = BLADE(config)
            state = torch.get_rng_state()
            reference.dynamic_behavior_intensity = None
            torch.manual_seed(2023)
            controlled = ControlledBLADE(config)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertIsNone(controlled.dynamic_behavior_intensity)
            self.assertTrue(torch.equal(reference(*toy_inputs()), controlled(*toy_inputs())))
            controlled(*toy_inputs()).square().sum().backward()
            selected = [p for n, p in controlled.named_parameters() if 'Q_behavior.weight' in n]
            self.assertTrue(selected)
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in selected))

    def test_matched_prefix_initial_model_and_rng_equal_full(self):
        with test_workdir() as directory:
            config = toy_config(directory, use_time=True, time_integration_stage='early',
                                tdbia_evidence='interval', interval_rank=2)
            torch.manual_seed(2023)
            reference = BLADE(config)
            state = torch.get_rng_state()
            torch.manual_seed(2023)
            controlled = ControlledBLADE(dict(config, mechanism_control='matched_prefix'))
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertEqual(set(reference.state_dict()), set(controlled.state_dict()))
            for key, value in reference.state_dict().items():
                self.assertTrue(torch.equal(value, controlled.state_dict()[key]), key)
            self.assertTrue(torch.equal(reference(*toy_inputs()), controlled(*toy_inputs())))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_cuda_matched_forward_backward(self):
        q, k, _, mask, layer = self.sample(device='cuda')
        actual = layer(q, k, ((q @ k.transpose(-2, -1)) / 2).tanh(), mask)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(torch.isfinite(layer.readout.grad).all())


if __name__ == '__main__':
    unittest.main()
