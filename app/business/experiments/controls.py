"""Causal controls with private deterministic sampling, never global RNG changes."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.interval_evidence import IntervalRelationEvidence


PRIME = 2147483647


def mix_integer(value):
    value = torch.remainder(value, PRIME)
    value = value ^ (value >> 16)
    value = torch.remainder(value * 1103515245 + 12345, PRIME)
    value = value ^ (value >> 13)
    value = torch.remainder(value * 48271 + 1, PRIME)
    return value ^ (value >> 16)


def prefix_keys(users, items, seed):
    positions = torch.arange(items.size(1), device=items.device, dtype=torch.long)
    prefix = torch.remainder(((items.long() + 17) * (positions + 1)).cumsum(-1), PRIME)
    return mix_integer(users.long()[:, None] * 48271 + prefix * 69621
                       + int(seed) * 1664525 + (positions + 1) * 1013904223)


def reassign_time(users, items, times, seed):
    """Sample with replacement from valid donors at or before each position."""
    if items.ndim != 2 or times.shape != items.shape or users.shape != items.shape[:1]:
        raise ValueError('Require users [B], items/times [B,L]')
    if not torch.isfinite(times).all():
        raise ValueError('Time input must be finite')
    length = items.size(1)
    positions = torch.arange(length, device=items.device).expand_as(items)
    valid = (items > 0) & (times >= 0)
    counts = valid.long().cumsum(-1)
    ordinal = prefix_keys(users, items, seed) % counts.clamp_min(1)
    donors = torch.where(valid, positions, length).sort(-1).values.gather(1, ordinal)
    enabled = valid & (counts >= 2)
    donors = torch.where(enabled, donors, positions)
    result = torch.where(enabled, times.gather(1, donors), times)
    return result, donors, enabled


class LocalLinear(nn.Module):
    """Linear initialized through a private generator after historical init."""
    def __init__(self, input_dim, output_dim, generator):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(output_dim, input_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim))
        nn.init.xavier_uniform_(self.weight, generator=generator)

    def forward(self, value):
        return F.linear(value, self.weight, self.bias)


class SemanticCapacityControl(nn.Module):
    def __init__(self, hidden_size, target_parameters, alpha, gate_bias,
                 dropout=0.0, tolerance=0.05, seed=92023, eps=1e-12):
        super().__init__()
        if target_parameters <= 0 or not 0 < tolerance <= 0.10:
            raise ValueError('Require positive target and tolerance in (0,0.10]')
        width = min(range(1, max(32, hidden_size * 16) + 1),
                    key=lambda w: abs(w * w + (5 * hidden_size + 4) * w + 5 * hidden_size - target_parameters))
        generator = torch.Generator(device='cpu').manual_seed(int(seed))
        self.network = nn.Sequential(
            LocalLinear(2 * hidden_size, width, generator),
            nn.LayerNorm(width, eps=eps), nn.GELU(), nn.Dropout(dropout),
            LocalLinear(width, width, generator), nn.GELU(), nn.Dropout(dropout),
            LocalLinear(width, 3 * hidden_size, generator),
        )
        self.behavior_norm = nn.LayerNorm(hidden_size, eps=eps)
        self.alpha = float(alpha)
        self.gate_bias = float(gate_bias)
        with torch.no_grad():
            self.network[-1].bias[2 * hidden_size:].fill_(gate_bias)
        actual = sum(p.numel() for p in self.parameters())
        difference = abs(actual - target_parameters) / target_parameters
        if difference > tolerance:
            raise ValueError(f'Cannot match active capacity: target={target_parameters}, actual={actual}, diff={difference}')
        self.capacity = dict(target_parameters=target_parameters, actual_parameters=actual,
                             relative_difference=difference, hidden_width=width,
                             tolerance=tolerance, initialization_seed=int(seed))

    def forward(self, item_emb, behavior_emb, times):
        # The numerical time values never enter the network; only the original mask does.
        gain, shift, gate = self.network(torch.cat([item_emb, behavior_emb], -1)).chunk(3, -1)
        delta = self.alpha * (gain.tanh() * self.behavior_norm(behavior_emb) + shift.tanh())
        return behavior_emb + (times >= 0).unsqueeze(-1).to(delta.dtype) * gate.sigmoid() * delta


class MatchedPrefixEvidence(IntervalRelationEvidence):
    """Same rank/parameters as interval; replace only the witness location rule."""
    def __init__(self, head_dim, num_heads, rank=16, seed=82023):
        super().__init__(head_dim, num_heads, rank=rank, variant='interval')
        self.sampling_seed = int(seed)
        self.sample_users = None
        self.sample_items = None
        self.first_selection_audit = None

    def set_context(self, users, items):
        self.sample_users = users.detach()
        self.sample_items = items.detach()

    def sampling_layout(self, allowed):
        batch, length, _ = allowed.shape
        positions = torch.arange(length, device=allowed.device)
        valid = allowed.diagonal(dim1=-2, dim2=-1)
        allowed = allowed & valid[:, :, None] & valid[:, None, :]
        strict = allowed & (positions[None, :] < positions[:, None])[None]
        if self.sample_users is None:
            users = torch.arange(1, batch + 1, device=allowed.device)
            items = (positions + 1)[None].expand(batch, -1) * valid.long()
        else:
            users, items = self.sample_users, self.sample_items
            if items.shape != (batch, length) or users.shape != (batch,):
                raise ValueError('Sampling context does not match current batch')
        query_keys = prefix_keys(users, items, self.sampling_seed)
        scores = mix_integer(query_keys[:, :, None] + (positions[None, None, :] + 1) * 104729)
        scores = scores.masked_fill(~strict, PRIME)
        order = scores.argsort(dim=-1, stable=True)
        inverse = order.argsort(dim=-1, stable=True)
        count = strict.sum(-1, keepdim=True) - strict.long().cumsum(-1)
        exclude_key = inverse < count
        end = count + exclude_key.long()
        return allowed, strict, order, count, exclude_key, end

    def _audit_first_selection(self, allowed, strict, order, count):
        if self.first_selection_audit is not None:
            return
        a, s, p, m = [x[:4].detach().cpu().tolist() for x in (allowed, strict, order, count)]
        audit = dict(scope='first_forward_up_to_4_sequences_only', pairs=0,
                     different_sets=0, identical_sets=0, count_failures=0,
                     invalid_or_endpoint_failures=0)
        for b in range(len(a)):
            for i in range(len(a[b])):
                for j in range(len(a[b][i])):
                    if not a[b][i][j] or m[b][i][j] == 0:
                        continue
                    selected = [k for k in p[b][i] if s[b][i][k] and k != j][:m[b][i][j]]
                    interval = [k for k in range(j + 1, i) if s[b][i][k]]
                    audit['pairs'] += 1
                    audit['count_failures'] += int(len(selected) != len(interval))
                    audit['invalid_or_endpoint_failures'] += int(any(k >= i or k == j or not s[b][i][k] for k in selected))
                    audit['identical_sets' if set(selected) == set(interval) else 'different_sets'] += 1
        self.first_selection_audit = audit

    def forward(self, query, key, bounded_matching, attention_mask=None):
        batch, heads, length, _ = query.shape
        positions = torch.arange(length, device=query.device)
        causal = positions[None, :] <= positions[:, None]
        if attention_mask is not None and attention_mask.dtype == torch.bool:
            raise ValueError('Expected additive attention mask')
        allowed = causal[None].expand(batch, -1, -1) if attention_mask is None else (
            (attention_mask[:, 0] > -1).expand(batch, length, length) & causal)
        allowed, strict, order, count, exclude_key, end = self.sampling_layout(allowed)
        weights = bounded_matching.exp() * strict[:, None].to(query.dtype)
        q = torch.einsum('bhid,hdr->bhir', query, self.query_projection)
        k = torch.einsum('bhjd,hdr->bhjr', key, self.key_projection)
        witness = torch.einsum('bhkd,hdr->bhkr', (query + key) * 0.5, self.witness_projection)
        witness = torch.einsum('bhkr,hrs->bhks', witness, self.readout)
        weighted = weights[..., None] * witness[:, :, None]
        gather = order[:, None, :, :, None].expand(batch, heads, length, length, self.rank)
        sorted_values = weighted.gather(3, gather)
        prefix = torch.cat([weighted.new_zeros(batch, heads, length, 1, self.rank), sorted_values.cumsum(3)], 3)
        sorted_weights = weights.gather(3, order[:, None].expand(batch, heads, length, length))
        mass = torch.cat([weights.new_zeros(batch, heads, length, 1), sorted_weights.cumsum(3)], 3)
        end_rank = end[:, None, :, :, None].expand(batch, heads, length, length, self.rank)
        numerator = prefix.gather(3, end_rank) - weighted * exclude_key[:, None, :, :, None]
        denominator = mass.gather(3, end[:, None].expand(batch, heads, length, length)) - weights * exclude_key[:, None]
        nonempty = allowed & (count > 0)
        context = numerator / denominator.clamp_min(1e-6)[..., None]
        context = context * nonempty[:, None, :, :, None]
        correction = (q[:, :, :, None] * k[:, :, None] * context).sum(-1) / math.sqrt(self.rank)
        selected = correction.detach().masked_select(allowed[:, None].expand_as(correction))
        self.last_diagnostics = dict(
            evidence_pair_fraction=nonempty.sum().to(query.dtype) / allowed.sum().clamp_min(1),
            correction_mean_abs=selected.abs().mean() if selected.numel() else correction.new_zeros(()),
            correction_norm=correction.detach().norm(),
            mean_readout_norm=self.readout.detach().norm(dim=(-2, -1)).mean(),
        )
        self._audit_first_selection(allowed, strict, order, count)
        return correction
