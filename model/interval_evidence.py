"""Pair-specific interval evidence for IEGA."""
import math

import torch
from torch import nn


class IntervalRelationEvidence(nn.Module):
    def __init__(self, head_dim, num_heads, rank=16, variant='interval'):
        super().__init__()
        if not 1 <= rank <= head_dim or num_heads < 1:
            raise ValueError('Require 1 <= interval_rank <= head_dim and positive heads')
        if variant != 'interval':
            raise ValueError('Expected interval evidence')
        self.rank = rank
        self.variant = variant
        # Trainable, deterministic coordinate projections; no new RNG draws.
        identity = torch.eye(head_dim, rank).unsqueeze(0).repeat(num_heads, 1, 1)
        self.query_projection = nn.Parameter(identity.clone())
        self.key_projection = nn.Parameter(identity.clone())
        self.witness_projection = nn.Parameter(identity.clone())
        self.readout = nn.Parameter(torch.zeros(num_heads, rank, rank))
        self.last_diagnostics = {}

    def forward(self, query, key, bounded_matching, attention_mask=None):
        batch, heads, length, _ = query.shape
        if attention_mask is not None and attention_mask.dtype == torch.bool:
            raise ValueError('Expected original additive attention mask')
        positions = torch.arange(length, device=query.device)
        causal = positions[None, :] <= positions[:, None]
        if attention_mask is None:
            allowed = causal[None].expand(batch, -1, -1)
        else:
            allowed = (attention_mask[:, 0] > -1).expand(batch, length, length) & causal
        valid = allowed.diagonal(dim1=-2, dim2=-1)
        allowed = allowed & valid[:, :, None] & valid[:, None, :]
        strict = allowed & (positions[None, :] < positions[:, None])[None]
        # Matching is tanh(original pre-activation / temperature), hence exp is
        # bounded. No future-dependent softmax normalizer is introduced.
        weights = bounded_matching.exp() * strict[:, None].to(query.dtype)
        q = torch.einsum('bhid,hdr->bhir', query, self.query_projection)
        k = torch.einsum('bhjd,hdr->bhjr', key, self.key_projection)
        witness = torch.einsum('bhkd,hdr->bhkr', (query + key) * 0.5, self.witness_projection)
        # Move the linear readout before summation; equivalent to W*u_ij, but
        # no [batch,head,i,j,k,rank] tensor and no cubic enumeration.
        witness = torch.einsum('bhkr,hrs->bhks', witness, self.readout)
        weighted = weights[..., None] * witness[:, :, None]
        total = weighted.sum(dim=-2, keepdim=True)
        mass = weights.sum(dim=-1, keepdim=True)
        numerator = total - weighted.cumsum(dim=-2)
        denominator = mass - weights.cumsum(dim=-1)
        count = strict.sum(-1, keepdim=True) - strict.long().cumsum(-1)
        has_evidence = allowed & (count > 0)
        # Positive weight >= exp(-1), so clamping to 1e-6 does not change any
        # nonempty interval. Count mask handles exact empty-interval fallback.
        context = numerator / denominator.clamp_min(1e-6)[..., None]
        context = context * has_evidence[:, None, :, :, None]
        correction = (q[:, :, :, None] * k[:, :, None] * context).sum(-1) / math.sqrt(self.rank)
        eligible = allowed[:, None].expand_as(correction)
        selected = correction.detach()[eligible]
        self.last_diagnostics = dict(
            evidence_pair_fraction=has_evidence.sum().to(query.dtype) / allowed.sum().clamp_min(1),
            correction_mean_abs=selected.abs().mean() if selected.numel() else correction.new_zeros(()),
            correction_norm=correction.detach().norm(),
            mean_readout_norm=self.readout.detach().norm(dim=(-2, -1)).mean(),
        )
        return correction
