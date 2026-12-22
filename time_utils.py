import math

import torch
from torch import nn


def _match_seq_len(x: torch.Tensor, target_len: int, pad_first: bool = True) -> torch.Tensor:
    """Align a [B, T] time feature tensor to the item sequence length."""
    cur_len = x.size(1)
    if cur_len == target_len:
        return x
    if cur_len == target_len - 1 and pad_first:
        return torch.cat([torch.zeros_like(x[:, :1]), x], dim=1)
    if cur_len > target_len:
        return x[:, -target_len:]

    pad_len = target_len - cur_len
    pad = torch.zeros(x.size(0), pad_len, dtype=x.dtype, device=x.device)
    if pad_first:
        return torch.cat([pad, x], dim=1)
    return torch.cat([x, pad], dim=1)


def preprocess_time_seq(
    time_seq: torch.Tensor,
    max_time: float,
    model_type: str = "user",
    pad_first: bool = True,
    target_len: int = None,
) -> torch.Tensor:
    """Preprocess timestamp or interval sequence for TSAPE-style time encoding.

    Args:
        time_seq: [B, T]. For ``model_type='user'`` this is usually absolute
            timestamps padded with 0. For ``model_type='interval'`` it is
            already adjacent time intervals, with negative values as padding.
        max_time: upper bound used for clipping and normalization.
        model_type: ``'user'`` means compute adjacent timestamp differences.
        pad_first: where to put zero padding when length alignment is needed.
        target_len: item sequence length. If provided, output is aligned to it.

    Returns:
        Tensor with shape [B, target_len, 1] if ``target_len`` is provided,
        otherwise [B, T', 1].
    """
    time_seq = time_seq.float()

    if model_type == "user":
        raw_diff = torch.diff(time_seq, dim=1)
        valid_pair = (time_seq[:, 1:] > 0) & (time_seq[:, :-1] > 0)
        time_diff = torch.where(valid_pair, raw_diff, torch.zeros_like(raw_diff))
    elif model_type == "interval":
        time_diff = time_seq
    else:
        time_diff = time_seq

    if target_len is not None:
        time_diff = _match_seq_len(time_diff, target_len, pad_first=pad_first)
    elif model_type == "user" and pad_first:
        time_diff = torch.cat([torch.zeros_like(time_seq[:, :1]), time_diff], dim=1)

    denom = float(max_time) if float(max_time) != 0.0 else 1.0
    time_diff = torch.clamp(time_diff, min=0.0, max=float(max_time)) / denom
    return time_diff.unsqueeze(-1)


def build_time_valid_mask(
    time_seq: torch.Tensor,
    model_type: str = "user",
    pad_first: bool = True,
    target_len: int = None,
) -> torch.Tensor:
    """Build [B, L, 1] mask for positions with valid time information."""
    if model_type == "user":
        valid = (time_seq[:, 1:] > 0) & (time_seq[:, :-1] > 0)
    elif model_type == "interval":
        valid = time_seq >= 0
    else:
        valid = time_seq > 0

    valid = valid.float()
    if target_len is not None:
        valid = _match_seq_len(valid, target_len, pad_first=pad_first)
    elif model_type == "user" and pad_first:
        valid = torch.cat([torch.zeros_like(time_seq[:, :1]), valid], dim=1)
    return valid.unsqueeze(-1)


class SEBlock(nn.Module):
    """Squeeze-and-excitation block used to recalibrate time hidden states."""

    def __init__(self, hidden_size: int, reduction: int = 16):
        super().__init__()
        reduced_size = max(1, hidden_size // reduction)
        self.fc1 = nn.Linear(hidden_size, reduced_size)
        self.fc2 = nn.Linear(reduced_size, hidden_size)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = x.mean(dim=1)
        weight = self.relu(self.fc1(weight))
        weight = self.sigmoid(self.fc2(weight)).unsqueeze(1)
        return x * weight


class TimeAwareEncoder(nn.Module):
    """TSAPE-style time interval encoder.

    Input:
        time_seq: [B, T] timestamp sequence or interval sequence.
        target_len: item sequence length L.

    Output:
        time-aware vector with shape [B, L, hidden_size].
    """

    def __init__(
        self,
        hidden_size: int,
        max_time: float,
        layer_norm_eps: float = 1e-12,
        initializer_range: float = 0.02,
        rnn_layers: int = 3,
        dropout_prob: float = 0.0,
        se_reduction: int = 16,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_time = max_time
        self.initializer_range = initializer_range

        self.rnn = nn.LSTM(
            input_size=1,
            hidden_size=hidden_size,
            num_layers=rnn_layers,
            batch_first=True,
            dropout=dropout_prob if rnn_layers > 1 else 0.0,
        )
        self.cnn = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=5, padding=2),
        )
        self.se_block = SEBlock(hidden_size, reduction=se_reduction)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout_prob)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def forward(
        self,
        time_seq: torch.Tensor,
        target_len: int,
        model_type: str = "user",
        pad_first: bool = True,
    ) -> torch.Tensor:
        time_input = preprocess_time_seq(
            time_seq=time_seq,
            max_time=self.max_time,
            model_type=model_type,
            pad_first=pad_first,
            target_len=target_len,
        )
        rnn_output, _ = self.rnn(time_input)
        cnn_feat = self.cnn(rnn_output.permute(0, 2, 1)).permute(0, 2, 1)
        hidden = self.se_block(rnn_output + cnn_feat)
        time_vector = self.layer_norm(self.mlp(hidden))
        return time_vector


class TimeAwareFusion(nn.Module):
    """Fuse item sequence embeddings with TSAPE time vectors.

    ``fusion='add'`` follows the original TSAPE implementation.
    ``fusion='gate'`` is kept for ablation experiments.
    """

    def __init__(
        self,
        hidden_size: int,
        max_time: float,
        layer_norm_eps: float = 1e-12,
        initializer_range: float = 0.02,
        dropout_prob: float = 0.0,
        fusion: str = "add",
    ):
        super().__init__()
        if fusion not in {"add", "gate"}:
            raise ValueError("fusion must be either 'add' or 'gate'")

        self.fusion = fusion
        self.time_encoder = TimeAwareEncoder(
            hidden_size=hidden_size,
            max_time=max_time,
            layer_norm_eps=layer_norm_eps,
            initializer_range=initializer_range,
            dropout_prob=dropout_prob,
        )
        self.gate = (
            nn.Linear(hidden_size * 2, hidden_size)
            if fusion == "gate"
            else None
        )

    def forward(
        self,
        seq_emb: torch.Tensor,
        time_seq: torch.Tensor,
        model_type: str = "user",
        pad_first: bool = True,
    ) -> torch.Tensor:
        time_vector = self.time_encoder(
            time_seq=time_seq,
            target_len=seq_emb.size(1),
            model_type=model_type,
            pad_first=pad_first,
        )
        if self.fusion == "add":
            return seq_emb + time_vector

        gate = torch.sigmoid(self.gate(torch.cat([seq_emb, time_vector], dim=-1)))
        return seq_emb + gate * time_vector


class TimeFeatureEncoder(nn.Module):
    """Multi-granularity time interval encoder for TC-BIM.

    Padding or missing intervals are represented by negative values and masked
    out. Real zero-second intervals remain valid and receive a dedicated flag
    and bucket.
    """

    def __init__(
        self,
        hidden_size: int,
        max_time: float,
        boundaries=None,
        layer_norm_eps: float = 1e-12,
        dropout_prob: float = 0.0,
    ):
        super().__init__()
        if boundaries is None:
            boundaries = [0, 60, 600, 3600, 21600, 86400]

        positive_boundaries = sorted(
            {float(boundary) for boundary in boundaries if float(boundary) > 0}
        )
        if not positive_boundaries:
            positive_boundaries = [float(max_time)]

        self.hidden_size = hidden_size
        self.max_time = float(max_time)
        self.register_buffer(
            "bucket_boundaries",
            torch.tensor(positive_boundaries, dtype=torch.float),
            persistent=False,
        )
        self.bucket_emb = nn.Embedding(len(positive_boundaries) + 2, hidden_size)
        self.time_mlp = nn.Sequential(
            nn.Linear(3, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size),
        )
        self.layer_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        valid_mask = (delta_t >= 0).unsqueeze(-1)
        max_time = max(self.max_time, 1.0)
        delta = torch.clamp(delta_t.float(), min=0.0, max=max_time)

        log_delta = torch.log1p(delta) / torch.log1p(delta.new_tensor(max_time))
        zero_flag = ((delta_t >= 0) & (delta == 0)).float()
        clip_flag = ((delta_t >= 0) & (delta_t.float() >= max_time)).float()
        dense_input = torch.stack([log_delta, zero_flag, clip_flag], dim=-1)

        bucket_id = torch.zeros_like(delta_t, dtype=torch.long)
        positive_mask = delta > 0
        if torch.any(positive_mask):
            positive_bucket_id = torch.bucketize(
                delta[positive_mask],
                self.bucket_boundaries.to(delta.device),
                right=False,
            ) + 1
            bucket_id[positive_mask] = positive_bucket_id

        time_dense = self.time_mlp(dense_input)
        time_bucket = self.bucket_emb(bucket_id)
        time_feature = self.layer_norm(time_dense + time_bucket)
        time_feature = self.dropout(time_feature)
        return time_feature * valid_mask.to(time_feature.dtype)


class DynamicBehaviorIntensityBias(nn.Module):
    """TD-BIA: target-conditioned pairwise behavior-intensity attention bias."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 1,
        bias_dim: int = None,
        alpha_max: float = 0.5,
        alpha_init: float = 0.0,
        temperature: float = 1.0,
        dropout_prob: float = 0.0,
        use_centering: bool = True,
        layer_norm_eps: float = 1e-12,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.bias_dim = bias_dim or max(1, hidden_size // num_heads)
        self.alpha_max = float(alpha_max)
        self.alpha_init = float(alpha_init)
        self.temperature = max(float(temperature), eps)
        self.use_centering = bool(use_centering)
        self.eps = float(eps)

        self.sequence_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.behavior_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        context_dim = hidden_size * 2
        proj_dim = num_heads * self.bias_dim
        self.query_proj = nn.Linear(context_dim, proj_dim)
        self.key_proj = nn.Linear(context_dim, proj_dim)
        self.raw_head_scale = nn.Parameter(torch.zeros(num_heads))
        self.bias_dropout = nn.Dropout(dropout_prob)
        self.interval_evidence = None
        self.reset_parameters()

    def _initial_raw_head_scale(self) -> float:
        if self.alpha_max <= 0:
            return 0.0
        scaled = max(min(self.alpha_init / self.alpha_max, 0.999), -0.999)
        return math.atanh(scaled)

    def reset_parameters(self):
        nn.init.xavier_normal_(self.query_proj.weight)
        nn.init.xavier_normal_(self.key_proj.weight)
        if self.query_proj.bias is not None:
            nn.init.zeros_(self.query_proj.bias)
        if self.key_proj.bias is not None:
            nn.init.zeros_(self.key_proj.bias)
        with torch.no_grad():
            self.raw_head_scale.fill_(self._initial_raw_head_scale())

    def forward(
        self,
        seq_emb: torch.Tensor,
        behavior_emb: torch.Tensor,
        attn_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = seq_emb.size()
        context = torch.cat(
            [self.sequence_norm(seq_emb), self.behavior_norm(behavior_emb)],
            dim=-1,
        )
        query = self.query_proj(context).view(
            batch_size, seq_len, self.num_heads, self.bias_dim
        )
        key = self.key_proj(context).view(
            batch_size, seq_len, self.num_heads, self.bias_dim
        )
        query = query.permute(0, 2, 1, 3)
        key = key.permute(0, 2, 1, 3)

        intensity = torch.matmul(query, key.transpose(-2, -1))
        intensity = intensity / math.sqrt(self.bias_dim)
        if self.interval_evidence is not None:
            intensity = intensity + self.interval_evidence(
                query, key, torch.tanh(intensity / self.temperature), attn_mask)
        intensity = torch.tanh(intensity / self.temperature)

        valid_pair = None
        if attn_mask is not None:
            valid_pair = (attn_mask > -1.0).to(intensity.dtype)
        if self.use_centering:
            if valid_pair is None:
                mean_intensity = intensity.mean(dim=-1, keepdim=True)
                intensity = intensity - mean_intensity
            else:
                valid_count = valid_pair.sum(dim=-1, keepdim=True).clamp_min(1.0)
                mean_intensity = (intensity * valid_pair).sum(dim=-1, keepdim=True) / valid_count
                intensity = (intensity - mean_intensity) * valid_pair
        elif valid_pair is not None:
            intensity = intensity * valid_pair

        head_scale = self.alpha_max * torch.tanh(self.raw_head_scale)
        bias = head_scale.view(1, self.num_heads, 1, 1) * intensity
        return self.bias_dropout(bias)


class TemporalContextEncoder(nn.Module):
    """Contextualize item, behavior-set, and time features for modulation."""

    def __init__(
        self,
        hidden_size: int,
        layer_norm_eps: float = 1e-12,
        dropout_prob: float = 0.0,
        encoder_type: str = "mlp",
        num_heads: int = 1,
    ):
        super().__init__()
        self.encoder_type = encoder_type.lower()
        self.input_proj = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.LayerNorm(hidden_size, eps=layer_norm_eps),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size),
        )
        self.output_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)

        if self.encoder_type == "transformer":
            self.sequence_encoder = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=max(1, num_heads),
                dim_feedforward=hidden_size * 4,
                dropout=dropout_prob,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
        else:
            self.sequence_encoder = None

    def forward(
        self,
        item_emb: torch.Tensor,
        behavior_emb: torch.Tensor,
        time_feature: torch.Tensor,
        valid_time_mask: torch.Tensor,
    ) -> torch.Tensor:
        context = self.input_proj(torch.cat([item_emb, behavior_emb, time_feature], dim=-1))
        if self.sequence_encoder is not None:
            context = self.sequence_encoder(context)
        context = self.output_norm(context)
        return context * valid_time_mask.to(context.dtype)


class TemporalBehaviorIntentModulator(nn.Module):
    """TC-BIM: time-conditioned behavior intent modulation before early fusion."""

    def __init__(
        self,
        hidden_size: int,
        max_time: float,
        boundaries=None,
        alpha: float = 0.1,
        gate_bias: float = -2.0,
        layer_norm_eps: float = 1e-12,
        dropout_prob: float = 0.0,
        context_encoder_type: str = "mlp",
        num_heads: int = 1,
        conditioning_mode: str = "full",
    ):
        super().__init__()
        if conditioning_mode not in {"full", "time_only", "constant_time"}:
            raise ValueError("Unknown TFA conditioning mode")
        self.conditioning_mode = conditioning_mode
        self.alpha = float(alpha)
        self.gate_bias = float(gate_bias)
        self.time_encoder = TimeFeatureEncoder(
            hidden_size=hidden_size,
            max_time=max_time,
            boundaries=boundaries,
            layer_norm_eps=layer_norm_eps,
            dropout_prob=dropout_prob,
        )
        self.context_encoder = TemporalContextEncoder(
            hidden_size=hidden_size,
            layer_norm_eps=layer_norm_eps,
            dropout_prob=dropout_prob,
            encoder_type=context_encoder_type,
            num_heads=num_heads,
        )
        self.modulator = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size, hidden_size * 3),
        )
        self.behavior_norm = nn.LayerNorm(hidden_size, eps=layer_norm_eps)
        self.reset_gate_bias()

    def reset_gate_bias(self):
        last_linear = self.modulator[-1]
        if isinstance(last_linear, nn.Linear) and last_linear.bias is not None:
            hidden_size = last_linear.out_features // 3
            with torch.no_grad():
                last_linear.bias[hidden_size * 2 :].fill_(self.gate_bias)

    def forward(
        self,
        item_emb: torch.Tensor,
        behavior_emb: torch.Tensor,
        delta_t: torch.Tensor,
    ) -> torch.Tensor:
        valid_time_mask = (delta_t >= 0).unsqueeze(-1)
        effective_time = delta_t
        if self.conditioning_mode == "constant_time":
            effective_time = torch.where(delta_t >= 0, torch.zeros_like(delta_t), delta_t)
        time_feature = self.time_encoder(effective_time)
        condition_item, condition_behavior = item_emb, behavior_emb
        if self.conditioning_mode == "time_only":
            condition_item = torch.zeros_like(item_emb)
            condition_behavior = torch.zeros_like(behavior_emb)
        context = self.context_encoder(
            item_emb=condition_item,
            behavior_emb=condition_behavior,
            time_feature=time_feature,
            valid_time_mask=valid_time_mask,
        )
        mod_input = torch.cat([condition_item, condition_behavior, context, time_feature], dim=-1)
        gamma_hat, beta_hat, gate_hat = self.modulator(mod_input).chunk(3, dim=-1)

        gamma = 1.0 + self.alpha * torch.tanh(gamma_hat)
        beta = self.alpha * torch.tanh(beta_hat)
        gate = torch.sigmoid(gate_hat)

        behavior_delta = (gamma - 1.0) * self.behavior_norm(behavior_emb) + beta
        valid_gate = valid_time_mask.to(behavior_delta.dtype)
        return behavior_emb + valid_gate * gate * behavior_delta
