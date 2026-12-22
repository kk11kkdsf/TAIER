from pathlib import Path
from contextlib import contextmanager
import uuid

import torch


@contextmanager
def test_workdir():
    path = Path(__file__).resolve().parents[1] / 'tmp/unit_tests' / uuid.uuid4().hex[:8]
    path.mkdir(parents=True)
    yield path


def toy_config(output_dir, **overrides):
    config = dict(
        user_num=4, item_num=32, behavior_types=3, cuda_condition=False,
        maxlen=5, hidden_dims=8, dropout=0.0, init_std=0.02,
        num_experts=2, num_blocks=1, num_heads=2, no=1,
        output_dir=str(output_dir), run_dir=str(Path(output_dir) / 'logs'),
        dataset='toy', rec_weight=1.0, cf_weight=0.1, trade_off=0.9,
        augment_type='Random', max_epochs=1, seed=2023, lr=0.001,
        ffn_acti='gelu', early_fusion_type='gate', transformer_num_heads=2,
        transformer_num_blocks=1, transformer_dropout=0.0,
        use_time=False, time_module='tcbim', time_integration_stage='none',
        time_dropout=0.0, max_time=600.0, tcbim_context_encoder='mlp',
        tcbim_alpha=0.1, tcbim_gate_bias=-1.0,
        use_dynamic_behavior_intensity=True,
        dynamic_intensity_alpha_max=0.05, dynamic_intensity_alpha_init=0.005,
        dynamic_intensity_dropout=0.0, dynamic_intensity_temperature=1.0,
        dynamic_intensity_centering=True,
        dynamic_intensity_use_behavior_similarity=True,
        dynamic_behavior_similarity_alpha_max=0.05,
        dynamic_behavior_similarity_alpha_init=0.005,
        tdbia_variant='legacy', independent_behavior_relation=False,
        experiment_tag='toy',
    )
    config.update(overrides)
    return config


def toy_inputs(device='cpu'):
    users = torch.tensor([1, 2], device=device)
    items = torch.tensor([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]], device=device)
    times = torch.tensor([[-1, -1, -1, 5, 30], [-1, -1, 20, 50, 100]], device=device)
    behaviors = torch.tensor([
        [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]],
        [[0, 0, 0], [1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]],
    ], device=device, dtype=torch.float32)
    target = torch.tensor([[[0, 0, 1]], [[0, 0, 1]]], device=device, dtype=torch.float32).expand(-1, 5, -1)
    return users, items, times, behaviors, target
