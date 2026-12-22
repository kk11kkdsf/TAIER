"""Experiment configurations for the mechanism ablations."""
from pathlib import Path
import sys

from .parameters import BASE_ARGS, DYNAMIC_INTENSITY_ARGS, TIME_ARGS


DATASETS = ['KUA_real_time', 'KuaiRand_Pure_real_time_no_target_leak',
            'Tenrec_QK_article_order_no_target_leak']
CONTROLS = ['e1_time_reassign', 'e1_semantic_capacity', 'e2a_base_relation', 'e2b_matched_prefix']
FULL_METHODS = dict(zip(DATASETS, ['tcbim_tdbia', 'tcbim_tdbia_soft_alpha003', 'tcbim_tdbia_soft_alpha003']))
TIME_CAPS = dict(zip(DATASETS, [28800, 172800, 600]))
MODES = dict(zip(CONTROLS, ['causal_time', 'semantic_capacity', 'base_relation', 'matched_prefix']))


def arguments_to_options(arguments):
    result = {}
    index = 0
    while index < len(arguments):
        key = arguments[index]
        if not key.startswith('--'):
            raise ValueError('Unexpected positional argument: ' + key)
        if index + 1 < len(arguments) and not arguments[index + 1].startswith('--'):
            result[key] = str(arguments[index + 1])
            index += 2
        else:
            result[key] = None
            index += 1
    return result


def build_command(dataset, control, seed, run_root, max_epochs=150, no_cuda=False, rank=16):
    if dataset not in DATASETS or control not in CONTROLS:
        raise ValueError('Unknown dataset/control')
    if not 0 <= seed < 2**31 or not 1 <= rank <= 64:
        raise ValueError('Invalid training seed or interval rank')
    options = arguments_to_options([*BASE_ARGS, *DYNAMIC_INTENSITY_ARGS, *TIME_ARGS[FULL_METHODS[dataset]]])
    time_on = control != 'e2a_base_relation'
    perturb_seed = seed + (70000 if control == 'e1_time_reassign' else 90000 if control == 'e1_semantic_capacity' else 80000)
    options.update({
        '--dataset': dataset, '--seed': str(seed), '--max_epochs': str(max_epochs),
        '--max_time': str(TIME_CAPS[dataset]),
        '--model': 'app.business.experiments.mechanism_model',
        '--trainer': 'app.business.experiments.mechanism_trainer',
        '--mechanism_control': MODES[control], '--mechanism_seed': str(perturb_seed),
        '--capacity_tolerance': '0.05', '--experiment_tag': control,
        '--output_dir': str(Path(run_root) / 'checkpoints'),
        '--run_dir': str(Path(run_root) / 'logs'),
        '--use_time': str(time_on).lower(), '--time_module': 'tcbim',
        '--time_integration_stage': 'early' if time_on else 'none',
        '--use_dynamic_behavior_intensity': str(control.startswith('e2')).lower(),
        '--independent_behavior_relation': str(control == 'e2a_base_relation').lower(),
        '--tdbia_evidence': 'interval' if control == 'e2b_matched_prefix' else 'off',
        '--interval_rank': str(rank),
    })
    if no_cuda:
        options['--no_cuda'] = None
    command = [sys.executable, '-B', '-u', 'main.py']
    for key, value in options.items():
        command.append(key)
        if value is not None:
            command.append(value)
    return command

