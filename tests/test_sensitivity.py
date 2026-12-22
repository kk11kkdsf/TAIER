import argparse
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.business.experiments import sensitivity as sensitivity, suite
from app.business.experiments.profiles import arguments_to_options
from helpers import test_workdir, toy_config, toy_inputs


class SensitivityTests(unittest.TestCase):
    def test_grid_unique_single_factor_and_actual_historical_commands(self):
        jobs = sensitivity.build_jobs(ROOT, 'TEST')
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({job['name'] for job in jobs}), 12)
        for job in jobs:
            ref = sensitivity.references()[job['dataset']]
            sensitivity.validate_command(job, ref)
            opts = arguments_to_options(job['command'][4:])
            self.assertEqual(opts['--model'], 'model.model')
            self.assertEqual(opts['--iega_evidence'], 'interval')
            self.assertEqual(opts['--use_time'], 'true')
            self.assertNotIn('--mechanism_control', opts)
            if job['axis'] == 'alpha':
                self.assertEqual(job['interval_rank'], 16)
                self.assertEqual(job['tfa_alpha'], sensitivity.DEFAULT_ALPHA[job['dataset']] * (.5 if job['level'] == 'low' else 2))
            else:
                self.assertEqual(job['tfa_alpha'], sensitivity.DEFAULT_ALPHA[job['dataset']])
                self.assertEqual(job['interval_rank'], 8 if job['level'] == 'low' else 32)

    def test_optional_defaults_are_three_shared_cells_not_six(self):
        jobs = sensitivity.build_jobs(ROOT, 'DEFAULT', include_defaults=True)
        self.assertEqual(len(jobs), 15)
        self.assertEqual(sum(job['axis'] == 'default' for job in jobs), 3)

    def test_additional_seed_uses_same_fixed_profile(self):
        jobs = sensitivity.build_jobs(ROOT, 'OTHER_SEED', include_defaults=True, seed=2025)
        for job in jobs:
            self.assertEqual(job['seed'], 2025)
            sensitivity.validate_command(job, sensitivity.references()[job['dataset']])

    def test_resolved_profiles_pass_actual_main_parser(self):
        import main
        from utils import load_config_files
        class StopBeforeData(Exception):
            pass
        configs = []
        def capture(folder, args):
            config = load_config_files(folder, args)
            config.update({key: sensitivity.references()[config['dataset']]['resolved_config'][key]
                           for key in ['user_num', 'item_num', 'behavior_types']})
            configs.append(config)
            return config
        for job in sensitivity.build_jobs(ROOT, 'PARSE', include_defaults=True, no_cuda=True):
            with patch.object(sys, 'argv', ['main.py', *job['command'][4:]]), \
                 patch.object(main, 'load_config_files', side_effect=capture), \
                 patch.object(main, 'data_partition', side_effect=StopBeforeData), \
                 patch.object(main, 'check_output_path'), redirect_stdout(io.StringIO()):
                with self.assertRaises(StopBeforeData):
                    main.main()
            self.assertTrue(sensitivity.validate_resolved_config(configs[-1])['passed'])
        self.assertEqual(len(configs), 15)

    def test_profile_guard_catches_wrong_dataset_tradeoff_and_optimizer(self):
        config = copy.deepcopy(sensitivity.references()[sensitivity.DATASETS[1]]['resolved_config'])
        config['experiment_tag'] = 'alpha_low'
        config['tfa_alpha'] *= .5
        self.assertTrue(sensitivity.validate_resolved_config(config)['passed'])
        for key, value in [('trade_off', .9), ('adam_beta2', .98), ('max_time', 600), ('interval_rank', 8)]:
            changed = dict(config, **{key: value})
            with self.assertRaises(ValueError):
                sensitivity.validate_resolved_config(changed)

    def test_profile_guard_checks_all_flags_and_real_reference_points(self):
        jobs = sensitivity.build_jobs(ROOT, 'MATCH')
        job = copy.deepcopy(jobs[0])
        job['command'][job['command'].index('--trade_off') + 1] = '.95'
        with self.assertRaises(ValueError):
            sensitivity.validate_command(job, sensitivity.references()[job['dataset']])
        self.assertEqual(len(sensitivity.references()), 3)
        for ref in sensitivity.references().values():
            self.assertEqual(ref['resolved_config']['interval_rank'], 16)
            self.assertNotIn('final_metrics', ref)
            self.assertIn('configuration', ref['provenance'])

    def test_preview_has_no_training_side_effects(self):
        refs = sensitivity.references()
        with test_workdir() as directory:
            with patch.object(sensitivity, 'ROOT', directory), patch.object(sensitivity, 'PARENT', directory / 'run'), \
                 patch.object(sensitivity, 'references', return_value=refs), \
                 patch.object(sys, 'argv', ['run_sensitivity.py', '--run-id', 'PREVIEW']), \
                 redirect_stdout(io.StringIO()) as output:
                sensitivity.cli()
            self.assertTrue(output.getvalue().startswith('DRY RUN: 12 new jobs;'))
            self.assertFalse((directory / 'run').exists())

    def test_background_uses_sensitivity_entry_and_monitor_parent(self):
        refs = sensitivity.references()
        with test_workdir() as directory:
            with patch.object(sensitivity, 'ROOT', directory), patch.object(sensitivity, 'PARENT', directory / 'run/sensitivity'), \
                 patch.object(sensitivity, 'references', return_value=refs), patch.object(suite, 'preflight'), \
                 patch.object(suite.subprocess, 'Popen', return_value=argparse.Namespace(pid=12345)) as spawn, \
                 patch.object(suite, 'watch', return_value=0) as watch, \
                 patch.object(sys, 'argv', ['run_sensitivity.py', '--execute', '--background', '--watch', '--include-defaults', '--run-id', 'BG']), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    sensitivity.cli()
            self.assertEqual(result.exception.code, 0)
            command = spawn.call_args.args[0]
            self.assertTrue(command[3].endswith('run_sensitivity.py'))
            self.assertNotIn('--watch', command)
            self.assertNotIn('--background', command)
            self.assertIn('--include-defaults', command)
            self.assertEqual(watch.call_args.kwargs['parent'], directory / 'run/sensitivity')

    def test_ranks_do_not_reinitialize_shared_weights_or_shift_rng(self):
        from model.model import TAIER
        with test_workdir() as directory:
            shared, rng = None, None
            for rank in (8, 16, 32):
                torch.manual_seed(2023)
                model = TAIER(toy_config(directory, hidden_dims=128, use_time=True,
                    time_integration_stage='early', iega_evidence='interval', interval_rank=rank))
                parameters = sum(p.numel() for name, p in model.named_parameters() if '.interval_evidence.' in name)
                self.assertEqual(parameters, 2 * (3 * 64 * rank + rank * rank))
                state = {k: v for k, v in model.state_dict().items() if '.interval_evidence.' not in k}
                if shared is not None:
                    self.assertEqual(set(state), set(shared))
                    self.assertTrue(all(torch.equal(state[k], shared[k]) for k in state))
                    self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                shared, rng = state, torch.get_rng_state()
                output = model(*toy_inputs())
                self.assertTrue(torch.isfinite(output).all())
                output.square().mean().backward()
                self.assertIsNotNone(model.dynamic_behavior_intensity.interval_evidence.readout.grad)

    def test_finalizer_uses_same_selected_checkpoint_and_rejects_disagreement(self):
        with test_workdir() as directory:
            logs = directory / 'logs'
            logs.mkdir()
            metrics = {key: .012345 for key in suite.METRICS}
            (logs / 'selected_checkpoint.json').write_text(json.dumps(dict(epoch=35, metrics=metrics)), encoding='utf-8')
            (logs / 'runtime_cost.json').write_text(json.dumps(dict(parameter_interval=6656)), encoding='utf-8')
            job = dict(path=str(directory), best_valid_epoch=35, valid_HR10='.0123', valid_NDCG10='.0123',
                       test_metrics_full_precision=metrics)
            sensitivity.finalize_job(job)
            self.assertEqual(job['valid_HR10'], .012345)
            self.assertEqual(job['parameter_interval'], 6656)
            with self.assertRaises(ValueError):
                sensitivity.finalize_job(dict(job, best_valid_epoch=40))


if __name__ == '__main__':
    unittest.main()
