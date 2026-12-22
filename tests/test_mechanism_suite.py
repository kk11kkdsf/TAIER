import json
import os
import argparse
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.business.experiments.profiles import DATASETS, arguments_to_options
from app.business.experiments import public, suite
from helpers import test_workdir


def control_jobs(base, no_cuda=False):
    return public.build_jobs(DATASETS, list(public.CONTROLS), [2023],
                             base, 150, no_cuda, 16)


class SuiteTests(unittest.TestCase):
    def test_live_process_probe_is_read_only(self):
        self.assertTrue(suite.process_exists(os.getpid()))
        self.assertFalse(suite.process_exists(None))

    def test_every_inherited_flag_matches_historical_full(self):
        from app.business.experiments.public import build_command as public_command
        changed = {'--model', '--trainer', '--mechanism_control', '--mechanism_seed',
                   '--capacity_tolerance', '--experiment_tag', '--use_time',
                   '--time_integration_stage', '--use_dynamic_behavior_intensity',
                   '--independent_behavior_relation', '--tdbia_evidence', '--interval_rank'}
        for job in control_jobs(ROOT/'tmp/ALL_FLAGS'):
            reference = public_command(job['dataset'], 'taier', 2023, Path(job['path']))
            old = arguments_to_options(reference[4:])
            new = arguments_to_options(job['command'][4:])
            self.assertEqual(set(old) - set(new), set())
            self.assertEqual(set(new) - set(old) - changed, set())
            for key, value in old.items():
                if key not in changed:
                    self.assertEqual(new[key], value, (job['name'], key))

    def test_twelve_unique_jobs_and_dataset_profiles(self):
        jobs = control_jobs(ROOT/'tmp/TEST')
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({j['name'] for j in jobs}), 12)
        for job in jobs:
            options = arguments_to_options(job['command'][4:])
            soft = job['dataset'] != DATASETS[0]
            self.assertEqual(options['--trade_off'], '0.95' if soft else '0.9')
            self.assertEqual(options['--tcbim_alpha'], '0.03' if soft else '0.1')
            self.assertEqual(options['--tcbim_gate_bias'], '-2.5' if soft else '-1.0')
            self.assertEqual(options['--dynamic_intensity_alpha_max'], '0.03' if soft else '0.05')
            self.assertEqual(options['--dynamic_intensity_alpha_init'], '0.0' if soft else '0.005')
            self.assertEqual(options['--seed'], '2023')
            self.assertEqual(options['--max_epochs'], '150')
            self.assertEqual(options['--time_bucket_boundaries'], '0,60,600,3600,21600,86400')
            base = job['control'] == 'iega-base'
            self.assertEqual(options['--independent_behavior_relation'], str(base).lower())
            self.assertEqual(options['--use_time'], str(not base).lower())

    def test_preview_is_read_only(self):
        with test_workdir() as directory:
            with patch.object(public, 'PARENT', directory / 'run'), \
                 patch.object(sys, 'argv', ['run_experiment.py', '--methods', *public.CONTROLS, '--run-id', 'PREVIEW']), redirect_stdout(io.StringIO()):
                public.cli()
            self.assertFalse((directory / 'run').exists())

    def test_all_twelve_commands_parse_in_real_main(self):
        import main
        from utils import load_config_files
        class StopBeforeData(Exception):
            pass
        resolved = []
        def record_config(folder, args):
            value = load_config_files(folder, args)
            resolved.append(value)
            return value
        with test_workdir() as directory:
            for job in control_jobs(directory, no_cuda=True):
                with patch.object(sys, 'argv', ['main.py', *job['command'][4:]]), \
                     patch.object(main, 'load_config_files', side_effect=record_config), \
                     patch.object(main, 'data_partition', side_effect=StopBeforeData), \
                     patch.object(main, 'check_output_path'), redirect_stdout(io.StringIO()):
                    with self.assertRaises(StopBeforeData):
                        main.main()
                config = resolved[-1]
                self.assertEqual(config['seed'], 2023)
                self.assertFalse(config['cuda_condition'])
                self.assertEqual(config['max_epochs'], 150)
                self.assertEqual(config['maxlen'], 50)
                self.assertEqual(config['lr'], .001)
                self.assertEqual(config['batch_size'], 256)
                self.assertEqual(config['tdbia_evidence'], 'interval' if job['control'] == 'taier-prefix' else 'off')
            self.assertEqual(len(resolved), 12)

    def fake_process(self, command, cwd, env, console, emit, on_start):
        on_start(12345)
        name = command[0]
        text = 'Synthetic test fixture\n'
        if name == 'ok':
            metrics = dict(Epoch=5, **{k: .02 for k in suite.METRICS})
            text += 'Final Test Metrics: ' + repr(metrics) + '\n'
        else:
            text += 'Controlled fixture failure\n'
        Path(console).write_text(text, encoding='utf-8')
        emit(text.rstrip())
        return 0 if name == 'ok' else 1

    def test_queue_continues_failure_and_monitor_reads_all_jobs(self):
        with test_workdir() as directory:
            base = directory / 'queue/TEST'
            jobs = [dict(name=str(i), dataset='SYNTHETIC', control='fixture', experiment='TEST',
                         seed=2023, status='queued', path=str(base / str(i)), command=[name])
                    for i, name in enumerate(['bad', 'ok'])]
            with redirect_stdout(io.StringIO()):
                result = suite.execute_queue(jobs, base, dict(seed=2023), root=directory,
                                             process_runner=self.fake_process)
            self.assertFalse(result)
            saved = json.loads((base / 'suite.json').read_text(encoding='utf-8'))
            self.assertEqual([j['status'] for j in saved['jobs']], ['failed', 'finished'])
            self.assertIn('fixture', (base / 'suite.log').read_text(encoding='utf-8'))
            self.assertTrue((base / 'summary.csv').is_file())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(suite.watch('TEST', once=True, parent=base.parent), 1)

    def test_background_drops_watch_flags_and_detaches(self):
        with test_workdir() as directory:
            child = type('Child', (), {'pid': 12345})()
            with patch.object(public, 'ROOT', directory), patch.object(public, 'PARENT', directory / 'run'), \
                 patch.object(suite, 'preflight'), patch.object(public.subprocess, 'Popen', return_value=child) as spawn, \
                 patch.object(sys, 'argv', ['run_experiment.py', '--execute', '--background', '--run-id', 'BACKGROUND']), \
                 redirect_stdout(io.StringIO()):
                public.cli()
            command = spawn.call_args.args[0]
            self.assertNotIn('--background', command)
            self.assertNotIn('--watch', command)
            self.assertIn('--execute', command)
            self.assertTrue(spawn.call_args.kwargs.get('start_new_session') or spawn.call_args.kwargs.get('creationflags'))

    def test_environment_and_unsafe_ids(self):
        with patch.dict('os.environ', {'OMP_NUM_THREADS': '1.0', 'MKL_NUM_THREADS': 'bad'}):
            env = suite.environment(2023)
        self.assertEqual(env['OMP_NUM_THREADS'], '1')
        self.assertEqual(env['MKL_NUM_THREADS'], '1')
        for value in ('../bad', '', 'a/b', 'a\\b', '..'):
            with self.assertRaises(ValueError):
                suite.validate_id(value)


if __name__ == '__main__':
    unittest.main()
