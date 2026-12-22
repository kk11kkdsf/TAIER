"""Parameter sensitivity experiments."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid

from .profiles import (DATASETS, DATASET_PROFILES, TIME_CAPS, arguments_to_options,
                       BASE_ARGS, JOINT_BIAS_ARGS, TIME_ARGS)
from . import suite

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / 'run/sensitivity'
AXES = ('alpha', 'rank')
DEFAULT_ALPHA = dict(zip(DATASETS, (.1, .03, .03)))
TRAINER = 'app.business.experiments.sensitivity_trainer'
SUMMARY_FIELDS = ['axis', 'level', 'tfa_alpha', 'interval_rank', 'parameter_total',
                  'parameter_trainable', 'parameter_interval', 'train_eval_seconds',
                  'peak_cuda_allocated_bytes']
OPERATIONAL = {'output_dir', 'run_dir', 'experiment_tag', 'trainer', 'config_files',
               'cuda_condition', 'no_cuda', 'checkpoint_path', 'do_eval', 'seed'}


def references():
    path = ROOT / 'config/full_profiles.json'
    return {row['dataset']: row for row in json.loads(path.read_text(encoding='utf-8'))['records']}


def configuration_tag(axis, level):
    return 'default' if axis == 'default' else f'{axis}_{level}'


def build_command(dataset, axis, level, run_root, no_cuda=False, seed=2023):
    if dataset not in DATASETS or axis not in (*AXES, 'default'):
        raise ValueError('Unknown dataset or Sensitivity axis')
    if (axis == 'default' and level != 'default') or (axis in AXES and level not in {'low', 'high'}):
        raise ValueError('Invalid Sensitivity level')
    options = arguments_to_options([*BASE_ARGS, *JOINT_BIAS_ARGS, *TIME_ARGS[DATASET_PROFILES[dataset]]])
    alpha = DEFAULT_ALPHA[dataset] * ({'low': .5, 'high': 2}[level] if axis == 'alpha' else 1)
    rank = {'low': 8, 'high': 32}[level] if axis == 'rank' else 16
    options.update({'--dataset': dataset, '--seed': str(seed), '--max_epochs': '150',
        '--max_time': str(TIME_CAPS[dataset]), '--model': 'model.model', '--trainer': TRAINER,
        '--experiment_tag': configuration_tag(axis, level), '--output_dir': str(Path(run_root) / 'checkpoints'),
        '--run_dir': str(Path(run_root) / 'logs'), '--use_time': 'true',
        '--time_integration_stage': 'early', '--use_joint_bias': 'true',
        '--independent_behavior_relation': 'false', '--iega_evidence': 'interval',
        '--interval_rank': str(rank), '--tfa_alpha': str(alpha)})
    if no_cuda:
        options['--no_cuda'] = None
    command = [sys.executable, '-B', '-u', 'main.py']
    for key, value in options.items():
        command.append(key)
        if value is not None:
            command.append(value)
    return command


def build_jobs(root, run_id, datasets=DATASETS, axes=AXES, include_defaults=False, no_cuda=False, seed=2023):
    base = Path(root) / 'run/sensitivity' / run_id
    jobs = []
    cells = [(axis, level) for axis in axes for level in ('low', 'high')]
    if include_defaults:
        cells = [('default', 'default'), *cells]
    for axis, level in cells:
        for dataset in datasets:
            control = configuration_tag(axis, level)
            name = f'{dataset}.{control}.seed{seed}'
            path = base / name
            command = build_command(dataset, axis, level, path, no_cuda, seed)
            options = arguments_to_options(command[4:])
            jobs.append(dict(name=name, experiment='sensitivity', control=control, axis=axis, level=level,
                dataset=dataset, seed=seed, status='queued', path=str(path), command=command,
                tfa_alpha=float(options['--tfa_alpha']), interval_rank=int(options['--interval_rank'])))
    return jobs


def validate_command(job, reference):
    """Compare every CLI flag to the actual original Full run, not a remembered profile."""
    before = arguments_to_options(reference['command'][4:])
    after = arguments_to_options(job['command'][4:])
    allowed = {'--' + key for key in OPERATIONAL} | {'--model'}
    if job['axis'] in AXES:
        allowed.add('--tfa_alpha' if job['axis'] == 'alpha' else '--interval_rank')
    differences = {}
    for key in before.keys() | after.keys():
        if key in allowed:
            continue
        old, new = before.get(key), after.get(key)
        # Historical integer-like floats can have different textual spellings.
        try:
            equal = float(old) == float(new)
        except (ValueError, TypeError):
            equal = old == new
        if not equal:
            differences[key] = [old, new]
    if differences:
        raise ValueError('Profile mismatch: ' + json.dumps(differences))
    if after['--model'] != 'model.model' or after['--trainer'] != TRAINER:
        raise ValueError('Sensitivity must use the unmodified Full model and the record-only trainer')
    if int(after['--seed']) != job['seed']:
        raise ValueError('Sensitivity job seed does not match command')


def validate_resolved_config(config):
    """Runs after real data preparation; checks inherited YAML settings and data dimensions too."""
    if config['dataset'].startswith('KUA_SYNTHETIC_SENSITIVITY'):
        return {'scope': 'synthetic_software_verification_only'}
    record = references()[config['dataset']]
    tag = config.get('experiment_tag', '')
    allowed = set(OPERATIONAL)
    if tag in {'alpha_low', 'alpha_high'}:
        allowed.add('tfa_alpha')
    elif tag in {'rank_low', 'rank_high'}:
        allowed.add('interval_rank')
    elif tag != 'default':
        raise ValueError('Unknown Sensitivity experiment tag')
    expected_alpha = DEFAULT_ALPHA[config['dataset']] * (.5 if tag == 'alpha_low' else 2 if tag == 'alpha_high' else 1)
    expected_rank = 8 if tag == 'rank_low' else 32 if tag == 'rank_high' else 16
    if config.get('tfa_alpha') != expected_alpha or config.get('interval_rank') != expected_rank:
        raise ValueError('Configuration is outside the fixed Sensitivity grid')
    differences = {key: [value, config.get(key)] for key, value in record['resolved_config'].items()
                   if key not in allowed and config.get(key) != value}
    if differences:
        raise ValueError('Resolved configuration mismatch: ' + json.dumps(differences))
    return dict(passed=True, reference=record['provenance'],
                varying_parameter='tfa_alpha' if 'alpha' in tag else 'interval_rank' if 'rank' in tag else None)


def prepare_references(base, datasets):
    records = references()
    suite.atomic_json(base / 'reference_points.json', dict(
        note='Default TAIER configurations.',
        records=[records[dataset] for dataset in datasets]))


def finalize_job(job):
    directory = Path(job['path']) / 'logs'
    selected = json.loads((directory / 'selected_checkpoint.json').read_text(encoding='utf-8'))
    metrics = selected['metrics']
    if selected['epoch'] != job['best_valid_epoch']:
        raise ValueError('Selected checkpoint epoch disagrees with training log')
    for short, key in [('valid_HR10', 'HR@10'), ('valid_NDCG10', 'NDCG@10')]:
        if abs(metrics[key] - float(job[short])) > .000051:
            raise ValueError('Selected checkpoint metric disagrees with console')
        job[short] = metrics[key]
    cost = json.loads((directory / 'runtime_cost.json').read_text(encoding='utf-8'))
    job.update({key: cost.get(key) for key in SUMMARY_FIELDS if key in cost})
    job['selected_validation_metrics_full_precision'] = metrics
    # A silent loss of precise records must not be marked a completed Sensitivity run.
    if not job.get('test_metrics_full_precision'):
        raise ValueError('Missing full-precision test metrics')


def monitor_cli():
    parser = argparse.ArgumentParser(description='Unified Sensitivity progress and live logs; Ctrl+C stops monitoring only')
    parser.add_argument('--run-id')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--tail-lines', type=int, default=40)
    args = parser.parse_args()
    raise SystemExit(suite.watch(args.run_id, args.once, args.tail_lines, parent=PARENT))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--axes', nargs='+', choices=AXES, default=list(AXES))
    parser.add_argument('--include-defaults', action='store_true', help='optional: train 3 default Full runs too (15 jobs)')
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--run-id')
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--fail-fast', action='store_true')
    parser.add_argument('--execute', action='store_true', help='omitted = read-only command preview')
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    try:
        run_id = suite.validate_id(args.run_id or datetime.now().strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])
        if len(set(args.datasets)) != len(args.datasets) or len(set(args.axes)) != len(args.axes):
            raise ValueError('Duplicate datasets or axes')
        if args.watch and not args.background:
            raise ValueError('--watch requires --background; foreground streams logs already')
        if not 0 <= args.seed < 2**31:
            raise ValueError('Invalid seed')
        jobs = build_jobs(ROOT, run_id, args.datasets, args.axes, args.include_defaults, args.no_cuda, args.seed)
        for job in jobs:
            validate_command(job, references()[job['dataset']])
        base = PARENT / run_id
        if base.exists():
            raise ValueError('Existing results will not be overwritten: ' + str(base))
        if not args.execute:
            print(f'DRY RUN: {len(jobs)} new jobs; seed={args.seed}; model=TAIER; no training')
            print('Add --include-defaults to train the default configuration.')
            for job in jobs:
                print(job['name'] + '\n' + subprocess.list2cmdline(job['command']))
            return
        suite.preflight(args)
    except ValueError as error:
        parser.error(str(error))
    settings = dict(vars(args), protocol='sensitivity', summary_fields=SUMMARY_FIELDS,
        description='Sensitivity: alpha=0.5x/2x at rank16; rank=8/32 at default alpha.')
    if args.background:
        directory = PARENT / 'launchers'
        directory.mkdir(parents=True, exist_ok=True)
        log_path = directory / (run_id + '.log')
        command = [sys.executable, '-B', '-u', str(ROOT / 'scripts/run_sensitivity.py'), '--execute',
                   '--run-id', run_id, '--datasets', *args.datasets, '--axes', *args.axes, '--seed', str(args.seed)]
        for flag in ('include_defaults', 'no_cuda', 'fail_fast'):
            if getattr(args, flag):
                command.append('--' + flag.replace('_', '-'))
        options = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS} if os.name == 'nt' else {'start_new_session': True}
        with log_path.open('x', encoding='utf-8') as handle:
            child = subprocess.Popen(command, cwd=ROOT, env=suite.environment(args.seed), stdin=subprocess.DEVNULL,
                                     stdout=handle, stderr=subprocess.STDOUT, **options)
        print(f'Background Sensitivity PID={child.pid}; run-id={run_id}; launcher log={log_path}', flush=True)
        if args.watch:
            raise SystemExit(suite.watch(run_id, parent=PARENT, expected_pid=child.pid))
        return
    def terminate(signum, frame):
        raise KeyboardInterrupt('SIGTERM')
    signal.signal(signal.SIGTERM, terminate)
    if not suite.execute_queue(jobs, base, settings, root=ROOT,
            prepare=lambda path: prepare_references(path, args.datasets), job_finalizer=finalize_job):
        raise SystemExit(1)

