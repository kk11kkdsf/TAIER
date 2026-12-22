"""Public experiment queue for the TAIER paper."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import uuid

from . import suite
from .profiles import (DATASETS, BASE_ARGS, DYNAMIC_INTENSITY_ARGS, TIME_ARGS,
                       FULL_METHODS, TIME_CAPS, arguments_to_options,
                       build_command as control_command)

ROOT = Path(__file__).resolve().parents[3]
PARENT = ROOT / 'run/taier'
ALIASES = dict(zip(('KuaiSAR', 'KuaiRand', 'QK-Article'), DATASETS))
METHODS = ('taier', 'blade', 'tfa', 'iega', 'tfa-time-only', 'tfa-fixed-time',
           'tfa-reassigned-time', 'tfa-semantic-res', 'iega-base',
           'iega-endpoint', 'taier-endpoint', 'taier-prefix', 'tsape')
CONTROLS = {
    'tfa-reassigned-time': 'e1_time_reassign',
    'tfa-semantic-res': 'e1_semantic_capacity',
    'iega-base': 'e2a_base_relation',
    'taier-prefix': 'e2b_matched_prefix',
}


def verify_data(datasets):
    fingerprints = json.loads((ROOT / 'config/data_sha256.json').read_text(encoding='utf-8'))
    for dataset in datasets:
        for filename, expected in fingerprints[dataset].items():
            path = ROOT / 'data' / dataset / filename
            if not path.is_file():
                raise ValueError(f'Missing prepared split: {path}')
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f'Prepared split SHA-256 mismatch: {path}')


def build_command(dataset, method, seed, path, max_epochs=150, no_cuda=False, rank=16):
    if dataset not in DATASETS or method not in METHODS:
        raise ValueError('Unknown dataset or method')
    if method in CONTROLS:
        return control_command(dataset, CONTROLS[method], seed, path, max_epochs, no_cuda, rank)
    options = arguments_to_options([*BASE_ARGS, *DYNAMIC_INTENSITY_ARGS,
                                   *TIME_ARGS[FULL_METHODS[dataset]]])
    time_on = method in {'taier', 'tfa', 'tfa-time-only', 'tfa-fixed-time', 'taier-endpoint', 'tsape'}
    bias_on = method in {'taier', 'iega', 'iega-endpoint', 'taier-endpoint'}
    options.update({
        '--dataset': dataset, '--seed': str(seed), '--max_epochs': str(max_epochs),
        '--max_time': str(TIME_CAPS[dataset]), '--experiment_tag': method,
        '--output_dir': str(path / 'checkpoints'), '--run_dir': str(path / 'logs'),
        '--use_time': str(time_on).lower(),
        '--time_integration_stage': 'early' if time_on else 'none',
        '--use_dynamic_behavior_intensity': str(bias_on).lower(),
        '--independent_behavior_relation': 'false',
        '--tdbia_evidence': 'interval' if method in {'taier', 'iega'} else 'off',
        '--interval_rank': str(rank),
        '--trainer': 'app.business.experiments.mechanism_trainer',
    })
    if method == 'blade':
        options['--trade_off'] = '0.9'
    if method == 'tsape':
        options.update({'--time_module': 'tsape', '--time_fusion': 'add'})
    if method in {'tfa-time-only', 'tfa-fixed-time'}:
        options['--tcbim_conditioning'] = 'time_only' if method == 'tfa-time-only' else 'constant_time'
    if no_cuda:
        options['--no_cuda'] = None
    command = [sys.executable, '-B', '-u', 'main.py']
    for key, value in options.items():
        command.append(key)
        if value is not None:
            command.append(value)
    return command


def build_jobs(datasets, methods, seeds, base, max_epochs, no_cuda, rank):
    jobs = []
    for method in methods:
        for dataset in datasets:
            for seed in seeds:
                name = f'{dataset}.{method}.seed{seed}'
                path = base / name
                jobs.append(dict(name=name, experiment='TAIER', control=method,
                                 dataset=dataset, seed=seed, status='queued', path=str(path),
                                 command=build_command(dataset, method, seed, path, max_epochs, no_cuda, rank)))
    return jobs


def aggregate(base, jobs):
    groups = {}
    for job in jobs:
        groups.setdefault((job['dataset'], job['control']), []).append(job)
    rows = []
    for (dataset, method), members in groups.items():
        if not all(j['status'] == 'finished' and j.get('final_metrics') for j in members):
            continue
        precise = all(j.get('test_metrics_full_precision') for j in members)
        key = 'test_metrics_full_precision' if precise else 'final_metrics'
        row = dict(dataset=dataset, method=method, n_seeds=len(members),
                   seeds=','.join(str(j['seed']) for j in members),
                   precision='full' if precise else 'console_4dp')
        for metric in suite.METRICS:
            values = [float(j[key][metric]) for j in members]
            row[metric+'_mean'] = statistics.mean(values)
            row[metric+'_sd'] = statistics.stdev(values) if len(values) > 1 else None
        rows.append(row)
    suite.atomic_json(base / 'aggregate.json', rows)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=tuple(ALIASES)+tuple(DATASETS), default=list(ALIASES))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=['taier'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[2023, 2024, 2025])
    parser.add_argument('--max-epochs', type=int, default=150)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--run-id')
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    args.datasets = [ALIASES.get(d, d) for d in args.datasets]
    try:
        run_id = suite.validate_id(args.run_id or datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:8])
        if args.max_epochs < 5 or not 1 <= args.rank <= 64 or any(not 0 <= s < 2**31 for s in args.seeds):
            raise ValueError('Require >=5 epochs, rank 1..64, and valid nonnegative seeds')
        if any(len(set(x)) != len(x) for x in (args.datasets, args.methods, args.seeds)):
            raise ValueError('Duplicate dataset, method, or seed')
        if args.watch and not args.background:
            raise ValueError('--watch requires --background (foreground already streams logs)')
        base = PARENT / run_id
        if base.exists():
            raise ValueError(f'Existing run will not be overwritten: {base}')
        jobs = build_jobs(args.datasets, args.methods, args.seeds, base, args.max_epochs, args.no_cuda, args.rank)
        if not args.execute:
            print(f'DRY RUN: {len(jobs)} jobs; no training or result writes')
            for job in jobs:
                print(job['name']+'\n'+subprocess.list2cmdline(job['command']))
            return
        suite.preflight(args)
    except ValueError as error:
        parser.error(str(error))
    if args.background:
        launchers = PARENT / 'launchers'
        launchers.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-B', '-u', str(ROOT/'scripts/run_experiment.py'), '--execute',
                   '--run-id', run_id, '--datasets', *args.datasets, '--methods', *args.methods,
                   '--seeds', *map(str, args.seeds), '--max-epochs', str(args.max_epochs), '--rank', str(args.rank)]
        if args.no_cuda:
            command.append('--no-cuda')
        options = {'creationflags': subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS} if os.name == 'nt' else {'start_new_session': True}
        with (launchers / (run_id+'.log')).open('x', encoding='utf-8') as handle:
            child = subprocess.Popen(command, cwd=ROOT, env=suite.environment(args.seeds[0]),
                                     stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT, **options)
        print(f'Background TAIER PID={child.pid}; run-id={run_id}', flush=True)
        if args.watch:
            raise SystemExit(suite.watch(run_id, parent=PARENT, expected_pid=child.pid))
        return
    settings = dict(vars(args), seed=args.seeds, protocol='taier-public',
                    description='TAIER paper configurations; per-job seeds, fixed data and profiles.')
    success = suite.execute_queue(jobs, base, settings, root=ROOT)
    aggregate(base, jobs)
    if not success:
        raise SystemExit(1)


def monitor_cli():
    parser = argparse.ArgumentParser(description='Monitor a TAIER training queue')
    parser.add_argument('--run-id')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    raise SystemExit(suite.watch(args.run_id, args.once, parent=PARENT))
