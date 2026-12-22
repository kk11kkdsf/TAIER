"""Register checkpoint pairs from completed, real public training runs."""
import argparse
import hashlib
import json
from pathlib import Path

from .profiles import DATASETS
from .suite import METRICS, ROOT


def build_records(run_dir, seed):
    run_dir = Path(run_dir).resolve()
    jobs = json.loads((run_dir / 'suite.json').read_text(encoding='utf-8'))['jobs']
    records = []
    for job in jobs:
        method = job.get('control')
        if method not in {'taier', 'taier-endpoint'} or job.get('seed') != seed or job.get('status') != 'finished':
            continue
        path = run_dir / job['name']
        cfg = json.loads((path / 'logs/resolved_config.json').read_text(encoding='utf-8'))
        checkpoint_files = list((path / 'checkpoints').glob('*.pth'))
        if len(checkpoint_files) != 1:
            raise ValueError(f'Require exactly one selected checkpoint in {path}')
        checkpoint = checkpoint_files[0]
        full = method == 'taier'
        if (cfg['dataset'] != job['dataset'] or cfg['seed'] != seed or not cfg['use_time'] or
                not cfg['use_dynamic_behavior_intensity'] or cfg['tdbia_evidence'] != ('interval' if full else 'off')):
            raise ValueError(f'Configuration mismatch: {path}')
        metrics = job['final_metrics']
        for key in ('output_dir', 'run_dir', 'checkpoint_path'):
            cfg.pop(key, None)
        records.append(dict(dataset=cfg['dataset'],variant='full' if full else 'endpoint_full',
                            config=cfg,checkpoint=str(checkpoint),
                            checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                            expected_metrics={key:f'{float(metrics[key]):.4f}' for key in METRICS},
                            configuration_source='resolved_config.json from the completed training job'))
    if not records:
        raise ValueError('No completed TAIER/TAIER-Endpoint jobs for that seed')
    return records


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True, nargs='+')
    parser.add_argument('--seed', type=int, default=2023)
    parser.add_argument('--output', type=Path, default=ROOT/'config/evaluation_checkpoints.local.json')
    args = parser.parse_args()
    try:
        records = [r for folder in args.run_dir for r in build_records(folder, args.seed)]
        identities = [(r['dataset'], r['variant']) for r in records]
        if len(set(identities)) != len(identities):
            raise ValueError('Duplicate checkpoint for dataset and variant')
        for dataset in {r['dataset'] for r in records}:
            if dataset not in DATASETS or {(d,v) for d,v in identities if d == dataset} != {(dataset,'full'),(dataset,'endpoint_full')}:
                raise ValueError('Require a trained Full and Endpoint pair for '+dataset)
        with args.output.open('x', encoding='utf-8') as handle:
            json.dump(dict(seed=args.seed,records=records),handle,indent=2)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f'Registered {len(records)} checkpoints: {args.output}')
