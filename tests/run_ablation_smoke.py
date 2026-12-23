"""Train/reload the full model and its controls on generated toy data."""
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from helpers import toy_config
from app.business.experiments.suite import environment


def main():
    base = ROOT / 'tmp/mechanism_synthetic_smoke' / uuid.uuid4().hex[:8]
    reports = []
    for control in ('full', 'time_only', 'constant_time', 'causal_time', 'semantic_capacity', 'base_relation', 'matched_prefix'):
        work = base / control
        data = work / 'data/KuaiSAR'
        data.mkdir(parents=True)
        start = datetime(2020, 1, 1)
        for split in ('train', 'valid', 'between_val_test', 'test'):
            lines = []
            for user in range(1, 5):
                steps = range(8) if split == 'train' else [dict(valid=8, between_val_test=9, test=10)[split]]
                for step in steps:
                    item = (user - 1) * 8 + step + 1 if step < 8 else 32 + (step - 8) * 4 + user
                    behavior = [int((step + user) % 3 == k or k == 0) for k in range(3)]
                    timestamp = (start + timedelta(seconds=step * (step + 1) * 30)).strftime('%Y-%m-%d %H:%M:%S')
                    lines.append(','.join(map(str, [user, item, *behavior])) + ',' + timestamp)
            (data / (split + '.txt')).write_text('\n'.join(lines) + '\n', encoding='utf-8')
        native = control in {'full', 'time_only', 'constant_time'}
        cfg = toy_config('./checkpoints', dataset='KuaiSAR', run_dir='./logs',
                         experiment_tag='smoke_' + control, use_time=control != 'base_relation',
                         time_integration_stage='none' if control == 'base_relation' else 'early',
                         use_joint_bias=control in {'base_relation', 'matched_prefix', 'full'},
                         independent_behavior_relation=control == 'base_relation',
                         iega_evidence='interval' if control in {'matched_prefix','full'} else 'off',
                         interval_rank=2, mechanism_control='none' if native else control, mechanism_seed=72023,
                         tfa_conditioning=control if control in {'time_only','constant_time'} else 'full',
                         model='model.model' if native else 'app.business.experiments.ablation_model',
                         trainer='app.business.experiments.metrics_trainer')
        cfg.update(adam_beta1=.9, adam_beta2=.999, decay_factor=.9, min_lr=1e-6,
                   weight_decay=0., patience=2, eval_freq=1, log_freq=1, batch_size=4,
                   contrast_type='InstanceCL', seq_representation_instancecl_type='concat',
                   click_prob=.2, mask_ratio=.2, time_prob=.4, dropout=.2,
                   transformer_dropout=.2, joint_bias_dropout=.1, time_dropout=.1)
        folder = work / 'config'
        folder.mkdir()
        (folder / (cfg['dataset'] + '.yaml')).write_text(yaml.safe_dump(cfg), encoding='utf-8')
        command = [sys.executable, '-B', str(ROOT / 'main.py'), '--dataset', cfg['dataset'],
                   '--config_files', str(folder) + os.sep, '--batch_size', '4', '--max_epochs', '1',
                   '--contrast_type', 'InstanceCL', '--temperature', '.05', '--no_cuda',
                   '--model', cfg['model'], '--trainer', cfg['trainer']]
        with (work / 'console.log').open('w', encoding='utf-8') as handle:
            result = subprocess.run(command, cwd=work, env=environment(2023), stdout=handle, stderr=subprocess.STDOUT)
        text = (work / 'console.log').read_text(encoding='utf-8', errors='replace')
        passed = result.returncode == 0 and 'Final Test Metrics:' in text
        passed = passed and not any((work / 'logs' / name).exists() for name in
                                    ('interval_diagnostics.json', 'interval_parameters.json'))
        if passed:
            first = json.loads((work / 'logs/test_metrics_full_precision.json').read_text(encoding='utf-8'))
            checkpoint = next((work / 'checkpoints').glob('*.pth'))
            with (work / 'reload.log').open('w', encoding='utf-8') as handle:
                reload = subprocess.run([*command, '--do_eval', '--checkpoint_path', str(checkpoint)],
                                        cwd=work, env=environment(2023), stdout=handle, stderr=subprocess.STDOUT)
            second = json.loads((work / 'logs/test_metrics_full_precision.json').read_text(encoding='utf-8'))
            passed = reload.returncode == 0 and first['metrics'] == second['metrics']
            if not passed:
                print((work / 'reload.log').read_text(encoding='utf-8', errors='replace')[-5000:])
        audit_path = work / 'logs/control_diagnostics.json'
        if passed and control == 'causal_time':
            audit = json.loads(audit_path.read_text(encoding='utf-8'))['time_reassignment']
            passed = audit['mask_changes'] == 0 and audit['invalid_or_future_donors'] == 0 and audit['changed_positions'] > 0
        if passed and control == 'matched_prefix':
            audit = json.loads(audit_path.read_text(encoding='utf-8'))['selection_audit']
            passed = audit['count_failures'] == 0 and audit['invalid_or_endpoint_failures'] == 0
        reports.append(dict(control=control, passed=passed, returncode=result.returncode,
                            checkpoint_reload_full_precision_equal=passed,
                            console=str((work / 'console.log').relative_to(ROOT))))
        if not passed:
            print(text[-6000:])
    report = dict(kind='synthetic_software_verification_not_real_experiment', checks=reports)
    (base / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not all(row['passed'] for row in reports):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
