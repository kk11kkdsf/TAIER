"""Recommendation metrics grouped by target frequency and behavior richness."""
from collections import Counter
import copy
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import BehaviorSetSequentialRecDataset
from model.model import TAIER
from utils import data_partition, setup_global_seed

ROOT = Path(__file__).resolve().parents[3]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_records():
    path = Path(os.environ.get('TAIER_CHECKPOINT_MANIFEST', ROOT / 'config/evaluation_checkpoints.local.json'))
    if not path.is_file():
        raise ValueError('Missing evaluation checkpoint manifest. Run scripts/register_checkpoints.py after training TAIER.')
    return json.loads(path.read_text(encoding='utf-8'))['records']


def instantiate(record, output, cpu=False):
    cfg = copy.deepcopy(record['config'])
    cfg.update(output_dir=str(output), run_dir=str(output), cuda_condition=torch.cuda.is_available() and not cpu)
    setup_global_seed(cfg['seed'])
    model = TAIER(cfg).to('cuda' if cfg['cuda_condition'] else 'cpu')
    path = ROOT / record['checkpoint']
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['checkpoint_sha256']:
        raise ValueError('Checkpoint SHA-256 mismatch: ' + str(path))
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    return model, cfg


def output_ranks(model, output, batch):
    scores = (output[:, -1] @ model.item_emb.weight.T).detach().cpu().numpy().copy()
    items = batch[1].detach().cpu().numpy()
    scores[np.arange(len(items))[:, None], items] = -np.inf
    scores[:, 0] = -np.inf
    truth = batch[-1].detach().cpu().numpy().reshape(-1)
    top = np.argpartition(scores, -20)[:, -20:]
    top = top[np.arange(len(top))[:, None], np.argsort(scores[np.arange(len(top))[:, None], top])[:, ::-1]]
    hit = top == truth[:, None]
    top_rank = np.where(hit.any(1), hit.argmax(1) + 1, 21)
    unavailable = ~np.isfinite(scores[np.arange(len(truth)), truth])
    return top_rank, unavailable


def metrics(ranks):
    ranks = np.asarray(ranks)
    if not len(ranks):
        return {key: None for k in (5, 10, 20) for key in (f'HR@{k}', f'NDCG@{k}')}
    return {key: float(value) for k in (5, 10, 20) for key, value in (
        (f'HR@{k}', (ranks <= k).mean()),
        (f'NDCG@{k}', np.where(ranks <= k, 1 / np.log2(ranks + 1), 0).mean()))}


def quantiles(values):
    return list(map(float, np.quantile(values, [1/3, 2/3]))) if len(values) else [0.,0.]


def group(value, thresholds):
    return 'low' if value <= thresholds[0] else 'middle' if value <= thresholds[1] else 'high'


def analyze(dataset, output, cpu=False, batch_size=32):
    output = Path(output)
    records = [r for r in checkpoint_records() if r['dataset'] == dataset and r['variant'] == 'taier']
    if len(records) != 1:
        raise ValueError(f'Require one TAIER checkpoint for {dataset}')
    record = records[0]
    model, cfg = instantiate(record, output, cpu)
    device = next(model.parameters()).device
    data = data_partition(dataset)
    assert (max(data[4]),max(data[5]),data[6]) == (cfg['user_num'],cfg['item_num'],cfg['behavior_types'])
    frequency = Counter(item[0] for seq in data[0].values() for item in seq)
    frequency_cuts = quantiles(list(frequency.values()))
    validation = BehaviorSetSequentialRecDataset(cfg,data,data_type='valid')
    richness = []
    for batch in DataLoader(validation,batch_size=batch_size,shuffle=False):
        valid = batch[1] > 0
        richness.extend(((batch[2].sum(-1)*valid).sum(-1)/valid.sum(-1).clamp_min(1)).tolist())
    richness_cuts = quantiles(richness)
    test = BehaviorSetSequentialRecDataset(cfg,data,data_type='test')
    loader = DataLoader(test,batch_size=batch_size,shuffle=False,num_workers=0)
    rows = []
    checkpoint_hash = record['checkpoint_sha256']
    with torch.no_grad():
        for batch_index, cpu_batch in enumerate(loader):
            batch = tuple(t.to(device) for t in cpu_batch)
            args = (batch[0],batch[1],batch[3],batch[2],batch[5])
            ranks, masked = output_ranks(model, model(*args), batch)
            users = cpu_batch[0].numpy().reshape(-1)
            targets = cpu_batch[-1].numpy().reshape(-1)
            for n,(uid,target) in enumerate(zip(users,targets)):
                if target <= 0:
                    continue
                valid = cpu_batch[1][n]>0
                rich = float(cpu_batch[2][n][valid].sum(-1).mean()) if valid.any() else 0.
                freq = frequency[int(target)]
                rows.append(dict(uid=int(uid),target=int(target),history_length=int(valid.sum()),
                    behavior_richness=rich,training_item_frequency=freq,
                    frequency_group='unseen' if not freq else group(freq,frequency_cuts),
                    richness_group=group(rich,richness_cuts),
                    full_top20_rank=int(ranks[n]),full_target_masked=bool(masked[n])))
            print(f'Group analysis {dataset}: batch {batch_index+1}/{len(loader)}',flush=True)
    native = metrics([r['full_top20_rank'] for r in rows])
    for key,value in native.items():
        assert f'{value:.4f}' == record['expected_metrics'][key], (key,value,record['expected_metrics'][key])
    assert hashlib.sha256((ROOT / record['checkpoint']).read_bytes()).hexdigest() == checkpoint_hash
    grouped = []
    for dimension in ('frequency_group','richness_group'):
        for name in ('unseen','low','middle','high'):
            selected = [r for r in rows if r[dimension]==name]
            if not selected:
                continue
            result = dict(dimension=dimension,group=name,n=len(selected),
                mean_history_length=float(np.mean([r['history_length'] for r in selected])))
            result.update({'full_'+k:v for k,v in metrics([r['full_top20_rank'] for r in selected]).items()})
            grouped.append(result)
    result = dict(dataset=dataset,n=len(rows),full_metrics=native,
        rank_policy='Top-20 metrics use the original NumPy sorting and history mask.',
        group_thresholds=dict(frequency=frequency_cuts,frequency_source='training unique-item frequencies',
            richness=richness_cuts,richness_source='validation inputs, before test metrics'),
        dropout_disabled=True,checkpoint_unchanged=True)
    write_csv(output/'per_user.csv',rows)
    write_csv(output/'groups.csv',grouped)
    write_json(output/'analysis.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result
