"""Interval evidence analysis and grouped recommendation metrics."""
from collections import Counter
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import BehaviorSetSequentialRecDataset
from model.model import TAIER
from module import MultiHeadAttention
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
        raise ValueError('Missing evaluation checkpoint manifest. Run scripts/register_checkpoints.py after training TAIER and TAIER-Endpoint.')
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
    target_scores = scores[np.arange(len(truth)), truth]
    # Full ranks use item-ID ascending tie break. Masked targets have a documented sentinel.
    full_rank = 1 + (scores > target_scores[:, None]).sum(1)
    full_rank += ((scores == target_scores[:, None]) & (np.arange(scores.shape[1])[None] < truth[:, None])).sum(1)
    unavailable = ~np.isfinite(target_scores)
    full_rank[unavailable] = scores.shape[1]
    return top_rank, full_rank, unavailable


def metrics(ranks):
    ranks = np.asarray(ranks)
    if not len(ranks):
        return {key: None for k in (5, 10, 20) for key in (f'HR@{k}', f'NDCG@{k}')}
    return {key: float(value) for k in (5, 10, 20) for key, value in (
        (f'HR@{k}', (ranks <= k).mean()),
        (f'NDCG@{k}', np.where(ranks <= k, 1 / np.log2(ranks + 1), 0).mean()))}


class WeightedStats:
    def __init__(self):
        self.values = {}

    def add(self, name, value, mask):
        selected = value.detach().masked_select(mask.expand_as(value)).double()
        n, total, square, largest = self.values.get(name, (0, 0., 0., 0.))
        if selected.numel():
            self.values[name] = (n + selected.numel(), total + selected.abs().sum().item(),
                square + selected.square().sum().item(), max(largest, selected.abs().max().item()))

    def result(self):
        return {name: dict(count=n, mean_abs=total/n, rms=math.sqrt(square/n), max_abs=largest)
                for name, (n,total,square,largest) in self.values.items() if n}


class Capture:
    def __init__(self, model):
        self.model = model
        self.bias = None
        self.correction = None
        self.nonlinear_delta = None
        self.attention = []
        self.handles = []
        self.handles.append(model.dynamic_behavior_intensity.register_forward_hook(self.bias_hook))
        self.handles.append(model.dynamic_behavior_intensity.interval_evidence.register_forward_hook(self.evidence_hook))
        for layer in model.modules():
            if isinstance(layer, MultiHeadAttention):
                self.handles.append(layer.attn_dropout_layer.register_forward_hook(self.attention_hook))

    def clear(self):
        self.bias, self.correction, self.nonlinear_delta, self.attention = None, None, None, []

    def bias_hook(self, module, args, output):
        self.bias = output.detach()

    def evidence_hook(self, module, args, output):
        q, k = args[:2]
        parent = self.model.dynamic_behavior_intensity
        base = q.detach() @ k.detach().transpose(-2,-1) / math.sqrt(parent.bias_dim)
        self.correction = output.detach()
        self.nonlinear_delta = torch.tanh((base+self.correction)/parent.temperature) - torch.tanh(base/parent.temperature)

    def attention_hook(self, module, args, output):
        self.attention.append(output.detach())

    def close(self):
        for handle in self.handles:
            handle.remove()


def quantiles(values):
    return list(map(float, np.quantile(values, [1/3, 2/3]))) if len(values) else [0.,0.]


def group(value, thresholds):
    return 'low' if value <= thresholds[0] else 'middle' if value <= thresholds[1] else 'high'


def analyze(dataset, output, cpu=False, batch_size=32):
    output = Path(output)
    records = {r['variant']:r for r in checkpoint_records() if r['dataset']==dataset}
    model, cfg = instantiate(records['taier'], output, cpu)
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
    capture, statistics = Capture(model), WeightedStats()
    rows = []
    pair_count, nonempty_count, witness_count, empty_correction_max = 0,0,0,0.
    checkpoint_hash = records['taier']['checkpoint_sha256']
    try:
        with torch.no_grad():
            for batch_index, cpu_batch in enumerate(loader):
                batch = tuple(t.to(device) for t in cpu_batch)
                args = (batch[0],batch[1],batch[3],batch[2],batch[5])
                capture.clear()
                output_on = model(*args)
                on = output_ranks(model,output_on,batch)
                mask = (model.attn_mask > -1) & (batch[1]>0)[:,None,:,None]
                valid_positions = batch[1] > 0
                length = valid_positions.shape[1]
                i,j = torch.arange(length,device=device)[:,None],torch.arange(length,device=device)[None,:]
                pairs = mask[:,0] & (j<i)
                prefix = torch.cat([valid_positions.new_zeros(len(batch[0]),1,dtype=torch.int64),valid_positions.long().cumsum(1)],1)
                counts = (prefix[:,i] - prefix[:,j+1]).clamp_min(0)
                pair_count += pairs.sum().item()
                nonempty_count += (pairs & (counts>0)).sum().item()
                witness_count += counts.masked_select(pairs).sum().item()
                statistics.add('pre_tanh_correction',capture.correction,mask)
                empty = capture.correction.masked_select((mask & (counts==0)[:,None]).expand_as(capture.correction))
                if empty.numel():empty_correction_max=max(empty_correction_max,empty.abs().max().item())
                statistics.add('tanh_output_change',capture.nonlinear_delta,mask)
                attention_on = capture.attention[:]
                bias_on = capture.bias
                evidence = model.dynamic_behavior_intensity.interval_evidence
                model.dynamic_behavior_intensity.interval_evidence = None
                try:
                    capture.clear()
                    output_off = model(*args)
                    off = output_ranks(model,output_off,batch)
                    statistics.add('final_bias_change',bias_on-capture.bias,mask)
                    assert len(attention_on) == len(capture.attention)
                    for layer,(a,b) in enumerate(zip(attention_on,capture.attention)):
                        statistics.add(f'attention_change_layer{layer}',a-b,mask)
                        statistics.add(f'last_query_attention_change_layer{layer}',(a-b)[:,:,-1:],mask[:,:,-1:])
                finally:
                    model.dynamic_behavior_intensity.interval_evidence = evidence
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
                        full_top20_rank=int(on[0][n]),interval_off_top20_rank=int(off[0][n]),
                        full_catalog_rank=int(on[1][n]),interval_off_catalog_rank=int(off[1][n]),
                        full_target_masked=bool(on[2][n]),interval_off_target_masked=bool(off[2][n])))
                print(f'Group analysis {dataset}: batch {batch_index+1}/{len(loader)}',flush=True)
    finally:
        capture.close()
    native = metrics([r['full_top20_rank'] for r in rows])
    for key,value in native.items():
        assert f'{value:.4f}' == records['taier']['expected_metrics'][key], (key,value,records['taier']['expected_metrics'][key])
    assert hashlib.sha256((ROOT / records['taier']['checkpoint']).read_bytes()).hexdigest() == checkpoint_hash
    # Independently trained endpoint checkpoint, strictly loaded and evaluated. Never call interval-off a retrained ablation.
    endpoint, endpoint_cfg = instantiate(records['taier-endpoint'], output, cpu)
    endpoint_ranks = {}
    with torch.no_grad():
        for cpu_batch in loader:
            batch = tuple(t.to(device) for t in cpu_batch)
            ranks = output_ranks(endpoint,endpoint(batch[0],batch[1],batch[3],batch[2],batch[5]),batch)[0]
            endpoint_ranks.update({int(u):int(r) for u,r in zip(cpu_batch[0],ranks)})
    for row in rows:
        row['taier_endpoint_top20_rank'] = endpoint_ranks[row['uid']]
    grouped = []
    for dimension in ('frequency_group','richness_group'):
        for name in ('unseen','low','middle','high'):
            selected = [r for r in rows if r[dimension]==name]
            if not selected:
                continue
            result = dict(dimension=dimension,group=name,n=len(selected),
                mean_history_length=float(np.mean([r['history_length'] for r in selected])))
            for tag,key in [('full','full_top20_rank'),('same_weight_interval_off','interval_off_top20_rank'),('trained_endpoint','taier_endpoint_top20_rank')]:
                result.update({tag+'_'+k:v for k,v in metrics([r[key] for r in selected]).items()})
            grouped.append(result)
    ranks_on=np.array([r['full_catalog_rank'] for r in rows]);ranks_off=np.array([r['interval_off_catalog_rank'] for r in rows])
    result = dict(dataset=dataset,n=len(rows),full_metrics=native,
        same_weight_interval_off_metrics=metrics([r['interval_off_top20_rank'] for r in rows]),
        trained_endpoint_metrics=metrics([r['taier_endpoint_top20_rank'] for r in rows]),
        trained_endpoint_config_source=records['taier-endpoint']['configuration_source'],
        nonempty_interval_pair_fraction=nonempty_count/pair_count if pair_count else 0,
        mean_witnesses_per_historical_pair=witness_count/pair_count if pair_count else 0,
        valid_historical_pairs=pair_count,process_statistics=statistics.result(),
        empty_interval_correction_max_abs=empty_correction_max,
        interval_readout_norm=float(model.dynamic_behavior_intensity.interval_evidence.readout.detach().norm().cpu()),
        joint_bias_head_scales=(model.dynamic_behavior_intensity.alpha_max*model.dynamic_behavior_intensity.raw_head_scale.detach().tanh()).cpu().tolist(),
        exact_rank_improved=int((ranks_on<ranks_off).sum()),exact_rank_worsened=int((ranks_on>ranks_off).sum()),
        exact_rank_unchanged=int((ranks_on==ranks_off).sum()),
        rank_policy='Full catalog, item-ID ascending tie break; masked target sentinel=item catalog size. Top20 metrics use original numpy sorting.',
        group_thresholds=dict(frequency=frequency_cuts,frequency_source='training unique-item frequencies',
            richness=richness_cuts,richness_source='validation inputs, before test metrics'),
        dropout_disabled=True,checkpoint_unchanged=True,
        comparison_protocol='Within-checkpoint intervention and independently trained endpoint control.')
    write_csv(output/'per_user.csv',rows)
    write_csv(output/'groups.csv',grouped)
    write_json(output/'analysis.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result
