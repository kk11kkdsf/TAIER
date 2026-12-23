"""Fixed-input model efficiency measurements."""
import copy
import gc
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import BehaviorSetSequentialRecDataset
from model.model import TAIER
from trainer import TAIERTrainer
from module import NCELoss
from utils import data_partition, setup_global_seed
from .evaluation import ROOT, write_csv, write_json

VARIANTS = ('backbone','tfa','taier-endpoint','taier')


def variant_config(config, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    result = copy.deepcopy(config)
    result.update(use_time=variant!='backbone',time_module='tfa',
        time_integration_stage='none' if variant=='backbone' else 'early',
        use_joint_bias=variant in {'taier-endpoint','taier'},
        iega_evidence='interval' if variant=='taier' else 'off',independent_behavior_relation=False)
    return result


def move(batch, device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    return type(batch)(move(part,device) for part in batch)


def synchronize(device):
    if device.type=='cuda':
        torch.cuda.synchronize(device)


def measure(function,device,warmup,steps):
    for _ in range(warmup):
        function()
    synchronize(device)
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(device)
    started=time.perf_counter()
    for _ in range(steps):
        function()
    synchronize(device)
    return dict(ms=(time.perf_counter()-started)*1000/steps,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None)


def benchmark(dataset,output,cpu=False,batch_size=256,warmup=20,steps=100,rounds=5,measure_epoch=True):
    output=Path(output)
    references=json.loads((ROOT/'config/full_profiles.json').read_text(encoding='utf-8'))['records']
    cfg=copy.deepcopy(next(r['resolved_config'] for r in references if r['dataset']==dataset))
    cfg.update(experiment_tag='cost')
    cfg.update(output_dir=str(output),run_dir=str(output),batch_size=batch_size,
        cuda_condition=torch.cuda.is_available() and not cpu)
    device=torch.device('cuda' if cfg['cuda_condition'] else 'cpu')
    setup_global_seed(cfg['seed'])
    data=data_partition(dataset)
    cache=output/'benchmark_cache';cache.mkdir()
    class CachedDataset(BehaviorSetSequentialRecDataset):
        def _get_co_occur_matrix(self,cache_path=None):
            return super()._get_co_occur_matrix(str(cache/'co_occurrence.pkl'))
        def _get_behavior_freq_dict(self,cache_path=None):
            return super()._get_behavior_freq_dict(str(cache/'behavior_frequency.pkl'))
    loader=DataLoader(CachedDataset(cfg,data,'train'),batch_size=batch_size,shuffle=False,num_workers=0)
    train_batch=move(next(iter(loader)),device)
    eval_loader=DataLoader(BehaviorSetSequentialRecDataset(cfg,data,'test'),batch_size=batch_size,shuffle=False,num_workers=0)
    eval_batch=move(next(iter(eval_loader)),device)
    cpu_items=eval_batch[1].cpu().numpy()
    measurements=[]
    for variant in VARIANTS:
        for repeat in range(rounds):
            setup_global_seed(cfg['seed'])
            current=variant_config(cfg,variant)
            model=TAIER(current).to(device)
            optimizer=torch.optim.Adam(model.parameters(),lr=current['lr'],
                betas=(current['adam_beta1'],current['adam_beta2']),weight_decay=current['weight_decay'])
            helper=object.__new__(TAIERTrainer)
            helper.model=model;helper.config=current;helper.cf_criterion=NCELoss(current).to(device)
            helper.user_num=current['user_num'];helper.behavior_types=current['behavior_types']
            def train_step(batch=train_batch):
                model.train();optimizer.zero_grad()
                ids,augmented=batch
                uid,items,bs,times,pos,target,neg,_=ids
                prediction=model(uid,items,times,bs,target)
                loss=current['rec_weight']*helper.BCELoss(prediction,pos,neg,target)
                if current['contrast_type']=='InstanceCL':
                    loss=loss+current['cf_weight']*helper._instance_cl_one_pair_contrastive_learning((ids,augmented))
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite benchmark loss')
                loss.backward();optimizer.step()
            train=measure(train_step,device,warmup,steps)
            active=sum(p.numel() for p in model.parameters() if p.requires_grad and p.grad is not None)
            total=sum(p.numel() for p in model.parameters())
            epoch_seconds=None
            # Keep the original first-round training trajectory before inference timing.
            if repeat==0 and measure_epoch:
                synchronize(device);started=time.perf_counter()
                for batch in loader:
                    train_step(move(batch,device))
                synchronize(device);epoch_seconds=time.perf_counter()-started
            optimizer.zero_grad(set_to_none=True)
            optimizer.state.clear()
            model.eval()
            uid,items,bs,times,_,target,_,_=eval_batch
            with torch.no_grad():
                def encode():
                    return model(uid,items,times,bs,target)[:,-1]
                cached=encode()
                def score():
                    return cached @ model.item_emb.weight.T
                def recommend():
                    values=(encode() @ model.item_emb.weight.T).cpu().numpy().copy()
                    values[np.arange(len(values))[:,None],cpu_items]=-np.inf
                    values[:,0]=-np.inf
                    top=np.argpartition(values,-20)[:,-20:]
                    return top[np.arange(len(top))[:,None],np.argsort(values[np.arange(len(top))[:,None],top])[:,::-1]]
                encoding=measure(encode,device,warmup,steps)
                scoring=measure(score,device,warmup,steps)
                end_to_end=measure(recommend,device,warmup,steps)
            row=dict(dataset=dataset,variant=variant,repeat=repeat+1,seed=2023,
                configured_batch=batch_size,actual_batch=int(train_batch[0][0].shape[0]),maxlen=current['maxlen'],
                total_parameters=total,gradient_observed_parameters=active,
                train_step_ms=train['ms'],train_peak_bytes=train['peak_allocated_bytes'],
                user_encoding_ms=encoding['ms'],catalog_matmul_ms=scoring['ms'],
                full_catalog_top20_ms=end_to_end['ms'],inference_peak_bytes=end_to_end['peak_allocated_bytes'],
                complete_epoch_seconds=epoch_seconds,epoch_includes_loader_and_transfer=True,
                weights='fresh_initialized_architecture_no_accuracy_claim')
            measurements.append(row)
            print('Efficiency '+str(row),flush=True)
            del model,optimizer,helper,cached
            gc.collect()
            if device.type=='cuda':torch.cuda.empty_cache()
    summary=[]
    for variant in VARIANTS:
        group=[r for r in measurements if r['variant']==variant]
        row=dict(dataset=dataset,variant=variant,total_parameters=group[0]['total_parameters'],
            gradient_observed_parameters=group[0]['gradient_observed_parameters'])
        for key in ('train_step_ms','user_encoding_ms','catalog_matmul_ms','full_catalog_top20_ms'):
            row[key+'_mean']=statistics.mean(r[key] for r in group)
            row[key+'_std']=statistics.stdev(r[key] for r in group) if len(group)>1 else None
        row['train_peak_bytes']=max(r['train_peak_bytes'] for r in group) if device.type=='cuda' else None
        row['inference_peak_bytes']=max(r['inference_peak_bytes'] for r in group) if device.type=='cuda' else None
        row['complete_epoch_seconds']=group[0]['complete_epoch_seconds']
        summary.append(row)
    write_csv(output/'cost_rounds.csv',measurements);write_csv(output/'cost_summary.csv',summary)
    write_json(output/'measurement.json',dict(dataset=dataset,device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
        warmup=warmup,steps=steps,rounds=rounds,batch=batch_size,training_updates_are_benchmark_only=True,
        active_parameter_definition='requires_grad and non-None gradient on the measured training batch',
        candidate_scoring='Full shared embedding table; isolated matmul excludes CPU transfer/top20.',
        end_to_end='user encoding + full catalog matmul + CPU transfer + history mask + native numpy top20; excludes disk input',
        source_checkpoints_modified=False,summary=summary))
