from contextlib import redirect_stdout
import copy
import csv
import hashlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from helpers import toy_config,toy_inputs,test_workdir
from model.model import TAIER
from app.business.experiments import evaluation
from app.business.experiments.evaluation import metrics,output_ranks,group,instantiate
from app.business.experiments.evaluation_queue import build_jobs
from app.business.experiments.measurement import variant_config,VARIANTS,measure


class EvaluationTests(unittest.TestCase):
    def test_six_jobs_do_not_launch_full_training(self):
        from app.business.experiments.profiles import DATASETS
        jobs=build_jobs('TEST',DATASETS,['analysis','cost'])
        self.assertEqual(len(jobs),6)
        self.assertFalse(any('main.py' in j['command'] for j in jobs))
        self.assertEqual(sum(j['control']=='analysis' for j in jobs),3)

    def test_checkpoint_load_strictly_without_bundled_weights(self):
        import hashlib
        with test_workdir() as work:
            with redirect_stdout(io.StringIO()):
                for variant in ('taier','taier-endpoint'):
                    cfg=toy_config(work,use_time=True,time_integration_stage='early',
                                   iega_evidence='interval' if variant=='taier' else 'off',interval_rank=2)
                    model=TAIER(cfg)
                    checkpoint=work/(variant+'.pth')
                    torch.save(model.state_dict(),checkpoint)
                    record=dict(config=cfg,checkpoint=str(checkpoint),
                                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                    restored,_=instantiate(record,work,cpu=True)
                    self.assertEqual(restored.iega_evidence,cfg['iega_evidence'])
                    self.assertTrue(all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items()))

    def test_group_analysis_uses_only_full_checkpoint_and_preserves_metrics(self):
        with test_workdir() as work:
            torch.manual_seed(2023)
            cfg=toy_config(work,dataset='KuaiSAR',use_time=True,time_integration_stage='early',iega_evidence='interval',interval_rank=2)
            model=TAIER(cfg).eval()
            checkpoint=work/'taier.pth'
            torch.save(model.state_dict(),checkpoint)
            users,items,times,behaviors,target=toy_inputs()
            truth=torch.tensor([[8],[9]])
            batch=(users,items,behaviors,times,items,target,items,truth)
            with torch.no_grad():
                ranks,_=output_ranks(model,model(*toy_inputs()),batch)
            expected=metrics(ranks)
            digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            record=dict(dataset='KuaiSAR',variant='taier',config=cfg,checkpoint=str(checkpoint),
                        checkpoint_sha256=digest,expected_metrics={k:f'{v:.4f}' for k,v in expected.items()})
            samples=[tuple(t[n] for t in batch) for n in range(len(users))]
            data=({1:[[8],[8],[9]],2:[[8],[10]]},{},{},{},set(range(1,5)),set(range(1,33)),3)
            with patch.object(evaluation,'checkpoint_records',return_value=[record]), \
                 patch.object(evaluation,'data_partition',return_value=data), \
                 patch.object(evaluation,'BehaviorSetSequentialRecDataset',return_value=samples), \
                 patch.object(evaluation,'instantiate',wraps=instantiate) as load, redirect_stdout(io.StringIO()):
                result=evaluation.analyze('KuaiSAR',work,cpu=True)
            self.assertEqual(load.call_count,1)
            self.assertEqual(result['full_metrics'],expected)
            self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(),digest)
            self.assertNotIn('process_statistics',result)
            with (work/'groups.csv').open(encoding='utf-8-sig') as handle:
                groups=list(csv.DictReader(handle))
            for dimension in ('frequency_group','richness_group'):
                selected=[row for row in groups if row['dimension']==dimension]
                self.assertEqual(sum(int(row['n']) for row in selected),len(users))
                for metric,value in expected.items():
                    weighted=sum(int(row['n'])*float(row['full_'+metric]) for row in selected)/len(users)
                    self.assertAlmostEqual(weighted,value)

    def test_metrics_and_empty_groups(self):
        result=metrics([1,6,11,21])
        self.assertEqual(result['HR@5'],.25)
        self.assertEqual(result['HR@10'],.5)
        self.assertIsNone(metrics([])['HR@10'])
        self.assertEqual(group(4,[4,10]),'low')
        self.assertEqual(group(10,[4,10]),'middle')
        self.assertEqual(group(11,[4,10]),'high')

    def test_variants_preserve_dataset_hyperparameters(self):
        base={'trade_off':.95,'tfa_alpha':.03,'seed':2023,'use_time':True}
        for variant in VARIANTS:
            cfg=variant_config(base,variant)
            self.assertEqual(cfg['trade_off'],.95)
            self.assertEqual(cfg['tfa_alpha'],.03)
            self.assertEqual(cfg['iega_evidence'],'interval' if variant=='taier' else 'off')
        self.assertEqual(base,{'trade_off':.95,'tfa_alpha':.03,'seed':2023,'use_time':True})

    def test_cpu_measurement_does_not_invent_cuda_memory(self):
        values=[]
        result=measure(lambda:values.append(1),torch.device('cpu'),2,3)
        self.assertEqual(len(values),5)
        self.assertIsNone(result['peak_allocated_bytes'])


if __name__=='__main__':unittest.main()
