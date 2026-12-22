from contextlib import redirect_stdout
import copy
import io
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from helpers import toy_config,toy_inputs,test_workdir
from model.model import BLADE
from app.business.experiments.evaluation import Capture,WeightedStats,metrics,output_ranks,quantiles,group,checkpoint_records,instantiate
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
                for variant in ('full','endpoint_full'):
                    cfg=toy_config(work,use_time=True,time_integration_stage='early',
                                   tdbia_evidence='interval' if variant=='full' else 'off',interval_rank=2)
                    model=BLADE(cfg)
                    checkpoint=work/(variant+'.pth')
                    torch.save(model.state_dict(),checkpoint)
                    record=dict(config=cfg,checkpoint=str(checkpoint),
                                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                    restored,_=instantiate(record,work,cpu=True)
                    self.assertEqual(restored.tdbia_evidence,cfg['tdbia_evidence'])
                    self.assertTrue(all(torch.equal(v,restored.state_dict()[k]) for k,v in model.state_dict().items()))

    def test_capture_does_not_change_native_output_or_weights(self):
        with test_workdir() as work:
            torch.manual_seed(2023)
            model=BLADE(toy_config(work,use_time=True,time_integration_stage='early',tdbia_evidence='interval',interval_rank=2)).eval()
            original={k:v.clone() for k,v in model.state_dict().items()}
            args=toy_inputs()
            with torch.no_grad():
                expected=model(*args)
                cap=Capture(model)
                actual=model(*args)
                self.assertTrue(torch.equal(expected,actual))
                self.assertEqual(len(cap.attention),1)
                self.assertIsNotNone(cap.correction)
                self.assertTrue(torch.isfinite(cap.nonlinear_delta).all())
                cap.close()
            self.assertTrue(all(torch.equal(v,original[k]) for k,v in model.state_dict().items()))

    def test_pair_weighted_statistics_not_batch_average(self):
        stats=WeightedStats()
        stats.add('x',torch.tensor([1.,3.]),torch.tensor([True,True]))
        stats.add('x',torch.tensor([8.]),torch.tensor([True]))
        self.assertEqual(stats.result()['x']['mean_abs'],4)
        self.assertEqual(stats.result()['x']['count'],3)

    def test_metrics_and_empty_groups(self):
        result=metrics([1,6,11,21])
        self.assertEqual(result['HR@5'],.25)
        self.assertEqual(result['HR@10'],.5)
        self.assertIsNone(metrics([])['HR@10'])
        self.assertEqual(group(4,[4,10]),'low')
        self.assertEqual(group(10,[4,10]),'middle')
        self.assertEqual(group(11,[4,10]),'high')

    def test_variants_preserve_dataset_hyperparameters(self):
        base={'trade_off':.95,'tcbim_alpha':.03,'seed':2023,'use_time':True}
        for variant in VARIANTS:
            cfg=variant_config(base,variant)
            self.assertEqual(cfg['trade_off'],.95)
            self.assertEqual(cfg['tcbim_alpha'],.03)
            self.assertEqual(cfg['tdbia_evidence'],'interval' if variant=='full' else 'off')
        self.assertEqual(base,{'trade_off':.95,'tcbim_alpha':.03,'seed':2023,'use_time':True})

    def test_cpu_measurement_does_not_invent_cuda_memory(self):
        values=[]
        result=measure(lambda:values.append(1),torch.device('cpu'),2,3)
        self.assertEqual(len(values),5)
        self.assertIsNone(result['peak_allocated_bytes'])


if __name__=='__main__':unittest.main()
