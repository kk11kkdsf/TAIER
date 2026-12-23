import json
from contextlib import redirect_stderr, redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.business.experiments import training
from app.business.experiments.checkpoint_registry import build_records
from app.business.experiments.profiles import arguments_to_options
from time_utils import TemporalFeedbackAdaptation
from helpers import test_workdir, toy_config


class TrainingTests(unittest.TestCase):
    def test_dataset_names_match_folders_and_configs(self):
        from utils import SUPPORTED_DATASETS, data_partition
        self.assertEqual(training.DATASETS, ['KuaiSAR', 'KuaiRand', 'QKA'])
        self.assertEqual(list(SUPPORTED_DATASETS), training.DATASETS)
        self.assertEqual({p.name for p in (ROOT/'data').iterdir() if p.is_dir()},
                         set(training.DATASETS))
        for dataset in training.DATASETS:
            config = yaml.safe_load((ROOT/'config'/f'{dataset}.yaml').read_text(encoding='utf-8'))
            self.assertEqual(config['dataset'], dataset)
        for dataset in ('QKV', 'Taobao', 'Tmall', 'JDsearch', 'KUA_real_time'):
            with self.assertRaisesRegex(ValueError, 'Unsupported dataset'):
                data_partition(dataset)

    def test_full_profiles_and_dataset_hashes(self):
        records=json.loads((ROOT/'config/full_profiles.json').read_text(encoding='utf-8'))['records']
        for record in records:
            before=arguments_to_options(record['command'][4:])
            after=arguments_to_options(training.build_command(record['dataset'],'taier',2023,Path('audit'))[4:])
            for key in before.keys()|after.keys():
                if key not in {'--model','--trainer','--experiment_tag','--run_dir','--output_dir'}:
                    self.assertEqual(before.get(key),after.get(key),(record['dataset'],key))
        training.verify_data(training.DATASETS)

    def test_dry_run_nine_jobs(self):
        result=subprocess.run([sys.executable,'-B','scripts/run_experiment.py','--run-id','UNITTEST'],
                              cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('DRY RUN: 9 jobs',result.stdout)
        self.assertFalse((training.PARENT/'UNITTEST').exists())

    def test_all_training_commands_parse_in_real_main(self):
        import main
        class StopBeforeData(Exception):
            pass
        for dataset in training.DATASETS:
            for method in training.METHODS:
                command = training.build_command(dataset,method,2023,Path('audit'))
                with patch.object(sys,'argv',['main.py',*command[4:]]), \
                     patch.object(main,'data_partition',side_effect=StopBeforeData), \
                     patch.object(main,'check_output_path'), redirect_stdout(io.StringIO()):
                    with self.assertRaises(StopBeforeData):
                        main.main()

    def test_retired_options_are_not_public_choices(self):
        import main
        for option, value in (
            ('--early_fusion_type', 'concat'), ('--time_fusion', 'gate'),
            ('--time_model_type', 'user'), ('--time_integration_stage', 'mid'),
            ('--time_integration_stage', 'both'), ('--tfa_context_encoder', 'transformer'),
            ('--contrast_type', 'Hybrid'), ('--seq_representation_type', 'mean'),
        ):
            with patch.object(sys, 'argv', ['main.py', option, value]), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as err:
                    main.main()
                self.assertEqual(err.exception.code, 2)

    def test_legacy_checkpoint_name_is_preserved(self):
        from model.model import TAIER
        with test_workdir() as directory:
            config = toy_config(directory, seq_representation_type='mean')
            old_name = TAIER(config).save_path
            del config['seq_representation_type']
            self.assertEqual(TAIER(config).save_path, old_name)

    def test_registry_uses_completed_job_checkpoint_only(self):
        from model.model import TAIER
        from app.business.experiments.suite import METRICS
        with test_workdir() as base:
            jobs=[]
            for method in ('taier','taier-endpoint'):
                name=method+'-toy'
                folder=base/name
                (folder/'logs').mkdir(parents=True)
                (folder/'checkpoints').mkdir()
                cfg=toy_config(folder/'checkpoints',dataset=training.DATASETS[0],use_time=True,
                               iega_evidence='interval' if method=='taier' else 'off',
                               time_integration_stage='early',interval_rank=2)
                torch.save(TAIER(cfg).state_dict(),folder/'checkpoints/toy.pth')
                (folder/'logs/resolved_config.json').write_text(json.dumps(cfg),encoding='utf-8')
                jobs.append(dict(name=name,dataset=cfg['dataset'],control=method,seed=2023,
                                 status='finished',final_metrics={k:0.0 for k in METRICS}))
            (base/'suite.json').write_text(json.dumps(dict(jobs=jobs)),encoding='utf-8')
            records=build_records(base,2023)
            self.assertEqual({r['variant'] for r in records},{'taier'})
            self.assertEqual(len(records), 1)
            self.assertTrue(all(Path(r['checkpoint']).is_file() for r in records))
            self.assertTrue(all(len(r['checkpoint_sha256'])==64 for r in records))

    def test_ablation_conditions(self):
        for name in ('full','time_only','constant_time'):
            torch.manual_seed(42)
            layer=TemporalFeedbackAdaptation(8,600,conditioning_mode=name)
            item=torch.randn(1,3,8)
            behavior=torch.randn(1,3,8)
            time=torch.tensor([[-1.,0.,30.]])
            result=layer(item,behavior,time)
            self.assertTrue(torch.equal(result[:,0],behavior[:,0]))
            if name=='time_only':
                torch.testing.assert_close(result,layer(item+2,behavior,time))
            if name=='constant_time':
                torch.testing.assert_close(result,layer(item,behavior,torch.tensor([[-1.,40.,400.]])))


if __name__=='__main__':
    unittest.main()
