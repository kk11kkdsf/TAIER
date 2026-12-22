"""Record Sensitivity evidence around the historical trainer, without extra forward/RNG calls."""
import json
from pathlib import Path
import time

import torch

from .metrics_trainer import TAIERTrainer as PrecisionTrainer
from .sensitivity import validate_resolved_config


class TAIERTrainer(PrecisionTrainer):
    def __init__(self, model, train_dataloader, valid_dataloader, test_dataloader, config):
        audit = validate_resolved_config(config)
        super().__init__(model, train_dataloader, valid_dataloader, test_dataloader, config)
        self.run_directory = Path(config['run_dir'])
        self.run_directory.mkdir(parents=True, exist_ok=True)
        self._write('profile_check.json', audit)
        self.runtime_cost = dict(
            parameter_total=sum(p.numel() for p in model.parameters()),
            parameter_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            parameter_interval=sum(p.numel() for name, p in model.named_parameters() if '.interval_evidence.' in name),
            batch_size=config['batch_size'], maxlen=config['maxlen'], interval_rank=config['interval_rank'],
            cost_scope='end_to_end_train_validation_final_test_not_pure_training_step',
            device=str(self.device), torch_version=torch.__version__,
            cuda_device=torch.cuda.get_device_name(self.device) if self.cuda_condition else None)
        self._write('parameter_inventory.json', self.runtime_cost)

    def _write(self, name, value):
        (self.run_directory / name).write_text(json.dumps(value, indent=2, sort_keys=True), encoding='utf-8')

    def iteration(self, dataloader, epoch, early_stopping):
        result = super().iteration(dataloader, epoch, early_stopping)
        self._write('training_progress.json', dict(last_completed_epoch=epoch + 1,
            best_valid_epoch=getattr(early_stopping, 'best_valid_epoch', None)))
        if early_stopping.best_scores is not None:
            self._write('selected_checkpoint.json', dict(epoch=int(early_stopping.best_valid_epoch),
                checkpoint=str(self.output_path), metrics=dict(zip(
                    ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10', 'HR@20', 'NDCG@20'],
                    map(float, early_stopping.best_scores))),
                rule='unchanged historical joint HR@10 and NDCG@10 checkpoint selection'))
        return result

    def train(self):
        if self.cuda_condition:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        try:
            return super().train()
        finally:
            if self.cuda_condition:
                torch.cuda.synchronize(self.device)
            self.runtime_cost.update(train_eval_seconds=time.perf_counter() - started,
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(self.device) if self.cuda_condition else None,
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(self.device) if self.cuda_condition else None,
                timing_note='Includes variable early-stop epochs, validation and final test; not a fixed-step microbenchmark.')
            self._write('runtime_cost.json', self.runtime_cost)

