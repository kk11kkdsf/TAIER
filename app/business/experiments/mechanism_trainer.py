"""Record full-precision evaluation metrics."""
import json
from pathlib import Path

from trainer import BLADETrainer as HistoricalTrainer


class BLADETrainer(HistoricalTrainer):
    def calculate_eval_metrics(self, mode, print_out_epoch, pred_item_list, ground_truth_list):
        scores, text = super().calculate_eval_metrics(mode, print_out_epoch, pred_item_list, ground_truth_list)
        names = ['HR@5', 'NDCG@5', 'HR@10', 'NDCG@10', 'HR@20', 'NDCG@20']
        record = dict(mode=mode, epoch=int(print_out_epoch), metrics=dict(zip(names, map(float, scores))),
                      evaluated_rows=len(ground_truth_list),
                      valid_targets=sum(list(row) != [0] for row in ground_truth_list))
        directory = Path(self.config['run_dir'])
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / 'evaluation_metrics_full_precision.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, sort_keys=True) + '\n')
        if mode == 'test':
            (directory / 'test_metrics_full_precision.json').write_text(
                json.dumps(record, indent=2, sort_keys=True), encoding='utf-8')
        return scores, text
