# TAIER

Temporal Adaptation and Interval Evidence for Behavior Set-Informed Sequential Recommendation

TAIER combines Temporal Feedback Adaptation (TFA) and Interval Evidence-Guided
Attention (IEGA) in the [BLADE](https://github.com/WindSighiii/BLADE) dual-path framework.

## Installation

Python 3.10, PyTorch 2.5.1 (CUDA 12.1 example):

```bash
conda create -n taier python=3.10
conda activate taier
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Datasets

KuaiSAR, KuaiRand and QKA use the prepared splits under `data/`.
See [dataset format and sources](data/README.md).

## Run TAIER

Run all three datasets using seeds 2023, 2024 and 2025:

```bash
python -B -u scripts/run_experiment.py --execute
```

Run a selected dataset and seed:

```bash
python -B -u scripts/run_experiment.py --datasets KuaiSAR --seeds 2023 --execute
```

Run the component ablations:

```bash
python -B -u scripts/run_experiment.py --methods blade tfa iega taier --execute
```

For a background run, add `--background --watch`; reconnect with
`python -B -u scripts/watch_experiments.py`.
Omit `--execute` to preview the configurations.

The dataset-specific parameters are in `config/` and
`app/business/experiments/parameters.py`. Results and checkpoints are saved in
`run/taier/<run-id>/`; see `summary.csv` and `aggregate.json` for metrics.
Additional [experiment commands](documents/documentation/EXPERIMENTS.md)
cover mechanism ablations, sensitivity, group analysis and efficiency.

## Code

- `time_utils.py`: temporal feedback adaptation and joint relation bias.
- `model/interval_evidence.py`: IEGA interval evidence.
- `model/model.py`: TAIER dual-path recommendation model.
- `scripts/run_experiment.py`: training and ablations.
- `scripts/run_sensitivity.py`: parameter sensitivity.
- `scripts/run_evaluation.py`: group analysis and efficiency measurements.

Attribution: [BLADE and dataset sources](NOTICE.md).
