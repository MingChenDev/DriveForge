# DriveForge — Autonomous Driving Foundation Models, World Models & Auto-GT

Offline research pipeline for camera keyframes. Candidate labels always require review. This is a portfolio implementation under validation. Do not use it to control a vehicle.

**Real nuScenes-mini run** · [Experiment report](docs/MINI_RESULTS.md) · The dashboard is generated locally as `report.html` in each run directory. Dataset files, model weights and local experiment outputs are excluded from this repository. The nuScenes terms apply separately to the dataset.

BF16 LoRA improved Qwen presence macro-F1 from 0.1260 to 0.4304 on one held-out scene. Persistence won the forecasting comparison. Reproduce from the checkout with the installed weights and dataset using `python -m driveforge benchmark --config configs/rtx4090.yaml --run experiments/replication`. Set PYTHONPATH to src to run the current source.

## Install from the project root

PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install ".[test,ml]"
python -m pip check
driveforge doctor
```

Linux / WSL2

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install '.[test,ml]'
python -m pip check
driveforge doctor
```

For CPU use the cpu wheel index in place of cu118 and install ".[test]". Use Python 3.12 or 3.13. Commands below work in either activated shell. Run from the checkout because configurations are external. Use python -m driveforge as an equivalent entry point.

## Reproduce the CPU check

```sh
python -m pytest -q -m "not gpu and not real"
driveforge benchmark --config configs/synthetic.yaml --run experiments/local
driveforge dashboard --config configs/synthetic.yaml --run experiments/local
```

Synthetic mode trains two networks on sine vectors. It skips Qwen and uses deterministic box fixtures with invalid semantic placeholders. It does not measure driving performance. The recorded cpu02 run used 400 frames, 232 training windows, 29 validation and 29 held-out windows.

| Synthetic forecast | MSE | MAE | Cosine |
|---|---:|---:|---:|
| Persistence | 0.518336 | 0.547247 | 0.740622 |
| Linear | **0.012830** | 0.054430 | 0.994213 |
| Transformer | 0.030987 | 0.129739 | 0.986370 |

## Real experiments

Obtain licensed [nuScenes mini](https://www.nuscenes.org/) and extract under data/raw. See [dataset](docs/DATASET.md). Once online and ready for several GB of model downloads, run the bootstrap once. It refuses to replace existing directories. Use the same downloaded snapshots for both evaluations.

```sh
python scripts/download.py
driveforge prepare-data
python -m pytest -q -m real
python -m pytest -q -m gpu
driveforge prepare-data --config configs/step.yaml --run experiments/step
driveforge train-vlm --config configs/step.yaml --run experiments/step
```

Inspect adapter.trainable, steps and validation loss in experiments/step/metrics.json before launching longer jobs. With ten mini scenes, the step preset selects 16 train, 2 validation and 2 held frames when sufficient samples exist. It is for adapter checks only.

```sh
driveforge extract-latents
driveforge train-world-model
driveforge evaluate-world-model
driveforge train-vlm
driveforge evaluate-vlm
driveforge detect
driveforge track
driveforge autogt
driveforge mine-hard-examples
driveforge report
driveforge dashboard
```

For the full labeled release, install metadata and all selected sample images, check available storage, then run the following. Reissue the identical benchmark command to resume. Never share a run directory between writers.

```sh
driveforge benchmark --config configs/full.yaml --run experiments/full01
driveforge dashboard --config configs/full.yaml --run experiments/full01
```

## Repository guide

- configs holds mini defaults and overrides. scripts contains network bootstrap and review export.
- src/driveforge contains [orchestration](docs/ARCHITECTURE.md), [data](docs/DATASET.md), [VLM and detector](docs/VLM_FINE_TUNING.md), [tracking](docs/TRACKING.md), [quality metrics](docs/EVALUATION.md), [forecasting](docs/WORLD_MODEL.md), [Auto-GT](docs/AUTOGT.md), [review](docs/HARD_EXAMPLE_MINING.md) and standalone HTML visualization.
- tests contains CPU, GPU and real-data checks. experiments/<run> holds manifests, caches, checkpoints, histories, metrics and report.html. Keep these local to protect licensed data and paths.
- See [reproducibility](docs/REPRODUCIBILITY.md), [troubleshooting](docs/TROUBLESHOOTING.md) and [interview notes](docs/INTERVIEW_GUIDE.md).

## Validation boundary

The mini run used one held-out scene. Full trainval, quantization and independent human label audits remain untested. Commit metadata is null because this checkout has no Git repository.
