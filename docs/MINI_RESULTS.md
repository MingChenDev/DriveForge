# DriveForge on nuScenes-mini

Run mini4090 used 404 CAM_FRONT keyframes from ten scenes, with 323 training frames in eight scenes, 41 validation frames and 40 held-out frames in separate scenes. Seed 42, stride one, minimum visibility token two. Labels are camera projections of 3D annotations. Conclusions apply to this split only.

## Qwen2.5-VL-3B-Instruct

The realstep smoke run used 16 training images and one optimizer update, then saved and reloaded the adapter. The main run started from the original pretrained weights. BF16 LoRA trained 3,686,400 language attention parameters over 82 updates with rank 16, alpha 32, accumulation eight and learning rate 0.0001. Epoch validation losses were 0.1760 and 0.1998. The first epoch supplied the evaluation adapter. The training stage took 195.05 seconds and peaked at 7.88 GiB of CUDA allocations.

Both inference files contain identical ordered frame IDs. Scores use only the 40 held-out images, greedy decoding and batches of eight.

| Metric | Pretrained | LoRA |
|---|---:|---:|
| Six-class macro-F1 | 0.1260 | 0.4304 |
| Micro precision | 0.4545 | 0.9429 |
| Micro recall | 0.1471 | 0.6471 |
| Micro-F1 | 0.2222 | 0.7674 |
| Schema-valid responses | 11/40 | 40/40 |
| Penalized count MAE | 1.6917 | 0.6917 |
| Exact counts | 1/40 | 0/40 |
| Batch seconds per image | 0.3842 | 0.2393 |
| Peak allocated GiB | 7.50 | 7.51 |

Invalid outputs contribute no positive predictions and incur at least one count error per class. Format adherence contributes to the gain. Tuned F1 was 0.9474 for cars, 0.8571 for buses and 0.7778 for pedestrians. Bicycle and motorcycle F1 remained zero. Trucks had no held-out positives and scored zero by convention. No tuned frame got all counts correct.

## Future latent prediction

Frozen ResNet18 features, first 256 channels, training-only normalization, eight past observations and four future targets. The same 29 overlapping held windows were used for each predictor, with 235 training and 30 validation windows.

| Model | MSE | MAE | Cosine | MSE by horizon |
|---|---:|---:|---:|---|
| Persistence | 1.0714 | 0.7359 | 0.5163 | 0.718, 1.033, 1.229, 1.305 |
| Linear | 1.3822 | 0.8863 | 0.4526 | 1.029, 1.362, 1.535, 1.603 |
| Transformer | 1.0814 | 0.7456 | 0.5094 | 0.734, 1.047, 1.240, 1.305 |

Transformer MSE exceeded persistence by 0.93%. Linear MSE exceeded it by 29.01%. Earlier synthetic sine-vector results in the README are separate pipeline checks.

## Detection, tracking and review

Grounding DINO Tiny at confidence 0.30 and Hungarian matching generated 2,722 unreviewed candidates across the full mini set. Held-out camera-space precision was 0.5311, recall 0.4633, AP50 0.3802 and mAP 0.1972. IDF1 was 0.2014 with 70 switches and 23 fragmentations. These are local 2D metrics with projected references.

After excluding the eight context frames, 31 of 32 eligible frames had a missed or extra box. The top 20% rounded up to seven frames. All seven contained errors versus 6.781 expected at random, giving 1.032× enrichment and 22.58% recall. Near-saturation and a single scene prevent a strong claim of review efficiency. No human verification or measured post-review improvement.

## Evidence and limits

[Run settings](../configs/rtx4090.yaml) override [mini defaults](../configs/mini.yaml). Each local run writes metrics.json, training_history.csv, report.html and config.yaml.

Windows RTX 4090, torch 2.7.1+cu118, Transformers 4.56.2, PEFT 0.17.1, Accelerate 1.10.1. Local model revisions are recorded in metrics.json. The original 14 tests passed. Headless Chrome could not initialize Crashpad, so its additional test skipped. Desktop Chrome displayed the data, training section and review queue. Playback advanced frame IDs and paused. Full trainval and QLoRA were not run.

## Resume bullets

- Fine-tuned Qwen2.5-VL-3B using BF16 LoRA on 323 nuScenes-mini frames, increasing six-class presence macro-F1 from 0.126 to 0.430 and schema validity from 27.5% to 100% on a 40-frame held-out scene.
- Integrated Grounding DINO and Hungarian tracking to export 2,722 candidate annotations across 404 camera frames, benchmarking detection against projected 3D references.
- Trained a four-horizon temporal Transformer and linear predictor on frozen visual embeddings and evaluated both against persistence on identical driving sequences.
