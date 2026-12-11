# Snap or Retake: final solution

## Selected submission

- File: `submissions/resnet_tiles_offsets_ensemble.csv`
- Public RMSE: **0.14024** (user-reported)
- Four-fold `group_strict` OOF RMSE: **0.12538**
- Method: equal-weight ensemble of five ResNet checkpoints. Three global
  models (ResNet-18 at 768 px, frozen ResNet-18 at 512 px with D4 test-time
  augmentation, and ResNet-34 at 512 px) are combined with two independently
  seeded ResNet-18 models. Each tile model pools eight native-resolution
  320 px crops per grid origin; inference averages the two shifted origins.

The public score is user-reported; the private score is not available here.
Inference uses image pixels only: no OCR output, test metadata, or extra data.
The experiment lineage and fold scores are in [EXPERIMENTS.md](./EXPERIMENTS.md).

## Checkpoints

All five full-data checkpoints used by the selected submission are committed:

- `models/resnet18_768_tta/resnet18_768_foldall_seed42.pt`
- `models/resnet18_512_trunk_frozen_d4_tta/resnet18_512_foldall_seed42.pt`
- `models/resnet34_512_tta/resnet34_512_foldall_seed42.pt`
- `models/resnet18_tiles320x8_offsets_tta/resnet18_320_foldall_seed42.pt`
- `models/resnet18_tiles320x8_offsets_seed1337/resnet18_320_foldall_seed1337.pt`

## Run the selected submission

The repository includes the trained checkpoints. Put the competition files in
`data/raw/`:

```
data/raw/train.csv
data/raw/train/
data/raw/test/
data/raw/sample_submission.csv
```

Then build the Docker image and predict:

```powershell
Copy-Item .env.example .env
docker compose build
docker compose run --rm dev python -m src.predict models/resnet18_768_tta/resnet18_768_foldall_seed42.pt models/resnet18_512_trunk_frozen_d4_tta/resnet18_512_foldall_seed42.pt models/resnet34_512_tta/resnet34_512_foldall_seed42.pt models/resnet18_tiles320x8_offsets_tta/resnet18_320_foldall_seed42.pt models/resnet18_tiles320x8_offsets_seed1337/resnet18_320_foldall_seed1337.pt --out submissions/resnet_tiles_offsets_ensemble.csv
docker compose run --rm dev python scripts/check_submission.py submissions/resnet_tiles_offsets_ensemble.csv
```

Set `WANDB_MODE=disabled` in `.env` to turn off training logs. For GPU
inference, uncomment the Windows `COMPOSE_FILE` setting in `.env`.

## Reproduce training

Run `src.prepare` once after placing the training data, then train the five
full-data models and rescore the two tile models with the shifted-grid
inference config:

```powershell
docker compose run --rm dev python -m src.prepare
docker compose run --rm dev python -m src.train --fold all --config configs/resnet18_768_tta.yaml --out models/resnet18_768_tta
docker compose run --rm dev python -m src.train --fold all --config configs/resnet18_512_trunk_frozen_d4_tta.yaml --out models/resnet18_512_trunk_frozen_d4_tta
docker compose run --rm dev python -m src.train --fold all --config configs/resnet34_512_tta.yaml --out models/resnet34_512_tta
docker compose run --rm dev python -m src.train --fold all --config configs/resnet18_tiles320x8_tta.yaml --out models/resnet18_tiles320x8_tta
docker compose run --rm dev python -m src.train --fold all --config configs/resnet18_tiles320x8_tta.yaml --seed 1337 --out models/resnet18_tiles320x8_seed1337
docker compose run --rm dev python scripts/rescore.py models/resnet18_tiles320x8_tta configs/resnet18_tiles320x8_offsets_tta.yaml --out models/resnet18_tiles320x8_offsets_tta
docker compose run --rm dev python scripts/rescore.py models/resnet18_tiles320x8_seed1337 configs/resnet18_tiles320x8_offsets_tta.yaml --out models/resnet18_tiles320x8_offsets_seed1337
```

For OOF validation, train each selected configuration on folds 0–3 and pool
the resulting validation predictions with `scripts/oof.py`. The reported OOF
uses only `eval_ok` rows and the four `group_strict` folds.

## External resources

The selected models use ImageNet-pretrained torchvision ResNet-18 and
ResNet-34 weights ([torchvision model weights](https://pytorch.org/vision/stable/models.html)).
No external training data or third-party code was used.
