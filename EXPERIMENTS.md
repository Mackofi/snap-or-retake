# Selected experiment lineage

This compact table contains the validated improvement chain to the selected
submission. Fold scores are pooled `eval_ok` predictions from four
`group_strict` folds. The last row records final selection, not another model
change.

| # | change | configuration | fold 0 | fold 1 | fold 2 | fold 3 | OOF RMSE | kept? |
|---|---|---|---:|---:|---:|---:|---:|---|
| 0 | Reference solution | `configs/reference.yaml` | — | — | — | — | 0.1940 | yes |
| 1 | Increase SmallCNN widths | `configs/model_width_128.yaml` | 0.1629 | 0.1791 | 0.2294 | 0.1828 | 0.1933 | yes |
| 2 | Use pretrained ResNet-18 at 512 px | `configs/resnet18.yaml` | 0.1298 | 0.1285 | 0.1573 | 0.1461 | 0.1432 | yes |
| 3 | Add horizontal-flip test-time augmentation | `configs/resnet18_512_tta.yaml` | 0.1285 | 0.1204 | 0.1568 | 0.1455 | 0.1413 | yes |
| 4 | Ensemble 512 px and 768 px ResNet-18 | Step 3 + `configs/resnet18_768.yaml` | 0.1256 | 0.1208 | 0.1561 | 0.1351 | 0.1373 | yes |
| 5 | Add flip TTA to the 768 px branch | Step 4 + `configs/resnet18_768_tta.yaml` | 0.1258 | 0.1184 | 0.1558 | 0.1342 | 0.1366 | yes |
| 6 | Add frozen 512 px ResNet-18 branch | Step 5 + `configs/resnet18_512_trunk_frozen_tta.yaml` | 0.1261 | 0.1224 | 0.1511 | 0.1293 | 0.1342 | yes |
| 7 | Replace the fine-tuned 512 px branch with ResNet-34 | Step 6 + `configs/resnet34_512_tta.yaml` | 0.1269 | 0.1237 | 0.1490 | 0.1267 | 0.1332 | yes |
| 8 | Use D4 TTA for the frozen branch | Step 7 + `configs/resnet18_512_trunk_frozen_d4_tta.yaml` | 0.1237 | 0.1232 | 0.1484 | 0.1293 | 0.1330 | yes |
| 9 | Add eight native-resolution 320 px crops per image | Step 8 + `configs/resnet18_tiles320x8_tta.yaml` | 0.1129 | 0.1218 | 0.1423 | 0.1226 | 0.1267 | yes |
| 10 | Add an independent tile-model seed | Step 9 + seed 1337 | 0.1108 | 0.1226 | 0.1414 | 0.1223 | 0.1260 | yes |
| 11 | Average two shifted tile grids at inference | Step 10 + `configs/resnet18_tiles320x8_offsets_tta.yaml` | 0.1106 | 0.1214 | 0.1403 | 0.1222 | 0.12538 | yes |
| 12 | Select the two-offset ensemble for submission | `submissions/resnet_tiles_offsets_ensemble.csv`; public RMSE 0.14024 (user-reported) | 0.1106 | 0.1214 | 0.1403 | 0.1222 | 0.12538 | yes |

## Reproduce the selected OOF

For each fold 0–3, train the selected-lineage models with the configs in the
table and these output folders:

For each model, run the following with `<fold>` set to 0, 1, 2, and 3:

```bash
docker compose run --rm dev python -m src.train --fold <fold> --config <config> --out <folder>
```

- `models/resnet18_768_tta`
- `models/resnet18_512_trunk_frozen_d4_tta`
- `models/resnet34_512_tta`
- `models/resnet18_tiles320x8_tta`
- `models/resnet18_tiles320x8_seed1337` (use `--seed 1337`)

Rescore the tile folds on the two shifted grids, then pool the five model
folders:

```bash
docker compose run --rm dev python scripts/rescore.py models/resnet18_tiles320x8_tta configs/resnet18_tiles320x8_offsets_tta.yaml --out models/resnet18_tiles320x8_offsets_tta
docker compose run --rm dev python scripts/rescore.py models/resnet18_tiles320x8_seed1337 configs/resnet18_tiles320x8_offsets_tta.yaml --out models/resnet18_tiles320x8_offsets_seed1337
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_d4_tta models/resnet34_512_tta models/resnet18_tiles320x8_offsets_tta models/resnet18_tiles320x8_offsets_seed1337
```

**Selected submission:** step 12, `submissions/resnet_tiles_offsets_ensemble.csv`,
public RMSE **0.14024** (user-reported). Checkpoints:
`models/resnet18_768_tta/resnet18_768_foldall_seed42.pt`,
`models/resnet18_512_trunk_frozen_d4_tta/resnet18_512_foldall_seed42.pt`,
`models/resnet34_512_tta/resnet34_512_foldall_seed42.pt`,
`models/resnet18_tiles320x8_offsets_tta/resnet18_320_foldall_seed42.pt`, and
`models/resnet18_tiles320x8_offsets_seed1337/resnet18_320_foldall_seed1337.pt`.
