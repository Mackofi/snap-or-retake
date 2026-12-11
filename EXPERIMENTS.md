# Experiment log

It is already at the root of your repository; fill it in as you go.

**What counts as a step.** One change to the data handling, the network, the
training or the prediction, applied on top of the previous step, with the
reason you expected it to help. Another seed, a rerun or the same change twice
is not a step. An ensemble counts once, however many models are in it.

**What counts as an improvement.** The out-of-fold RMSE of the four
`group_strict` folds (the four `*_val.csv` files pooled, `eval_ok` rows) is
lower than the step before. The leaderboard does not count here.

The signature needs at least four steps that improved, in one chain from the
reference to your selected submission. Steps that did not help stay in the
table, marked "no", and the next step builds on the last one that did.

| # | change | why I expected it to help | config | fold 0 | fold 1 | fold 2 | fold 3 | out-of-fold | kept? |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Reference solution | Baseline from the README; reported four-fold OOF RMSE | `configs/reference.yaml` | | | | | 0.1940 | yes |
| 1 | Increase SmallCNN widths to [16, 32, 64, 128] | More capacity may capture fine-grained image-quality cues | `configs/model_width_128.yaml` | 0.1629 | 0.1791 | 0.2294 | 0.1828 | 0.1933 | yes |
| 2 | Replace SmallCNN with pretrained ResNet-18 at 512 px | ImageNet features may transfer better from the small training set | `configs/resnet18.yaml` | 0.1298 | 0.1285 | 0.1573 | 0.1461 | 0.1432 | yes |
| 3 | Increase ResNet-18 input size to 768 px | More pixels may preserve small text and blur details | `configs/resnet18_768.yaml` | 0.1332 | 0.1314 | 0.1696 | 0.1357 | 0.1452 | no |
| 4 | Average original and horizontally flipped 512 px predictions | The training pipeline already uses horizontal mirroring; averaging should reduce orientation-sensitive prediction noise | `configs/resnet18_512_tta.yaml` | 0.1285 | 0.1204 | 0.1568 | 0.1455 | 0.1413 | yes |
| 5 | Equal-weight ensemble of 512 px TTA and 768 px ResNet-18 | Different input resolutions make partly complementary errors | `configs/resnet18_512_tta.yaml` + `configs/resnet18_768.yaml` | 0.1256 | 0.1208 | 0.1561 | 0.1351 | 0.1373 | yes |
| 6 | Enable horizontal-flip TTA for the 768 px ensemble model | The same safe mirror augmentation also reduces the 768 px model's orientation-sensitive error | `configs/resnet18_512_tta.yaml` + `configs/resnet18_768_tta.yaml` | 0.1258 | 0.1184 | 0.1558 | 0.1342 | 0.1366 | yes |
| 7 | Replace the 512 px branch with learned spatial-attention pooling | Attention may focus the summary on text-bearing regions instead of treating all page locations equally | `configs/resnet18_512_attention_tta.yaml` + `configs/resnet18_768_tta.yaml` | 0.1312 | 0.1202 | 0.1658 | 0.1310 | 0.1404 | no |
| 8 | Add a trunk-frozen 512 px model to the three-model ensemble | A partially frozen model should contribute different errors and reduce ensemble variance | `configs/resnet18_512_tta.yaml` + `configs/resnet18_768_tta.yaml` + `configs/resnet18_512_trunk_frozen_tta.yaml` | 0.1261 | 0.1224 | 0.1511 | 0.1293 | 0.1342 | yes |
| 9 | Add an independent seed-1337 512 px model to the ensemble | A second initialization may reduce training variance | `configs/resnet18_512_tta.yaml` + `configs/resnet18_768_tta.yaml` + `configs/resnet18_512_trunk_frozen_tta.yaml` + `configs/resnet18_512_seed1337_tta.yaml` | 0.1272 | 0.1208 | 0.1520 | 0.1321 | 0.1354 | no |
| 10 | Replace the fine-tuned 512 px ResNet-18 with ResNet-34 | A deeper ImageNet backbone may recognize document structure better while the frozen and 768 px models retain complementary views | `configs/resnet18_768_tta.yaml` + `configs/resnet18_512_trunk_frozen_tta.yaml` + `configs/resnet34_512_tta.yaml` | 0.1269 | 0.1237 | 0.1490 | 0.1267 | 0.1332 | yes |
| 11 | Add an RGB 512 px ResNet-18 to the selected ensemble | Color and illumination cues may complement grayscale detail features | `configs/resnet18_768_tta.yaml` + `configs/resnet18_512_trunk_frozen_tta.yaml` + `configs/resnet34_512_tta.yaml` + `configs/resnet18_512_rgb_tta.yaml` | 0.1252 | 0.1220 | 0.1500 | 0.1278 | 0.1332 | no |
| 12 | Use four rotations and horizontal reflections for the frozen 512 px branch | Averaging orientation-preserving views may reduce orientation sensitivity without changing per-image inputs | `configs/resnet18_768_tta.yaml` + `configs/resnet18_512_trunk_frozen_d4_tta.yaml` + `configs/resnet34_512_tta.yaml` | 0.1237 | 0.1232 | 0.1484 | 0.1293 | 0.1330 | yes |
| 13 | Add a ResNet-18 that reads 8 native-resolution 320 px crops per photograph (the most detailed grid windows), features pooled over the crops | The label is the error of an OCR engine reading the full 2048 px photograph; a page shrunk to 512–768 px hides the stroke-level blur that decides it (alone: 0.1239 / 0.1414 / 0.1595 / 0.1371, OOF 0.1422; error correlation with the ensemble 0.61) | step 12 + `configs/resnet18_tiles320x8_tta.yaml` | 0.1129 | 0.1218 | 0.1423 | 0.1226 | 0.1267 | yes |
| 14 | Predict the tile model from its 16 most detailed crops instead of 8 | More of the page is read; alone the tile model improves to OOF 0.1380 | step 12 + `configs/resnet18_tiles320x8_k16_tta.yaml` (`scripts/rescore.py`) | 0.1142 | 0.1228 | 0.1420 | 0.1228 | 0.1270 | no |
| 15 | Add a second tile model: 8 crops of 256 px from the photograph at half resolution | A middle scale between the whole page and the native strokes (alone: 0.1306 / 0.1439 / 0.1552 / 0.1335, OOF 0.1415) | step 13 + `configs/resnet18_tiles256x8_half_tta.yaml` | 0.1124 | 0.1241 | 0.1426 | 0.1218 | 0.1268 | no |
| 16 | Blend OCR-free global and 4 × 4 regional sharpness/exposure descriptors from a ridge regressor at a fixed 20% weight | Focus, gradient and edge features correlate with OCR usability; a fixed blend tests whether they add signal beyond the CNNs | step 13 + `scripts/quality_feature_oof.py` | 0.1128 | 0.1267 | 0.1474 | 0.1264 | 0.1303 | no |
| 17 | Add an independent seed-1337 native-resolution tile model to the equal-weight ensemble | A second tile seed adds capture-detail diversity; its fold-0 errors improved the fixed five-model blend | step 13 + `configs/resnet18_tiles320x8_tta.yaml` (`--seed 1337`) | 0.1108 | 0.1226 | 0.1414 | 0.1223 | 0.1260 | yes |
| 18 | Add a frozen Swin-T linear probe to the equal-weight ensemble | Transformer patch features may provide a different global/local representation than the ResNet branches | step 17 + `configs/swin_t_512_linear_tta.yaml` | 0.1107 | 0.1228 | 0.1403 | 0.1223 | 0.1257 | yes |
| 19 | Give the Swin-T probe 10% weight and rescale the other five models to 18% each | Fold-0 residual screening suggested a small Swin contribution; the three untouched folds also improved | step 17 + step 18, `scripts/oof.py --weights` | 0.1103 | 0.1224 | 0.1405 | 0.1220 | 0.1255 | yes* |
| 20 | Average two half-crop-shifted tile grids at inference for both tile seeds | Different grid origins reduce sensitivity to crop boundaries and improve coverage without retraining | step 17 + `configs/resnet18_tiles320x8_offsets_tta.yaml` (`scripts/rescore.py`) | 0.1106 | 0.1214 | 0.1403 | 0.1222 | 0.1254 | yes |
| 21 | Average four tile-grid origins instead of two | More offsets may cover more document regions | step 20 + `configs/resnet18_tiles320x8_offsets4_tta.yaml` | 0.1108 | 0.1213 | 0.1406 | 0.1221 | 0.1254 | no |
| 22 | Select the step-20 two-offset five-model ensemble as the final submission (no model change) | Its reported public RMSE of 0.14024 beats the previous best while retaining the lower group-strict OOF | `submissions/resnet_tiles_offsets_ensemble.csv` (step 20) | 0.1106 | 0.1214 | 0.1403 | 0.1222 | 0.12538 | yes |

For steps 4–10, the four validation files are scored with:

```bash
docker compose run --rm dev python scripts/oof.py models/resnet18_512_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_512_tta models/resnet18_768
docker compose run --rm dev python scripts/oof.py models/resnet18_512_tta models/resnet18_768_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_512_attention_tta models/resnet18_768_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_512_tta models/resnet18_768_tta models/resnet18_512_trunk_frozen_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_512_tta models/resnet18_768_tta models/resnet18_512_trunk_frozen_tta models/resnet18_512_seed1337_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_tta models/resnet34_512_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_tta models/resnet34_512_tta models/resnet18_512_rgb_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_d4_tta models/resnet34_512_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_d4_tta models/resnet34_512_tta models/resnet18_tiles320x8_tta
docker compose run --rm dev python scripts/rescore.py models/resnet18_tiles320x8_tta configs/resnet18_tiles320x8_k16_tta.yaml --out models/resnet18_tiles320x8_k16_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_d4_tta models/resnet34_512_tta models/resnet18_tiles320x8_k16_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_d4_tta models/resnet34_512_tta models/resnet18_tiles320x8_tta models/resnet18_tiles256x8_half_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_d4_tta models/resnet34_512_tta models/resnet18_tiles320x8_tta models/resnet18_tiles320x8_seed1337 models/swin_t_512_linear_tta
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_d4_tta models/resnet34_512_tta models/resnet18_tiles320x8_tta models/resnet18_tiles320x8_seed1337 models/swin_t_512_linear_tta --weights 0.18 0.18 0.18 0.18 0.18 0.10
docker compose run --rm dev python scripts/rescore.py models/resnet18_tiles320x8_tta configs/resnet18_tiles320x8_offsets_tta.yaml --out models/resnet18_tiles320x8_offsets_tta
docker compose run --rm dev python scripts/rescore.py models/resnet18_tiles320x8_seed1337 configs/resnet18_tiles320x8_offsets_tta.yaml --out models/resnet18_tiles320x8_offsets_seed1337
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_d4_tta models/resnet34_512_tta models/resnet18_tiles320x8_offsets_tta models/resnet18_tiles320x8_offsets_seed1337
docker compose run --rm dev python scripts/rescore.py models/resnet18_tiles320x8_tta configs/resnet18_tiles320x8_offsets4_tta.yaml --out models/resnet18_tiles320x8_offsets4_tta
docker compose run --rm dev python scripts/rescore.py models/resnet18_tiles320x8_seed1337 configs/resnet18_tiles320x8_offsets4_tta.yaml --out models/resnet18_tiles320x8_offsets4_seed1337
docker compose run --rm dev python scripts/oof.py models/resnet18_768_tta models/resnet18_512_trunk_frozen_d4_tta models/resnet34_512_tta models/resnet18_tiles320x8_offsets4_tta models/resnet18_tiles320x8_offsets4_seed1337
```

Tile variants stopped before all four folds, since they were clearly worse
than the 320 px × 8 tile model alone (fold 0 0.1239, fold 1 0.1414): 16 native
crops of 256 px (fold 0 0.1282), ResNet-34 on the same tiles (0.1364, 0.1549,
0.2136), and the tile model trained for 20 epochs instead of 12 (fold 0 0.1449).

Step 16 used a fixed 80/20 CNN/ridge blend; the feature-only ridge OOF RMSE was
0.1757. ExtraTrees and histogram gradient boosting feature-only models scored
0.1826 and 0.1821, and their fixed 80/20 blends scored 0.1322 and 0.1319.
Feature-model residual correlations with the selected CNN ensemble were
0.77–0.80, so these descriptors did not provide sufficiently independent
signal. The script writes all three feature-model OOF files under
`models/quality_feature_oof/`.

Additional fold-0 screens were stopped early and are not full OOF results:

* The human-consensus rating auxiliary head scored 0.1364 alone; its residual
  correlation with the selected ensemble was 0.91, and a 5% blend scored
  0.1135 versus the ensemble's 0.1129 on fold 0.
* Multi-level ResNet-18 pooling of early and late features scored 0.1320 alone;
  its 5% blend scored 0.1131 on fold 0.
* Auxiliary language classification and font-size regression scored 0.1324
  alone; its 5% blend scored 0.1132 on fold 0.
* Same-page ranking loss (`configs/resnet18_512_pairwise_tta.yaml`) scored
  0.1412 alone; its residual correlation with
  the five-model ensemble was 0.84, and a 5% blend worsened fold 0 from 0.1108
  to 0.1112.
* Fine-tuned ConvNeXt-Tiny failed the overfit sanity check. Its frozen linear
  probe scored 0.1717 on fold 0 and a 5% blend worsened the five-model
  ensemble from 0.1108 to 0.1110.
* Fine-tuned Swin-T also failed the overfit sanity check. Its frozen linear
  probe was retained for step 18. A 10% Swin blend reached 0.1255 OOF, but
  that weight was screened on fold 0; the selected experiment uses equal
  weights (0.1257 OOF) to avoid adopting a tuned blend.
* A sigmoid MLP head on frozen Swin-T features scored 0.1595 on fold 0. Its
  10% blend slightly improved that fold but was not run across all folds.
* A frozen DINOv2 ViT-S/14 linear probe passed sanity but scored 0.1880 on
  fold 0; even a 1% blend worsened the ensemble. It was stopped before the
  remaining folds.
* The SigLIP2 vision-tower probe passed sanity but scored 0.1908 on fold 0;
  its residual correlation with the six-model ensemble was 0.63 and 0.5%–5%
  blends did not help. It was stopped before the remaining folds.
* Two shifted crop grids lowered step-17 OOF from 0.1260 to 0.12538. Four
  grids scored 0.12544, so the two-grid inference is retained.

The 10% Swin weight in step 19 was selected during a fold-0 screen; folds 1–3
were not used to choose it and each also improved over the five-model baseline.
The pooled 0.1255 OOF includes fold 0, so regard it as mildly selection-biased;
step 18's equal-weight 0.1257 is the cleaner comparison.

The partial fold-0 screens above are not full OOF experiments and are not
counted as validated steps. Reproduce the first fold of the auxiliary experiments with
`scripts/train_aux_rating.py --fold 0` and
`scripts/train_aux_metadata.py --fold 0`. Multi-level pooling is configured
by `configs/resnet18_512_multilevel_tta.yaml`.

To reproduce a fold, run `python -m src.train --fold <fold> --config <config>
--out <matching-model-folder>`. Steps 5 and 6 use the `src.predict`
multi-checkpoint averaging; submit the two `foldall` checkpoints together.
For step 17, use `--seed 1337` and output folder
`models/resnet18_tiles320x8_seed1337` for each of the four folds. The full
five-model OOF score is the equal-weight average of the four step-13 folders
and that seed-1337 folder. For step 18, run the four folds with
`configs/swin_t_512_linear_tta.yaml` and output folder
`models/swin_t_512_linear_tta`; pool it with the five step-17 folders.
For step 19, use the same six folders and
`scripts/oof.py --weights 0.18 0.18 0.18 0.18 0.18 0.10`.

**Latest public-scored submission:** step 20,
`submissions/resnet_tiles_offsets_ensemble.csv`, public RMSE 0.14024
(user-reported), OOF RMSE 0.12538. The private score is not visible here.

Step 20 uses two offset grids for each native-tile model. Its two tile-model
checkpoints are rescored with `configs/resnet18_tiles320x8_offsets_tta.yaml`;
the other three models are unchanged from step 17.

**Other Swin alternatives:** step 18 equal-weight OOF 0.1257/public 0.14442;
step 19 10% Swin OOF 0.1255/public 0.14291 (user-reported). Both are worse on
the public score than step 20. Step 19's weight was screened on fold 0.

**Four-offset tile variant:** step 21 OOF 0.12544, slightly worse than step
20's 0.12538 despite rounding to the same four decimals; it was not
public-scored.

**Swin-blend base:** step 17, `submissions/resnet_tiles_seedavg_ensemble.csv`,
OOF RMSE 0.1260. It adds
`models/resnet18_tiles320x8_seed1337/resnet18_320_foldall_seed1337.pt` to the
four step-13 checkpoints.

**Previous public-scored candidate:** step 13, `submissions/resnet_tiles_ensemble.csv`,
public RMSE 0.14704 (user-reported), OOF RMSE 0.1267.

**Earlier candidate:** step 12, `submissions/resnet18_resnet34_d4_ensemble.csv`,
OOF RMSE 0.1330, public RMSE 0.15741 (user-reported). Its checkpoints are
`models/resnet18_768_tta/resnet18_768_foldall_seed42.pt`,
`models/resnet18_512_trunk_frozen_d4_tta/resnet18_512_foldall_seed42.pt`, and
`models/resnet34_512_tta/resnet34_512_foldall_seed42.pt`.

**Previous public-scored candidate:** step 17,
`submissions/resnet_tiles_seedavg_ensemble.csv`, public RMSE 0.14149
(user-reported), OOF RMSE 0.1260. Step 20 supersedes it.

**Selected by public score:** step 20,
`submissions/resnet_tiles_offsets_ensemble.csv`, public RMSE 0.14024
(user-reported), OOF RMSE 0.12538. Step 22 records this final selection.
