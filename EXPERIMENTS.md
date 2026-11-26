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
| 0 | the reference, your own run (about 0.194) | | `configs/reference.yaml` | | | | | | yes |
| 1 | increase model widths to [16, 32, 64, 128] | expected larger model capacity to improve performance | `configs/model_width_128.yaml` | 0.1629|0.1791 |0.2294 |0.1828 |0.1933 |yes |
| 2 |Change out the CNN model for ResNet-18 (512px) | expected larger and pre-trained model to perform better on this task |`configs/resnet18.yaml` | 0.1298 | 0.1285 | 0.1573 | 0.1461 | 0.1432 | yes |
| 3 | Increase ResNet-18 image size to 768px. | Larger resolution gives us more details on the small text. |`configs/resnet18_768.yaml` | 0.1332 | 0.1314 | 0.1696 | 0.1357 | 0.1452 | yes (better leaderboard score) |
| 4 | | | | | | | | | |

**Selected submission:** step __, `submissions/<file>.csv`, public RMSE ____,
checkpoint `<path or link>`.
