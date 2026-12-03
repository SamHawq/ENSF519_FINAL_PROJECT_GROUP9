# Detecting Computer-Generated Product Reviews: Results

ENSF 519 Final Project, Group 9. Client: MapleMarket (hypothetical). Positive class = CG (computer-generated). Predictions concern review *origin*, not honesty.

## Data

Fake Reviews Dataset (Salminen et al., 2022): 40432 rows. Duplicate checks removed 27 exact duplicates, 0 rows whose text appears with both labels, and 0 empty texts → 40405 reviews.

Held-out categories (test only): Movies_and_TV_5, Tools_and_Home_Improvement_5.

| split | rows | OR | CG |
|---|---|---|---|
| train | 23074 | 11544 | 11530 |
| val | 4944 | 2475 | 2469 |
| test | 4945 | 2473 | 2472 |
| heldout | 7442 | 3723 | 3719 |

Train/val/test is a 70/15/15 split of the other eight categories, stratified on category × label. Thresholds and hyper-parameters were chosen on validation data only.

## Main results (threshold tuned on validation, mean ± std over seeds, %)

### In-domain test set

| Model | Seeds | Accuracy | Precision | Recall | F1 | ROC AUC | False flag rate |
|---|---|---|---|---|---|---|---|
| Baseline: TF-IDF MLP | 3 | 93.51 ± 0.20 | 93.77 ± 0.72 | 93.22 ± 0.57 | 93.49 ± 0.17 | 98.49 ± 0.11 | 6.20 ± 0.79 |
| Model 1: TextCNN + AdamW | 3 | 94.59 ± 0.17 | 95.04 ± 0.30 | 94.08 ± 0.45 | 94.56 ± 0.18 | 98.72 ± 0.03 | 4.91 ± 0.33 |
| TextCNN + SGD-momentum (ablation) | 3 | 94.55 ± 0.36 | 95.54 ± 0.63 | 93.47 ± 0.82 | 94.49 ± 0.37 | 98.74 ± 0.05 | 4.37 ± 0.66 |
| Model 2: DistilBERT (fine-tuned) | 3 | 97.37 ± 0.35 | 96.78 ± 1.20 | 98.02 ± 0.77 | 97.39 ± 0.33 | 99.70 ± 0.04 | 3.28 ± 1.30 |

### Held-out categories

| Model | Seeds | Accuracy | Precision | Recall | F1 | ROC AUC | False flag rate |
|---|---|---|---|---|---|---|---|
| Baseline: TF-IDF MLP | 3 | 86.61 ± 1.29 | 94.91 ± 0.34 | 77.35 ± 2.44 | 85.23 ± 1.59 | 95.95 ± 0.75 | 4.14 ± 0.19 |
| Model 1: TextCNN + AdamW | 3 | 91.70 ± 0.48 | 96.36 ± 0.28 | 86.67 ± 1.02 | 91.26 ± 0.56 | 98.05 ± 0.03 | 3.27 ± 0.27 |
| TextCNN + SGD-momentum (ablation) | 3 | 91.38 ± 0.31 | 96.29 ± 0.57 | 86.07 ± 1.07 | 90.89 ± 0.39 | 97.94 ± 0.06 | 3.32 ± 0.56 |
| Model 2: DistilBERT (fine-tuned) | 3 | 97.29 ± 0.21 | 97.77 ± 0.76 | 96.79 ± 1.13 | 97.27 ± 0.23 | 99.67 ± 0.03 | 2.21 ± 0.81 |

*False flag rate* = share of genuine (OR) reviews flagged as CG = 1 − specificity; this is the error that damages customer trust.

### Generalisation to unfamiliar categories

| Model | Test F1 | Held-out F1 | Gap (pts) |
|---|---|---|---|
| Baseline: TF-IDF MLP | 93.49 | 85.23 | +8.26 |
| Model 1: TextCNN + AdamW | 94.56 | 91.26 | +3.30 |
| TextCNN + SGD-momentum (ablation) | 94.49 | 90.89 | +3.60 |
| Model 2: DistilBERT (fine-tuned) | 97.39 | 97.27 | +0.12 |

![F1 comparison](figures/f1_comparison.png)

## Compute cost

Device: `cuda`.

| Model | Trainable params | Train time (s) | Best epoch | Inference (ms / 1000 reviews) |
|---|---|---|---|---|
| Baseline: TF-IDF MLP | 20,762,625 | 21.8 ± 2.3 | 1.3 | 106 |
| Model 1: TextCNN + AdamW | 2,381,830 | 41.7 ± 10.1 | 7.0 | 67 |
| TextCNN + SGD-momentum (ablation) | 2,381,830 | 55.2 ± 0.1 | 13.3 | 68 |
| Model 2: DistilBERT (fine-tuned) | 66,955,010 | 566.5 ± 0.8 | 1.7 | 7244 |

## Optimiser comparison on TextCNN (AdamW vs momentum SGD)

Each optimiser received the same learning-rate search budget (4 values, seed 0, validation F1).

- **Model 1: TextCNN + AdamW**: 0.0001 → 94.63, 0.0003 → 94.86, 0.001 → 94.94, 0.003 → 94.13. Selected lr = 0.001.
- **TextCNN + SGD-momentum (ablation)**: 0.01 → 94.58, 0.03 → 92.28, 0.1 → 82.59, 0.3 → 79.86. Selected lr = 0.01.

| | AdamW | SGD-momentum |
|---|---|---|
| Epochs to reach 99% of best val F1 | 2.667 ± 1.155 | 6.333 ± 2.082 |
| Best epoch (early-stopping checkpoint) | 7.000 ± 2.646 | 13.333 ± 1.528 |
| Train loss at best epoch | 0.067 ± 0.033 | 0.077 ± 0.004 |
| Mean abs. change in val loss per epoch (lower = smoother) | 0.018 ± 0.005 | 0.036 ± 0.016 |

![lr](figures/lr_search_cnn.png)

![loss](figures/loss_curves_cnn_optimizers.png)

![MLP curves](figures/loss_curves_mlp_distilbert.png)

## MLP architecture search (validation F1, seed 0)

| hidden layers | dropout | val F1 |
|---|---|---|
| [512, 128] | 0.5 | 94.24 |
| [512, 128] | 0.3 | 94.14 |
| [1024, 256, 64] | 0.5 | 94.29 |
| [256, 128, 64] | 0.3 | 93.95 |

Selected: [1024, 256, 64], dropout 0.5.

## Error analysis (test + held-out, averaged over seeds)

### Baseline: TF-IDF MLP

**By category**

| category | n | accuracy | f1 |
|---|---|---|---|
| Movies_and_TV_5 (held out) | 3585 | 80.36 | 76.56 |
| Tools_and_Home_Improvement_5 (held out) | 3857 | 92.42 | 92.17 |
| Books_5 | 656 | 92.53 | 92.35 |
| Clothing_Shoes_and_Jewelry_5 | 576 | 92.77 | 92.78 |
| Toys_and_Games_5 | 567 | 93.00 | 92.99 |
| Kindle_Store_5 | 710 | 93.00 | 93.01 |
| Sports_and_Outdoors_5 | 592 | 93.69 | 93.69 |
| Electronics_5 | 598 | 93.76 | 93.78 |
| Pet_Supplies_5 | 638 | 94.46 | 94.40 |
| Home_and_Kitchen_5 | 608 | 94.90 | 94.94 |

**By review length**

| length_bucket | n | accuracy | f1 |
|---|---|---|---|
| <20 words | 2865 | 79.80 | 81.75 |
| 20-49 | 4434 | 90.01 | 89.11 |
| 50-99 | 2372 | 94.08 | 93.38 |
| 100+ | 2716 | 94.28 | 93.28 |

**By star rating**

| rating | n | accuracy | f1 |
|---|---|---|---|
| 1 | 695 | 89.98 | 88.72 |
| 2 | 615 | 90.84 | 89.18 |
| 3 | 1135 | 90.48 | 90.51 |
| 4 | 2421 | 90.71 | 90.07 |
| 5 | 7521 | 88.59 | 87.96 |

Most confident mistakes: `results/errors_mlp.csv`.

### Model 1: TextCNN + AdamW

**By category**

| category | n | accuracy | f1 |
|---|---|---|---|
| Movies_and_TV_5 (held out) | 3585 | 89.46 | 88.61 |
| Kindle_Store_5 | 710 | 93.57 | 93.51 |
| Tools_and_Home_Improvement_5 (held out) | 3857 | 93.79 | 93.61 |
| Books_5 | 656 | 93.75 | 93.70 |
| Clothing_Shoes_and_Jewelry_5 | 576 | 94.27 | 94.32 |
| Toys_and_Games_5 | 567 | 94.42 | 94.35 |
| Electronics_5 | 598 | 94.59 | 94.58 |
| Home_and_Kitchen_5 | 608 | 95.29 | 95.25 |
| Pet_Supplies_5 | 638 | 95.40 | 95.40 |
| Sports_and_Outdoors_5 | 592 | 95.61 | 95.56 |

**By review length**

| length_bucket | n | accuracy | f1 |
|---|---|---|---|
| <20 words | 2865 | 85.34 | 87.11 |
| 20-49 | 4434 | 93.40 | 92.96 |
| 50-99 | 2372 | 96.43 | 96.12 |
| 100+ | 2716 | 96.77 | 96.30 |

**By star rating**

| rating | n | accuracy | f1 |
|---|---|---|---|
| 1 | 695 | 93.72 | 93.20 |
| 2 | 615 | 94.80 | 94.13 |
| 3 | 1135 | 93.92 | 94.10 |
| 4 | 2421 | 93.29 | 93.03 |
| 5 | 7521 | 92.31 | 92.08 |

Most confident mistakes: `results/errors_cnn_adamw.csv`.

### TextCNN + SGD-momentum (ablation)

**By category**

| category | n | accuracy | f1 |
|---|---|---|---|
| Movies_and_TV_5 (held out) | 3585 | 88.89 | 87.91 |
| Kindle_Store_5 | 710 | 93.10 | 93.03 |
| Books_5 | 656 | 93.60 | 93.44 |
| Tools_and_Home_Improvement_5 (held out) | 3857 | 93.69 | 93.50 |
| Electronics_5 | 598 | 94.59 | 94.52 |
| Toys_and_Games_5 | 567 | 94.59 | 94.56 |
| Home_and_Kitchen_5 | 608 | 95.01 | 94.94 |
| Clothing_Shoes_and_Jewelry_5 | 576 | 94.97 | 94.98 |
| Pet_Supplies_5 | 638 | 95.04 | 95.01 |
| Sports_and_Outdoors_5 | 592 | 95.89 | 95.81 |

**By review length**

| length_bucket | n | accuracy | f1 |
|---|---|---|---|
| <20 words | 2865 | 84.87 | 86.61 |
| 20-49 | 4434 | 93.18 | 92.68 |
| 50-99 | 2372 | 96.50 | 96.21 |
| 100+ | 2716 | 96.60 | 96.11 |

**By star rating**

| rating | n | accuracy | f1 |
|---|---|---|---|
| 1 | 695 | 93.14 | 92.51 |
| 2 | 615 | 94.47 | 93.70 |
| 3 | 1135 | 93.69 | 93.84 |
| 4 | 2421 | 92.99 | 92.66 |
| 5 | 7521 | 92.18 | 91.92 |

Most confident mistakes: `results/errors_cnn_sgd.csv`.

### Model 2: DistilBERT (fine-tuned)

**By category**

| category | n | accuracy | f1 |
|---|---|---|---|
| Toys_and_Games_5 | 567 | 96.77 | 96.80 |
| Books_5 | 656 | 96.95 | 96.94 |
| Movies_and_TV_5 (held out) | 3585 | 97.14 | 97.11 |
| Electronics_5 | 598 | 97.10 | 97.13 |
| Clothing_Shoes_and_Jewelry_5 | 576 | 97.22 | 97.24 |
| Pet_Supplies_5 | 638 | 97.39 | 97.42 |
| Tools_and_Home_Improvement_5 (held out) | 3857 | 97.43 | 97.43 |
| Kindle_Store_5 | 710 | 97.70 | 97.71 |
| Sports_and_Outdoors_5 | 592 | 97.86 | 97.88 |
| Home_and_Kitchen_5 | 608 | 97.92 | 97.92 |

**By review length**

| length_bucket | n | accuracy | f1 |
|---|---|---|---|
| <20 words | 2865 | 93.16 | 94.26 |
| 20-49 | 4434 | 97.40 | 97.28 |
| 50-99 | 2372 | 99.45 | 99.42 |
| 100+ | 2716 | 99.73 | 99.70 |

**By star rating**

| rating | n | accuracy | f1 |
|---|---|---|---|
| 1 | 695 | 98.18 | 98.11 |
| 2 | 615 | 98.27 | 98.10 |
| 3 | 1135 | 97.59 | 97.73 |
| 4 | 2421 | 97.55 | 97.51 |
| 5 | 7521 | 97.05 | 97.07 |

Most confident mistakes: `results/errors_distilbert.csv`.

![Confusion matrices](figures/confusion_matrices.png)

## Truncation

Share of reviews longer than the TextCNN limit (256 tokens): train 5.57%, val 5.60%, test 5.64%, heldout 5.89%.

## Limitations

- CG reviews in this dataset come from GPT-2; models may learn GPT-2-specific artefacts. Results do not establish reliability on newer generators or on human-written fraud.
- The MLP sees TF-IDF features only, so word order beyond bigrams is discarded.
- Labels describe review origin, not honesty; flagged reviews should go to human moderators.

## Contribution Statement (not counted)

We worked together and discussed the model choices, experiments, and findings as a group. Our approximate contribution split was 35% Samiul Haque, 30% Emmanuel Idoro, and 35% Erioluwa Olubadejo. The responsibilities below summarize each member's main area within that shared work.

**Samiul Haque (approximately 35%):** Data preparation and splitting in `src/data.py`, the TextCNN in `src/models.py`, and running all final experiments on the GPU, including the AdamW and momentum SGD comparison. Drafted the report and led its final revision, including the padding and near-duplicate audit (`src/audit.py`) and the report build (`paper/`).

**Emmanuel Idoro (approximately 30%):** The DistilBERT integration and fine-tuning workflow in `src/experiments.py` and the comparison of its saved results with the other models. Contributed to and reviewed the Background, Data, and Methods sections of the report (Sections II–IV).

**Erioluwa Olubadejo (approximately 35%):** The TF-IDF MLP baseline and the error analysis by category, length and rating in `src/report.py`. Contributed to and reviewed the Results, Discussion, and Conclusion sections of the report (Sections V–VII), including the recommendation to MapleMarket.

**AI tool use:** Claude Code (Anthropic) helped with the project code, README, the report draft and its final revision, and the post-hoc padding and near-duplicate audit (`src/audit.py`). ChatGPT helped review the repository and results, draft and edit the reflection wording, and revise the report, figures and contribution statement. The group is responsible for checking the code, results, and submitted text.
