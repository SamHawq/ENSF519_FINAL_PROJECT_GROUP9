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
| Baseline: TF-IDF MLP | 3 | 93.90 ± 0.10 | 94.45 ± 0.69 | 93.28 ± 0.70 | 93.86 ± 0.10 | 98.52 ± 0.07 | 5.49 ± 0.76 |
| Model 1: TextCNN + AdamW | 3 | 94.65 ± 0.19 | 95.01 ± 0.61 | 94.24 ± 0.28 | 94.63 ± 0.17 | 98.74 ± 0.04 | 4.95 ± 0.65 |
| TextCNN + SGD-momentum (ablation) | 3 | 94.04 ± 0.13 | 95.14 ± 0.69 | 92.83 ± 0.53 | 93.97 ± 0.10 | 98.56 ± 0.05 | 4.74 ± 0.74 |
| Model 2: DistilBERT (fine-tuned) | 3 | 97.41 ± 0.23 | 96.57 ± 0.55 | 98.31 ± 0.27 | 97.43 ± 0.22 | 99.70 ± 0.02 | 3.49 ± 0.59 |

### Held-out categories

| Model | Seeds | Accuracy | Precision | Recall | F1 | ROC AUC | False flag rate |
|---|---|---|---|---|---|---|---|
| Baseline: TF-IDF MLP | 3 | 86.35 ± 0.82 | 95.48 ± 0.20 | 76.30 ± 1.82 | 84.81 ± 1.08 | 96.05 ± 0.21 | 3.61 ± 0.23 |
| Model 1: TextCNN + AdamW | 3 | 92.14 ± 0.78 | 96.32 ± 0.46 | 87.62 ± 2.07 | 91.75 ± 0.93 | 98.14 ± 0.09 | 3.35 ± 0.51 |
| TextCNN + SGD-momentum (ablation) | 3 | 91.05 ± 0.46 | 96.13 ± 0.58 | 85.54 ± 1.42 | 90.52 ± 0.58 | 97.75 ± 0.03 | 3.45 ± 0.59 |
| Model 2: DistilBERT (fine-tuned) | 3 | 97.61 ± 0.12 | 97.91 ± 0.33 | 97.30 ± 0.32 | 97.60 ± 0.12 | 99.72 ± 0.01 | 2.08 ± 0.34 |

*False flag rate* = share of genuine (OR) reviews flagged as CG = 1 − specificity; this is the error that damages customer trust.

### Generalisation to unfamiliar categories

| Model | Test F1 | Held-out F1 | Gap (pts) |
|---|---|---|---|
| Baseline: TF-IDF MLP | 93.86 | 84.81 | +9.05 |
| Model 1: TextCNN + AdamW | 94.63 | 91.75 | +2.87 |
| TextCNN + SGD-momentum (ablation) | 93.97 | 90.52 | +3.45 |
| Model 2: DistilBERT (fine-tuned) | 97.43 | 97.60 | -0.17 |

![F1 comparison](figures/f1_comparison.png)

## Compute cost

Device: `cpu`.

| Model | Trainable params | Train time (s) | Best epoch | Inference (ms / 1000 reviews) |
|---|---|---|---|---|
| Baseline: TF-IDF MLP | 10,307,585 | 94.5 ± 13.0 | 1.7 | 214 |
| Model 1: TextCNN + AdamW | 2,381,830 | 364.6 ± 109.9 | 11.3 | 541 |
| TextCNN + SGD-momentum (ablation) | 2,381,830 | 344.1 ± 181.9 | 10.0 | 561 |
| Model 2: DistilBERT (fine-tuned) | 66,955,010 | 8522.3 ± 1100.9 | 2.0 | 32695 |

## Optimiser comparison on TextCNN (AdamW vs momentum SGD)

Each optimiser received the same learning-rate search budget (4 values, seed 0, validation F1).

- **Model 1: TextCNN + AdamW**: 0.0001 → 94.61, 0.0003 → 95.09, 0.001 → 95.04, 0.003 → 93.92. Selected lr = 0.0003.
- **TextCNN + SGD-momentum (ablation)**: 0.01 → 93.90, 0.03 → 92.50, 0.1 → 83.09, 0.3 → 71.50. Selected lr = 0.01.

| | AdamW | SGD-momentum |
|---|---|---|
| Epochs to reach 99% of best val F1 | 5.000 ± 1.000 | 5.000 ± 1.732 |
| Best epoch (early-stopping checkpoint) | 11.333 ± 3.055 | 10.000 ± 4.359 |
| Train loss at best epoch | 0.072 ± 0.028 | 0.120 ± 0.060 |
| Mean abs. change in val loss per epoch (lower = smoother) | 0.017 ± 0.003 | 0.052 ± 0.029 |

![lr](figures/lr_search_cnn.png)

![loss](figures/loss_curves_cnn_optimizers.png)

![MLP curves](figures/loss_curves_mlp_distilbert.png)

## MLP architecture search (validation F1, seed 0)

| hidden layers | dropout | val F1 |
|---|---|---|
| [512, 128] | 0.5 | 94.45 |
| [512, 128] | 0.3 | 94.14 |
| [1024, 256, 64] | 0.5 | 94.05 |
| [256, 128, 64] | 0.3 | 94.17 |

Selected: [512, 128], dropout 0.5.

## Error analysis (test + held-out, averaged over seeds)

### Baseline: TF-IDF MLP

**By category**

| category | n | accuracy | f1 |
|---|---|---|---|
| Movies_and_TV_5 (held out) | 3585 | 79.80 | 75.70 |
| Tools_and_Home_Improvement_5 (held out) | 3857 | 92.45 | 92.14 |
| Books_5 | 656 | 93.09 | 92.92 |
| Clothing_Shoes_and_Jewelry_5 | 576 | 93.34 | 93.36 |
| Kindle_Store_5 | 710 | 93.52 | 93.48 |
| Electronics_5 | 598 | 93.59 | 93.59 |
| Sports_and_Outdoors_5 | 592 | 93.98 | 93.96 |
| Toys_and_Games_5 | 567 | 94.24 | 94.21 |
| Pet_Supplies_5 | 638 | 94.78 | 94.69 |
| Home_and_Kitchen_5 | 608 | 94.74 | 94.75 |

**By review length**

| length_bucket | n | accuracy | f1 |
|---|---|---|---|
| <20 words | 2865 | 80.21 | 81.99 |
| 20-49 | 4434 | 90.26 | 89.31 |
| 50-99 | 2372 | 93.69 | 92.92 |
| 100+ | 2716 | 93.79 | 92.66 |

**By star rating**

| rating | n | accuracy | f1 |
|---|---|---|---|
| 1 | 695 | 89.98 | 88.74 |
| 2 | 615 | 90.08 | 88.21 |
| 3 | 1135 | 90.22 | 90.19 |
| 4 | 2421 | 91.19 | 90.55 |
| 5 | 7521 | 88.53 | 87.81 |

Most confident mistakes: `results/errors_mlp.csv`.

### Model 1: TextCNN + AdamW

**By category**

| category | n | accuracy | f1 |
|---|---|---|---|
| Movies_and_TV_5 (held out) | 3585 | 90.08 | 89.34 |
| Kindle_Store_5 | 710 | 93.71 | 93.66 |
| Books_5 | 656 | 93.70 | 93.67 |
| Tools_and_Home_Improvement_5 (held out) | 3857 | 94.05 | 93.90 |
| Toys_and_Games_5 | 567 | 94.18 | 94.12 |
| Electronics_5 | 598 | 94.48 | 94.48 |
| Clothing_Shoes_and_Jewelry_5 | 576 | 94.91 | 94.94 |
| Sports_and_Outdoors_5 | 592 | 95.38 | 95.34 |
| Home_and_Kitchen_5 | 608 | 95.50 | 95.47 |
| Pet_Supplies_5 | 638 | 95.51 | 95.52 |

**By review length**

| length_bucket | n | accuracy | f1 |
|---|---|---|---|
| <20 words | 2865 | 85.96 | 87.76 |
| 20-49 | 4434 | 93.64 | 93.22 |
| 50-99 | 2372 | 96.67 | 96.40 |
| 100+ | 2716 | 96.82 | 96.37 |

**By star rating**

| rating | n | accuracy | f1 |
|---|---|---|---|
| 1 | 695 | 93.62 | 93.10 |
| 2 | 615 | 94.91 | 94.23 |
| 3 | 1135 | 94.16 | 94.33 |
| 4 | 2421 | 93.57 | 93.33 |
| 5 | 7521 | 92.66 | 92.47 |

Most confident mistakes: `results/errors_cnn_adamw.csv`.

### TextCNN + SGD-momentum (ablation)

**By category**

| category | n | accuracy | f1 |
|---|---|---|---|
| Movies_and_TV_5 (held out) | 3585 | 88.56 | 87.55 |
| Books_5 | 656 | 92.78 | 92.65 |
| Kindle_Store_5 | 710 | 92.77 | 92.71 |
| Tools_and_Home_Improvement_5 (held out) | 3857 | 93.36 | 93.14 |
| Toys_and_Games_5 | 567 | 93.94 | 93.84 |
| Clothing_Shoes_and_Jewelry_5 | 576 | 94.10 | 94.11 |
| Electronics_5 | 598 | 94.26 | 94.16 |
| Pet_Supplies_5 | 638 | 94.72 | 94.67 |
| Home_and_Kitchen_5 | 608 | 94.90 | 94.84 |
| Sports_and_Outdoors_5 | 592 | 95.16 | 95.07 |

**By review length**

| length_bucket | n | accuracy | f1 |
|---|---|---|---|
| <20 words | 2865 | 84.55 | 86.30 |
| 20-49 | 4434 | 92.74 | 92.21 |
| 50-99 | 2372 | 96.12 | 95.79 |
| 100+ | 2716 | 96.17 | 95.60 |

**By star rating**

| rating | n | accuracy | f1 |
|---|---|---|---|
| 1 | 695 | 92.95 | 92.31 |
| 2 | 615 | 94.25 | 93.44 |
| 3 | 1135 | 92.83 | 92.95 |
| 4 | 2421 | 92.73 | 92.35 |
| 5 | 7521 | 91.77 | 91.49 |

Most confident mistakes: `results/errors_cnn_sgd.csv`.

### Model 2: DistilBERT (fine-tuned)

**By category**

| category | n | accuracy | f1 |
|---|---|---|---|
| Books_5 | 656 | 96.85 | 96.85 |
| Clothing_Shoes_and_Jewelry_5 | 576 | 97.05 | 97.07 |
| Toys_and_Games_5 | 567 | 97.18 | 97.21 |
| Kindle_Store_5 | 710 | 97.32 | 97.36 |
| Pet_Supplies_5 | 638 | 97.39 | 97.42 |
| Electronics_5 | 598 | 97.44 | 97.46 |
| Movies_and_TV_5 (held out) | 3585 | 97.55 | 97.53 |
| Tools_and_Home_Improvement_5 (held out) | 3857 | 97.68 | 97.67 |
| Home_and_Kitchen_5 | 608 | 97.86 | 97.88 |
| Sports_and_Outdoors_5 | 592 | 98.25 | 98.27 |

**By review length**

| length_bucket | n | accuracy | f1 |
|---|---|---|---|
| <20 words | 2865 | 93.61 | 94.66 |
| 20-49 | 4434 | 97.66 | 97.57 |
| 50-99 | 2372 | 99.47 | 99.44 |
| 100+ | 2716 | 99.77 | 99.74 |

**By star rating**

| rating | n | accuracy | f1 |
|---|---|---|---|
| 1 | 695 | 98.27 | 98.22 |
| 2 | 615 | 98.48 | 98.34 |
| 3 | 1135 | 97.65 | 97.79 |
| 4 | 2421 | 97.66 | 97.63 |
| 5 | 7521 | 97.33 | 97.35 |

Most confident mistakes: `results/errors_distilbert.csv`.

![Confusion matrices](figures/confusion_matrices.png)

## Truncation

Share of reviews longer than the TextCNN limit (256 tokens): train 5.57%, val 5.60%, test 5.64%, heldout 5.89%.

## Limitations

- CG reviews in this dataset come from GPT-2; models may learn GPT-2-specific artefacts. Results do not establish reliability on newer generators or on human-written fraud.
- The MLP sees TF-IDF features only, so word order beyond bigrams is discarded.
- Labels describe review origin, not honesty; flagged reviews should go to human moderators.
