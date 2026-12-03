---
title: Detecting Computer-Generated Product Reviews
authors: Samiul Haque, Emmanuel Idoro and Erioluwa Olubadejo
affiliation: ENSF 519 Final Project | Group 9 | University of Calgary
---

<!-- Edit this file, then run python paper/build_paper.py from the repository root.
Values in {{braces}} come from saved PC results. Use --keys to list them.
Edit group roles in contribution_statement.md and complete ai_declaration.md.
PAGE_BREAK controls the layout; BACK_MATTER separates the supporting sections.
-->

## Abstract

We compared a TextCNN trained from scratch, a fine-tuned DistilBERT and a TF-IDF MLP baseline to detect GPT-2-generated product reviews. Two categories were kept out of training to test unfamiliar reviews. Test F1 was {{mlp_test_f1m}}% for the baseline, {{cnn_test_f1m}}% for TextCNN and {{db_test_f1m}}% for DistilBERT. Held-out F1 was {{mlp_ho_f1m}}%, {{cnn_ho_f1m}}% and {{db_ho_f1m}}%, respectively. DistilBERT performed best but took longer to run. We recommend further testing it as a tool to help moderators review flagged content.

## 1. Introduction

People use online reviews to decide what to buy. Generated reviews can make this harder, but wrongly flagging a real review also causes problems. Our hypothetical client, MapleMarket, wants to flag reviews for a moderator to check.

Each model takes review text and predicts human or computer-generated origin (CG, the positive class), using a score threshold chosen on validation data. Our main metric is CG F1, alongside precision, recall and the fraction of human reviews incorrectly flagged. This does not establish whether a review is truthful. We compare performance on familiar and unfamiliar categories, computing cost, and AdamW versus momentum SGD for TextCNN.

## 2. Background

Salminen et al. [1] created the dataset using GPT-2 and compared TF-IDF classifiers with a fine-tuned RoBERTa detector. TextCNN [2] learns local patterns using filters of different widths. DistilBERT [3] is a smaller pretrained transformer that provides contextual features. Our comparison includes a category holdout, three training seeds, and measured training and inference times.

## 3. Data

The Fake Reviews Dataset [1] contains {{raw}} English reviews across ten categories, with equal numbers of original (OR) and generated reviews. Reviews average 67 words. We collapsed whitespace and removed {{dups}} case-insensitive exact duplicates before splitting, leaving {{clean}} reviews. There were no empty texts or conflicting-label exact duplicates. We used no augmentation because rewriting could change the cues used for detection.

Movies & TV and Tools & Home Improvement were held out from training. The other eight categories were split 70/15/15 by category and label, using seed 519. Vocabulary and TF-IDF fitting used training text only.

| Split | Reviews | OR | CG |
|---|---:|---:|---:|
| Training | {{n_train}} | {{or_train}} | {{cg_train}} |
| Validation | {{n_val}} | {{or_val}} | {{cg_val}} |
| Test | {{n_test}} | {{or_test}} | {{cg_test}} |
| Held-out categories | {{n_heldout}} | {{or_heldout}} | {{cg_heldout}} |

## 4. Methods

### TextCNN

We implemented TextCNN in PyTorch [5], following Kim [2]. Lowercased word and punctuation tokens appearing at least twice in training form a vocabulary of 17,401 entries. Inputs are limited to 256 tokens; {{cnn_trunc}}% of test reviews exceed this. Random, trainable 128-dimensional embeddings feed convolution branches of widths 3, 4 and 5, with 100 filters and ReLU each. Max pooling, dropout 0.5 and a two-output linear layer produce logits for cross-entropy training. The model has {{cnn_params}} parameters.

[[PAGE_BREAK]]

### DistilBERT

We reused Hugging Face's `distilbert-base-uncased` weights, WordPiece tokenizer and model class [7,8], with its standard classification head. All {{db_params}} parameters were fine-tuned for two epochs using AdamW [4], learning rate 2e-5, weight decay 0.01, batch size 16 and gradient clipping at 1.0. The learning rate warms up for 10% of steps, then decreases linearly. Inputs are limited to 256 WordPiece tokens; about {{db_trunc}}% of test inputs reach this limit. The training loop, batching and evaluation are implemented in our project code.

### TF-IDF MLP baseline

We fitted unigram and bigram TF-IDF [6] on training reviews, using sublinear term frequency and 20,000 features. These feed hidden layers of widths {{mlp_dims}}, each with BatchNorm, ReLU and dropout {{mlp_drop}}. A single output logit uses binary cross-entropy. The model has {{mlp_params}} parameters. We selected its configuration from four options using validation F1.

### Training and selection

Runs used an {{hw}} in fp32 after fp16 produced non-finite losses. TextCNN used batch size 64. The MLP used AdamW, batch size 256, learning rate 0.001 and weight decay 0.01. Both clipped gradients at 5 and trained for up to 15 epochs, stopping after four epochs without better validation F1 at threshold 0.5. We retained the best checkpoint; DistilBERT kept its best of two epochs.

TextCNN's AdamW search tested {1e-4, 3e-4, 1e-3, 3e-3}, selecting {{cnn_lr}} with weight decay 0.01. SGD tested {0.01, 0.03, 0.1, 0.3}, selecting {{sgd_lr}} with momentum 0.9 and L2 0.0001. Regularization also differs, so this does not isolate the optimizer's effect. Searches used seed 0; selected configurations used seeds 0, 1 and 2.

Final thresholds maximize validation F1 over 0.05-0.95 in steps of 0.01. The search runner also saves test scores, although selection reads validation scores only. The test sets were therefore accessed during searches as well as final runs. Saved-model evaluation requires the trained weights and fitted preprocessing files.

## 5. Results

[[TABLE_RESULTS: Mean results over three seeds; F1 (%) with sample standard deviation. Training time is per run, and inference covers 1,000 reviews on the same GPU. All models use the same splits and validation-selected thresholds.]]

[[FIGURE paper_curves.png: Loss across three seeds for each model. Solid lines show training and dashed lines show validation. DistilBERT's training loss is a running average within each epoch.]]

[[PAGE_BREAK]]

DistilBERT had the highest F1 on both test sets. Held-out F1 dropped by {{mlp_gap}} points for the baseline, {{cnn_gap}} for TextCNN with AdamW and {{db_gap}} for DistilBERT. The baseline's held-out precision stayed at {{mlp_ho_p}}%, but recall fell to {{mlp_ho_r}}%. DistilBERT's held-out precision and recall were {{db_ho_p}}% and {{db_ho_r}}%. It incorrectly flagged {{db_test_ffr}}% of human reviews in-domain and {{db_ho_ffr}}% on the holdout.

AdamW and SGD gave similar final TextCNN F1. AdamW reached its best epoch sooner ({{cnn_epoch}} versus {{sgd_epoch}}), with less average change in validation loss ({{cnn_osc}} versus {{sgd_osc}}). Adaptive updates may help when words receive different numbers of training updates. AdamW varied less across the tested learning rates, but this conclusion is limited to our grids; SGD's best rate was the lowest tested.

As an extra check, choosing a threshold directly on held-out labels gave TextCNN F1 of {{cnn_oracle}}%, versus {{cnn_ho_f1m}}% with the validation threshold. This is optimistic because the same labels choose and evaluate the threshold. It does not establish the gain from separate calibration data. Table 1 keeps validation-selected thresholds.

[[FIGURE paper_errors.png: Mean F1 by category and review length. Starred categories were held out from training. Length results combine the two test sets.]]

Movies & TV was difficult for the baseline and TextCNN (F1 {{mlp_movies}}% and {{cnn_movies}}%), while DistilBERT reached {{db_movies}}%. Different vocabulary is a possible explanation, not a tested cause. TextCNN scored {{cnn_short}}% on reviews under 20 words versus {{cnn_long}}% for 50-99 words. Confident mistakes included generic human reviews flagged as generated and repetitive generated lists missed by the model.

## 6. Discussion

We would start by testing DistilBERT with moderators. It performed best, but took {{db_train}} minutes to train per run versus {{cnn_train}} for TextCNN, and about {{db_slow}} times as long for inference. Before deployment, we would test current generators and real reviews, then choose a threshold on separate calibration data. Precision would also depend on how common generated reviews are. Flags should help moderators, not automatically remove reviews.

The study has limitations. A later check found two near-duplicate groups across splits, and 45 test reviews shared their first 20 normalized words with training reviews; none in the category holdout did. Future splits should keep related reviews together. TextCNN also does not mask padded convolution outputs before pooling, so a review's score can depend on its batch. We have not measured the effect on these scores; this needs correction and re-evaluation.

The models received different tuning budgets and differ in size, tokenization and architecture, so we cannot isolate pretraining's benefit. Results cover GPT-2 and two held-out categories. Next steps are to address splitting and padding, restrict searches to validation data, and test newer generators and different writing styles.

## 7. Conclusion

DistilBERT gave the best F1 and smallest drop on unfamiliar categories. TextCNN was smaller and faster; the TF-IDF MLP struggled more with the category change. We recommend further testing DistilBERT for moderator assistance, considering running cost and mistakes alongside F1.

[[BACK_MATTER]]

## Response to feedback

The report now compares TextCNN trained from scratch with fine-tuned DistilBERT, using TF-IDF MLP as the baseline (Methods and Table 1). The held-out category test is retained and examined by category and threshold (Results and Figure 2). Implementations and saved runs are in `src/experiments.py` and `results/runs/`.

{{contribution_statement}}

{{ai_declaration}}

## References

[1] J. Salminen et al., "Creating and detecting fake reviews of online products," *Journal of Retailing and Consumer Services*, 64, 102771, 2022. Dataset: https://osf.io/tyue9/

[2] Y. Kim, "Convolutional neural networks for sentence classification," *EMNLP*, pp. 1746-1751, 2014.

[3] V. Sanh et al., "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.

[4] I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," *ICLR*, 2019.

[5] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," *NeurIPS*, 2019.

[6] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, 2011.

[7] T. Wolf et al., "Transformers: State-of-the-art natural language processing," *EMNLP: System Demonstrations*, 2020.

[8] Hugging Face, `distilbert-base-uncased` model card and weights. https://huggingface.co/distilbert/distilbert-base-uncased
