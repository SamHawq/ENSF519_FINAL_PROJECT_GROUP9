---
title: Detecting Computer-Generated Product Reviews:
subtitle: A From-Scratch TextCNN vs. a Fine-Tuned DistilBERT
authors: Samiul Haque, Emmanuel Idoro, Erioluwa Olubadejo
affiliation: ENSF 519 Final Project, Group 9, University of Calgary
---

<!--
HOW TO EDIT THIS REPORT
  * Edit the text freely, then run:  python paper/build_paper.py
    -> paper/report.html and paper/ENSF519_Group9_Report.pdf (it also prints the main-body page count).
  * {{name}} is a number filled in from results/ (list of names: python paper/build_paper.py --keys).
    You can also just type a number instead.
  * ## heading = section, ### heading = subsection. **bold**, *italic*, `code` work as usual.
  * Special lines (each on its own, may span several lines, can be moved anywhere):
      [[TABLE_RESULTS: caption]]          the main results table (full page width), numbered "Table I"
      [[FIGURE file.png: caption]]        a full-width figure from results/figures/, numbered Fig. 1, 2, ...
      [[BACK_MATTER]]                     everything after this starts on a new page and is not counted
  * The "## Abstract" section is formatted as the abstract.
  * Paragraphs starting with [1], [2], ... are formatted as references.
  * Comments like this one are not printed.
-->

## Abstract

MapleMarket, a hypothetical online marketplace, wants to flag computer-generated (CG) product reviews for human
moderators. We compare a TextCNN trained from scratch with a fine-tuned DistilBERT and a TF-IDF
multilayer-perceptron baseline on the Fake Reviews Dataset (40k Amazon reviews, half written by GPT-2). To test
generalization, two product categories are never seen in training. On the in-domain test set the models are close
(F1 {{mlp_test_f1m}} baseline, {{cnn_test_f1m}} TextCNN, {{db_test_f1m}} DistilBERT), but on the unseen categories
the baseline drops to {{mlp_ho_f1m}} while TextCNN keeps {{cnn_ho_f1m}} and DistilBERT {{db_ho_f1m}}. Part of the
remaining loss is a shifted decision threshold rather than lost ranking ability. For TextCNN, AdamW and momentum SGD
reach similar accuracy, but AdamW converges faster and is far less sensitive to the learning rate. We recommend a
calibrated detector that routes reviews to moderators, never one that removes them automatically.

## I. Introduction

Online reviews drive purchase decisions, and language models can now write fluent reviews at almost no cost. A
marketplace that cannot tell generated reviews from real ones loses its customers' trust; one that flags too many
genuine reviews loses its reviewers. Our client, MapleMarket, wants a model that flags likely computer-generated
reviews for a moderator to check. The prediction concerns a review's *origin* (human or GPT-2), not its honesty.

**Task.** The input is the raw text of one review (no rating, product or user metadata). The output is a probability
that the review is computer-generated (CG, the positive class) and a flag at a threshold chosen on validation data.
Our main metric is F1 for the CG class. We also report precision, recall and the *false-flag rate* (share of genuine
reviews flagged), because each false flag is a real customer accused of posting a fake review.

**Questions.** (1) Does a pretrained transformer detect generated reviews better than a CNN trained from scratch,
and is the gain worth its compute? (2) Do the models still work on product categories they have never seen? (3) For
the from-scratch model, does AdamW or momentum SGD train better under an equal tuning budget?

**Main results.** All three models exceed 93% F1 in-domain. On unseen categories, word-order-aware models generalize
much better than the bag-of-n-grams baseline (§V). TextCNN reaches {{cnn_ho_f1m}} held-out F1 with {{cnn_params}}
parameters in {{cnn_train}} {{hw_short}}-minutes; DistilBERT reaches {{db_ho_f1m}} but needs {{db_train}}
{{hw_short}}-minutes to train and is about {{db_slow}}× slower to run.

## II. Background

Salminen et al. [1] built our dataset by generating reviews with GPT-2 [5] and found that a fine-tuned RoBERTa
detector outperformed classical classifiers on TF-IDF features. Detectors of GPT-2 text in general [12], [13] and of
generated news (Grover, [14]) are also mostly fine-tuned transformers, and Ippolito et al. [12] show that the
decoding strategy changes which cues a detector can use. For text classification trained from scratch, Kim's
TextCNN [2] applies 1-D convolutions of several widths over word embeddings and is a strong, cheap baseline.
DistilBERT [3] is a 6-layer student distilled from BERT [4]; following the course recipe (Week 10 [15]), we fine-tune it
end to end with a small head on the [CLS] output. Our setup differs from [1] in two ways: we evaluate on product
categories held out from training (distribution shift, as in the Week 12 CLIP robustness discussion [15]), and we report
seed variance and compute cost.

## III. Data

**Source.** The Fake Reviews Dataset [1] (OSF, tyue9) has {{raw}} English Amazon reviews in 10 categories
(3.6k–4.7k each), labelled OR (original) or CG (GPT-2), exactly balanced. Reviews average 67 words (median 39, max
373).

**Preprocessing.** We collapse whitespace and remove exact duplicates (case-insensitive) *before* splitting, so no
text can appear in two splits: {{dups}} duplicates, leaving {{clean}} reviews; no text appears with both labels.
There is no data augmentation: paraphrasing or back-translation would change exactly the stylistic cues that
separate human and GPT-2 text.

**Splits.** Two categories, *Movies & TV* and *Tools & Home Improvement*, are used only for testing (held-out set).
The other eight are split 70/15/15 into train/val/test, stratified on category×label (seed 519). The vocabulary and TF-IDF are fit on training text only. Every hyper-parameter,
early-stopping decision and threshold is chosen on validation data; test metrics are logged for every run, but no
selection step reads them.

| Split               | Reviews         | OR               | CG               | Categories |
|---------------------|----------------:|-----------------:|-----------------:|-----------:|
| Train               | {{n_train}}     | {{or_train}}     | {{cg_train}}     | 8 (70%)    |
| Validation          | {{n_val}}       | {{or_val}}       | {{cg_val}}       | 8 (15%)    |
| Test (in-domain)    | {{n_test}}      | {{or_test}}      | {{cg_test}}      | 8 (15%)    |
| Held-out categories | {{n_heldout}}   | {{or_heldout}}   | {{cg_heldout}}   | 2 (100%)   |

## IV. Methods

### A. Model 1: TextCNN, trained from scratch (our implementation)

Following Kim [2], reviews are lower-cased and split into word and punctuation tokens. A vocabulary of tokens seen
at least twice in *training* (17,401 entries) maps them to ids; sequences are cut at 256 tokens ({{cnn_trunc}}% of
test reviews are longer). A randomly initialized 128-d embedding feeds three parallel 1-D convolutions of widths 3, 4
and 5 (100 filters each, ReLU), max-over-time pooling, dropout 0.5 and a 2-way linear layer trained with
cross-entropy ({{cnn_params}} parameters). Wider filters see longer phrases; max pooling makes the detector
position-invariant, which suits cues that can appear anywhere in a review.

### B. Model 2: DistilBERT, fine-tuned (pretrained weights reused)

We reuse the pretrained `distilbert-base-uncased` checkpoint and its WordPiece tokenizer from Hugging Face [9], [16]
and add the standard classification head on the [CLS] output (Week 10). All {{db_params}} weights are fine-tuned
with AdamW (lr 2e-5, weight decay 0.01), batch 16, 10% linear warm-up then linear decay, gradient clipping at 1.0,
max length 256 WordPiece tokens ({{db_trunc}}% truncated), for 2 epochs. The reused parts are the pretrained
weights, tokenizer and model class; the training loop, batching, evaluation and checkpointing are our own and shared
by all models.

### C. Baseline: TF-IDF MLP (our implementation)

Unigram+bigram TF-IDF [11] (sublinear tf, 20,000 features, fit on training text only) feeds an MLP with hidden layers
{{mlp_dims}}, each with BatchNorm [7], ReLU and dropout [8] (p = {{mlp_drop}}), and one sigmoid output trained with binary
cross-entropy ({{mlp_params}} parameters). Depth, width and dropout were chosen from four configurations on
validation F1 (Appendix). It sees which words occur, not their order beyond bigrams.

### D. Training protocol (shared)

All models are written in PyTorch [10] and trained on one {{hw}} in fp32 (this card's fp16 kernels produced NaN
losses, so mixed precision is disabled). TextCNN (batch 64) and the MLP (batch 256, AdamW [6], lr 1e-3, weight decay
0.01) clip gradients at 5 and train for up to 15 epochs with early stopping (patience 4) on validation F1 at threshold
0.5, keeping the best epoch; DistilBERT keeps its best of 2 epochs. For TextCNN we ran an equal learning-rate search
for each optimizer (4 values each, seed 0, validation F1): AdamW (weight decay 0.01) {1e-4, 3e-4, 1e-3, 3e-3} →
{{cnn_lr}}; momentum SGD (0.9, L2 1e-4) {0.01, 0.03, 0.1, 0.3} → {{sgd_lr}}. The decision threshold is the value in
[0.05, 0.95] that maximizes validation F1. Every selected model is retrained with seeds 0, 1 and 2; we report mean ±
sample standard deviation. Code, configs, seeds and checkpoints are in the repository; `python main.py evaluate`
reproduces Table I from the saved checkpoints.

## V. Experiments and Results

[[TABLE_RESULTS: Mean over 3 seeds (F1 ± std); % for the CG class at the validation-chosen threshold. False flag =
genuine reviews flagged as CG. Train min = wall-clock minutes for one full training run on the {{hw}}; s / 1k rev. =
seconds to score 1,000 test reviews.]]

[[FIGURE paper_curves.png: Training (solid) and validation (dashed) cross-entropy for each model and seed; right:
validation F1 per epoch (threshold 0.5). DistilBERT's training loss is a running average every 100 steps. The MLP
overfits after one epoch; TextCNN-AdamW's validation loss is lowest at epochs 4–6 and then rises while validation F1
still improves slightly; SGD converges more slowly and its validation F1 is the noisiest.]]

**Comparison (Table I).** All models are trained and tested on identical splits and selected only on validation
data, so the comparison is fair. In-domain, TextCNN beats the baseline by {{cnn_test_f1m}} vs {{mlp_test_f1m}} F1,
and DistilBERT reaches {{db_test_f1m}}. The differences grow on unseen categories. The baseline loses {{mlp_gap}} F1
points, TextCNN {{cnn_gap}} and DistilBERT {{db_gap}}. The baseline's held-out precision stays high ({{mlp_ho_p}}%)
while recall falls to {{mlp_ho_r}}%, so it mostly misses generated reviews it has not seen the vocabulary for. All
models flag fewer genuine reviews on held-out categories than in-domain (held-out false-flag rate
{{ho_ffr_range}}%), so a moderator queue built from them stays mostly generated reviews.

**Threshold shift and lost ranking.** Part of the held-out drop is calibration. TextCNN's held-out ROC-AUC is
{{cnn_ho_auc}}% (vs {{cnn_test_auc}}% in-domain), and if the threshold were re-tuned on held-out data (a diagnostic
only; not used for any reported number) its held-out F1 would be {{cnn_oracle}} (baseline {{mlp_oracle}},
DistilBERT {{db_oracle}}). Re-tuning thus recovers at most about {{cnn_recover}}% of TextCNN's gap and
{{mlp_recover}}% of the baseline's; this is an upper bound, because the same labels choose and score the threshold.
The rest is genuinely weaker ranking on unseen categories. Scores of reviews from a new category shift toward
"original" (held-out recall falls far more than precision), so a threshold tuned on known categories becomes too
strict.

**Robustness checks** (`python main.py audit`, Appendix). *Padding:* TextCNN max-pools over every position, padding
included, and was scored in batches of 64, so a review's score can depend on its batch. Re-scoring each review alone
(threshold re-tuned on validation scored the same way) flips {{pad_flip_range}}% of predictions and gives F1
{{cnn_test_f1_unpad}} in-domain and {{cnn_ho_f1_unpad}} held-out (Table I: {{cnn_test_f1m}}, {{cnn_ho_f1m}}). Table I
therefore flatters TextCNN by under one point; it still clearly beats the baseline and trails DistilBERT. *Near-duplicates:* {{nd_groups}} groups of reviews
that differ only in case or punctuation span two splits (train–val and val–test; none train–test), and
{{nd_test}} test reviews share their first 20 words with a training review ({{nd_heldout}} held-out). Removing them
changes any model's test F1 by at most {{nd_change_max}} points.

**Optimizer ablation (TextCNN).** With equal learning-rate budgets, validation F1 over the grid was AdamW
{{cnn_lrgrid}} and SGD {{sgd_lrgrid}} (%). AdamW is robust: all four learning rates are within one point of its
best, while SGD loses 12–15 points at learning rates ≥ 0.1. At their selected learning rates the two end almost
level (in-domain {{cnn_test_f1m}} vs {{sgd_test_f1m}}, held-out {{cnn_ho_f1m}} vs {{sgd_ho_f1m}}), differences
within about one standard deviation over seeds. AdamW gets there faster (best epoch {{cnn_epoch}} vs
{{sgd_epoch}}) and more smoothly: its validation loss changes by {{cnn_osc}} per epoch on average against
{{sgd_osc}} for SGD (Fig. 1). A plausible reason: AdamW scales each parameter's step by its own gradient history,
which suits sparse embedding gradients where rare words get few, noisy updates, whereas SGD needs one global step
size that suits all of them. Two caveats: the configurations also differ in regularization (decoupled weight decay
0.01 vs L2 1e-4), so this compares optimizer-plus-regularization settings; and SGD's best rate is the lowest one
tested, so a lower rate might have helped it.

[[FIGURE paper_errors.png: Error analysis on the test and held-out sets (mean over seeds). Left: F1 per category;
starred categories were never seen in training. Right: F1 by review length.]]

**Error analysis (Fig. 2).** *Movies & TV* is the hardest category for the baseline and TextCNN (F1
{{mlp_movies}} and {{cnn_movies}}) but not for DistilBERT ({{db_movies}}, within a point of its other categories).
Its reviews discuss plots and actors, a vocabulary unlike the eight training categories, which plausibly hurts models
that learn words only from our training set (a hypothesis we did not test directly); *Tools & Home Improvement* resembles the seen *Home & Kitchen* and stays near
in-domain accuracy (TextCNN {{cnn_tools}}). Length matters more than star rating: reviews under 20 words reach only
{{cnn_short}} F1 for TextCNN ({{db_short}} for DistilBERT), against {{cnn_long}} for 50–99 words, because a short
review carries little stylistic evidence. Inspecting the most confident mistakes shows two patterns. The false
positives are short, generic genuine reviews (e.g., "I enjoyed this book very much. The story was well written."),
which read like generated text. The false negatives include degenerate GPT-2 output that repeats a product name or a
list ("Disc 1 Disc 2 Disc 3 …"); TextCNN's max pooling records only whether a phrase pattern occurs, not how often,
so the repetition itself is not recognized.

## VI. Discussion

**Why the models differ.** The baseline's 20k n-gram features are partly category-specific (product words that
happen to co-occur with a label in training), so on a new category many informative features are absent. Its
{{mlp_params}} parameters on 23k reviews also overfit within 1–2 epochs (Fig. 1). TextCNN learns local phrase
patterns over embeddings of function words and punctuation, the kind of stylistic regularity GPT-2 leaves
regardless of topic, so it transfers better with far fewer parameters ({{cnn_params}} vs {{mlp_params}}).
DistilBERT adds contextual representations pretrained on general English, so a review from an unseen category is
less out-of-distribution for it. The price is compute: it has {{db_params}} parameters and needed {{db_train}}
{{hw_short}}-minutes per run against {{cnn_train}} for TextCNN.

**Recommendation to MapleMarket.** Use the detector to *prioritize* moderator review, never to remove reviews
automatically: even the best model flags {{db_ho_ffr}}–{{db_test_ffr}}% of genuine reviews. DistilBERT is our
recommended detector: it is the most accurate and loses almost nothing on unseen categories, and fine-tuning took
under 10 minutes on a consumer GPU. For very high-volume or CPU-only serving, TextCNN is the cost-effective
fallback: it scores 1,000 reviews in about {{cnn_infer}} s against {{db_infer}} s for DistilBERT on the same card.
In both cases, choose the threshold for each new product category on a separate set of moderator-labelled reviews:
our oracle diagnostic bounds the benefit at about {{cnn_recover}}% of TextCNN's held-out gap. Expect lower precision
in production than here, because generated reviews will be rarer than in this balanced dataset. Score TextCNN with
padding masked. Treat reviews under 20 words as low-confidence.

**Limitations and risks.** (1) All CG reviews come from GPT-2 with one decoding setup; a detector tuned to GPT-2
artefacts may fail on modern LLMs or on human-written fraud, so these results do not establish reliability there.
(2) We tested two held-out categories; a wider leave-one-category-out study would give tighter conclusions. (3)
DistilBERT used one setting from the course recipe (2 epochs, no hyper-parameter search), so its numbers are a lower
bound; TextCNN received a learning-rate search and the MLP an architecture search. The models also differ in size and
tokenization, so the comparison cannot isolate the effect of pretraining alone. (4) A false flag targets a real customer;
the risk falls more on writers of short or formulaic reviews, including non-native writers, so flagged reviews need
human judgement and an appeal path.

**Future work.** Mask padding in TextCNN's pooling and retrain; group near-duplicate reviews before splitting;
evaluate on reviews generated by current LLMs; per-category threshold calibration on separate labelled data;
character or WordPiece input for TextCNN so repeated rare tokens are visible; and ensembling TextCNN with DistilBERT.

## VII. Conclusion

A from-scratch TextCNN ({{cnn_test_f1m}} F1 in-domain) and a fine-tuned DistilBERT ({{db_test_f1m}}) both detect
GPT-2-generated reviews well, and both clearly beat a TF-IDF MLP on product categories never seen in training, where
DistilBERT loses almost nothing ({{db_ho_f1m}}) and TextCNN about {{cnn_gap}} points. Pretraining therefore buys
most of its value in robustness to new categories, at about {{db_slow}}× the inference cost. Part of TextCNN's
held-out loss is a shifted decision threshold, which per-category calibration on labelled data may reduce. AdamW and momentum
SGD reach similar TextCNN accuracy, but AdamW converges faster and needs far less learning-rate tuning. For
MapleMarket we recommend DistilBERT as a calibrated detector that routes reviews to human moderators rather than
deleting them.

[[BACK_MATTER]]

## Response to Feedback (not counted)

**TA:** "Relevant problem, and the held-out product-category test is a great design. Make the models consistent
with your problem statement: TextCNN (scratch) vs fine-tuned DistilBERT, with the TF-IDF model as a baseline."

- **Model consistency — done.** The two compared models are now Model 1, TextCNN trained from scratch (§IV-A), and
  Model 2, fine-tuned DistilBERT (§IV-B); the TF-IDF MLP is reported as the baseline (§IV-C). Evidence: Table I,
  Fig. 1–2; code `src/experiments.py` (`run_cnn`, `run_distilbert`, `run_mlp`); per-run logs
  `results/runs/final_*.json`; checkpoints in `checkpoints/` (download link in the README). The AdamW-vs-SGD comparison from the proposal is kept
  as an ablation of Model 1.
- **Held-out category test — kept and extended.** Two categories are never seen in training (§III), and we added an
  analysis of why performance drops there (threshold shift, §V) and per-category F1 (Fig. 2).

<!-- The contribution statement is written in paper/contribution_statement.md (also copied into results/REPORT.md). -->
{{contribution_statement}}

## References (not counted)

[1] J. Salminen, C. Kandpal, A. M. Kamel, S.-G. Jung, B. J. Jansen, "Creating and detecting fake reviews of online
products," *J. Retailing and Consumer Services*, vol. 64, 102771, 2022. Dataset: https://osf.io/tyue9/

[2] Y. Kim, "Convolutional neural networks for sentence classification," in *Proc. EMNLP*, 2014, pp. 1746–1751.

[3] V. Sanh, L. Debut, J. Chaumond, T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and
lighter," arXiv:1910.01108, 2019.

[4] J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for
language understanding," in *Proc. NAACL*, 2019.

[5] A. Radford et al., "Language models are unsupervised multitask learners," OpenAI, 2019.

[6] I. Loshchilov, F. Hutter, "Decoupled weight decay regularization," in *Proc. ICLR*, 2019.

[7] S. Ioffe, C. Szegedy, "Batch normalization," in *Proc. ICML*, 2015.

[8] N. Srivastava et al., "Dropout: A simple way to prevent neural networks from overfitting," *JMLR*, vol. 15, 2014.

[9] T. Wolf et al., "Transformers: State-of-the-art natural language processing," in *Proc. EMNLP: System
Demonstrations*, 2020.

[10] A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library," in *NeurIPS*, 2019.

[11] F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, 2011 (TF-IDF, metrics,
splitting).

[12] D. Ippolito, D. Duckworth, C. Callison-Burch, D. Eck, "Automatic detection of generated text is easiest when
humans are fooled," in *Proc. ACL*, 2020.

[13] I. Solaiman et al., "Release strategies and the social impacts of language models," arXiv:1908.09203, 2019.

[14] R. Zellers et al., "Defending against neural fake news," in *NeurIPS*, 2019.

[15] Y. Feng, Y. Ioannou, ENSF 519 lecture notes, Weeks 10 (BERT, fine-tuning), 12 (distribution shift) and 14
(GPUs), University of Calgary, 2026.

[16] Hugging Face, `distilbert-base-uncased` model card and checkpoint,
https://huggingface.co/distilbert/distilbert-base-uncased

## Appendix (not counted)

**Baseline MLP architecture search** (validation F1 %, seed 0): {{mlp_grid}}.

**TextCNN learning-rate search** (validation F1 %, seed 0): AdamW {{cnn_lrgrid}}; momentum SGD {{sgd_lrgrid}}.

**Accuracy** (%, in-domain / held-out): baseline {{mlp_test_acc}} / {{mlp_ho_acc}}; TextCNN {{cnn_test_acc}} /
{{cnn_ho_acc}}; TextCNN-SGD {{sgd_test_acc}} / {{sgd_ho_acc}}; DistilBERT {{db_test_acc}} / {{db_ho_acc}}.

**Robustness checks** (`python main.py audit`; `results/audit_*.csv`). TextCNN scored one review at a time, threshold
re-tuned on validation scored the same way (F1 %, in-domain / held-out): AdamW {{cnn_test_f1_unpad}} /
{{cnn_ho_f1_unpad}} (predictions flipped {{cnn_test_flip}}% / {{cnn_ho_flip}}%); SGD {{sgd_test_f1_unpad}} /
{{sgd_ho_f1_unpad}} ({{sgd_test_flip}}% / {{sgd_ho_flip}}%). Near-duplicates: text lower-cased and stripped to letters
and digits; {{nd_groups}} groups span two splits; {{nd_test}} test and {{nd_heldout}} held-out reviews match a training
review exactly or in their first 20 words. Without them, test F1 changes by at most {{nd_change_max}} points.

**Additional metrics** (ROC-AUC %, in-domain / held-out): baseline {{mlp_test_auc}} / {{mlp_ho_auc}}; TextCNN
{{cnn_test_auc}} / {{cnn_ho_auc}}; TextCNN-SGD {{sgd_test_auc}} / {{sgd_ho_auc}}; DistilBERT {{db_test_auc}} /
{{db_ho_auc}}. Oracle held-out F1 (threshold re-tuned on held-out; diagnostic only): baseline {{mlp_oracle}},
TextCNN {{cnn_oracle}}, DistilBERT {{db_oracle}}. Full per-category, per-length and per-rating tables, confusion
matrices and the most confident errors are in `results/REPORT.md` and `results/`.
