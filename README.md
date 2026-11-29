# Detecting Computer-Generated Product Reviews

ENSF 519 Final Project, Group 9 (Samiul Haque, Emmanuel Idoro, Erioluwa Olubadejo).

MapleMarket, a hypothetical online marketplace, wants to flag computer-generated (CG) reviews so
moderators can check them. This repository implements the experiments in
`ENSF 519 Final Project Proposal.pdf`. A prediction says where a review came from (human or GPT-2).
It says nothing about whether the review is honest.

## What is implemented

| Proposal item | Where |
|---|---|
| Fake Reviews Dataset (Salminen et al., 2022), ~40k Amazon reviews, OR vs CG | `src/data.py` (auto-download from OSF) |
| Duplicate checks before splitting | `deduplicate()` drops empty texts, texts that appear under both labels, and exact duplicates (case-insensitive) |
| Two categories held out for testing only | `config.HELDOUT_CATEGORIES` = Movies_and_TV, Tools_and_Home_Improvement |
| 70/15/15 split of the other eight categories, stratified by label and category | `make_splits()` writes `data/splits/*.csv` |
| Text-only inputs; category and rating used only for analysis | `src/text.py` |
| **Model 1, TextCNN**: trainable random embeddings, filter widths 3/4/5, max pooling, dropout, binary classifier, cross-entropy, AdamW, up to 15 epochs | `src/models.py::TextCNN` |
| **Model 2, MLP**: TF-IDF unigrams and bigrams (20k features), 2–3 hidden layers with BatchNorm, ReLU and dropout, one sigmoid output | `src/models.py::TfidfMLP` |
| CNN input is padded token-ID sequences; MLP input is TF-IDF vectors | `SequenceBatches`, `SparseBatches` |
| Settings and thresholds chosen on validation data only | `experiments.search_*`, `metrics.tune_threshold` |
| Accuracy, plus precision, recall and F1 for the CG class (F1 is the main metric) | `src/metrics.py` (also ROC-AUC and the false-flag rate) |
| AdamW vs momentum SGD on TextCNN, same LR search budget for each | `CNN_LR_GRID`: 4 learning rates per optimiser |
| Training and validation loss curves for the convergence comparison | `results/figures/loss_curves_cnn_optimizers.png` |
| Three seeds for the selected neural models, reported as mean ± std | `config.FINAL_SEEDS = (0, 1, 2)` |
| Mixed precision and smaller batches to save memory | fp16 autocast and GradScaler turn on automatically when CUDA is available |
| Error analysis by category (incl. held-out), rating and length; truncation | `src/report.py`, `results/error_analysis_*.csv`, `results/errors_*.csv` |
| Optional pretrained-transformer baseline (DistilBERT, refs [3], [4]) | `python main.py distilbert` |

## Setup

```bash
pip install -r requirements.txt          # add `transformers` for the DistilBERT baseline
```

## Running

```bash
python main.py all              # prepare -> MLP search -> CNN LR search -> 3-seed final runs -> report
python main.py all --quick      # ~3 min smoke test on a subsample (writes to results_quick/)
```

You can also run each stage on its own: `prepare`, `search-mlp`, `search-cnn`, `final`, `report`,
`distilbert`. Every run is saved to `results/runs/*.json`. If a pipeline is interrupted, running it
again resumes where it stopped. Use `--force` to retrain runs that already have saved results.

## Outputs

- `results/REPORT.md`: the full write-up, covering data statistics, the main results tables (in-domain
  and held-out), the generalisation gap, compute cost, the optimiser comparison, the MLP architecture
  search and the error analysis
- `results/summary.csv`: per-model mean and std of every metric
- `results/figures/`: F1 comparison, loss curves, LR search, confusion matrices
- `results/selection.json`: hyper-parameters selected on validation data
- `results/predictions/*.csv.gz`: per-review probabilities for the final runs

## Design notes

- **Thresholds.** Each run picks the decision threshold that maximises validation F1. That threshold
  is then applied unchanged to the test and held-out sets. Metrics at 0.5 are also stored in the run
  JSONs.
- **Checkpointing.** Training keeps the epoch with the best validation F1 and stops early after 4
  epochs without improvement.
- **SGD weight decay.** AdamW uses decoupled weight decay of 1e-2. SGD uses L2 of 1e-4, the
  conventional value, because applying 1e-2 L2 together with momentum regularises much more strongly.
- **Limitations.** The CG reviews come from GPT-2, so the models may learn artefacts specific to
  GPT-2. These results do not show that the models are reliable on newer generators or on fraud
  written by humans.
