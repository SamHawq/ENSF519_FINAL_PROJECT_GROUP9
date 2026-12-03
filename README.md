# Detecting Computer-Generated Product Reviews

ENSF 519 Final Project, Group 9 (Samiul Haque, Emmanuel Idoro, Erioluwa Olubadejo).

MapleMarket, a hypothetical online marketplace, wants to flag computer-generated (CG) reviews so
moderators can check them. This repository implements the experiments in
`ENSF 519 Final Project Proposal.pdf`, updated after TA feedback: **Model 1 is a TextCNN trained from
scratch, Model 2 is a fine-tuned DistilBERT, and the TF-IDF MLP is the baseline.** A prediction says
where a review came from (human or GPT-2). It says nothing about whether the review is honest.

The group report is `paper/ENSF519_Group9_Report.pdf`, built from the results by
`python paper/build_paper.py`.

## What to submit

- **Group report dropbox:** upload `submission/group/ENSF519_Group9_Report.pdf` (a copy of
  `paper/ENSF519_Group9_Report.pdf`) once for the group.
- **Individual reflection dropbox:** each student uploads only their own PDF from
  `submission/individual/`. Each reflection is one page and must match the contribution statement
  (`paper/contribution_statement.md`).
- **Code dropbox:** submit a link to this repository's final branch, or a ZIP containing the same
  code, data and checkpoints. The TAs must be able to access it.

**Trained checkpoints** (678 MB) are too large for GitHub. Download them from
https://drive.google.com/file/d/1rc8nqsXoe93s7igth448OM-vkpIFsqJD/view?usp=sharing and unzip so
that the files sit directly in `checkpoints/` (contents listed below).

## What is implemented

| Proposal item | Where |
|---|---|
| Fake Reviews Dataset (Salminen et al., 2022), ~40k Amazon reviews, OR vs CG | `src/data.py` (auto-download from OSF) |
| Duplicate checks before splitting | `deduplicate()` drops empty texts, texts that appear under both labels, and exact duplicates (case-insensitive) |
| Two categories held out for testing only | `config.HELDOUT_CATEGORIES` = Movies_and_TV, Tools_and_Home_Improvement |
| 70/15/15 split of the other eight categories, stratified by label and category | `make_splits()` writes `data/splits/*.csv` |
| Text-only inputs; category and rating used only for analysis | `src/text.py` |
| **Model 1, TextCNN**: trainable random embeddings, filter widths 3/4/5, max pooling, dropout, binary classifier, cross-entropy, AdamW, up to 15 epochs | `src/models.py::TextCNN` |
| **Model 2, DistilBERT** (pretrained `distilbert-base-uncased`, fine-tuned end to end: AdamW 2e-5, batch 16, warm-up + linear decay, 2 epochs, max 256 tokens) | `src/experiments.py::DistilBertClassifier`, `run_distilbert` |
| **Baseline, TF-IDF MLP**: unigrams and bigrams (20k features), 2–3 hidden layers with BatchNorm, ReLU and dropout, one sigmoid output | `src/models.py::TfidfMLP` |
| CNN input is padded token-ID sequences; DistilBERT input is WordPiece ids; MLP input is TF-IDF vectors | `SequenceBatches`, `SparseBatches` |
| Settings and thresholds chosen on validation data only | `experiments.search_*`, `metrics.tune_threshold` |
| Accuracy, plus precision, recall and F1 for the CG class (F1 is the main metric) | `src/metrics.py` (also ROC-AUC and the false-flag rate) |
| AdamW vs momentum SGD on TextCNN, same LR search budget for each | `CNN_LR_GRID`: 4 learning rates per optimiser |
| Training and validation loss curves for the convergence comparison | `results/figures/loss_curves_cnn_optimizers.png` |
| Three seeds for the selected neural models, reported as mean ± std | `config.FINAL_SEEDS = (0, 1, 2)` |
| Mixed precision and smaller batches to save memory | fp16 autocast and GradScaler turn on automatically when CUDA is available (not on GTX 16-series: fp32) |
| Error analysis by category (incl. held-out), rating and length; truncation | `src/report.py`, `results/error_analysis_*.csv`, `results/errors_*.csv` |

## Repository layout

```
main.py                 command-line entry point (all stages)
src/config.py           paths, held-out categories, seeds
src/data.py             download, de-duplication, train/val/test/held-out split
src/text.py             tokenizer + vocabulary (TextCNN), TF-IDF (MLP), batching
src/models.py           TextCNN and TfidfMLP (DistilBERT wrapper: src/experiments.py)
src/train.py            training loop (AdamW / SGD, early stopping, mixed precision on GPU)
src/metrics.py          accuracy / precision / recall / F1 / ROC-AUC, validation threshold tuning
src/experiments.py      searches, optimiser comparison, final multi-seed runs, checkpoint saving
src/evaluate.py         re-scores saved checkpoints without training
src/report.py           tables, figures, error analysis -> results/REPORT.md
src/audit.py            post-hoc checks: TextCNN padding effect, cross-split near-duplicates
reflections/            individual reflection sources (.md) and build_reflections.py (needs reportlab)
paper/                  group report: report.md (text), report_style.css, contribution_statement.md,
                        build_paper.py, PDF
data/                   the dataset CSV (15 MB) and the exact splits used (data/splits/)
checkpoints/            trained weights for all final runs, fitted vocabulary / TF-IDF vectoriser,
                        DistilBERT tokenizer (download link above; not in git)
results/                run logs (JSON), summary.csv, figures, error analysis, REPORT.md
```

## Setup

Python 3.12 was used. Either:

```bash
conda env create -f environment.yml && conda activate ensf519-fakereviews
# or
pip install -r requirements.txt
```

Run all commands from this folder. The reported results were produced on one NVIDIA GeForce GTX 1660
SUPER (6 GB) in fp32; the GPU used for each run is recorded in `results/runs/*.json` (`hardware`).
A CUDA GPU is used automatically when present, with fp16 mixed precision except on GTX 16-series
cards, whose fp16 kernels give NaN losses (`--no-amp` forces fp32 on any card). Everything also runs on
CPU, only slower (DistilBERT about 2 h per seed). The first DistilBERT run downloads the pretrained
checkpoint (~270 MB) from Hugging Face.

## Data

The dataset is included as `data/fake reviews dataset.csv`. If it is missing, `python main.py prepare`
downloads it from OSF (https://osf.io/tyue9/, file https://osf.io/download/3vds7/). The exact splits
used for the reported results are in `data/splits/` and `prepare` regenerates them identically
(fixed seed 519).

## Reproducing the main results table

**From the saved checkpoints (no training; DistilBERT inference takes a while on CPU):**

```bash
python main.py evaluate         # prints test / held-out accuracy and F1 per model, mean +/- std over 3 seeds
python main.py audit            # padding and near-duplicate checks reported in the paper (results/audit_*)
```

**From scratch:**

```bash
python main.py all --force      # prepare -> MLP search -> CNN LR search -> 3-seed TextCNN/MLP runs -> report
                                #   (about 30 min on a GTX 1660 SUPER)
python main.py distilbert       # 3-seed DistilBERT fine-tuning (~15 min per seed on that GPU, ~2 h on CPU)
python main.py report           # tables + figures with all models
python paper/build_paper.py     # rebuild the group report PDF from the results
python main.py all --quick      # ~3 min smoke test on a subsample (writes to results_quick/)
```

You can also run each stage on its own: `prepare`, `search-mlp`, `search-cnn`, `final`, `report`,
`evaluate`, `distilbert`. Every run is saved to `results/runs/*.json` with its seed, full training
config, per-epoch curves and metrics. If a pipeline is interrupted, running it again resumes where it
stopped. Use `--force` to retrain runs that already have saved results.

Seeds: data split 519; searches seed 0; final runs seeds 0, 1, 2. Selected hyper-parameters are
recorded in `results/selection.json`. CPU training is not bit-for-bit deterministic across machines,
so retrained numbers can differ from the reported ones in the second decimal place.

`checkpoints/` is excluded from git (`.gitignore`) because the files are too large for GitHub. The
download bundle contains the 12 final weights and their preprocessing files:

```text
checkpoints/final_cnn_adamw_lr0.001_s0.pt  (also seeds 1 and 2)
checkpoints/final_cnn_sgd_lr0.01_s0.pt     (also seeds 1 and 2)
checkpoints/final_distilbert_lr2e-05_s0.pt (also seeds 1 and 2)
checkpoints/final_mlp_h1024-256-64_d0.5_s0.pt (also seeds 1 and 2)
checkpoints/vocab.json
checkpoints/tfidf_vectorizer.joblib
checkpoints/distilbert_tokenizer/
```

`python main.py evaluate` and `python main.py audit` need this bundle.

## Outputs

- `results/REPORT.md`: the full write-up, covering data statistics, the main results tables (in-domain
  and held-out), the generalisation gap, compute cost, the optimiser comparison, the MLP architecture
  search and the error analysis
- `results/summary.csv`: per-model mean and std of every metric
- `results/figures/`: F1 comparison, loss curves, LR search, confusion matrices
- `results/selection.json`: hyper-parameters selected on validation data
- `results/predictions/*.csv.gz`: per-review probabilities for the final runs
- `results/checkpoint_eval.csv`: per-checkpoint scores from `python main.py evaluate`
- `results/audit_padding.csv`, `results/audit_neardup.csv`, `results/audit_summary.json`: the
  robustness checks from `python main.py audit`
- `checkpoints/final_*.pt`: one checkpoint per final run (weights, constructor arguments, training
  config, validation-chosen threshold); `vocab.json` and `tfidf_vectorizer.joblib` hold the fitted
  preprocessing

## Design notes

- **Thresholds.** Each run picks the decision threshold that maximises validation F1. That threshold
  is then applied unchanged to the test and held-out sets. Metrics at 0.5 are also stored in the run
  JSONs.
- **Checkpointing.** Training keeps the epoch with the best validation F1 and stops early after 4
  epochs without improvement.
- **SGD weight decay.** AdamW uses decoupled weight decay of 1e-2. SGD uses L2 of 1e-4, the
  conventional value, because applying 1e-2 L2 together with momentum regularises much more strongly.
- **TextCNN padding.** TextCNN max-pools over all positions, padding included, and the final runs
  scored it in batches of 64, so a review's score can depend on its batch. `python main.py audit`
  measures the effect (under one F1 point; see the report). Masking padding before pooling is the fix.
- **Limitations.** The CG reviews come from GPT-2, so the models may learn artefacts specific to
  GPT-2. These results do not show that the models are reliable on newer generators or on fraud
  written by humans.

## Acknowledgements and attribution

**Dataset.** Fake Reviews Dataset, Salminen, J., Kandpal, C., Kamel, A. M., Jung, S.-G., & Jansen, B. J.
(2022). Creating and detecting fake reviews of online products. *Journal of Retailing and Consumer
Services*, 64, 102771. https://osf.io/tyue9/ (documentation: https://github.com/joolsa/FakeReviews).

**Methods.**
- TextCNN architecture follows Kim, Y. (2014). Convolutional neural networks for sentence
  classification. EMNLP 2014. Our implementation in `src/models.py` is written from scratch in PyTorch;
  no code was copied.
- Model 2: DistilBERT (Sanh et al., 2019, arXiv:1910.01108). We reuse the pretrained checkpoint and
  tokenizer `distilbert-base-uncased` from Hugging Face
  (https://huggingface.co/distilbert/distilbert-base-uncased) via the `transformers` library; the
  fine-tuning loop, batching, evaluation and checkpointing are our own code.

**Libraries.** PyTorch, scikit-learn (`TfidfVectorizer`, metrics, `train_test_split`), pandas, NumPy,
Matplotlib, joblib, Hugging Face Transformers. The report PDF is printed with a headless browser.

**AI tool use.** Claude Code (Anthropic) was used to help write the code in this repository (data
pipeline, models, training/evaluation scripts, report generation, the audit), this README, and to draft
and revise the group report. ChatGPT assisted with the repository review, reflection wording, report
editing and the monochrome figures. The group reviewed, ran and is responsible for all code, results and
submitted text.
