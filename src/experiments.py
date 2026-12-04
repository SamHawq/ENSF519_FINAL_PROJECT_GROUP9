"""Experiment runners: hyper-parameter search, optimiser comparison and final multi-seed runs.

Every run is saved to results/runs/<name>.json (and final runs also save per-review predictions),
so interrupted pipelines resume where they left off unless --force is given.
"""
from __future__ import annotations

import json
import time
from functools import cached_property

import joblib
import numpy as np
import pandas as pd
import torch

from . import config
from .data import load_splits
from .metrics import compute_metrics, tune_threshold
from .models import TextCNN, TfidfMLP, count_params
from .text import SequenceBatches, SparseBatches, Vocab, build_tfidf, tokenize
from .train import TrainConfig, fit, get_device, predict, set_seed

EVAL_SPLITS = ("val", "test", "heldout")

# ---- default hyper-parameters (proposal) ------------------------------------------------------
CNN_MAX_LEN = 256
CNN_BATCH = 64
MLP_BATCH = 256
EPOCHS = 15

# Equal learning-rate search budgets (4 values each) for the optimiser comparison on TextCNN.
CNN_LR_GRID = {"adamw": [1e-4, 3e-4, 1e-3, 3e-3], "sgd": [0.01, 0.03, 0.1, 0.3]}
WEIGHT_DECAY = {"adamw": 1e-2, "sgd": 1e-4}

# MLP architecture search: depth (2 vs 3 hidden layers), width and dropout.
MLP_GRID = [
    {"hidden_dims": [512, 128], "dropout": 0.5},
    {"hidden_dims": [512, 128], "dropout": 0.3},
    {"hidden_dims": [1024, 256, 64], "dropout": 0.5},
    {"hidden_dims": [256, 128, 64], "dropout": 0.3},
]
MLP_LR = 1e-3


class Data:
    """Lazily builds the shared splits and each model's input representation."""

    def __init__(self, quick: bool = False):
        self.quick = quick

    @cached_property
    def splits(self) -> dict[str, pd.DataFrame]:
        """The data splits, subsampled in --quick mode."""
        s = load_splits()
        if self.quick:  # small stratified-ish subsample for smoke tests
            s = {k: v.sample(n=min(len(v), 3000 if k == "train" else 800), random_state=0)
                 .reset_index(drop=True) for k, v in s.items()}
        return s

    def labels(self, split):
        """Return the 0/1 labels of a split as a NumPy array."""
        return self.splits[split]["y"].to_numpy()

    @cached_property
    def vocab(self) -> Vocab:
        """TextCNN vocabulary built from the training split only."""
        return Vocab(min_freq=2, max_size=30000).build(self.splits["train"]["text"])

    @cached_property
    def sequences(self) -> dict[str, list[list[int]]]:
        """Token-id sequences for TextCNN, one list per split."""
        return {k: [self.vocab.encode(t, CNN_MAX_LEN) for t in df["text"]] for k, df in self.splits.items()}

    @cached_property
    def truncation_rate(self) -> dict[str, float]:
        """Fraction of reviews per split that are longer than the TextCNN length limit."""
        return {k: float(np.mean([len(tokenize(t)) > CNN_MAX_LEN for t in df["text"]]))
                for k, df in self.splits.items()}

    @cached_property
    def tfidf(self):
        """TF-IDF vectoriser fitted on the training split, and the transformed matrix for every split."""
        vec = build_tfidf(max_features=20000)
        X = {"train": vec.fit_transform(self.splits["train"]["text"])}  # fit on training data only
        for k in EVAL_SPLITS:
            X[k] = vec.transform(self.splits[k]["text"])
        return vec, X

    def save_preprocessing(self):
        """Save the fitted vocabulary (TextCNN) and TF-IDF vectoriser (MLP) next to the checkpoints."""
        config.CKPT_DIR.mkdir(parents=True, exist_ok=True)
        if "vocab" in self.__dict__:
            (config.CKPT_DIR / "vocab.json").write_text(json.dumps(
                {"itos": self.vocab.itos, "max_len": CNN_MAX_LEN}))
        if "tfidf" in self.__dict__:
            joblib.dump(self.tfidf[0], config.CKPT_DIR / "tfidf_vectorizer.joblib")

    # batch iterables ---------------------------------------------------------------------------
    def cnn_batches(self, split, shuffle=False, seed=0):
        """Padded token-id batches of a split for TextCNN."""
        return SequenceBatches(self.sequences[split], self.labels(split), CNN_BATCH, shuffle, seed=seed)

    def mlp_batches(self, split, shuffle=False, seed=0):
        """Sparse TF-IDF batches of a split for the MLP."""
        return SparseBatches(self.tfidf[1][split], self.labels(split), MLP_BATCH, shuffle, seed=seed)


# ---- run bookkeeping -----------------------------------------------------------------------------
def _run_path(name):
    return config.RUNS_DIR / f"{name}.json"


def load_run(name):
    """Return the saved JSON record for a run name, or None if that run has not been done."""
    p = _run_path(name)
    return json.loads(p.read_text()) if p.exists() else None


def _done(name, needs_checkpoint: bool) -> bool:
    """A run is complete when its results exist (and, for final runs, its checkpoint too)."""
    r = load_run(name)
    if r is None:
        return False
    return r.get("diverged") or not needs_checkpoint or (config.CKPT_DIR / f"{name}.pt").exists()


def save_checkpoint(name: str, model_type: str, model, model_kwargs: dict, cfg: TrainConfig, thr: float):
    """Save trained weights plus everything needed to rebuild the model (see src/evaluate.py)."""
    config.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "model_type": model_type, "model_kwargs": model_kwargs,
                "train_config": cfg.to_dict(), "threshold": thr,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
               config.CKPT_DIR / f"{name}.pt")


def hardware_name(device) -> str:
    """Human-readable name of the device a run trained on (recorded in every run JSON)."""
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    import platform
    return platform.processor() or "CPU"


def _finish_run(name, model_type, model, data: Data, batch_fn, history, cfg: TrainConfig,
                extra: dict, save_preds: bool, model_kwargs: dict | None = None) -> dict:
    """Evaluate a trained model on val/test/held-out, tune the threshold on val, and save results."""
    device = get_device()
    preds, results = {}, {}
    infer_time = None
    for split in EVAL_SPLITS:
        t0 = time.time()
        batches = batch_fn(split)
        y, p, loss = predict(model, batches, device)
        order = getattr(batches, "order", None)
        if order is not None:  # batches were visited shortest-first; restore the original row order
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            y, p = y[inv], p[inv]
        if split == "test":
            infer_time = (time.time() - t0) / len(y) * 1000
        preds[split] = (y, p)
    thr = tune_threshold(*preds["val"])  # threshold chosen on validation data only
    for split, (y, p) in preds.items():
        results[split] = {"default": compute_metrics(y, p, 0.5), "tuned": compute_metrics(y, p, thr)}

    record = {
        "name": name, "model_type": model_type, "seed": cfg.seed, "train_config": cfg.to_dict(),
        "params": count_params(model), "threshold": thr, "history": history, "metrics": results,
        "train_time_sec": history["train_time_sec"], "infer_ms_per_1000": infer_time * 1000,
        "device": str(device), "hardware": hardware_name(device), "quick": data.quick, **extra,
    }
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    _run_path(name).write_text(json.dumps(record, indent=2))

    if save_preds:
        config.PRED_DIR.mkdir(parents=True, exist_ok=True)
        frames = []
        for split, (y, p) in preds.items():
            df = data.splits[split][["category", "rating", "label", "y", "text"]].copy()
            df["split"], df["prob_cg"] = split, p
            df["pred"] = (p >= thr).astype(int)
            frames.append(df)
        pd.concat(frames).to_csv(config.PRED_DIR / f"{name}.csv.gz", index=False)
        if model_kwargs is not None:
            save_checkpoint(name, model_type, model, model_kwargs, cfg, thr)
            data.save_preprocessing()

    t = results["test"]["tuned"]
    h = results["heldout"]["tuned"]
    print(f"[{name}] val_f1={results['val']['tuned']['f1']:.4f} test_f1={t['f1']:.4f} "
          f"heldout_f1={h['f1']:.4f} thr={thr:.2f} train_time={history['train_time_sec']:.0f}s")
    return record


def _epochs(data):
    return 2 if data.quick else EPOCHS


# ---- individual runs -----------------------------------------------------------------------------
def run_cnn(data: Data, optimizer: str, lr: float, seed: int, stage: str,
            save_preds=False, force=False) -> dict:
    """Train one TextCNN (Model 1). Final runs (save_preds=True) also save predictions + checkpoint."""
    name = f"{stage}_cnn_{optimizer}_lr{lr:g}_s{seed}"
    if not force and _done(name, save_preds):
        return load_run(name)
    print(f"\n=== {name} ===")
    set_seed(seed)
    model_kwargs = {"vocab_size": len(data.vocab), "embed_dim": 128, "num_filters": 100,
                    "kernel_sizes": [3, 4, 5], "dropout": 0.5}
    model = TextCNN(**model_kwargs)
    cfg = TrainConfig(optimizer=optimizer, lr=lr, weight_decay=WEIGHT_DECAY[optimizer],
                      epochs=_epochs(data), seed=seed)
    try:
        history = fit(model, data.cnn_batches("train", True, seed), data.cnn_batches("val"), cfg)
    except FloatingPointError as e:  # diverged: record as a failed configuration
        print(f"  diverged: {e}")
        rec = {"name": name, "model_type": f"cnn_{optimizer}", "diverged": True, "train_config": cfg.to_dict(),
               "history": {"best_val_f1": 0.0}}
        config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        _run_path(name).write_text(json.dumps(rec, indent=2))
        return rec
    extra = {"vocab_size": len(data.vocab), "max_len": CNN_MAX_LEN, "truncation_rate": data.truncation_rate}
    return _finish_run(name, f"cnn_{optimizer}", model, data, data.cnn_batches, history, cfg, extra, save_preds,
                       model_kwargs)


def run_mlp(data: Data, hidden_dims, dropout: float, seed: int, stage: str,
            save_preds=False, force=False) -> dict:
    """Train one TF-IDF MLP (Model 2). Final runs (save_preds=True) also save predictions + checkpoint."""
    tag = "-".join(map(str, hidden_dims))
    name = f"{stage}_mlp_h{tag}_d{dropout:g}_s{seed}"
    if not force and _done(name, save_preds):
        return load_run(name)
    print(f"\n=== {name} ===")
    set_seed(seed)
    vec, X = data.tfidf
    model_kwargs = {"input_dim": X["train"].shape[1], "hidden_dims": list(hidden_dims), "dropout": dropout}
    model = TfidfMLP(**model_kwargs)
    cfg = TrainConfig(optimizer="adamw", lr=MLP_LR, weight_decay=1e-2, epochs=_epochs(data), seed=seed)
    history = fit(model, data.mlp_batches("train", True, seed), data.mlp_batches("val"), cfg)
    extra = {"hidden_dims": list(hidden_dims), "dropout": dropout, "tfidf_features": X["train"].shape[1]}
    return _finish_run(name, "mlp", model, data, data.mlp_batches, history, cfg, extra, save_preds,
                       model_kwargs)


DISTILBERT_CKPT = "distilbert-base-uncased"


class DistilBertClassifier(torch.nn.Module):
    """Pretrained DistilBERT (Sanh et al., 2019) with a 2-way classification head on the [CLS] output.
    Input: padded WordPiece ids (pad id 0); the attention mask is derived from the padding."""

    def __init__(self, checkpoint: str = DISTILBERT_CKPT, pretrained: bool = True):
        super().__init__()
        from transformers import AutoConfig, AutoModelForSequenceClassification
        if pretrained:
            self.m = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
        else:  # architecture only; weights come from our saved checkpoint
            self.m = AutoModelForSequenceClassification.from_config(
                AutoConfig.from_pretrained(checkpoint, num_labels=2))

    def forward(self, x):
        """Return (batch, 2) logits; padding tokens (id 0) are masked out of attention."""
        return self.m(input_ids=x, attention_mask=(x != 0).long()).logits


def distilbert_tokenize(texts, max_len: int, tokenizer=None):
    """Convert texts to DistilBERT WordPiece ids (truncated to max_len); returns (ids, tokenizer)."""
    from transformers import AutoTokenizer
    tok = tokenizer or AutoTokenizer.from_pretrained(DISTILBERT_CKPT)
    return tok(list(texts), truncation=True, max_length=max_len)["input_ids"], tok


def run_distilbert(data: Data, seed: int, lr: float = 2e-5, epochs: int = 2, max_len: int = 256,
                   batch_size: int = 16, force=False) -> dict:
    """Model 2: fine-tune pretrained DistilBERT end to end (Week 10 recipe: small head on [CLS],
    AdamW, linear warm-up then linear decay). Uses a GPU automatically if one is available."""
    name = f"final_distilbert_lr{lr:g}_s{seed}"
    if not force and _done(name, True):
        return load_run(name)
    print(f"\n=== {name} ===", flush=True)
    set_seed(seed)
    splits = data.splits
    if data.quick:  # smoke test: a few hundred reviews only
        splits = {k: v.head(160 if k != "train" else 320) for k, v in splits.items()}
    enc, tok = {}, None
    for k, df in splits.items():
        enc[k], tok = distilbert_tokenize(df["text"], max_len, tok)
    trunc = {k: float(np.mean([len(e) >= max_len for e in v])) for k, v in enc.items()}

    def batches(split, shuffle=False):
        """Batches of WordPiece ids for one split (shuffled for training, length-sorted for evaluation)."""
        return SequenceBatches(enc[split], splits[split]["y"].to_numpy(), batch_size if shuffle else 64,
                               shuffle, seed=seed, sort_by_length=not shuffle)

    model = DistilBertClassifier()
    cfg = TrainConfig(optimizer="adamw", lr=lr, weight_decay=1e-2, epochs=1 if data.quick else epochs,
                      patience=0, grad_clip=1.0, warmup_frac=0.1, seed=seed, log_every=10 if data.quick else 100)
    history = fit(model, batches("train", True), batches("val"), cfg)
    extra = {"checkpoint": DISTILBERT_CKPT, "max_len": max_len, "truncation_rate": trunc}
    view = Data(data.quick)
    view.__dict__["splits"] = splits  # predictions are saved against the (possibly subsampled) splits
    rec = _finish_run(name, "distilbert", model, view, batches, history, cfg, extra, save_preds=True)

    # checkpoint: fp16 weights (~130 MB, under the 200 MB limit) + the tokenizer files
    config.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"name": name, "model_type": "distilbert", "model_kwargs": {"checkpoint": DISTILBERT_CKPT},
                "max_len": max_len, "train_config": cfg.to_dict(), "threshold": rec["threshold"],
                "state_dict": {k: v.detach().cpu().half() for k, v in model.state_dict().items()}},
               config.CKPT_DIR / f"{name}.pt")
    tok.save_pretrained(config.CKPT_DIR / "distilbert_tokenizer")
    return rec


# ---- experiment stages ---------------------------------------------------------------------------
def _selection_path():
    return config.RESULTS_DIR / "selection.json"


def _load_selection() -> dict:
    p = _selection_path()
    return json.loads(p.read_text()) if p.exists() else {}


def _save_selection(sel: dict):
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _selection_path().write_text(json.dumps(sel, indent=2))


def search_mlp(data: Data, force=False) -> dict:
    """Choose MLP depth/width/dropout on validation F1 (single seed)."""
    runs = [run_mlp(data, g["hidden_dims"], g["dropout"], config.SEARCH_SEED, "search", force=force)
            for g in MLP_GRID]
    best = max(runs, key=lambda r: r["metrics"]["val"]["tuned"]["f1"])
    sel = _load_selection()
    sel["mlp"] = {"hidden_dims": best["hidden_dims"], "dropout": best["dropout"],
                  "val_f1": best["metrics"]["val"]["tuned"]["f1"],
                  "grid": [{"hidden_dims": r["hidden_dims"], "dropout": r["dropout"],
                            "val_f1": r["metrics"]["val"]["tuned"]["f1"]} for r in runs]}
    _save_selection(sel)
    print(f"\nSelected MLP: {sel['mlp']['hidden_dims']} dropout={sel['mlp']['dropout']}")
    return sel["mlp"]


def search_cnn_lr(data: Data, force=False) -> dict:
    """Equal-budget learning-rate search for AdamW and momentum SGD on TextCNN (validation F1)."""
    sel = _load_selection()
    for opt, grid in CNN_LR_GRID.items():
        runs = [run_cnn(data, opt, lr, config.SEARCH_SEED, "search", force=force) for lr in grid]
        scores = [r["history"]["best_val_f1"] if r.get("diverged") else r["metrics"]["val"]["tuned"]["f1"]
                  for r in runs]
        i = int(np.argmax(scores))
        sel[f"cnn_{opt}"] = {"lr": grid[i], "val_f1": scores[i],
                             "grid": [{"lr": lr, "val_f1": s, "diverged": bool(r.get("diverged"))}
                                      for lr, s, r in zip(grid, scores, runs)]}
        print(f"\nSelected {opt} lr={grid[i]:g} (val F1 {scores[i]:.4f})")
    _save_selection(sel)
    return sel


def final_runs(data: Data, seeds=config.FINAL_SEEDS, force=False) -> list[dict]:
    """Retrain the validation-selected MLP and TextCNN (AdamW and SGD) settings with each final seed.

    Runs the searches first if no selection is saved. Returns the run records."""
    sel = _load_selection()
    if "mlp" not in sel:
        search_mlp(data)
    if "cnn_adamw" not in sel or "cnn_sgd" not in sel:
        search_cnn_lr(data)
    sel = _load_selection()
    out = []
    for seed in seeds:
        out.append(run_mlp(data, sel["mlp"]["hidden_dims"], sel["mlp"]["dropout"], seed, "final",
                           save_preds=True, force=force))
        for opt in ("adamw", "sgd"):
            out.append(run_cnn(data, opt, sel[f"cnn_{opt}"]["lr"], seed, "final", save_preds=True, force=force))
    return out
