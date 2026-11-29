"""Experiment runners: hyper-parameter search, optimiser comparison and final multi-seed runs.

Every run is saved to results/runs/<name>.json (and final runs also save per-review predictions),
so interrupted pipelines resume where they left off unless --force is given.
"""
from __future__ import annotations

import json
import time
from functools import cached_property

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
        s = load_splits()
        if self.quick:  # small stratified-ish subsample for smoke tests
            s = {k: v.sample(n=min(len(v), 3000 if k == "train" else 800), random_state=0)
                 .reset_index(drop=True) for k, v in s.items()}
        return s

    def labels(self, split):
        return self.splits[split]["y"].to_numpy()

    @cached_property
    def vocab(self) -> Vocab:
        return Vocab(min_freq=2, max_size=30000).build(self.splits["train"]["text"])

    @cached_property
    def sequences(self) -> dict[str, list[list[int]]]:
        return {k: [self.vocab.encode(t, CNN_MAX_LEN) for t in df["text"]] for k, df in self.splits.items()}

    @cached_property
    def truncation_rate(self) -> dict[str, float]:
        return {k: float(np.mean([len(tokenize(t)) > CNN_MAX_LEN for t in df["text"]]))
                for k, df in self.splits.items()}

    @cached_property
    def tfidf(self):
        vec = build_tfidf(max_features=20000)
        X = {"train": vec.fit_transform(self.splits["train"]["text"])}  # fit on training data only
        for k in EVAL_SPLITS:
            X[k] = vec.transform(self.splits[k]["text"])
        return vec, X

    # batch iterables ---------------------------------------------------------------------------
    def cnn_batches(self, split, shuffle=False, seed=0):
        return SequenceBatches(self.sequences[split], self.labels(split), CNN_BATCH, shuffle, seed=seed)

    def mlp_batches(self, split, shuffle=False, seed=0):
        return SparseBatches(self.tfidf[1][split], self.labels(split), MLP_BATCH, shuffle, seed=seed)


# ---- run bookkeeping -----------------------------------------------------------------------------
def _run_path(name):
    return config.RUNS_DIR / f"{name}.json"


def load_run(name):
    p = _run_path(name)
    return json.loads(p.read_text()) if p.exists() else None


def _finish_run(name, model_type, model, data: Data, batch_fn, history, cfg: TrainConfig,
                extra: dict, save_preds: bool) -> dict:
    device = get_device()
    preds, results = {}, {}
    infer_time = None
    for split in EVAL_SPLITS:
        t0 = time.time()
        y, p, loss = predict(model, batch_fn(split), device)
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
        "device": str(device), "quick": data.quick, **extra,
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
    name = f"{stage}_cnn_{optimizer}_lr{lr:g}_s{seed}"
    if not force and (r := load_run(name)):
        return r
    print(f"\n=== {name} ===")
    set_seed(seed)
    model = TextCNN(len(data.vocab), embed_dim=128, num_filters=100, kernel_sizes=(3, 4, 5), dropout=0.5)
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
    return _finish_run(name, f"cnn_{optimizer}", model, data, data.cnn_batches, history, cfg, extra, save_preds)


def run_mlp(data: Data, hidden_dims, dropout: float, seed: int, stage: str,
            save_preds=False, force=False) -> dict:
    tag = "-".join(map(str, hidden_dims))
    name = f"{stage}_mlp_h{tag}_d{dropout:g}_s{seed}"
    if not force and (r := load_run(name)):
        return r
    print(f"\n=== {name} ===")
    set_seed(seed)
    vec, X = data.tfidf
    model = TfidfMLP(X["train"].shape[1], hidden_dims=hidden_dims, dropout=dropout)
    cfg = TrainConfig(optimizer="adamw", lr=MLP_LR, weight_decay=1e-2, epochs=_epochs(data), seed=seed)
    history = fit(model, data.mlp_batches("train", True, seed), data.mlp_batches("val"), cfg)
    extra = {"hidden_dims": list(hidden_dims), "dropout": dropout, "tfidf_features": X["train"].shape[1]}
    return _finish_run(name, "mlp", model, data, data.mlp_batches, history, cfg, extra, save_preds)


def run_distilbert(data: Data, seed: int, lr: float = 2e-5, epochs: int = 3, max_len: int = 256,
                   batch_size: int = 16, force=False) -> dict:
    """Optional pretrained-transformer baseline (Sanh et al., 2019). Needs `pip install transformers`
    and realistically a GPU: fine-tuning on CPU takes many hours."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    name = f"final_distilbert_lr{lr:g}_s{seed}"
    if not force and (r := load_run(name)):
        return r
    print(f"\n=== {name} ===")
    set_seed(seed)
    ckpt = "distilbert-base-uncased"
    tok = AutoTokenizer.from_pretrained(ckpt)

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = AutoModelForSequenceClassification.from_pretrained(ckpt, num_labels=2)

        def forward(self, x):  # x: (B, 2, L) = stacked input_ids / attention_mask
            return self.m(input_ids=x[:, 0], attention_mask=x[:, 1]).logits

    enc = {k: tok(list(df["text"]), truncation=True, max_length=max_len)["input_ids"]
           for k, df in data.splits.items()}

    class Batches:
        def __init__(self, split, shuffle):
            self.split, self.shuffle = split, shuffle
            self.rng = np.random.default_rng(seed)

        def __len__(self):
            return (len(enc[self.split]) + batch_size - 1) // batch_size

        def __iter__(self):
            ids, y = enc[self.split], data.labels(self.split)
            order = self.rng.permutation(len(ids)) if self.shuffle else np.arange(len(ids))
            for s in range(0, len(order), batch_size):
                b = order[s:s + batch_size]
                L = max(len(ids[i]) for i in b)
                x = torch.zeros((len(b), 2, L), dtype=torch.long)
                for r, i in enumerate(b):
                    x[r, 0, :len(ids[i])] = torch.tensor(ids[i])
                    x[r, 1, :len(ids[i])] = 1
                yield x, torch.as_tensor(y[b], dtype=torch.long)

    model = Wrapper()
    cfg = TrainConfig(optimizer="adamw", lr=lr, weight_decay=1e-2, epochs=1 if data.quick else epochs,
                      patience=0, grad_clip=1.0, warmup_frac=0.1, seed=seed)
    history = fit(model, Batches("train", True), Batches("val", False), cfg)
    extra = {"checkpoint": ckpt, "max_len": max_len}
    return _finish_run(name, "distilbert", model, data, lambda s: Batches(s, False), history, cfg,
                       extra, save_preds=True)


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
