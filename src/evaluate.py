"""Re-evaluate saved checkpoints on the test and held-out sets without retraining.

Each checkpoint stores its weights, constructor arguments and the decision threshold chosen on
validation data. The TextCNN vocabulary and the MLP's TF-IDF vectoriser are loaded from
checkpoints/vocab.json and checkpoints/tfidf_vectorizer.joblib, so this reproduces the main results
table from the saved models alone.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import torch

from . import config
from .data import load_splits
from .metrics import compute_metrics
from .models import TextCNN, TfidfMLP
from .text import SequenceBatches, SparseBatches, Vocab
from .train import get_device, predict

SPLITS = ("test", "heldout")


def load_vocab() -> tuple[Vocab, int]:
    """Load the saved TextCNN vocabulary and its maximum sequence length from checkpoints/vocab.json."""
    saved = json.loads((config.CKPT_DIR / "vocab.json").read_text())
    vocab = Vocab()
    vocab.itos = saved["itos"]
    vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
    return vocab, saved["max_len"]


def load_model(path) -> tuple[torch.nn.Module, dict]:
    """Rebuild a model from a saved checkpoint file; returns (model, checkpoint dict)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["model_type"] == "distilbert":
        from .experiments import DistilBertClassifier
        model = DistilBertClassifier(ckpt["model_kwargs"]["checkpoint"], pretrained=False)
        model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    else:
        cls = TfidfMLP if ckpt["model_type"] == "mlp" else TextCNN
        model = cls(**ckpt["model_kwargs"])
        model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def evaluate_checkpoints() -> pd.DataFrame:
    """Re-score every final checkpoint on the test and held-out sets without training.

    Uses each checkpoint's validation-chosen threshold, prints mean +/- std per model and saves results/checkpoint_eval.csv."""
    paths = sorted(config.CKPT_DIR.glob("final_*.pt"))
    if not paths:
        raise SystemExit(f"No checkpoints in {config.CKPT_DIR}. Run `python main.py final` first.")
    splits = load_splits()
    device = get_device()
    inputs = {}  # built lazily, once per model family

    rows = []
    for path in paths:
        model, ckpt = load_model(path)
        model.to(device)
        mt = ckpt["model_type"]
        family = mt if mt in ("mlp", "distilbert") else "cnn"
        if family not in inputs:
            if family == "distilbert":
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(config.CKPT_DIR / "distilbert_tokenizer")
                inputs[family] = {s: SequenceBatches(tok(list(splits[s]["text"]), truncation=True,
                                                         max_length=ckpt["max_len"])["input_ids"],
                                                     splits[s]["y"], 64, False, sort_by_length=True)
                                  for s in SPLITS}
            elif family == "mlp":
                vec = joblib.load(config.CKPT_DIR / "tfidf_vectorizer.joblib")
                inputs[family] = {s: SparseBatches(vec.transform(splits[s]["text"]), splits[s]["y"], 256, False)
                                  for s in SPLITS}
            else:
                vocab, max_len = load_vocab()
                inputs[family] = {s: SequenceBatches([vocab.encode(t, max_len) for t in splits[s]["text"]],
                                                     splits[s]["y"], 64, False) for s in SPLITS}
        row = {"checkpoint": path.name, "model_type": mt, "seed": ckpt["train_config"]["seed"],
               "threshold": ckpt["threshold"]}
        for s in SPLITS:
            y, p, _ = predict(model, inputs[family][s], device)  # order irrelevant: y comes with p
            m = compute_metrics(y, p, ckpt["threshold"])
            for k in ("accuracy", "precision", "recall", "f1"):
                row[f"{s}_{k}"] = m[k]
        rows.append(row)
        print(f"{path.name}: test F1 {row['test_f1']:.4f}  held-out F1 {row['heldout_f1']:.4f}")

    df = pd.DataFrame(rows)
    agg = df.groupby("model_type").agg(
        seeds=("seed", "count"),
        **{f"{s}_{k}": (f"{s}_{k}", lambda v: f"{np.mean(v) * 100:.2f} +/- {np.std(v, ddof=1) * 100:.2f}"
                        if len(v) > 1 else f"{np.mean(v) * 100:.2f}")
           for s in SPLITS for k in ("accuracy", "f1")})
    print("\nMean +/- std over seeds (%):")
    print(agg.to_string())
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS_DIR / "checkpoint_eval.csv", index=False)
    return df
