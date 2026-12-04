"""Post-hoc checks of the reported results (no training): `python main.py audit`.

1. TextCNN padding. The final runs scored TextCNN in batches of 64 in data order, padded to the
   longest review in each batch. TextCNN max-pools over every position, padding included, so a
   review's score can depend on the other reviews in its batch. This re-scores every TextCNN
   checkpoint with each review on its own (batch size 1: only the minimum padding to 5 tokens) and
   re-tunes the threshold on validation data scored the same way.
2. Near-duplicates across splits. Exact de-duplication runs before splitting; this looks for reviews
   that match after removing case and punctuation, and test / held-out reviews whose first 20
   normalised words match a training review, then recomputes every final run's F1 without them.

Writes results/audit_padding.csv, results/audit_neardup.csv and results/audit_summary.json.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from . import config
from .data import load_splits
from .evaluate import load_model, load_vocab
from .metrics import compute_metrics, tune_threshold
from .text import SequenceBatches
from .train import get_device, predict

EVAL_BATCH = 64  # batch size used when the final runs were scored (src/experiments.py, CNN_BATCH)


def padding_audit(splits) -> pd.DataFrame:
    """Re-score each TextCNN checkpoint one review at a time (no padding) and compare with batched scoring.

    Returns one row per checkpoint with F1 batched vs unpadded, the prediction flip rate and probability changes."""
    vocab, max_len = load_vocab()
    seqs = {s: [vocab.encode(t, max_len) for t in splits[s]["text"]] for s in ("val", "test", "heldout")}
    device = get_device()
    rows = []
    for path in sorted(config.CKPT_DIR.glob("final_cnn_*.pt")):
        model, ckpt = load_model(path)
        model.to(device)
        p = {}
        for s in seqs:
            y = splits[s]["y"].to_numpy()
            p[s] = {bs: predict(model, SequenceBatches(seqs[s], y, bs, False), device)[1] for bs in (EVAL_BATCH, 1)}
        thr_single = tune_threshold(splits["val"]["y"], p["val"][1])
        row = {"run": path.stem, "model_type": ckpt["model_type"], "threshold": ckpt["threshold"],
               "threshold_unpadded": thr_single}
        for s in ("test", "heldout"):
            y = splits[s]["y"].to_numpy()
            batched, single = p[s][EVAL_BATCH], p[s][1]
            row[f"{s}_f1_batched"] = compute_metrics(y, batched, ckpt["threshold"])["f1"]
            row[f"{s}_f1_unpadded"] = compute_metrics(y, single, thr_single)["f1"]
            row[f"{s}_flip_rate"] = float(((batched >= ckpt["threshold"]) != (single >= ckpt["threshold"])).mean())
            row[f"{s}_mean_abs_prob_change"] = float(np.abs(batched - single).mean())
            row[f"{s}_max_abs_prob_change"] = float(np.abs(batched - single).max())
        rows.append(row)
        print(f"{path.stem}: test F1 {row['test_f1_batched']:.4f} -> {row['test_f1_unpadded']:.4f}, "
              f"held-out F1 {row['heldout_f1_batched']:.4f} -> {row['heldout_f1_unpadded']:.4f}")
    return pd.DataFrame(rows)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def neardup_audit(splits) -> tuple[pd.DataFrame, dict]:
    """Find near-duplicate reviews shared across splits and measure their effect on F1.

    Returns per-run F1 with and without the flagged test/held-out reviews, and a summary of the groups found."""
    for d in splits.values():
        d["norm"] = d["text"].map(_norm)
        d["pre20"] = d["norm"].map(lambda t: " ".join(t.split()[:20]) if len(t.split()) >= 20 else None)
    allrows = pd.concat([d.assign(split=s) for s, d in splits.items()])
    groups = allrows.groupby("norm")["split"].agg(lambda x: sorted(set(x)))
    cross = groups[groups.map(len) > 1]
    train_norm, train_pre = set(splits["train"]["norm"]), set(splits["train"]["pre20"].dropna())
    flags = {s: (splits[s]["norm"].isin(train_norm) | splits[s]["pre20"].isin(train_pre)).to_numpy()
             for s in ("test", "heldout")}
    summary = {"cross_split_groups": [list(v) for v in cross.values],
               "flagged": {s: int(f.sum()) for s, f in flags.items()}}
    rows = []
    for p in sorted(config.PRED_DIR.glob("final_*.csv.gz")):
        df = pd.read_csv(p)
        row = {"run": p.name.removesuffix(".csv.gz")}
        for s in ("test", "heldout"):
            d, keep = df[df.split == s], ~flags[s]
            row[f"{s}_f1"] = f1_score(d.y, d.pred)
            row[f"{s}_f1_without_flagged"] = f1_score(d.y[keep], d.pred[keep])
        rows.append(row)
    print(f"near-duplicate groups across splits: {[list(v) for v in cross.values]}; flagged {summary['flagged']}")
    return pd.DataFrame(rows), summary


def run_audit():
    """Run both audits and save results/audit_padding.csv, audit_neardup.csv and audit_summary.json."""
    splits = load_splits()
    pad = padding_audit(splits)
    nd, nd_summary = neardup_audit(splits)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pad.to_csv(config.RESULTS_DIR / "audit_padding.csv", index=False)
    nd.to_csv(config.RESULTS_DIR / "audit_neardup.csv", index=False)
    (config.RESULTS_DIR / "audit_summary.json").write_text(json.dumps({"neardup": nd_summary}, indent=2))
    print(f"Wrote audit_padding.csv, audit_neardup.csv and audit_summary.json to {config.RESULTS_DIR}")
