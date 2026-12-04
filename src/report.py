"""Aggregate saved runs into tables, figures, error analysis and results/REPORT.md."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from . import config  # noqa: E402

MODEL_NAMES = {"mlp": "Baseline: TF-IDF MLP", "cnn_adamw": "Model 1: TextCNN + AdamW",
               "cnn_sgd": "TextCNN + SGD-momentum (ablation)", "distilbert": "Model 2: DistilBERT (fine-tuned)"}
SHORT = {"mlp": "TF-IDF MLP", "cnn_adamw": "TextCNN-AdamW", "cnn_sgd": "TextCNN-SGD", "distilbert": "DistilBERT"}
ORDER = ["mlp", "cnn_adamw", "cnn_sgd", "distilbert"]
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "false_flag_rate"]
METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
                 "roc_auc": "ROC AUC", "false_flag_rate": "False flag rate"}
LENGTH_ORDER = ["<20 words", "20-49", "50-99", "100+"]
COLORS = {"mlp": "#4C72B0", "cnn_adamw": "#DD8452", "cnn_sgd": "#55A868", "distilbert": "#8172B3"}


def load_runs(stage="final") -> list[dict]:
    """Load the saved run records for one stage (e.g. final), skipping runs that diverged."""
    runs = []
    for p in sorted(config.RUNS_DIR.glob(f"{stage}_*.json")):
        r = json.loads(p.read_text())
        if not r.get("diverged"):
            runs.append(r)
    return runs


def _ms(vals):
    vals = np.asarray(vals, dtype=float)
    return vals.mean(), (vals.std(ddof=1) if len(vals) > 1 else 0.0)


def summary_table(runs) -> pd.DataFrame:
    """Build the per-model table of mean and std of every metric over seeds (results/summary.csv)."""
    rows = []
    for mt in [m for m in ORDER if any(r["model_type"] == m for r in runs)]:
        rs = [r for r in runs if r["model_type"] == mt]
        row = {"model": MODEL_NAMES[mt], "model_type": mt, "seeds": len(rs), "params": rs[0]["params"]}
        for split in ("test", "heldout"):
            for m in METRICS:
                row[f"{split}_{m}_mean"], row[f"{split}_{m}_std"] = _ms(
                    [r["metrics"][split]["tuned"][m] for r in rs])
        row["val_f1_mean"], row["val_f1_std"] = _ms([r["metrics"]["val"]["tuned"]["f1"] for r in rs])
        row["train_time_sec_mean"], row["train_time_sec_std"] = _ms([r["train_time_sec"] for r in rs])
        row["infer_ms_per_1000_mean"], _ = _ms([r["infer_ms_per_1000"] for r in rs])
        row["best_epoch_mean"], _ = _ms([r["history"]["best_epoch"] for r in rs])
        row["threshold_mean"], _ = _ms([r["threshold"] for r in rs])
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(mean, std, pct=True):
    return f"{mean * 100:.2f} ± {std * 100:.2f}" if pct else f"{mean:.1f} ± {std:.1f}"


# ---- figures -----------------------------------------------------------------------------------------
def _savefig(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / name, dpi=150)
    plt.close(fig)
    return f"figures/{name}"


def plot_loss_curves(runs, model_types, fname, title):
    """Plot training and validation loss curves for the given model types and save the figure."""
    present = [m for m in model_types if any(r["model_type"] == m for r in runs)]
    if not present:
        return None
    fig, axes = plt.subplots(1, len(present) + 1, figsize=(5 * (len(present) + 1), 4))
    axes = np.atleast_1d(axes)
    for ax, mt in zip(axes, present):
        for r in [r for r in runs if r["model_type"] == mt]:
            ep = np.arange(1, len(r["history"]["train_loss"]) + 1)
            ax.plot(ep, r["history"]["train_loss"], "-", color=COLORS[mt], alpha=0.8,
                    label=f"train (seed {r['seed']})")
            ax.plot(ep, r["history"]["val_loss"], "--", color=COLORS[mt], alpha=0.5,
                    label=f"val (seed {r['seed']})")
        ax.set(title=MODEL_NAMES[mt], xlabel="epoch", ylabel="loss")
        ax.legend(fontsize=7)
    ax = axes[-1]
    for mt in present:
        for i, r in enumerate([r for r in runs if r["model_type"] == mt]):
            ep = np.arange(1, len(r["history"]["val_f1"]) + 1)
            ax.plot(ep, r["history"]["val_f1"], color=COLORS[mt], alpha=0.8,
                    label=MODEL_NAMES[mt] if i == 0 else None)
    ax.set(title="Validation F1 (threshold 0.5)", xlabel="epoch", ylabel="F1")
    ax.legend(fontsize=8)
    fig.suptitle(title)
    return _savefig(fig, fname)


def plot_lr_search(selection):
    """Plot validation F1 against learning rate for the TextCNN optimiser searches."""
    opts = [o for o in ("cnn_adamw", "cnn_sgd") if o in selection]
    if not opts:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    for o in opts:
        g = selection[o]["grid"]
        ax.plot([x["lr"] for x in g], [x["val_f1"] for x in g], "o-", color=COLORS[o], label=MODEL_NAMES[o])
    ax.set(xscale="log", xlabel="learning rate", ylabel="validation F1",
           title="TextCNN learning-rate search (equal budget: 4 values each)")
    ax.legend()
    return _savefig(fig, "lr_search_cnn.png")


def plot_f1_bars(df):
    """Plot mean in-domain and held-out F1 per model with std error bars."""
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(df))
    for i, (split, lab) in enumerate([("test", "In-domain test (8 categories)"),
                                      ("heldout", "Held-out categories")]):
        ax.bar(x + (i - 0.5) * 0.38, df[f"{split}_f1_mean"], 0.38, yerr=df[f"{split}_f1_std"],
               capsize=3, label=lab, color=["#4C72B0", "#C44E52"][i])
    ax.set_xticks(x, df["model"], rotation=10)
    lo = max(0.0, min(df["test_f1_mean"].min(), df["heldout_f1_mean"].min()) - 0.08)
    ax.set(ylim=(lo, 1.0), ylabel="F1 (CG class)", title="F1 by model: mean ± std over seeds")
    ax.legend()
    return _savefig(fig, "f1_comparison.png")


def plot_confusions(runs):
    """Plot test and held-out confusion matrices for the first seed of each model."""
    seed0 = [r for mt in ORDER for r in runs if r["model_type"] == mt and r["seed"] == min(
        x["seed"] for x in runs if x["model_type"] == mt)]
    if not seed0:
        return None
    fig, axes = plt.subplots(2, len(seed0), figsize=(3.3 * len(seed0), 6.2), squeeze=False)
    for j, r in enumerate(seed0):
        for i, split in enumerate(("test", "heldout")):
            c = r["metrics"][split]["tuned"]["confusion"]
            mat = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
            ax = axes[i, j]
            ax.imshow(mat, cmap="Blues")
            for (a, b), v in np.ndenumerate(mat):
                ax.text(b, a, str(v), ha="center", va="center",
                        color="white" if v > mat.max() / 2 else "black")
            ax.set_xticks([0, 1], ["OR", "CG"])
            ax.set_yticks([0, 1], ["OR", "CG"])
            ax.set(title=f"{MODEL_NAMES[r['model_type']]}\n{split}", xlabel="predicted", ylabel="true")
    return _savefig(fig, "confusion_matrices.png")


def plot_paper_figures(runs, ea):
    """Monochrome figures with readable labels for the full-width group report."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.legend_handler import HandlerTuple

    types = [m for m in ORDER if any(r["model_type"] == m for r in runs)]
    names = {"mlp": "MLP", "cnn_adamw": "CNN AdamW", "cnn_sgd": "CNN SGD", "distilbert": "DistilBERT"}
    with plt.rc_context({"font.size": 10.5, "axes.titlesize": 10.5,
                         "axes.labelsize": 10.5, "xtick.labelsize": 10.5,
                         "ytick.labelsize": 10.5, "legend.fontsize": 10.5}):
        fig, axes = plt.subplots(1, len(types) + 1, figsize=(7.2, 2.35), squeeze=False)
        for ax, mt in zip(axes[0], types):
            for r in sorted((r for r in runs if r["model_type"] == mt), key=lambda r: r["seed"]):
                h = r["history"]
                ep = np.arange(1, len(h["train_loss"]) + 1)
                if h.get("step_loss"):
                    ax.plot(h["step_epoch"], h["step_loss"], color="black", lw=0.9)
                else:
                    ax.plot(ep, h["train_loss"], color="black", lw=0.9)
                ax.plot(ep, h["val_loss"], "--", color="0.45", lw=1.2,
                        marker="o" if mt == "distilbert" else None, ms=3)
            ax.set_title(names[mt])
            ax.set_xlabel("Epoch")
            ax.set_ylim(bottom=0)
            ax.locator_params(axis="y", nbins=3)
            ax.locator_params(axis="x", nbins=3, integer=True)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].set_ylabel("Loss")
        # last panel: validation F1 per epoch (threshold 0.5), one line style per model
        ax = axes[0, -1]
        f1_styles = {"mlp": ("-", "o"), "cnn_adamw": ("--", "s"), "cnn_sgd": ("-.", "^"), "distilbert": (":", "D")}
        for mt in types:
            for i, r in enumerate(r for r in runs if r["model_type"] == mt):
                vf = r["history"]["val_f1"]
                ls, mk = f1_styles[mt]
                ax.plot(np.arange(1, len(vf) + 1), vf, color="black", ls=ls, lw=0.9,
                        marker=mk if mt == "distilbert" else None, ms=3, markerfacecolor="white",
                        label=names[mt] if i == 0 else None)
        ax.set_title("Val. F1")
        ax.set_xlabel("Epoch")
        ax.locator_params(axis="y", nbins=3)
        ax.locator_params(axis="x", nbins=3, integer=True)
        ax.spines[["top", "right"]].set_visible(False)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend([Line2D([], [], color="black"), Line2D([], [], color="0.45", ls="--")] + handles,
                   ["Training loss", "Validation loss"] + [f"{l} (F1)" for l in labels],
                   loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03),
                   fontsize=8, handlelength=2.2, columnspacing=0.9)
        fig.tight_layout(rect=(0, 0, 1, 0.88), pad=0.4, w_pad=0.7)
        config.FIG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(config.FIG_DIR / "paper_curves.png", dpi=200)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), gridspec_kw={"width_ratios": [2.1, 1]})
        cats = ea[types[0]]["category"].sort_values("category")["category"].tolist()
        x = np.arange(len(cats))
        width = 0.8 / len(types)
        hatches = ["", "///", "xx", "..."]
        styles = ["-", "--", "-.", ":"]
        markers = ["o", "s", "^", "D"]
        fills = ["white", "0.85", "white", "0.65"]
        handles = []
        for j, mt in enumerate(types):
            c = ea[mt]["category"].set_index("category").loc[cats]
            axes[0].bar(x + (j - (len(types) - 1) / 2) * width, c["f1"], width,
                        facecolor=fills[j], edgecolor="black", linewidth=0.45, hatch=hatches[j])
            lf = ea[mt]["length"].set_index("length_bucket").reindex(LENGTH_ORDER)
            axes[1].plot(np.arange(len(LENGTH_ORDER)), lf["f1"], color="black", ls=styles[j],
                         marker=markers[j], ms=4, lw=1, markerfacecolor="white")
            handles.append((Patch(facecolor=fills[j], edgecolor="black", hatch=hatches[j]),
                            Line2D([], [], color="black", ls=styles[j], marker=markers[j],
                                   markerfacecolor="white", ms=4)))
        short = {"Books_5": "Books", "Clothing_Shoes_and_Jewelry_5": "Clothes",
                 "Electronics_5": "Electr.", "Home_and_Kitchen_5": "Home",
                 "Kindle_Store_5": "Kindle", "Movies_and_TV_5": "Movies*",
                 "Pet_Supplies_5": "Pets", "Sports_and_Outdoors_5": "Sports",
                 "Tools_and_Home_Improvement_5": "Tools*", "Toys_and_Games_5": "Toys"}
        axes[0].set_xticks(x, [short.get(c, c) for c in cats], rotation=45, ha="right")
        axes[0].set_title("By category (* held out)")
        axes[0].set_ylabel("F1 (CG)")
        axes[1].set_xticks(np.arange(4), ["<20", "20–49", "50–99", "100+"], rotation=30, ha="right")
        axes[1].set_title("By review length")
        axes[1].set_xlabel("Words")
        for ax in axes:
            ax.set_ylim(0.7, 1.01)
            ax.set_yticks([0.7, 0.8, 0.9, 1.0])
            ax.spines[["top", "right"]].set_visible(False)
        fig.legend(handles, [names[m] for m in types], handler_map={tuple: HandlerTuple(ndivide=None)},
                   loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False,
                   handlelength=2.3, columnspacing=0.8)
        fig.tight_layout(rect=(0, 0, 1, 0.88), pad=0.4, w_pad=1)
        fig.savefig(config.FIG_DIR / "paper_errors.png", dpi=200)
        plt.close(fig)


# ---- error analysis -----------------------------------------------------------------------------
def _pred_frame(mt, runs):
    frames = []
    for r in [r for r in runs if r["model_type"] == mt]:
        p = config.PRED_DIR / f"{r['name']}.csv.gz"
        if p.exists():
            d = pd.read_csv(p, keep_default_na=False)
            d["seed"] = r["seed"]
            frames.append(d)
    return pd.concat(frames) if frames else None


def _group_scores(d: pd.DataFrame, key: str) -> pd.DataFrame:
    """Accuracy / F1 per group, averaged over seeds."""
    rows = []
    for (g, seed), part in d.groupby([key, "seed"]):
        rows.append({key: g, "seed": seed, "n": len(part), "accuracy": (part["pred"] == part["y"]).mean(),
                     "f1": f1_score(part["y"], part["pred"], zero_division=0)})
    t = pd.DataFrame(rows).groupby(key).agg(n=("n", "first"), accuracy=("accuracy", "mean"),
                                            f1=("f1", "mean")).reset_index()
    return t


def error_analysis(runs):
    """Break down each model's errors by category, rating and review length.

    Saves the tables and example mistakes to results/ and returns them per model."""
    out = {}
    for mt in [m for m in ORDER if any(r["model_type"] == m for r in runs)]:
        d = _pred_frame(mt, runs)
        if d is None:
            continue
        d = d[d["split"].isin(["test", "heldout"])].copy()
        d["words"] = d["text"].str.split().str.len()
        d["length_bucket"] = pd.cut(d["words"], [0, 20, 50, 100, 10_000], right=False,
                                    labels=LENGTH_ORDER).astype(str)
        d["rating"] = d["rating"].astype(float).astype(int)
        res = {
            "category": _group_scores(d, "category"),
            "rating": _group_scores(d, "rating"),
            "length": _group_scores(d, "length_bucket").set_index("length_bucket")
                      .reindex(LENGTH_ORDER).dropna().reset_index(),
        }
        res["length"]["n"] = res["length"]["n"].astype(int)
        res["category"]["held_out"] = res["category"]["category"].isin(config.HELDOUT_CATEGORIES)
        # most confident mistakes of the first seed
        s0 = d[d["seed"] == d["seed"].min()]
        fp = s0[(s0["y"] == 0) & (s0["pred"] == 1)].nlargest(10, "prob_cg")
        fn = s0[(s0["y"] == 1) & (s0["pred"] == 0)].nsmallest(10, "prob_cg")
        errs = pd.concat([fp.assign(error="false positive (real flagged as CG)"),
                          fn.assign(error="false negative (CG missed)")])
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        errs[["error", "split", "category", "rating", "prob_cg", "text"]].to_csv(
            config.RESULTS_DIR / f"errors_{mt}.csv", index=False)
        for k, t in res.items():
            t.to_csv(config.RESULTS_DIR / f"error_analysis_{mt}_by_{k}.csv", index=False)
        res["examples"] = errs
        out[mt] = res
    return out


def convergence_stats(runs, mt):
    """Summarise convergence for one model type: epochs to reach 99% of best F1, loss oscillation, best epoch."""
    rs = [r for r in runs if r["model_type"] == mt]
    if not rs:
        return None
    ep90, osc, best_ep, final_tl = [], [], [], []
    for r in rs:
        f1 = np.array(r["history"]["val_f1"])
        target = 0.99 * f1.max()
        ep90.append(int(np.argmax(f1 >= target)) + 1)
        vl = np.array(r["history"]["val_loss"])
        osc.append(float(np.abs(np.diff(vl)).mean()) if len(vl) > 1 else 0.0)
        best_ep.append(r["history"]["best_epoch"])
        final_tl.append(r["history"]["train_loss"][r["history"]["best_epoch"] - 1])
    return {"epochs_to_99pct_best_f1": _ms(ep90), "mean_abs_val_loss_change": _ms(osc),
            "best_epoch": _ms(best_ep), "train_loss_at_best": _ms(final_tl)}


# ---- markdown -----------------------------------------------------------------------------------------
def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


def build_report() -> str:
    """Collect the results, tables and figures into results/REPORT.md and return its text."""
    runs = load_runs("final")
    if not runs:
        raise SystemExit("No final runs found. Run `python main.py final` first.")
    selection = json.loads((config.RESULTS_DIR / "selection.json").read_text()) \
        if (config.RESULTS_DIR / "selection.json").exists() else {}
    split_info = json.loads((config.SPLIT_DIR / "split_info.json").read_text())
    df = summary_table(runs)
    df.to_csv(config.RESULTS_DIR / "summary.csv", index=False)

    figs = {
        "loss": plot_loss_curves(runs, ["cnn_adamw", "cnn_sgd"], "loss_curves_cnn_optimizers.png",
                                 "TextCNN: AdamW vs momentum SGD"),
        "loss_other": plot_loss_curves(runs, ["mlp", "distilbert"], "loss_curves_mlp_distilbert.png",
                                       "MLP / DistilBERT training curves"),
        "lr": plot_lr_search(selection),
        "f1": plot_f1_bars(df),
        "cm": plot_confusions(runs),
    }
    ea = error_analysis(runs)
    plot_paper_figures(runs, ea)
    quick = any(r.get("quick") for r in runs)

    L = ["# Detecting Computer-Generated Product Reviews: Results", ""]
    if quick:
        L += ["> **QUICK / SMOKE-TEST RUN** — subsampled data and 2 epochs. Numbers are not meaningful.", ""]
    L += ["ENSF 519 Final Project, Group 9. Client: MapleMarket (hypothetical). Positive class = CG "
          "(computer-generated). Predictions concern review *origin*, not honesty.", ""]

    # data
    s = split_info["splits"]
    dd = split_info["dedup"]
    L += ["## Data", "",
          f"Fake Reviews Dataset (Salminen et al., 2022): {dd['raw_rows']} rows. Duplicate checks removed "
          f"{dd['exact_duplicates_removed']} exact duplicates, {dd['conflicting_label_rows_removed']} rows whose "
          f"text appears with both labels, and {dd['empty_removed']} empty texts "
          f"→ {dd['rows_after_dedup']} reviews.", "",
          f"Held-out categories (test only): {', '.join(split_info['heldout_categories'])}.", "",
          "| split | rows | OR | CG |", "|---|---|---|---|"]
    for k in ("train", "val", "test", "heldout"):
        lc = s[k]["label_counts"]
        L.append(f"| {k} | {s[k]['rows']} | {lc.get('OR', 0)} | {lc.get('CG', 0)} |")
    L += ["", "Train/val/test is a 70/15/15 split of the other eight categories, stratified on "
          "category × label. Thresholds and hyper-parameters were chosen on validation data only.", ""]

    # main results
    L += ["## Main results (threshold tuned on validation, mean ± std over seeds, %)", ""]
    for split, title in (("test", "In-domain test set"), ("heldout", "Held-out categories")):
        t = pd.DataFrame({
            "Model": df["model"], "Seeds": df["seeds"],
            **{METRIC_LABELS[m]: [_fmt(a, b) for a, b in zip(df[f"{split}_{m}_mean"],
                                                                        df[f"{split}_{m}_std"])]
               for m in METRICS}})
        L += [f"### {title}", "", _md_table(t), ""]
    L += ["*False flag rate* = share of genuine (OR) reviews flagged as CG = 1 − specificity; this is the "
          "error that damages customer trust.", ""]
    gap = pd.DataFrame({"Model": df["model"],
                        "Test F1": [f"{v * 100:.2f}" for v in df["test_f1_mean"]],
                        "Held-out F1": [f"{v * 100:.2f}" for v in df["heldout_f1_mean"]],
                        "Gap (pts)": [f"{(a - b) * 100:+.2f}" for a, b in
                                      zip(df["test_f1_mean"], df["heldout_f1_mean"])]})
    L += ["### Generalisation to unfamiliar categories", "", _md_table(gap), ""]
    if figs["f1"]:
        L += [f"![F1 comparison]({figs['f1']})", ""]

    cost = pd.DataFrame({"Model": df["model"], "Trainable params": [f"{p:,}" for p in df["params"]],
                         "Train time (s)": [_fmt(a, b, pct=False) for a, b in
                                            zip(df["train_time_sec_mean"], df["train_time_sec_std"])],
                         "Best epoch": [f"{v:.1f}" for v in df["best_epoch_mean"]],
                         "Inference (ms / 1000 reviews)": [f"{v:.0f}" for v in df["infer_ms_per_1000_mean"]]})
    dev = runs[0]["device"]
    L += ["## Compute cost", "", f"Device: `{dev}`.", "", _md_table(cost), ""]

    # optimiser comparison
    L += ["## Optimiser comparison on TextCNN (AdamW vs momentum SGD)", "",
          "Each optimiser received the same learning-rate search budget (4 values, seed 0, validation F1).", ""]
    for o in ("cnn_adamw", "cnn_sgd"):
        if o in selection:
            g = ", ".join(f"{x['lr']:g} → {x['val_f1'] * 100:.2f}{' (diverged)' if x['diverged'] else ''}"
                          for x in selection[o]["grid"])
            L.append(f"- **{MODEL_NAMES[o]}**: {g}. Selected lr = {selection[o]['lr']:g}.")
    L.append("")
    conv = {o: convergence_stats(runs, o) for o in ("cnn_adamw", "cnn_sgd")}
    if all(conv.values()):
        L += ["| | AdamW | SGD-momentum |", "|---|---|---|"]
        labels = {"epochs_to_99pct_best_f1": "Epochs to reach 99% of best val F1",
                  "best_epoch": "Best epoch (early-stopping checkpoint)",
                  "train_loss_at_best": "Train loss at best epoch",
                  "mean_abs_val_loss_change": "Mean abs. change in val loss per epoch (lower = smoother)"}
        for k, lab in labels.items():
            a, b = conv["cnn_adamw"][k], conv["cnn_sgd"][k]
            L.append(f"| {lab} | {a[0]:.3f} ± {a[1]:.3f} | {b[0]:.3f} ± {b[1]:.3f} |")
        L.append("")
    for k in ("lr", "loss"):
        if figs[k]:
            L += [f"![{k}]({figs[k]})", ""]
    if figs["loss_other"]:
        L += [f"![MLP curves]({figs['loss_other']})", ""]

    if "mlp" in selection:
        L += ["## MLP architecture search (validation F1, seed 0)", "", "| hidden layers | dropout | val F1 |",
              "|---|---|---|"]
        for g in selection["mlp"]["grid"]:
            L.append(f"| {g['hidden_dims']} | {g['dropout']} | {g['val_f1'] * 100:.2f} |")
        L += ["", f"Selected: {selection['mlp']['hidden_dims']}, dropout {selection['mlp']['dropout']}.", ""]

    # error analysis
    L += ["## Error analysis (test + held-out, averaged over seeds)", ""]
    for mt, res in ea.items():
        L += [f"### {MODEL_NAMES[mt]}", ""]
        c = res["category"].copy()
        c["category"] = c.apply(lambda r: f"{r['category']}{' (held out)' if r['held_out'] else ''}", axis=1)
        c = c.drop(columns="held_out").sort_values("f1")
        for col in ("accuracy", "f1"):
            c[col] = (c[col] * 100).map("{:.2f}".format)
        L += ["**By category**", "", _md_table(c), ""]
        for k, lab in (("length", "review length"), ("rating", "star rating")):
            t = res[k].copy()
            for col in ("accuracy", "f1"):
                t[col] = (t[col] * 100).map("{:.2f}".format)
            L += [f"**By {lab}**", "", _md_table(t), ""]
        L += [f"Most confident mistakes: `results/errors_{mt}.csv`.", ""]
    if figs["cm"]:
        L += [f"![Confusion matrices]({figs['cm']})", ""]

    cnn_run = next((r for r in runs if "truncation_rate" in r), None)
    if cnn_run:
        L += ["## Truncation", "", f"Share of reviews longer than the TextCNN limit ({cnn_run['max_len']} "
              "tokens): " + ", ".join(f"{k} {v * 100:.2f}%" for k, v in cnn_run["truncation_rate"].items()) + ".",
              ""]

    L += ["## Limitations", "",
          "- CG reviews in this dataset come from GPT-2; models may learn GPT-2-specific artefacts. Results "
          "do not establish reliability on newer generators or on human-written fraud.",
          "- The MLP sees TF-IDF features only, so word order beyond bigrams is discarded.",
          "- Labels describe review origin, not honesty; flagged reviews should go to human moderators.", ""]

    contributions = config.ROOT / "paper" / "contribution_statement.md"
    if contributions.exists():
        L += [contributions.read_text(encoding="utf-8").strip(), ""]

    md = "\n".join(L)
    (config.RESULTS_DIR / "REPORT.md").write_text(md, encoding="utf-8")
    print(f"Wrote {config.RESULTS_DIR / 'REPORT.md'}")
    return md
