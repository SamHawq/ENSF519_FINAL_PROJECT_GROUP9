"""Build the group report PDF from the saved results.

    python paper/build_paper.py          # -> paper/report.html and submission/group/ENSF519_Group9_Report.pdf

The main metric tables are filled in from results/ (summary.csv, run JSONs, predictions).
Narrative interpretations and audit observations are maintained in the template. Placeholders in report_template.html look like {{key}}; a model
that has not been run yet shows "n/a".
"""
from __future__ import annotations

import json
import re
from html import escape
import subprocess
import shutil
import tempfile
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.report import convergence_stats, load_runs  # noqa: E402

PAPER = ROOT / "paper"
KEYS = {"mlp": "mlp", "cnn_adamw": "cnn", "cnn_sgd": "sgd", "distilbert": "db"}
EDGE = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"]


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def oracle_heldout_f1(run_name):
    """Diagnostic only: best possible held-out F1 if the threshold were re-tuned on held-out data."""
    p = config.PRED_DIR / f"{run_name}.csv.gz"
    if not p.exists():
        return np.nan
    d = pd.read_csv(p, usecols=["split", "y", "prob_cg"])
    d = d[d.split == "heldout"]
    return max(f1_score(d.y, d.prob_cg >= t) for t in np.arange(0.02, 0.99, 0.01))


def collect() -> dict:
    v = {}
    contribution_source = PAPER / "contribution_statement.md"
    contribution_parts = []
    for paragraph in contribution_source.read_text(encoding="utf-8").strip().split("\n\n"):
        if paragraph.startswith("## "):
            contribution_parts.append(f"<h2>{escape(paragraph[3:])}</h2>")
        else:
            paragraph = escape(paragraph)
            paragraph = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", paragraph)
            paragraph = re.sub(r"`([^`]+)`", r"<code>\1</code>", paragraph)
            contribution_parts.append(f'<p class="ni">{paragraph}</p>')
    v["contribution_statement"] = "\n".join(contribution_parts)
    runs = load_runs("final")
    summ = pd.read_csv(config.RESULTS_DIR / "summary.csv").set_index("model_type")
    info = json.loads((config.SPLIT_DIR / "split_info.json").read_text())
    sel = json.loads((config.RESULTS_DIR / "selection.json").read_text())

    s = info["splits"]
    v.update(raw=f"{info['dedup']['raw_rows']:,}", dups=info["dedup"]["exact_duplicates_removed"],
             clean=f"{info['dedup']['rows_after_dedup']:,}")
    for k in ("train", "val", "test", "heldout"):
        v[f"n_{k}"] = f"{s[k]['rows']:,}"
        v[f"or_{k}"] = f"{s[k]['label_counts'].get('OR', 0):,}"
        v[f"cg_{k}"] = f"{s[k]['label_counts'].get('CG', 0):,}"

    for mt, k in KEYS.items():
        if mt not in summ.index:
            continue
        r = summ.loc[mt]
        rs = [x for x in runs if x["model_type"] == mt]
        v[f"{k}_seeds"] = int(r["seeds"])
        v[f"{k}_params"] = f"{r['params'] / 1e6:.2f}M"
        v[f"{k}_train"] = f"{r['train_time_sec_mean'] / 60:.1f}"
        v[f"{k}_infer"] = f"{r['infer_ms_per_1000_mean'] / 1000:.2f}"
        v[f"{k}_epoch"] = f"{r['best_epoch_mean']:.1f}"
        for split, sk in (("test", "test"), ("heldout", "ho")):
            sd = r[f"{split}_f1_std"]
            v[f"{k}_{sk}_f1"] = f"{pct(r[f'{split}_f1_mean'], 2)}" + (f"&nbsp;±&nbsp;{pct(sd, 2)}" if r["seeds"] > 1 else "")
            v[f"{k}_{sk}_f1m"] = pct(r[f"{split}_f1_mean"])
            for m, mk in (("precision", "p"), ("recall", "r"), ("false_flag_rate", "ffr"), ("roc_auc", "auc"),
                          ("accuracy", "acc")):
                v[f"{k}_{sk}_{mk}"] = pct(r[f"{split}_{m}_mean"])
        v[f"{k}_gap"] = f"{100 * (r['test_f1_mean'] - r['heldout_f1_mean']):.1f}"
        oracle = np.nanmean([oracle_heldout_f1(x["name"]) for x in rs])
        v[f"{k}_oracle"] = pct(oracle)
        gap = r["test_f1_mean"] - r["heldout_f1_mean"]
        if gap > 0.005:  # share of the in-domain -> held-out F1 gap that re-tuning the threshold recovers
            v[f"{k}_recover"] = f"{100 * (oracle - r['heldout_f1_mean']) / gap:.0f}"
        ea = config.RESULTS_DIR / f"error_analysis_{mt}_by_category.csv"
        if ea.exists():
            c = pd.read_csv(ea).set_index("category")
            v[f"{k}_movies"] = pct(c.loc["Movies_and_TV_5", "f1"])
            v[f"{k}_tools"] = pct(c.loc["Tools_and_Home_Improvement_5", "f1"])
            ln = pd.read_csv(config.RESULTS_DIR / f"error_analysis_{mt}_by_length.csv").set_index("length_bucket")
            v[f"{k}_short"] = pct(ln.loc["<20 words", "f1"])
            v[f"{k}_long"] = pct(ln.loc["50-99", "f1"])
        if rs and "truncation_rate" in rs[0]:
            v[f"{k}_trunc"] = pct(rs[0]["truncation_rate"]["test"])

    for o, k in (("cnn_adamw", "cnn"), ("cnn_sgd", "sgd")):
        cs = convergence_stats(runs, o)
        if cs:
            v[f"{k}_ep99"] = f"{cs['epochs_to_99pct_best_f1'][0]:.1f}"
            v[f"{k}_osc"] = f"{cs['mean_abs_val_loss_change'][0]:.3f}"
        g = sel[o]["grid"]
        v[f"{k}_lrgrid"] = ", ".join(f"{x['lr']:g}: {pct(x['val_f1'])}" for x in g)
        v[f"{k}_lr"] = f"{sel[o]['lr']:g}"
    v["mlp_grid"] = "; ".join(f"{x['hidden_dims']}, p={x['dropout']}: {pct(x['val_f1'])}" for x in sel["mlp"]["grid"])
    v["mlp_dims"] = "–".join(str(d) for d in sel["mlp"]["hidden_dims"])
    v["mlp_drop"] = sel["mlp"]["dropout"]
    ffr = [float(v[f"{k}_ho_ffr"]) for k in KEYS.values() if f"{k}_ho_ffr" in v]
    v["ho_ffr_range"] = f"{min(ffr):.1f}–{max(ffr):.1f}"
    if "distilbert" in summ.index and "cnn_adamw" in summ.index:
        v["db_slow"] = f"{summ.loc['distilbert', 'infer_ms_per_1000_mean'] / summ.loc['cnn_adamw', 'infer_ms_per_1000_mean']:.0f}"
    hw = sorted({x.get("hardware", x.get("device", "?")) for x in runs})
    if len(hw) != 1:
        print("WARNING: final runs were trained on different hardware:", hw)
    v["hw"] = " / ".join(hw)
    v["hw_short"] = "GPU" if all(x.get("device") == "cuda" for x in runs) else "CPU"
    return v


def results_rows(v) -> str:
    rows = []
    for mt, k in KEYS.items():
        name = {"mlp": "TF-IDF MLP baseline", "cnn": "TextCNN + AdamW",
                "sgd": "TextCNN + SGD", "db": "DistilBERT"}[k]
        if f"{k}_test_f1" not in v:
            rows.append(f"<tr><td>{name}</td><td colspan=5 class=c><i>pending</i></td></tr>")
            continue
        cells = [v[f"{k}_params"], v[f"{k}_train"], v[f"{k}_infer"],
                 v[f"{k}_test_f1"], v[f"{k}_ho_f1"]]
        rows.append(f"<tr><td>{name}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(rows)


def build():
    v = collect()
    v["results_rows"] = results_rows(v)
    html = (PAPER / "report_template.html").read_text(encoding="utf-8")
    missing = sorted(set(re.findall(r"{{(\w+)}}", html)) - set(v))
    html = re.sub(r"{{(\w+)}}", lambda m: str(v.get(m.group(1), "n/a")), html)
    out = PAPER / "report.html"
    out.write_text(html, encoding="utf-8")
    pdf = ROOT / "submission" / "group" / "ENSF519_Group9_Report.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    exe = next((e for e in EDGE if Path(e).exists()), None)
    exe = exe or next((p for name in ("google-chrome", "chromium", "chromium-browser")
                       if (p := shutil.which(name))), None)
    if exe:
        pdf.unlink(missing_ok=True)
        with tempfile.TemporaryDirectory(prefix="ensf519_paper_browser_") as profile:
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                            f"--user-data-dir={profile}", f"--print-to-pdf={pdf}",
                            out.resolve().as_uri()], check=True, capture_output=True, timeout=60)
        for _ in range(60):  # the browser can return before the file is written
            if pdf.exists() and pdf.stat().st_size > 0:
                break
            time.sleep(1)
        print(f"Wrote {pdf}")
    else:
        print(f"Wrote {out} (open it in a browser and print to PDF)")
    if missing:
        print("not yet available (shown as n/a):", ", ".join(missing))


if __name__ == "__main__":
    build()
