"""Build the group report PDF from the saved results.

    python paper/build_paper.py          # -> paper/report.html and paper/ENSF519_Group9_Report.pdf
    python paper/build_paper.py --keys   # list every {{name}} that can be used in report.md

The text lives in paper/report.md (Markdown) and the layout in paper/report_style.css. Numbers are
written as {{name}} placeholders and filled in from results/ (summary.csv, run JSONs, predictions), so
the report cannot drift from the code; a model that has not been run yet shows "n/a".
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
# fallback install locations, used only if no browser is set in $REPORT_BROWSER or found on PATH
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
    audit_keys(v)
    return v


def audit_keys(v: dict) -> None:
    """Numbers from `python main.py audit` (padding and near-duplicate checks), if it has been run."""
    pad_csv, nd_csv = config.RESULTS_DIR / "audit_padding.csv", config.RESULTS_DIR / "audit_neardup.csv"
    if pad_csv.exists():
        pad = pd.read_csv(pad_csv)
        for mt, k in (("cnn_adamw", "cnn"), ("cnn_sgd", "sgd")):
            p = pad[pad.model_type == mt]
            for s, sk in (("test", "test"), ("heldout", "ho")):
                v[f"{k}_{sk}_f1_unpad"] = pct(p[f"{s}_f1_unpadded"].mean())
                v[f"{k}_{sk}_flip"] = pct(p[f"{s}_flip_rate"].mean())
        # Range over the per-optimizer means, so it matches the figures listed in the appendix.
        flips = pad.groupby("model_type")[["test_flip_rate", "heldout_flip_rate"]].mean().to_numpy()
        v["pad_flip_range"] = f"{pct(flips.min())}–{pct(flips.max())}"
    if nd_csv.exists():
        nd = pd.read_csv(nd_csv)
        summ = json.loads((config.RESULTS_DIR / "audit_summary.json").read_text())["neardup"]
        v["nd_groups"] = len(summ["cross_split_groups"])
        v["nd_test"] = summ["flagged"]["test"]
        v["nd_heldout"] = summ["flagged"]["heldout"]
        change = 100 * (nd["test_f1_without_flagged"] - nd["test_f1"])
        v["nd_change_max"] = f"{change.abs().max():.2f}"


def results_rows(v) -> str:
    rows = []
    for mt, k in KEYS.items():
        name = {"mlp": "Baseline: TF-IDF MLP", "cnn": "<b>Model 1: TextCNN</b> (AdamW)",
                "sgd": "&nbsp;&nbsp;ablation: TextCNN, SGD", "db": "<b>Model 2: DistilBERT</b>"}[k]
        if f"{k}_test_f1" not in v:
            rows.append(f"<tr><td>{name}</td><td colspan=11 class=c><i>pending</i></td></tr>")
            continue
        cells = [v[f"{k}_params"], v[f"{k}_train"], v[f"{k}_infer"], v[f"{k}_test_f1"], v[f"{k}_test_p"],
                 v[f"{k}_test_r"], v[f"{k}_test_ffr"], v[f"{k}_ho_f1"], v[f"{k}_ho_p"], v[f"{k}_ho_r"],
                 v[f"{k}_ho_ffr"]]
        rows.append(f"<tr><td>{name}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(rows)


def results_table(v, caption_html: str) -> str:
    return (f'<table><thead><tr><th></th><th colspan=3 class="grp">Cost ({v.get("hw_short", "")})</th>'
            '<th colspan=4 class="grp">In-domain test (8 categories)</th>'
            '<th colspan=4 class="grp">Held-out categories (unseen)</th></tr>'
            '<tr><th>Model</th><th>Params</th><th>Train min</th><th>s / 1k rev.</th><th>F1</th><th>Prec.</th>'
            '<th>Recall</th><th>False flag</th><th>F1</th><th>Prec.</th><th>Recall</th><th>False flag</th></tr>'
            f'</thead><tbody>{results_rows(v)}</tbody></table>\n<div class="tcap">{caption_html}</div>')


# ---------------------------------------------------------------------------------------------------
# paper/report.md -> HTML.  See the comment at the top of report.md for the syntax.
MARKER = re.compile(r"^\[\[(\w+)(?:[ \t]+([^\s:\]]+))?(?::\s*(.*?))?\]\]\s*$", re.M | re.S)
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]


def md(text: str, inline: bool = False) -> str:
    import markdown
    h = markdown.markdown(text, extensions=["tables"])
    if inline:
        h = re.sub(r"^<p>(.*)</p>$", r"\1", h.strip(), flags=re.S)
    return h


def render(src: str, v: dict, body_only: bool = False) -> str:
    front = {}
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", src, re.S)
    if m:
        for line in m.group(1).splitlines():
            key, _, val = line.partition(":")
            front[key.strip()] = val.strip()
        src = src[m.end():]
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S)
    src = re.sub(r"{{(\w+)}}", lambda mm: str(v.get(mm.group(1), "n/a")), src)
    main, _, back = src.partition("[[BACK_MATTER]]")

    abstract = ""
    am = re.search(r"^## Abstract[ \t]*\n(.*?)(?=^## |\Z)", main, re.S | re.M)
    if am:
        abstract = f'<div class="abstract">{md("*Abstract*—" + am.group(1).strip())}</div>'
        main = main[:am.start()] + main[am.end():]

    body, cols = [], [abstract]
    figno = tabno = 0

    def flush():
        if "".join(cols).strip():
            body.append('<div class="cols">' + "".join(cols) + "</div>")
        cols.clear()

    pos = 0
    for mm in MARKER.finditer(main):
        cols.append(md(main[pos:mm.start()]))
        pos = mm.end()
        kind, arg, cap = mm.group(1), mm.group(2), " ".join((mm.group(3) or "").split())
        flush()
        if kind == "TABLE_RESULTS":
            body.append(results_table(v, f"<b>Table {ROMAN[tabno]}.</b> " + md(cap, inline=True)))
            tabno += 1
        elif kind == "FIGURE":
            figno += 1
            img = (ROOT / "results" / "figures" / arg)
            if not img.exists():
                print(f"WARNING: figure not found: {img}")
            body.append(f'<figure class="wide"><img src="../results/figures/{arg}" alt="Figure {figno}">'
                        f'<figcaption><b>Fig. {figno}.</b> {md(cap, inline=True)}</figcaption></figure>')
        else:
            sys.exit(f"report.md: unknown marker [[{kind}]] (use TABLE_RESULTS, FIGURE or BACK_MATTER)")
    cols.append(md(main[pos:]))
    flush()

    html_back = ""
    if back.strip() and not body_only:
        html_back = '<div class="back">' + re.sub(r"<p>(\[\d+\])", r'<p class="ref">\1', md(back)) + "</div>"
    title = front.get("title", "Report") + (f"<br>{front['subtitle']}" if front.get("subtitle") else "")
    css = (PAPER / "report_style.css").read_text(encoding="utf-8")
    return (f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            f'<title>{front.get("title", "Report").rstrip(":")}</title>\n<style>\n{css}</style>\n</head>\n<body>\n'
            f'<h1>{title}</h1>\n<div class="authors">{front.get("authors", "")}</div>\n'
            f'<div class="affil">{front.get("affiliation", "")}</div>\n'
            + "\n".join(body) + "\n" + html_back + "\n</body>\n</html>\n")


def find_browser() -> str | None:
    """A Chromium-based browser for printing: $REPORT_BROWSER, then one on PATH, then usual install paths."""
    import os
    if os.environ.get("REPORT_BROWSER"):
        return os.environ["REPORT_BROWSER"]
    for name in ("msedge", "chrome", "google-chrome", "chromium", "chromium-browser"):
        if shutil.which(name):
            return shutil.which(name)
    return next((e for e in EDGE if Path(e).exists()), None)


def print_pdf(html_path: Path, pdf: Path) -> bool:
    exe = find_browser()
    if not exe:
        return False
    pdf.unlink(missing_ok=True)
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html_path.resolve().as_uri()], check=True, capture_output=True)
    for _ in range(60):  # the browser can return before the file is written
        if pdf.exists() and pdf.stat().st_size > 0:
            return True
        time.sleep(1)
    return pdf.exists()


def count_pages(pdf: Path) -> int:
    return len(re.findall(rb"/Type\s*/Page[^s]", pdf.read_bytes()))


def build():
    v = collect()
    if "--keys" in sys.argv:
        for k in sorted(v):
            print(f"{{{{{k}}}}}  =  {v[k]}")
        return
    src = (PAPER / "report.md").read_text(encoding="utf-8")
    missing = sorted(set(re.findall(r"{{(\w+)}}", re.sub(r"<!--.*?-->", "", src, flags=re.S))) - set(v))
    out = PAPER / "report.html"
    out.write_text(render(src, v), encoding="utf-8")
    pdf = PAPER / "ENSF519_Group9_Report.pdf"
    if print_pdf(out, pdf):
        # print the main body alone to count its pages (the back matter is not counted)
        tmp_html, tmp_pdf = PAPER / "_body_only.html", PAPER / "_body_only.pdf"
        tmp_html.write_text(render(src, v, body_only=True), encoding="utf-8")
        body_pages = count_pages(tmp_pdf) if print_pdf(tmp_html, tmp_pdf) else None
        tmp_html.unlink(missing_ok=True)
        tmp_pdf.unlink(missing_ok=True)
        print(f"Wrote {pdf}: {count_pages(pdf)} pages, main body {body_pages} "
              f"{'(OK, limit 4)' if body_pages and body_pages <= 4 else '(OVER the 4-page limit!)'}")
        # keep the upload copy in sync with the build
        upload = ROOT / "submission" / "group" / pdf.name
        upload.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf, upload)
        print(f"Copied to {upload}")
    else:
        print(f"Wrote {out} (open it in a browser and print to PDF)")
    if missing:
        print("unknown or not-yet-available {{names}} (shown as n/a):", ", ".join(missing))


if __name__ == "__main__":
    build()
