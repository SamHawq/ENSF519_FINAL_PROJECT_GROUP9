"""Command-line entry point.

    python main.py prepare            # download data, de-duplicate, build splits
    python main.py search-mlp         # MLP depth/width/dropout search (validation F1)
    python main.py search-cnn         # equal-budget LR search: AdamW vs momentum SGD on TextCNN
    python main.py final              # 3 seeds x {MLP, TextCNN-AdamW, TextCNN-SGD} on test + held-out
    python main.py distilbert         # optional pretrained transformer (needs `transformers`, GPU advised)
    python main.py report             # tables, figures, error analysis -> results/REPORT.md
    python main.py all                # prepare + search-mlp + search-cnn + final + report

Add --quick to any command for a fast smoke test on a subsample (written to results_quick/).
"""
from __future__ import annotations

import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # allow running from any working directory

try:
    import torch  # noqa: F401
    import sklearn  # noqa: F401
except Exception as e:  # wrong interpreter selected (e.g. base Anaconda without PyTorch)
    sys.exit(f"Missing/broken dependency ({e}).\nRun with an environment that has the requirements, e.g.\n"
             f"  C:\\Users\\<you>\\anaconda3\\envs\\ensf-ml\\python.exe main.py\n"
             f"or: pip install -r requirements.txt\n(current interpreter: {sys.executable})")

from src import config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="all",
                    choices=["prepare", "search-mlp", "search-cnn", "final", "distilbert", "report", "all"],
                    help="stage to run (default: all; finished runs are reused, so this is fast once trained)")
    ap.add_argument("--quick", action="store_true", help="subsample + 2 epochs smoke test")
    ap.add_argument("--force", action="store_true", help="retrain runs even if saved results exist")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(config.FINAL_SEEDS))
    args = ap.parse_args()

    if args.quick:
        config.RESULTS_DIR = config.ROOT / "results_quick"
        config.RUNS_DIR = config.RESULTS_DIR / "runs"
        config.PRED_DIR = config.RESULTS_DIR / "predictions"
        config.FIG_DIR = config.RESULTS_DIR / "figures"

    from src import data as data_mod
    from src import experiments as ex
    from src import report

    if args.command in ("prepare", "all"):
        info = data_mod.make_splits()
        print({k: v["rows"] for k, v in info["splits"].items()}, info["dedup"])
    d = ex.Data(quick=args.quick)
    if args.command in ("search-mlp", "all"):
        ex.search_mlp(d, force=args.force)
    if args.command in ("search-cnn", "all"):
        ex.search_cnn_lr(d, force=args.force)
    if args.command in ("final", "all"):
        ex.final_runs(d, seeds=args.seeds, force=args.force)
    if args.command == "distilbert":
        for s in args.seeds:
            ex.run_distilbert(d, seed=s, force=args.force)
    if args.command in ("report", "all"):
        report.build_report()


if __name__ == "__main__":
    main()
