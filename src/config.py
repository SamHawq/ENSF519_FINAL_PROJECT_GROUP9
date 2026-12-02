"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "fake reviews dataset.csv"
SPLIT_DIR = DATA_DIR / "splits"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
PRED_DIR = RESULTS_DIR / "predictions"
FIG_DIR = RESULTS_DIR / "figures"
CKPT_DIR = ROOT / "checkpoints"   # trained weights + fitted vocabulary / TF-IDF vectoriser

# Fake Reviews Dataset (Salminen et al., 2022), OSF project tyue9.
DATASET_URL = "https://osf.io/download/3vds7/"

# Labels: OR = original (human) review, CG = computer-generated (GPT-2). CG is the positive class.
LABEL_MAP = {"OR": 0, "CG": 1}

# Two categories are reserved exclusively for testing generalisation to unfamiliar products.
HELDOUT_CATEGORIES = ("Movies_and_TV_5", "Tools_and_Home_Improvement_5")

SPLIT_SEED = 519          # fixed seed for the data split (shared by all models)
FINAL_SEEDS = (0, 1, 2)   # seeds for final neural model runs
SEARCH_SEED = 0           # seed used during hyper-parameter / learning-rate search
