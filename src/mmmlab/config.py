"""Central configuration. Set MMM_FAST=1 for a tiny smoke-test run."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = Path(os.environ.get("MMM_DATA", ROOT / "data/raw/geo_all_channels.csv"))
OUT = Path(os.environ.get("MMM_OUT", ROOT / "outputs"))
FIG_DIR = OUT / "figures"
TABLE_DIR = OUT / "tables"
MODEL_DIR = OUT / "models"
for _d in (FIG_DIR, TABLE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
HOLDOUT_RATIO = 0.10          # share of geo-week cells held out for evaluation
TARGET_ACCEPT_PROB = 0.95     # NUTS step-size adaptation target (lower divergences)

FAST = os.environ.get("MMM_FAST") == "1"

if FAST:
    SAMPLING_COMPARE = dict(n_chains=2, n_adapt=30, n_burnin=20, n_keep=20)
    SAMPLING_FINAL = dict(n_chains=2, n_adapt=30, n_burnin=20, n_keep=20)
    N_PRIOR = 20
else:
    SAMPLING_COMPARE = dict(n_chains=4, n_adapt=1000, n_burnin=500, n_keep=1000)
    SAMPLING_FINAL = dict(n_chains=4, n_adapt=1500, n_burnin=1000, n_keep=2000)
    N_PRIOR = 500

# Specs compared on held-out data. Time effects (knots) and carryover length
# (max_lag) are the two choices the data identifies worst.
SPEC_GRID = {
    "k8_lag8":   dict(knots=8,  max_lag=8),
    "k13_lag8":  dict(knots=13, max_lag=8),
    "k27_lag8":  dict(knots=27, max_lag=8),
    "k13_lag4":  dict(knots=13, max_lag=4),
    "k13_lag13": dict(knots=13, max_lag=13),
}

# Colour-blind-safe categorical order (blue, orange, aqua, yellow, magenta, green)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_SOFT = "#191919", "#666666"
