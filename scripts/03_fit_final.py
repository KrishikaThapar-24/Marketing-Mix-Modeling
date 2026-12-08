"""Refit the chosen spec on ALL data (no holdout) with longer chains.

Selection rule if --spec is omitted: among specs with max R-hat < 1.05, take the
lowest held-out weighted MAPE at geo level; ties broken by fewer divergences.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
import pandas as pd
from mmmlab import data, modeling, diagnostics
from mmmlab.config import SPEC_GRID, SAMPLING_FINAL, TABLE_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--spec", default=None)
args = ap.parse_args()

spec_name = args.spec
if spec_name is None:
    comp = pd.read_csv(TABLE_DIR / "spec_comparison.csv")
    ok = comp[comp["max_rhat"] < 1.05]
    pool = ok if len(ok) else comp
    spec_name = pool.sort_values(["test_wMAPE_geo", "divergences"]).iloc[0]["spec"]
print("Final spec:", spec_name)

df = data.load_data()
cols = data.detect_columns(df)
inp = data.build_input_data(df, cols)
mmm, secs = modeling.fit(inp, modeling.build_spec(holdout=False, **SPEC_GRID[spec_name]), SAMPLING_FINAL)
path = modeling.save(mmm, "final")

health = diagnostics.sampler_health(mmm)
acc = diagnostics.accuracy_row(diagnostics.accuracy(mmm))
resid = diagnostics.residual_checks(mmm, "final")
summary = {"spec": spec_name, **SPEC_GRID[spec_name], "fit_minutes": round(secs / 60, 1),
           **health, **acc, **resid}
(TABLE_DIR / "final_model_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
print("Saved", path)
