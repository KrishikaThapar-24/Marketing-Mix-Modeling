"""Fit each candidate spec with a 10% random holdout and compare.

Resumable: specs already in outputs/tables/spec_comparison.csv are skipped.
Usage: python scripts/02_compare_specs.py [--only k13_lag8 k27_lag8]
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import pandas as pd
from mmmlab import data, modeling, diagnostics
from mmmlab.config import SPEC_GRID, SAMPLING_COMPARE, TABLE_DIR

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", default=None)
args = ap.parse_args()

df = data.load_data()
cols = data.detect_columns(df)
inp = data.build_input_data(df, cols)

out_path = TABLE_DIR / "spec_comparison.csv"
rows = pd.read_csv(out_path).to_dict("records") if out_path.exists() else []
done = {r["spec"] for r in rows}

for name, cfg in SPEC_GRID.items():
    if (args.only and name not in args.only) or name in done:
        continue
    print(f"\n=== Fitting {name} {cfg} ===", flush=True)
    mmm, secs = modeling.fit(inp, modeling.build_spec(holdout=True, **cfg), SAMPLING_COMPARE)
    row = {"spec": name, **cfg, "fit_minutes": round(secs / 60, 1)}
    row.update(diagnostics.sampler_health(mmm))
    row.update(diagnostics.accuracy_row(diagnostics.accuracy(mmm)))
    roi = mmm.inference_data.posterior["roi_m"]
    for ch, v in zip(roi["media_channel"].values, roi.mean(("chain", "draw")).values):
        row[f"roi_{ch}"] = round(float(v), 3)
    rows.append(row)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(pd.Series(row).to_string(), flush=True)

print("\nSaved", out_path)
