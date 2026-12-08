"""Assemble outputs/REPORT.md from the generated tables (no hand-typed numbers)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json
import pandas as pd
from mmmlab.config import OUT, TABLE_DIR


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


parts = ["# Results report (auto-generated)\n"]
def add(title, path, reader):
    p = TABLE_DIR / path
    if p.exists():
        parts.append(f"\n## {title}\n\n" + reader(p) + "\n")

add("Data validation", "data_validation.csv", lambda p: md(pd.read_csv(p)))
add("Channel profile", "eda_channel_profile.csv", lambda p: md(pd.read_csv(p)))
add("Channel spend collinearity (VIF)", "eda_vif.csv", lambda p: md(pd.read_csv(p)))

def spec_tbl(p):
    d = pd.read_csv(p)
    keep = [c for c in ["spec", "knots", "max_lag", "divergences", "max_rhat", "min_ess_bulk",
                        "train_wMAPE_geo", "test_wMAPE_geo", "train_R_Squared_geo", "test_R_Squared_geo",
                        "test_wMAPE_national"] if c in d]
    return md(d[keep])
add("Spec comparison (10% random geo-week holdout)", "spec_comparison.csv", spec_tbl)

def final_tbl(p):
    d = json.loads(p.read_text())
    return md(pd.DataFrame({"metric": list(d), "value": list(d.values())}))
add("Final model (all data)", "final_model_summary.json", final_tbl)
add("ROI: prior vs posterior (90% HDI)", "roi_prior_vs_posterior.csv", lambda p: md(pd.read_csv(p)))

(OUT / "REPORT.md").write_text("\n".join(parts))
print("Wrote", OUT / "REPORT.md")
