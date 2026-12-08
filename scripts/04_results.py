"""ROI tables/figures, contribution summaries and budget optimisation for the final model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from mmmlab import modeling, results
from mmmlab.config import TABLE_DIR

mmm = modeling.load("final")
tbl = results.roi_table(mmm)
tbl.to_csv(TABLE_DIR / "roi_prior_vs_posterior.csv", index=False)
print(tbl[tbl.distribution == "posterior"].to_string(index=False))
results.roi_figure(tbl)
results.summary_outputs(mmm)
res = results.optimise_budget(mmm)
print("Saved optimisation summary to outputs/budget_optimization.html")
