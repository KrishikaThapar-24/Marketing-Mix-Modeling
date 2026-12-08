"""Validate the data and produce EDA tables/figures."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from mmmlab import data, eda
from mmmlab.config import TABLE_DIR

df = data.load_data()
cols = data.detect_columns(df)
checks = data.validate(df, cols)
checks.to_csv(TABLE_DIR / "data_validation.csv", index=False)
print(checks.to_string(index=False))
prof, corr, vif = eda.run(df, cols)
print("\nChannel profile\n", prof.to_string(index=False))
print("\nVIF (national weekly spend; >10 = severe collinearity)\n", vif.to_string(index=False))
