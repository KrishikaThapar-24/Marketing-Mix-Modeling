"""Sampler health, predictive accuracy and residual checks."""
import warnings
import numpy as np
import pandas as pd
import arviz as az
import matplotlib.pyplot as plt

from . import plotting  # noqa: F401
from .config import FIG_DIR, PALETTE
from meridian.analysis import visualizer

warnings.filterwarnings("ignore", message=".*trace.*InferenceData scheme.*")


def sampler_health(mmm) -> dict:
    idata = mmm.inference_data
    rhat = az.rhat(idata.posterior)
    ess = az.ess(idata.posterior, method="bulk")
    ess_t = az.ess(idata.posterior, method="tail")
    rmax = max(float(rhat[v].max()) for v in rhat.data_vars)
    rcount = sum(int((rhat[v] > 1.01).sum()) for v in rhat.data_vars)
    ess_min = min(float(ess[v].min()) for v in ess.data_vars)
    esst_min = min(float(ess_t[v].min()) for v in ess_t.data_vars)
    div = idata.sample_stats["diverging"]
    n_div, n_draws = int(div.sum()), int(div.size)
    return {
        "max_rhat": round(rmax, 4),
        "n_params_rhat_gt_1.01": rcount,
        "min_ess_bulk": round(ess_min, 1),
        "min_ess_tail": round(esst_min, 1),
        "divergences": n_div,
        "divergence_pct": round(100 * n_div / n_draws, 3),
    }


def accuracy(mmm) -> pd.DataFrame:
    """Long table: metric, geo_granularity, [evaluation_set], value."""
    return visualizer.ModelDiagnostics(mmm).predictive_accuracy_table()


def accuracy_row(acc: pd.DataFrame) -> dict:
    """Flatten the accuracy table into one row (Train/Test if a holdout exists)."""
    out = {}
    has_sets = "evaluation_set" in acc.columns
    for _, r in acc.iterrows():
        key = f"{r['metric']}_{r['geo_granularity']}"
        if has_sets:
            key = f"{str(r['evaluation_set']).lower().replace(' ', '_')}_{key}"
        out[key] = round(float(r["value"]), 4)
    return out


def residual_checks(mmm, name="final") -> dict:
    """National residual diagnostics: autocorrelation and Durbin-Watson."""
    from meridian.analysis import analyzer
    d = analyzer.Analyzer(mmm).expected_vs_actual_data(aggregate_geos=True)
    exp = d["expected"].sel(metric="mean").values.squeeze()
    act = d["actual"].values.squeeze()
    res = act - exp
    t = d["time"].values
    r = res - res.mean()
    ac1 = float((r[1:] * r[:-1]).sum() / (r**2).sum())
    dw = float((np.diff(res) ** 2).sum() / (res**2).sum())

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(t, act / 1e6, color=PALETTE[0], lw=1.8, label="actual")
    axes[0].plot(t, exp / 1e6, color=PALETTE[1], lw=1.8, label="model")
    axes[0].set_title("National conversions: actual vs model"); axes[0].legend()
    axes[0].set_ylabel("Millions")
    axes[1].bar(t, res / 1e6, width=5, color=PALETTE[0])
    axes[1].axhline(0, color="#999", lw=1)
    axes[1].set_title("Residuals over time")
    fig.savefig(FIG_DIR / f"residuals_{name}.png"); plt.close(fig)
    return {"residual_lag1_autocorr": round(ac1, 3), "durbin_watson": round(dw, 3)}
