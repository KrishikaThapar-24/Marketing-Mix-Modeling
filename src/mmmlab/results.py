"""ROI, contributions, response curves and budget optimisation."""
import numpy as np
import pandas as pd
import arviz as az
import matplotlib.pyplot as plt

from . import plotting  # noqa: F401
from .config import FIG_DIR, TABLE_DIR, OUT, PALETTE
from meridian.analysis import visualizer, optimizer


def roi_table(mmm) -> pd.DataFrame:
    """Posterior ROI per channel with 90% HDI, next to the prior for context."""
    rows = []
    for group in ("prior", "posterior"):
        roi = getattr(mmm.inference_data, group)["roi_m"]
        flat = roi.stack(s=("chain", "draw"))
        for ch in roi["media_channel"].values:
            v = flat.sel(media_channel=ch).values
            lo, hi = az.hdi(v, hdi_prob=0.90)
            rows.append({"distribution": group, "channel": str(ch), "roi_mean": v.mean(),
                         "roi_hdi90_low": lo, "roi_hdi90_high": hi,
                         "p_roi_gt_1": float((v > 1).mean())})
    return pd.DataFrame(rows).round(3)


def roi_figure(tbl: pd.DataFrame):
    post = tbl[tbl.distribution == "posterior"].reset_index(drop=True)
    prior = tbl[tbl.distribution == "prior"].reset_index(drop=True)
    y = np.arange(len(post))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hlines(y + 0.17, prior.roi_hdi90_low, prior.roi_hdi90_high, color="#bdbdbd", lw=6, label="prior (90% HDI)")
    ax.plot(prior.roi_mean, y + 0.17, "o", color="#8a8a8a", ms=6)
    ax.hlines(y - 0.17, post.roi_hdi90_low, post.roi_hdi90_high, color=PALETTE[0], lw=6, label="posterior (90% HDI)")
    ax.plot(post.roi_mean, y - 0.17, "o", color="white", mec=PALETTE[0], ms=7, mew=2)
    ax.axvline(1, color="#999", ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(post.channel); ax.invert_yaxis()
    ax.set_xlabel("ROI (incremental revenue per $ of spend)")
    ax.set_title("Channel ROI: prior vs posterior")
    ax.legend(loc="lower right")
    fig.savefig(FIG_DIR / "roi_prior_vs_posterior.png"); plt.close(fig)


def _save_chart(chart, name):
    try:
        chart.save(str(FIG_DIR / f"{name}.html"))
    except Exception as e:  # interactive HTML only; never block the pipeline
        print(f"  (skipped {name}: {type(e).__name__})")


def summary_outputs(mmm) -> pd.DataFrame:
    ms = visualizer.MediaSummary(mmm)
    table = ms.summary_table()
    table.to_csv(TABLE_DIR / "media_summary.csv", index=False)
    for name, fn in [("contribution_waterfall", ms.plot_contribution_waterfall_chart),
                     ("roi_vs_effectiveness", ms.plot_roi_vs_effectiveness),
                     ("roi_vs_mroi", ms.plot_roi_vs_mroi),
                     ("spend_vs_contribution", ms.plot_spend_vs_contribution)]:
        try:
            _save_chart(fn(), name)
        except Exception as e:
            print(f"  (skipped {name}: {type(e).__name__}: {e})")
    me = visualizer.MediaEffects(mmm)
    for name, fn in [("response_curves", me.plot_response_curves),
                     ("adstock_decay", me.plot_adstock_decay)]:
        try:
            _save_chart(fn(), name)
        except Exception as e:
            print(f"  (skipped {name}: {type(e).__name__}: {e})")
    return table


def optimise_budget(mmm, max_cut=0.5, max_raise=1.0):
    """Reallocate the *current total* budget across channels.

    Each channel may fall by at most `max_cut` (0.5 = -50%) or rise by at most
    `max_raise` (1.0 = +100%) versus its historical spend, so the answer stays
    inside the range of spend the data actually covers.
    """
    opt = optimizer.BudgetOptimizer(mmm)
    res = opt.optimize(fixed_budget=True, spend_constraint_lower=max_cut,
                       spend_constraint_upper=max_raise)
    res.output_optimization_summary("budget_optimization.html", str(OUT))
    return res
