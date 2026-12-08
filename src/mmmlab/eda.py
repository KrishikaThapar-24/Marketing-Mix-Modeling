"""Exploratory analysis that matters for MMM: scale, sparsity, collinearity."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from . import plotting  # noqa: F401  (applies style)
from .config import FIG_DIR, TABLE_DIR, PALETTE
from .data import Columns
from .transforms import geometric_adstock, hill


def channel_profile(df, cols: Columns) -> pd.DataFrame:
    rows = []
    total = df[cols.spend].sum().sum()
    for c in cols.paid:
        s, i = df[f"{c}_spend"], df[f"{c}_impression"]
        rows.append({
            "channel": c,
            "total_spend": s.sum(),
            "spend_share_pct": 100 * s.sum() / total,
            "zero_spend_weeks_pct": 100 * (s == 0).mean(),
            "cost_per_1k_impressions": 1000 * s.sum() / i.sum(),
            "impressions_cv": i.std() / i.mean(),
        })
    return pd.DataFrame(rows).round(2)


def national_series(df, cols: Columns) -> pd.DataFrame:
    agg = {c: "sum" for c in ["conversions", "population"] + cols.spend}
    agg["Promo"] = "mean"
    return df.groupby("time").agg(agg)


def collinearity(df, cols: Columns):
    nat = national_series(df, cols)[cols.spend]
    corr = nat.corr()
    X = add_constant(nat)
    vif = pd.DataFrame({
        "channel": cols.spend,
        "vif": [variance_inflation_factor(X.values, i + 1) for i in range(len(cols.spend))],
    }).round(2)
    return corr, vif


def make_figures(df, cols: Columns):
    nat = national_series(df, cols)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(nat.index, nat["conversions"] / 1e6, color=PALETTE[0], lw=2)
    ax.set_title("National weekly conversions")
    ax.set_ylabel("Conversions (millions)")
    fig.savefig(FIG_DIR / "01_kpi_national.png"); plt.close(fig)

    prof = channel_profile(df, cols)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].barh(prof["channel"], prof["spend_share_pct"], color=PALETTE[0], height=0.55)
    axes[0].set_title("Share of total spend (%)"); axes[0].invert_yaxis()
    axes[1].barh(prof["channel"], prof["zero_spend_weeks_pct"], color=PALETTE[1], height=0.55)
    axes[1].set_title("Geo-weeks with zero spend (%)"); axes[1].invert_yaxis()
    fig.savefig(FIG_DIR / "02_spend_profile.png"); plt.close(fig)

    corr, _ = collinearity(df, cols)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    labels = [c.replace("_spend", "") for c in corr.columns]
    ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
    ax.grid(False)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Spend correlation (national, weekly)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(FIG_DIR / "03_spend_correlation.png"); plt.close(fig)

    # Explainer: adstock + saturation on one example channel/geo
    c = cols.paid[0]
    g = df[df.geo == df.geo.iloc[0]].sort_values("time")
    x = g[f"{c}_impression"].to_numpy(float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(g["time"], x / 1e3, color=PALETTE[0], alpha=0.5, label="raw")
    axes[0].plot(g["time"], geometric_adstock(x, 0.6, 8) / 1e3, color=PALETTE[1], lw=2,
                 label="adstock (illustrative α=0.6)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].set_title(f"Carryover: {c}, one geo"); axes[0].set_ylabel("Impressions (k)")
    axes[0].legend()
    grid = np.linspace(0, x.max() * 2, 200)
    ec = np.median(x[x > 0])
    for s, col in zip((1, 2), PALETTE):
        axes[1].plot(grid / 1e3, hill(grid, ec, s), color=col, lw=2, label=f"slope {s}")
    axes[1].axvline(ec / 1e3, color="#999", ls="--", lw=1)
    axes[1].set_title("Diminishing returns (Hill curve)")
    axes[1].set_xlabel("Impressions (k)"); axes[1].set_ylabel("Share of max effect")
    axes[1].legend()
    fig.savefig(FIG_DIR / "04_adstock_hill_concepts.png"); plt.close(fig)


def run(df, cols):
    prof = channel_profile(df, cols)
    corr, vif = collinearity(df, cols)
    prof.to_csv(TABLE_DIR / "eda_channel_profile.csv", index=False)
    corr.round(3).to_csv(TABLE_DIR / "eda_spend_correlation.csv")
    vif.to_csv(TABLE_DIR / "eda_vif.csv", index=False)
    make_figures(df, cols)
    return prof, corr, vif
