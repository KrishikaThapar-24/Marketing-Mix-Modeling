"""Load, validate and convert the geo-level dataset to Meridian InputData."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .config import DATA_PATH


@dataclass
class Columns:
    paid: list
    organic: list
    controls: list
    non_media: list

    @property
    def impressions(self):
        return [f"{c}_impression" for c in self.paid]

    @property
    def spend(self):
        return [f"{c}_spend" for c in self.paid]

    @property
    def organic_impressions(self):
        return [f"{c}_impression" for c in self.organic]


def load_data(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["time"] = pd.to_datetime(df["time"])
    return df.sort_values(["geo", "time"]).reset_index(drop=True)


def detect_columns(df: pd.DataFrame) -> Columns:
    imp = [c[: -len("_impression")] for c in df.columns if c.endswith("_impression")]
    organic = [c for c in imp if c.lower().startswith("organic_")]
    paid = [c for c in imp if c not in organic]
    controls = [c for c in ("competitor_sales_control", "sentiment_score_control") if c in df]
    # Promo is a non-media treatment, NOT a control (never list it in both).
    non_media = [c for c in ("Promo",) if c in df]
    return Columns(paid, organic, controls, non_media)


def validate(df: pd.DataFrame, cols: Columns) -> pd.DataFrame:
    """Return a table of checks; raise AssertionError if any fails."""
    num = (["population", "conversions", "revenue_per_conversion"] + cols.impressions
           + cols.spend + cols.organic_impressions + cols.controls + cols.non_media)
    missing = [c for c in ["geo", "time"] + num if c not in df]
    assert not missing, f"Missing columns: {missing}"
    weeks = df.groupby("geo")["time"].nunique()
    gaps = df.groupby("geo")["time"].apply(lambda s: s.sort_values().diff().dropna().dt.days.unique())
    checks = {
        "no missing values": bool(df[num].notna().all().all()),
        "all values finite": bool(np.isfinite(df[num].to_numpy(float)).all()),
        "no duplicate geo-week rows": int(df.duplicated(["geo", "time"]).sum()) == 0,
        "balanced panel (same weeks per geo)": weeks.nunique() == 1,
        "regular 7-day spacing": all(list(g) == [7] for g in gaps),
        "population > 0": bool((df["population"] > 0).all()),
        "conversions >= 0": bool((df["conversions"] >= 0).all()),
        "media & spend >= 0": bool((df[cols.impressions + cols.spend + cols.organic_impressions] >= 0).all().all()),
        "spend>0 implies impressions>0": bool(
            all(((df[f"{c}_spend"] > 0) <= (df[f"{c}_impression"] > 0)).all() for c in cols.paid)),
    }
    table = pd.DataFrame({"check": list(checks), "passed": list(checks.values())})
    assert table["passed"].all(), f"Data validation failed:\n{table}"
    return table


def build_input_data(df: pd.DataFrame, cols: Columns):
    from meridian.data import data_frame_input_data_builder as b

    builder = b.DataFrameInputDataBuilder(
        kpi_type="non_revenue",
        default_kpi_column="conversions",
        default_revenue_per_kpi_column="revenue_per_conversion",
    )
    builder.currency_code = "USD"
    builder = (builder.with_kpi(df).with_revenue_per_kpi(df).with_population(df)
               .with_controls(df, control_cols=cols.controls)
               .with_media(df, media_cols=cols.impressions, media_spend_cols=cols.spend,
                           media_channels=cols.paid))
    if cols.organic:
        builder = builder.with_organic_media(
            df, organic_media_cols=cols.organic_impressions, organic_media_channels=cols.organic)
    if cols.non_media:
        builder = builder.with_non_media_treatments(df, non_media_treatment_cols=cols.non_media)
    return builder.build()
