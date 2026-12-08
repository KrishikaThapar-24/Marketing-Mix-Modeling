# Marketing Mix Modeling with Google Meridian

A geo-level Bayesian Marketing Mix Model (MMM) that estimates how much each marketing channel
contributes to conversions, how its return diminishes with spend, and how a fixed budget
could be reallocated, with validation and documentation written the way a model-governance
review would expect.

> **Data:** Google Meridian's *simulated* geo dataset (`geo_all_channels.csv`, from the
> [google/meridian](https://github.com/google/meridian) repo): 40 geos x 156 weeks, 5 paid
> channels, 1 organic channel, a promotion variable and 2 external controls. No real company
> data is used, and all results describe the simulated data only.

## The question

Sales move because of marketing, but also because of seasonality, promotions and
competitors. An MMM separates these effects statistically and answers:
1. How many conversions did each channel *cause* (vs. the baseline that would happen anyway)?
2. What is each channel's ROI, with an honest uncertainty range?
3. For a fixed budget, where should the next dollar go?

Two ideas distinguish MMM from plain regression: **adstock** (advertising keeps working
for several weeks, decaying over time) and **saturation** (the tenth million buys less than
the first). Both are learned per channel. See `outputs/figures/04_adstock_hill_concepts.png`.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/01_eda.py` | Data validation (9 checks), spend share, zero-spend weeks, channel collinearity (correlation + VIF) |
| 2 | `scripts/02_compare_specs.py` | Fits 5 specs (time-effect knots 8/13/27, carryover length 4/8/13) with a **10% random geo-week holdout**; compares train vs test error, divergences, R-hat, ESS and ROI stability |
| 3 | `scripts/03_fit_final.py` | Picks the spec by a stated rule, refits on all data with longer chains, runs residual checks |
| 4 | `scripts/04_results.py` | ROI with 90% intervals (prior vs posterior), contribution, response curves, adstock decay, budget optimisation |
| 5 | `scripts/05_make_report.py` | Builds `outputs/REPORT.md` from the saved tables, so no number is typed by hand |

Run everything on Colab (GPU) with `notebooks/run_on_colab.ipynb`. Locally:

```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/01_eda.py
python scripts/02_compare_specs.py && python scripts/03_fit_final.py
python scripts/04_results.py && python scripts/05_make_report.py
```

`MMM_FAST=1` runs every step with tiny sampling (minutes on CPU) to check the code; its numbers
are meaningless.

## Design decisions

- **Out-of-sample evaluation.** In-sample R-squared rewards a flexible model, so every candidate is
  scored on held-out geo-week cells (Meridian's random holdout). This is not a forward-in-time
  forecast test; see Limitations.
- **Time-effect flexibility is tested, not assumed.** One knot every ~6 weeks (27 knots) let the
  time curve compete with media effects, and the weakest sampler diagnostics in a first run were on the
  time-effect parameters, so fewer knots are compared against it.
- **Carryover length is a sensitivity check.** Several adstock-decay posteriors were pushed against
  the upper bound, a sign the data does not identify carryover well, so `max_lag` is varied.
- **Priors are Meridian's defaults and are stated as such.** No experiment or business input was
  used, and the ROI figure shows prior vs posterior so the reader can see how much the data moved
  each channel.
- **Promo is a non-media treatment**, not also a control.
- Sampler health is a reported result (R-hat, ESS, divergences), not a pass/fail afterthought.

## Repository layout

```
src/mmmlab/    data.py, eda.py, transforms.py, modeling.py, diagnostics.py, results.py
scripts/       01_eda ... 05_make_report
tests/         unit tests for adstock / Hill transforms
notebooks/     run_on_colab.ipynb
docs/          MODEL_DOCUMENT.md (assumptions, validation, limitations, monitoring)
outputs/       figures, tables, REPORT.md (generated)
```

## Limitations

- Simulated data: ROI values show the method works, not what any real channel earns.
- Observational data cannot prove causality. Correlated spend and omitted variables can bias
  channel effects; geo-level variation helps but does not remove this.
- The holdout is random across geo-weeks, so it checks interpolation more than forecasting.
- One run per spec: no repeated cross-validation, because each fit is expensive.
- Default priors; calibration against lift tests or geo experiments would be the next step.

See `docs/MODEL_DOCUMENT.md` for the full write-up.
