# Resume bullets (fill in AFTER you run the pipeline)

Only use numbers that appear in `outputs/REPORT.md` from a run you have seen. Template:

- Built a geo-level Bayesian Marketing Mix Model in Python (Google Meridian, JAX) on 40 geos x
  156 weeks of simulated data, modelling adstock carryover and Hill saturation for 5 paid channels.
- Validated with a 10% random holdout across 5 specifications (time-effect knots, carryover length),
  reporting held-out wMAPE of **[X]%** vs **[Y]%** in-sample and tracking R-hat, ESS and divergences.
- Quantified channel ROI with 90% credible intervals and a bounded budget optimisation
  (**[channel]** ROI **[a]-[b]**; optimiser shifts **[Z]%** of spend, predicted lift **[W]%** under model assumptions).
- Automated the workflow (validation, EDA, spec comparison, reporting) as a tested, reproducible
  pipeline and wrote a governance-style model document covering assumptions, diagnostics and limitations.

Be ready to explain: adstock, saturation, why in-sample fit misleads, correlated-spend problems,
what priors you used and why, and what your holdout does and does not test.
Do not describe this as industry experience. It is a simulated-data project.
