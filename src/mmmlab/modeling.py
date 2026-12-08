"""Build, fit, save and load Meridian models."""
import time
from meridian.model import model, spec, prior_distribution
from meridian.schema.serde import meridian_serde

from .config import (SEED, HOLDOUT_RATIO, TARGET_ACCEPT_PROB, N_PRIOR, MODEL_DIR)


class _HashableDict(dict):
    """JAX needs static args to be hashable; Meridian forwards this dict as one."""
    def __hash__(self):
        return hash(tuple(sorted(self.items())))


def build_spec(knots: int, max_lag: int, holdout: bool = False) -> spec.ModelSpec:
    kw = {}
    if holdout:
        kw["holdout"] = spec.HoldoutSpec(
            spec=spec.RandomHoldoutSpec(ratio=HOLDOUT_RATIO, seed=SEED, balanced=True))
    return spec.ModelSpec(
        prior=prior_distribution.PriorDistribution(),   # Meridian default priors (documented)
        media_effects_dist="log_normal",
        hill_before_adstock=False,
        max_lag=max_lag,
        media_prior_type="roi",
        organic_media_prior_type="contribution",
        non_media_treatments_prior_type="contribution",
        adstock_decay_spec="geometric",
        saturation_spec="hill",
        knots=knots,
        enable_aks=False,
        **kw,
    )


def fit(input_data, model_spec, sampling: dict, prior_draws: int = N_PRIOR):
    mmm = model.Meridian(input_data=input_data, model_spec=model_spec)
    mmm.sample_prior(prior_draws, seed=SEED)
    t0 = time.time()
    mmm.sample_posterior(
        **sampling,
        dual_averaging_kwargs=_HashableDict(target_accept_prob=TARGET_ACCEPT_PROB),
        seed=SEED,
    )
    return mmm, time.time() - t0


def save(mmm, name: str):
    path = MODEL_DIR / f"{name}.binpb"
    meridian_serde.save_meridian(mmm, str(path))
    return path


def load(name: str):
    return meridian_serde.load_meridian(str(MODEL_DIR / f"{name}.binpb"))
