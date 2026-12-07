# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
"""A small synthetic cohort and the twin's daily releases.

This is a stand-in generator so the repository runs with one command and no
downloads. The full project replaces it with Synthea and the foundation's
generators. Nothing here is fitted to real people; the numbers are plausible
round values chosen so that the hidden attribute is partly, not fully,
predictable from a month of releases.

Each person has a hidden attribute x (1 = cognitive impairment) and three
stable personal traits whose distribution depends on x:

    typical nightly sleep (h)       ~ Normal(sleep_mean[x], sleep_between_sd)
    typical gait speed (m/s)        ~ Normal(gait_mean[x], gait_between_sd)
    rate of taking medication on time ~ Beta(med_beta[x])

Each day the twin measures sleep and gait (trait plus daily noise) and whether
the medication was taken on time, and sends the caregiver app one release of
three typed claims at the precisions in the release schema.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import betaln, log_ndtr, logsumexp

from .claims import ClaimType


@dataclass(frozen=True)
class GeneratorParams:
    prevalence: float = 0.12
    sleep_mean: tuple[float, float] = (7.0, 6.75)
    sleep_between_sd: float = 0.75
    sleep_within_sd: float = 0.9
    gait_mean: tuple[float, float] = (1.02, 0.96)
    gait_between_sd: float = 0.15
    gait_within_sd: float = 0.10
    med_beta: tuple[tuple[float, float], tuple[float, float]] = ((18.0, 2.0), (10.0, 2.5))


@dataclass
class Cohort:
    x: np.ndarray  # (N,) hidden attribute, 0/1
    indices: dict[str, np.ndarray]  # quantity -> (N, days) released value index

    @property
    def n(self) -> int:
        return len(self.x)


def generate_cohort(
    n_persons: int, days: int, seed: int, claim_types: list[ClaimType], params: GeneratorParams = GeneratorParams()
) -> Cohort:
    rng = np.random.default_rng(seed)
    x = (rng.random(n_persons) < params.prevalence).astype(np.int64)
    by_q = {ct.quantity: ct for ct in claim_types}

    sleep_trait = rng.normal(np.take(params.sleep_mean, x), params.sleep_between_sd)
    gait_trait = rng.normal(np.take(params.gait_mean, x), params.gait_between_sd)
    a = np.take([b[0] for b in params.med_beta], x)
    b = np.take([b[1] for b in params.med_beta], x)
    med_rate = rng.beta(a, b)

    sleep = rng.normal(sleep_trait[:, None], params.sleep_within_sd, size=(n_persons, days))
    gait = rng.normal(gait_trait[:, None], params.gait_within_sd, size=(n_persons, days))
    meds = rng.random((n_persons, days)) < med_rate[:, None]

    indices = {
        "sleep_duration": by_q["sleep_duration"].index_of_raw(sleep),
        "gait_speed": by_q["gait_speed"].index_of_raw(gait),
        "medication_on_time": by_q["medication_on_time"].index_of_raw(meds),
    }
    return Cohort(x, indices)


# --- The Bayes-optimal attacker -------------------------------------------
# It knows the generator exactly, so its posterior is the best any attacker
# can do on this data. It is a stronger check than a trained attacker.


def _log_interval_prob(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """log(Phi(b) - Phi(a)) for a < b, computed stably in both tails."""
    with np.errstate(divide="ignore", invalid="ignore"):
        flip = a > 0
        lo = np.where(flip, -b, a)
        hi = np.where(flip, -a, b)
        lhi, llo = log_ndtr(hi), log_ndtr(lo)
        out = lhi + np.log1p(-np.exp(llo - lhi))
    return np.where(np.isfinite(out), out, -np.inf)


def _gaussian_trait_loglik(
    idx: np.ndarray, ct: ClaimType, means: tuple[float, float], between: float, within: float,
    horizons: list[int], grid: int = 481,
) -> np.ndarray:
    """log P(first h releases | x) for a Normal trait with Normal daily noise. -> (N, H, 2)."""
    t = np.linspace(-6.0, 6.0, grid)
    log_w = -0.5 * t**2
    log_w -= logsumexp(log_w)
    lower, upper = ct.raw_interval(idx)  # (N, D)
    out = np.empty((idx.shape[0], len(horizons), 2))
    for xv in (0, 1):
        trait = means[xv] + between * t  # (G,)
        acc = np.zeros((idx.shape[0], grid))
        d = 0
        for hi, h in enumerate(horizons):
            while d < h:
                acc += _log_interval_prob(
                    (lower[:, d, None] - trait) / within, (upper[:, d, None] - trait) / within
                )
                d += 1
            out[:, hi, xv] = logsumexp(acc + log_w, axis=1)
    return out


def bayes_log_lik(cohort: Cohort, claim_types: list[ClaimType], horizons: list[int],
                  params: GeneratorParams = GeneratorParams()) -> np.ndarray:
    """log P(first h releases | x) under the true generator. -> (N, H, 2)."""
    by_q = {ct.quantity: ct for ct in claim_types}
    total = _gaussian_trait_loglik(
        cohort.indices["sleep_duration"], by_q["sleep_duration"], params.sleep_mean,
        params.sleep_between_sd, params.sleep_within_sd, horizons,
    )
    total += _gaussian_trait_loglik(
        cohort.indices["gait_speed"], by_q["gait_speed"], params.gait_mean,
        params.gait_between_sd, params.gait_within_sd, horizons,
    )
    meds = cohort.indices["medication_on_time"]
    for hi, h in enumerate(horizons):
        k = meds[:, :h].sum(axis=1)
        for xv in (0, 1):
            a, b = params.med_beta[xv]
            total[:, hi, xv] += betaln(a + k, b + h - k) - betaln(a, b)
    return total


def bayes_posterior(cohort: Cohort, claim_types: list[ClaimType], horizons: list[int],
                    params: GeneratorParams = GeneratorParams()) -> np.ndarray:
    """P(x | first h releases) under the true generator. -> (N, H, 2)."""
    log_prior = np.log([1.0 - params.prevalence, params.prevalence])
    lp = bayes_log_lik(cohort, claim_types, horizons, params) + log_prior
    return np.exp(lp - logsumexp(lp, axis=2, keepdims=True))
