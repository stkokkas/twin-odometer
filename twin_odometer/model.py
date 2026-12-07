# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
"""The meter's population model.

The meter needs P(released values | hidden attribute) to compute leakage. Daily
releases about one person are not independent: they share stable personal
traits (a person who sleeps little tends to sleep little every night). The
model therefore has one discrete latent "profile" per claim type and person:

    P(x)                         hidden attribute, x in {0, 1}
    P(z_c | x)                   profile of the person for claim type c
    P(value of claim c | z_c, x) one categorical distribution per profile

Profiles for different claim types are independent given x, and every release
of claim type c by the same person is drawn from the same profile. This is a
latent-class model, fitted by EM to a separate synthetic cohort in which x is
known. It is deliberately not the generator's own model (the generator uses
continuous traits), so the experiment also tests what happens when the meter's
model is only approximately right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .claims import ClaimType


@dataclass
class ClaimModel:
    claim_type: ClaimType
    log_w: np.ndarray  # (2, K) log P(z | x)
    log_theta: np.ndarray  # (2, K, V) log P(value | z, x)


@dataclass
class PopulationModel:
    log_prior: np.ndarray  # (2,) log P(x)
    claims: dict[str, ClaimModel]

    @property
    def prior(self) -> np.ndarray:
        return np.exp(self.log_prior)


def value_counts(indices: np.ndarray, n_values: int) -> np.ndarray:
    """Per-person counts of each released value. indices: (persons, days)."""
    n = indices.shape[0]
    counts = np.zeros((n, n_values))
    np.add.at(counts, (np.repeat(np.arange(n), indices.shape[1]), indices.ravel()), 1.0)
    return counts


def _fit_mixture(counts: np.ndarray, n_classes: int, alpha: float, n_iter: int, tol: float):
    """EM for a mixture of categorical distributions with repeated draws.

    Deterministic: persons are first split into ``n_classes`` equal groups by
    their mean value index, which gives ordered starting profiles.
    """
    n, v = counts.shape
    if n < n_classes:
        raise ValueError(f"need at least {n_classes} persons per group, got {n}")
    k = n_classes
    totals = counts.sum(axis=1)
    mean_index = (counts @ np.arange(v)) / np.maximum(totals, 1.0)
    order = np.argsort(mean_index, kind="stable")
    resp = np.zeros((n, k))
    resp[order, (np.arange(n) * k) // n] = 1.0

    prev = -np.inf
    for _ in range(n_iter):
        # M-step, with light Dirichlet smoothing so no value has probability 0.
        w = (resp.sum(axis=0) + 1.0) / (n + k)
        theta = resp.T @ counts + alpha
        theta /= theta.sum(axis=1, keepdims=True)
        log_w, log_theta = np.log(w), np.log(theta)
        # E-step.
        log_r = log_w + counts @ log_theta.T
        ll = logsumexp(log_r, axis=1)
        resp = np.exp(log_r - ll[:, None])
        total_ll = ll.sum()
        if total_ll - prev < tol * abs(total_ll):
            break
        prev = total_ll
    return log_w, log_theta


def fit_population_model(
    x: np.ndarray,
    indices: dict[str, np.ndarray],
    claim_types: list[ClaimType],
    n_classes: int = 8,
    alpha: float = 0.5,
    n_iter: int = 500,
    tol: float = 1e-8,
) -> PopulationModel:
    """Fit the model to a cohort with known x.

    x: (persons,) 0/1. indices: claim quantity -> (persons, days) released value indices.
    """
    x = np.asarray(x)
    n1 = x.sum()
    prior = np.array([(len(x) - n1 + 1.0), (n1 + 1.0)]) / (len(x) + 2.0)
    claims = {}
    for ct in claim_types:
        counts = value_counts(indices[ct.quantity], ct.n_values)
        log_w = np.empty((2, n_classes))
        log_theta = np.empty((2, n_classes, ct.n_values))
        for xv in (0, 1):
            lw, lt = _fit_mixture(counts[x == xv], n_classes, alpha, n_iter, tol)
            log_w[xv], log_theta[xv] = lw, lt
        claims[ct.quantity] = ClaimModel(ct, log_w, log_theta)
    return PopulationModel(np.log(prior), claims)
