# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests of the properties the meter's guarantee rests on."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from scipy.stats import binom

from twin_odometer.claims import ClaimType, make_claim, release_schema
from twin_odometer.experiment import poisson_binomial_sf, realised_check, run
from twin_odometer.meter import Odometer, charge, joint_leakage, new_state, preview
from twin_odometer.model import ClaimModel, PopulationModel, fit_population_model
from twin_odometer.synth import generate_cohort

SCHEMA = release_schema()
ORDER = [ct.quantity for ct in SCHEMA]


@pytest.fixture(scope="module")
def fitted():
    fit = generate_cohort(800, 20, seed=1, claim_types=SCHEMA)
    model = fit_population_model(fit.x, fit.indices, SCHEMA, n_classes=3)
    stream = generate_cohort(200, 10, seed=2, claim_types=SCHEMA)
    return model, stream


def test_released_value_lies_in_its_raw_interval():
    rng = np.random.default_rng(0)
    for ct in SCHEMA[:2]:
        raw = rng.uniform(ct.low - 2, ct.high + 2, 10_000)
        lo, hi = ct.raw_interval(ct.index_of_raw(raw))
        assert np.all((lo <= raw) & (raw < hi))
        idx = ct.index_of_raw(raw)
        assert all(ct.index_of_value(ct.value_of(i)) == i for i in np.unique(idx))


def test_reading_never_decreases_and_bounds_leakage(fitted):
    model, stream = fitted
    state = new_state(model, stream.n)
    prev = state.reading.copy()
    cap = -np.log(model.prior.min())
    for day in range(stream.indices[ORDER[0]].shape[1]):
        for q in ORDER:
            charge(model, state, q, stream.indices[q][:, day])
            now = joint_leakage(model, state)
            assert np.all(state.reading >= prev)
            assert np.all(state.reading >= now - 1e-12)
            assert np.all(state.per_claim_sum >= now - 1e-9)  # chain rule
            assert np.all(now <= cap + 1e-12)
            prev = state.reading.copy()


def test_posterior_ceiling_holds_for_every_value(fitted):
    model, stream = fitted
    state = new_state(model, stream.n)
    for day in range(5):
        for q in ORDER:
            charge(model, state, q, stream.indices[q][:, day])
    post = np.exp(state.log_post)
    assert np.all(post <= model.prior * np.exp(state.reading)[:, None] + 1e-12)


def test_preview_is_a_worst_case(fitted):
    model, stream = fitted
    state = new_state(model, 20)
    for day in range(3):
        for q in ORDER:
            charge(model, state, q, stream.indices[q][:20, day])
    for ct in SCHEMA:
        worst = preview(model, state, ct.quantity)
        for v in range(ct.n_values):
            s = copy.deepcopy(state)
            rise = charge(model, s, ct.quantity, np.full(20, v))
            assert np.all(rise <= worst + 1e-12)


def test_uninformative_claim_costs_nothing():
    ct = ClaimType("noise", "u", 1.0, 0.0, 3.0)
    theta = np.log(np.array([0.1, 0.2, 0.3, 0.4]))
    cm = ClaimModel(ct, np.log(np.full((2, 1), 1.0)), np.tile(theta, (2, 1, 1)))
    model = PopulationModel(np.log([0.9, 0.1]), {"noise": cm})
    state = new_state(model, 4)
    for v in range(4):
        assert np.allclose(charge(model, state, "noise", np.full(4, v)), 0.0)
    assert np.allclose(state.reading, 0.0)


def test_accounts_are_per_recipient_and_untyped_claims_are_refused(fitted):
    model, stream = fitted
    meter = Odometer(model)
    sleep = SCHEMA[0]
    meter.charge("caregiver", make_claim(sleep, 0, "day 1"))
    assert meter.reading("caregiver") > 0
    assert meter.reading("clinician") == 0
    with pytest.raises(KeyError):
        meter.charge("caregiver", make_claim(ClaimType("mood", "score", 1.0, 0, 5), 2, "day 1"))
    with pytest.raises(ValueError):
        coarse = ClaimType(sleep.quantity, sleep.unit, 1.0, sleep.low, sleep.high)
        meter.charge("caregiver", make_claim(coarse, 1, "day 1"))


def test_poisson_binomial_matches_binomial():
    probs = np.full(40, 0.3)
    for k in (0, 5, 12, 25, 40):
        assert poisson_binomial_sf(k, probs) == pytest.approx(binom.sf(k - 1, 40, 0.3), abs=1e-12)


def test_realised_check_flags_real_extra_knowledge():
    rng = np.random.default_rng(3)
    n = 2000
    x = (rng.random(n) < 0.12).astype(int)
    bound = np.full(n, 0.1)  # claims P(impaired) is never believable above ~13%
    # An attacker that really knows x, stated with confidence.
    q1 = np.where(x == 1, 0.9, 0.05)
    post = np.column_stack([1 - q1, q1])
    prior = np.array([0.88, 0.12])
    assert not realised_check(post, prior, bound, x, prior, 0.05)["passed"]
    # An attacker that is just as confident but knows nothing.
    q1 = np.where(rng.random(n) < 0.12, 0.9, 0.05)
    post = np.column_stack([1 - q1, q1])
    assert realised_check(post, prior, bound, x, prior, 0.05)["passed"]


def test_experiment_runs_end_to_end():
    cfg = {
        "cohorts": {"fit_persons": 500, "fit_days": 10, "fit_seed": 1, "attack_persons": 500,
                    "attack_seed": 2, "test_persons": 150, "test_seed": 3, "days": 4},
        "releases": {"sleep_precision_h": 0.5, "gait_precision_mps": 0.05, "order": ORDER},
        "meter": {"profiles_per_claim": 3, "smoothing": 0.5, "bootstrap_resamples": 2,
                  "bootstrap_seed": 4, "bound_quantile": 0.95},
        "attack": {"seed": 5},
        "check": {"horizons": [1, 4], "max_share_over_bound": 0.05, "alpha": 0.05, "primary": "realised"},
    }
    out = run(cfg, log=lambda s: None)
    assert [r["horizon"] for r in out["results"]] == [1, 4]
    assert all(0.0 <= r["trained_auroc"] <= 1.0 for r in out["results"])
