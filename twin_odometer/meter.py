# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
"""Pointwise maximal leakage and the per-recipient odometer.

Notation: x is the hidden attribute, y_1, y_2, ... are the claims one recipient
has received, in order, and p_i(x) = P(x | y_1..y_i) under the population
model, with p_0 the prior.

Pointwise maximal leakage (PML; Saeidian et al., IEEE Trans. Inf. Theory 2023)
of everything received up to claim i is

    L_i = log max_x p_i(x) / p_0(x).

It bounds what the recipient can learn: for every value x,
P(x | y_1..y_i) <= p_0(x) * exp(L_i), and the same factor bounds the gain in
the chance of correctly guessing any function of x.

The odometer reading is the highest leakage the recipient has ever reached,

    R_n = max(L_1, ..., L_n),

so it never decreases and never resets, and at every point in time the
recipient's belief about any value of x is at most p_0(x) * exp(R_n).

Joint, not per-claim. The textbook way to compose leakage is to charge each
claim its conditional PML l_i = log max_x p_i(x) / p_{i-1}(x) and add the
charges up; since p_n / p_0 is the product of the per-step ratios,
L_n <= l_1 + ... + l_n. That sum is also a valid bound, but it adds up every
movement of the recipient's belief, up and down, so after a month of daily
releases it is far too loose to be useful. The meter holds the whole ledger on
the person's device, so it computes L_n directly. The per-claim sum is kept
in ``MeterState.per_claim_sum`` for comparison.

Adaptive releases. If what is released next (which quantity, at what
precision, or nothing) is decided only from what the recipient already has,
the posterior is computed exactly as above and the reading stays valid.
``preview`` gives the worst-case reading after the next claim, over every
value the claim could take. It depends only on what the recipient already has,
so a decision to withhold a claim based on it leaks nothing further. A
decision based on the value itself would leak.

The guarantee is relative to the population model. If the model is wrong,
the reading can be wrong; the experiment measures how often that happens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp

from .claims import Claim
from .model import PopulationModel


@dataclass
class MeterState:
    """Account state for one recipient, for a batch of persons at once."""

    log_lik: dict[str, np.ndarray]  # quantity -> (P, 2, K) log P(claims so far | z, x)
    terms: dict[str, np.ndarray]  # quantity -> (P, 2) log P(claims so far | x)
    log_post: np.ndarray  # (P, 2) log p_n(x)
    reading: np.ndarray  # (P,) R_n, the odometer reading, in nats
    per_claim_sum: np.ndarray  # (P,) l_1 + ... + l_n, for comparison only


def new_state(model: PopulationModel, n_persons: int = 1) -> MeterState:
    log_lik, terms = {}, {}
    for q, cm in model.claims.items():
        log_lik[q] = np.zeros((n_persons, 2, cm.log_w.shape[1]))
        terms[q] = np.zeros((n_persons, 2))
    log_post = np.tile(model.log_prior, (n_persons, 1))
    return MeterState(log_lik, terms, log_post, np.zeros(n_persons), np.zeros(n_persons))


def _normalise(lp: np.ndarray, axis: int = 1) -> np.ndarray:
    return lp - logsumexp(lp, axis=axis, keepdims=True)


def _other_terms(state: MeterState, quantity: str) -> np.ndarray:
    other = np.zeros_like(state.log_post)
    for q, t in state.terms.items():
        if q != quantity:
            other = other + t
    return other


def joint_leakage(model: PopulationModel, state: MeterState) -> np.ndarray:
    """L_n: the PML of everything received so far, under the model (not the running max)."""
    return np.maximum(np.max(state.log_post - model.log_prior, axis=1), 0.0)


def charge(model: PopulationModel, state: MeterState, quantity: str, value_index: np.ndarray) -> np.ndarray:
    """Record one released claim of ``quantity`` per person and update the account.

    value_index: (P,) index of the released value for each person.
    Returns how much the reading went up, per person, in nats.
    """
    cm = model.claims[quantity]
    value_index = np.asarray(value_index)
    state.log_lik[quantity] = state.log_lik[quantity] + np.moveaxis(cm.log_theta[:, :, value_index], -1, 0)
    state.terms[quantity] = logsumexp(cm.log_w[None] + state.log_lik[quantity], axis=2)
    new_post = _normalise(model.log_prior + _other_terms(state, quantity) + state.terms[quantity])
    step = np.maximum(np.max(new_post - state.log_post, axis=1), 0.0)  # >= 0 exactly; removes rounding noise
    state.log_post = new_post
    state.per_claim_sum = state.per_claim_sum + step
    before = state.reading
    state.reading = np.maximum(before, joint_leakage(model, state))
    return state.reading - before


def preview(model: PopulationModel, state: MeterState, quantity: str) -> np.ndarray:
    """Worst-case rise in the reading from the next ``quantity`` claim, over every value it could take."""
    cm = model.claims[quantity]
    hyp = state.log_lik[quantity][..., None] + cm.log_theta[None]  # (P, 2, K, V)
    hyp_terms = logsumexp(cm.log_w[None, :, :, None] + hyp, axis=2)  # (P, 2, V)
    base = (model.log_prior + _other_terms(state, quantity))[..., None]
    hyp_post = _normalise(base + hyp_terms, axis=1)
    worst = np.max(hyp_post - model.log_prior[None, :, None], axis=1).max(axis=1)  # (P,)
    return np.maximum(worst - state.reading, 0.0)


def ceiling_on(prior: float | np.ndarray, nats: float | np.ndarray) -> np.ndarray:
    """The most a recipient can believe a value of x, given its prior and a reading."""
    return np.minimum(1.0, np.asarray(prior) * np.exp(nats))


@dataclass
class LedgerEntry:
    recipient: str
    claim: Claim
    rise: float
    reading: float


@dataclass
class Odometer:
    """The person-held meter: one account per recipient, for one person.

    Claims whose quantity or precision the model does not know cannot be
    charged, so they raise an error: an output that cannot be typed and
    charged should not be released.
    """

    model: PopulationModel
    accounts: dict[str, MeterState] = field(default_factory=dict)
    ledger: list[LedgerEntry] = field(default_factory=list)

    def _account(self, recipient: str) -> MeterState:
        if recipient not in self.accounts:
            self.accounts[recipient] = new_state(self.model, 1)
        return self.accounts[recipient]

    def _index(self, claim: Claim) -> int:
        if claim.quantity not in self.model.claims:
            raise KeyError(f"the meter has no model for {claim.quantity!r}; do not release it")
        ct = self.model.claims[claim.quantity].claim_type
        if ct.precision != claim.precision:
            raise ValueError(
                f"{claim.quantity} released at precision {claim.precision}, "
                f"but the meter models precision {ct.precision}"
            )
        return ct.index_of_value(claim.value)

    def charge(self, recipient: str, claim: Claim) -> float:
        """Record a released claim. Returns how much the reading went up, in nats."""
        idx = self._index(claim)
        state = self._account(recipient)
        rise = float(charge(self.model, state, claim.quantity, np.array([idx]))[0])
        self.ledger.append(LedgerEntry(recipient, claim, rise, float(state.reading[0])))
        return rise

    def preview(self, recipient: str, quantity: str) -> float:
        return float(preview(self.model, self._account(recipient), quantity)[0])

    def would_fit(self, recipient: str, quantity: str, ceiling: float) -> bool:
        """True if the next ``quantity`` claim cannot push the reading past ``ceiling``."""
        return self.reading(recipient) + self.preview(recipient, quantity) <= ceiling

    def reading(self, recipient: str) -> float:
        return float(self._account(recipient).reading[0])

    def leakage_now(self, recipient: str) -> float:
        return float(joint_leakage(self.model, self._account(recipient))[0])

    def most_believable(self, recipient: str, x: int = 1) -> float:
        """Upper bound on P(x | everything this recipient received), at any time so far."""
        return float(ceiling_on(self.model.prior[x], self.reading(recipient)))
