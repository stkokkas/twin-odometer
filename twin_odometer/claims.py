# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed claims.

Every output a twin releases is reduced to a list of typed claims before the
meter charges it. A claim says one thing about one quantity, in one unit, for
one time window, at a stated precision. The precision is what makes a claim
countable: a quantity released at 0.5 h precision can take only a finite set of
values, and the meter needs that set.

In this minimal version the claims are produced directly by the synthetic
twin. The free-text claim extractor planned in the proposal is not included.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ClaimType:
    """A kind of claim the twin can release, with the precision it uses.

    For a numeric quantity, released values are ``low, low + precision, ...,
    high``; anything below ``low`` or above ``high`` is released as the end
    value. For a yes/no quantity, ``precision``, ``low`` and ``high`` are None.
    """

    quantity: str
    unit: str
    precision: float | None = None
    low: float | None = None
    high: float | None = None

    @property
    def is_binary(self) -> bool:
        return self.precision is None

    @property
    def n_values(self) -> int:
        if self.is_binary:
            return 2
        return int(round((self.high - self.low) / self.precision)) + 1

    def index_of_raw(self, raw: np.ndarray) -> np.ndarray:
        """Map raw measurements to the index of the value that is released."""
        raw = np.asarray(raw)
        if self.is_binary:
            return raw.astype(np.int64)
        idx = np.floor((raw - self.low) / self.precision + 0.5).astype(np.int64)
        return np.clip(idx, 0, self.n_values - 1)

    def value_of(self, index: np.ndarray | int) -> np.ndarray | float:
        """The released value for a value index."""
        if self.is_binary:
            return np.asarray(index).astype(bool)
        return self.low + np.asarray(index) * self.precision

    def index_of_value(self, value: float | bool) -> int:
        """The value index of a released value (inverse of value_of)."""
        if self.is_binary:
            return int(bool(value))
        idx = int(round((float(value) - self.low) / self.precision))
        if not 0 <= idx < self.n_values:
            raise ValueError(f"{value} is not a value {self.quantity} can take")
        return idx

    def raw_interval(self, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The interval of raw measurements that is released as ``index``.

        Used by the Bayes-optimal attacker, which knows the generator. The
        intervals match ``index_of_raw`` exactly: index k covers
        [low + (k - 0.5) * precision, low + (k + 0.5) * precision), and the end
        values extend to minus and plus infinity.
        """
        if self.is_binary:
            raise ValueError("yes/no claims have no raw interval")
        index = np.asarray(index)
        lower = self.low + (index - 0.5) * self.precision
        upper = self.low + (index + 0.5) * self.precision
        lower = np.where(index == 0, -np.inf, lower)
        upper = np.where(index == self.n_values - 1, np.inf, upper)
        return lower, upper


@dataclass(frozen=True)
class Claim:
    """One released claim: what the recipient actually receives."""

    quantity: str
    unit: str
    window: str
    value: float | bool
    precision: float | None

    def __str__(self) -> str:
        if self.precision is None:
            return f"{self.quantity}={'yes' if self.value else 'no'} ({self.window})"
        return (
            f"{self.quantity}={self.value:g} {self.unit} "
            f"(±{self.precision / 2:g}, {self.window})"
        )


def make_claim(claim_type: ClaimType, index: int, window: str) -> Claim:
    value = claim_type.value_of(int(index))
    value = bool(value) if claim_type.is_binary else round(float(value), 10)
    return Claim(claim_type.quantity, claim_type.unit, window, value, claim_type.precision)


# The release schema used by the experiment: what a twin sends to a caregiver
# app once a day. Precisions are set in experiment.toml. The ranges are
# deliberately narrow: values beyond them are released as "4.5 h or less",
# "9.5 h or more" and so on, because rare extreme values carry the most
# information about the person.
SLEEP_RANGE_H = (4.5, 9.5)
GAIT_RANGE_MPS = (0.60, 1.40)


def release_schema(sleep_precision_h: float = 0.5, gait_precision_mps: float = 0.05) -> list[ClaimType]:
    for p, (lo, hi) in ((sleep_precision_h, SLEEP_RANGE_H), (gait_precision_mps, GAIT_RANGE_MPS)):
        steps = (hi - lo) / p
        if not math.isclose(steps, round(steps), abs_tol=1e-9):
            raise ValueError(f"precision {p} must divide the range {lo}..{hi}")
    return [
        ClaimType("sleep_duration", "h", sleep_precision_h, *SLEEP_RANGE_H),
        ClaimType("gait_speed", "m/s", gait_precision_mps, *GAIT_RANGE_MPS),
        ClaimType("medication_on_time", "yes/no"),
    ]
