# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
"""The trained attacker: an honest-but-curious recipient with a classifier.

It keeps every release it receives, summarises the stream into features and
uses a gradient-boosted classifier, trained on separate synthetic persons whose
attribute it knows, to estimate P(impaired | releases). Probabilities are
calibrated (Platt scaling, 5-fold) so that the attacker's stated belief can be
compared with the meter's bound.

The language-model attacker on free text described in the proposal is not part
of this minimal version.
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier

from .claims import ClaimType


def features(indices: dict[str, np.ndarray], claim_types: list[ClaimType], horizon: int) -> np.ndarray:
    """Summary features of the first ``horizon`` releases. -> (N, F)."""
    cols = []
    for ct in claim_types:
        values = np.asarray(ct.value_of(indices[ct.quantity][:, :horizon]), dtype=float)
        cols.append(values.mean(axis=1))
        if not ct.is_binary:
            cols += [values.std(axis=1), values.min(axis=1), values.max(axis=1)]
    return np.column_stack(cols)


def train_attacker(feats: np.ndarray, x: np.ndarray, seed: int) -> CalibratedClassifierCV:
    base = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
        early_stopping=False, random_state=seed,
    )
    model = CalibratedClassifierCV(base, method="sigmoid", cv=5)
    return model.fit(feats, x)


def gain(posterior: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """log max_x q(x) / prior(x): how far the attacker's belief moved, in nats.

    posterior: (N, 2), prior: (2,). Comparable with the meter's bound, which
    caps exactly this quantity.
    """
    with np.errstate(divide="ignore"):
        return np.max(np.log(posterior) - np.log(prior), axis=1)
