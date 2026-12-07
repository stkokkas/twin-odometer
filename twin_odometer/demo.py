# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
"""Watch the meter move: one synthetic person, two recipients, a ceiling.

    python -m twin_odometer.demo [--ceiling 0.5] [--person 0]

The caregiver app gets sleep, gait speed and medication timing every day. The
clinician gets gait speed once a week. Each recipient has its own account.
Before each claim, the twin asks the meter for the worst case: if any value the
claim could take would push that recipient's reading past the ceiling, the
claim is withheld. The decision uses only what the recipient already has, so
withholding does not itself leak the value.
"""

from __future__ import annotations

import argparse
import tomllib

import numpy as np

from .claims import make_claim, release_schema
from .experiment import ROOT
from .meter import Odometer, ceiling_on
from .model import fit_population_model
from .synth import generate_cohort

SHORT = {"sleep_duration": "sleep", "gait_speed": "gait", "medication_on_time": "meds on time"}


def _fmt(claim) -> str:
    if claim.precision is None:
        return f"{SHORT[claim.quantity]} {'yes' if claim.value else 'no'}"
    return f"{SHORT[claim.quantity]} {claim.value:g} {claim.unit}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Watch the meter move for one synthetic person.")
    p.add_argument("--ceiling", type=float, default=1.0, help="ceiling in nats for every recipient")
    p.add_argument("--person", type=int, default=0, help="which impaired synthetic person to show")
    p.add_argument("--days", type=int, default=30)
    args = p.parse_args(argv)

    with open(ROOT / "experiment.toml", "rb") as f:
        cfg = tomllib.load(f)
    c, r, m = cfg["cohorts"], cfg["releases"], cfg["meter"]
    schema = release_schema(r["sleep_precision_h"], r["gait_precision_mps"])
    by_q = {ct.quantity: ct for ct in schema}

    fit = generate_cohort(c["fit_persons"], c["fit_days"], c["fit_seed"], schema)
    model = fit_population_model(fit.x, fit.indices, schema, m["profiles_per_claim"], m["smoothing"])
    people = generate_cohort(200, args.days, c["test_seed"] + 1, schema)
    who = np.flatnonzero(people.x == 1)[args.person]

    meter = Odometer(model)
    prior = float(model.prior[1])
    print(f"One synthetic person who has the hidden attribute. Prior P(impaired) = {100 * prior:.1f}%.")
    print(f"Ceiling: {args.ceiling:g} nats for each recipient, so no recipient may ever be able to believe")
    print(f"P(impaired) above {100 * float(ceiling_on(prior, args.ceiling)):.1f}%. 'held' = withheld by the worst-case check.\n")
    print(f"{'day':>3}  {'caregiver app gets':<44}{'reading':>8}{'max belief':>11}   {'clinician':>9}")
    plan = [("caregiver_app", q) for q in r["order"]]
    for day in range(args.days):
        window = f"day {day + 1}"
        sent = []
        todays = plan + ([("clinician", "gait_speed")] if day % 7 == 6 else [])
        for recipient, q in todays:
            if not meter.would_fit(recipient, q, args.ceiling):
                if recipient == "caregiver_app":
                    sent.append(f"{SHORT[q]} held")
                continue
            claim = make_claim(by_q[q], people.indices[q][who, day], window)
            meter.charge(recipient, claim)
            if recipient == "caregiver_app":
                sent.append(_fmt(claim))
        clin = f"{meter.reading('clinician'):.3f}" if "clinician" in meter.accounts else "-"
        print(f"{day + 1:>3}  {', '.join(sent):<44}{meter.reading('caregiver_app'):>8.3f}"
              f"{100 * meter.most_believable('caregiver_app'):>10.1f}%   {clin:>9}")
    print()
    for rec in meter.accounts:
        n = sum(1 for e in meter.ledger if e.recipient == rec)
        print(f"{rec}: {n} claims released, reading {meter.reading(rec):.3f} nats, "
              f"P(impaired) can never have been believed above {100 * meter.most_believable(rec):.1f}% "
              f"(leakage right now {meter.leakage_now(rec):.3f}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
