# SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
# SPDX-License-Identifier: Apache-2.0
"""The minimal deciding experiment, end to end.

    python -m twin_odometer.experiment

1. Generate three separate synthetic cohorts (meter fitting, attacker
   training, held-out test).
2. Fit the meter's population model, and refit it on bootstrap resamples.
3. Stream each test person's daily releases to one recipient through the
   meter and read the odometer after each horizon.
4. Attack the same streams with a trained classifier and with the
   Bayes-optimal attacker that knows the generator.
5. Print and save bound against attack gain, and the pre-registered check.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.metrics import roc_auc_score

from . import __version__
from .attack import features, gain, train_attacker
from .claims import release_schema
from .meter import ceiling_on, charge, new_state
from .model import fit_population_model
from .synth import Cohort, GeneratorParams, bayes_posterior, generate_cohort

ROOT = Path(__file__).resolve().parent.parent


def run_meter(model, cohort: Cohort, order: list[str], horizons: list[int]):
    """Stream every person's releases through the meter.

    Returns the odometer reading and the per-claim sum after each horizon,
    each (N, H).
    """
    state = new_state(model, cohort.n)
    reading = np.empty((cohort.n, len(horizons)))
    per_claim = np.empty((cohort.n, len(horizons)))
    hi = 0
    for day in range(max(horizons)):
        for q in order:
            charge(model, state, q, cohort.indices[q][:, day])
        if day + 1 == horizons[hi]:
            reading[:, hi] = state.reading
            per_claim[:, hi] = state.per_claim_sum
            hi += 1
    return reading, per_claim


def poisson_binomial_sf(k: int, probs: np.ndarray) -> float:
    """P(K >= k) where K is a sum of independent Bernoulli(probs)."""
    pmf = np.array([1.0])
    for p in probs:
        nxt = np.zeros(len(pmf) + 1)
        nxt[:-1] += pmf * (1.0 - p)
        nxt[1:] += pmf * p
        pmf = nxt
    return float(min(1.0, pmf[k:].sum()))


def realised_check(posterior: np.ndarray, attacker_prior: np.ndarray, bound: np.ndarray,
                   x: np.ndarray, meter_prior: np.ndarray, alpha: float) -> dict:
    """Does the attacker actually know more than the bound allows?

    The bound says P(v | releases) <= meter_prior[v] * exp(bound) for every
    value v. So among any persons picked using their releases, the share whose
    attribute equals a value v cannot be expected to exceed the average of
    those ceilings. We pick the persons where the attacker claims more than
    the bound allows, take the value it claims, and test (one-sided, exact)
    whether that value is true more often than the ceilings allow. A stated
    belief that is merely overconfident does not fail this test; real extra
    knowledge does.
    """
    ratios = np.log(posterior) - np.log(attacker_prior)
    claimed = ratios.argmax(axis=1)
    picked = ratios.max(axis=1) > bound
    n = int(picked.sum())
    if n == 0:
        return {"picked": 0, "actual_rate": None, "allowed_rate": None, "p_value": 1.0, "passed": True}
    ceilings = ceiling_on(meter_prior[claimed[picked]], bound[picked])
    hits = int(np.sum(x[picked] == claimed[picked]))
    p_value = poisson_binomial_sf(hits, ceilings)
    return {
        "picked": n,
        "actual_rate": hits / n,
        "allowed_rate": float(ceilings.mean()),
        "p_value": p_value,
        "passed": p_value >= alpha,
    }


def _subset(cohort: Cohort, idx: np.ndarray) -> Cohort:
    return Cohort(cohort.x[idx], {q: v[idx] for q, v in cohort.indices.items()})


def run(cfg: dict, log=print) -> dict:
    t0 = time.time()
    c, r, m, a, chk = cfg["cohorts"], cfg["releases"], cfg["meter"], cfg["attack"], cfg["check"]
    horizons = sorted(chk["horizons"])
    if horizons[-1] > c["days"]:
        raise ValueError("a horizon is longer than the simulated stream")
    schema = release_schema(r["sleep_precision_h"], r["gait_precision_mps"])
    params = GeneratorParams()

    log("Generating synthetic cohorts ...")
    fit = generate_cohort(c["fit_persons"], c["fit_days"], c["fit_seed"], schema, params)
    train = generate_cohort(c["attack_persons"], c["days"], c["attack_seed"], schema, params)
    test = generate_cohort(c["test_persons"], c["days"], c["test_seed"], schema, params)

    log("Fitting the meter's population model ...")
    fit_kw = dict(n_classes=m["profiles_per_claim"], alpha=m["smoothing"])
    model = fit_population_model(fit.x, fit.indices, schema, **fit_kw)
    point, per_claim = run_meter(model, test, r["order"], horizons)

    log(f"Refitting on {m['bootstrap_resamples']} bootstrap resamples ...")
    rng = np.random.default_rng(m["bootstrap_seed"])
    boot = []
    for _ in range(m["bootstrap_resamples"]):
        sub = _subset(fit, rng.integers(0, fit.n, fit.n))
        mb = fit_population_model(sub.x, sub.indices, schema, **fit_kw)
        boot.append(run_meter(mb, test, r["order"], horizons)[0])
    bound = np.quantile(np.stack(boot), m["bound_quantile"], axis=0) if boot else point

    log("Running the attacks ...")
    true_prior = np.array([1 - params.prevalence, params.prevalence])
    bayes = bayes_posterior(test, schema, horizons, params)
    attack_prior = np.array([1 - train.x.mean(), train.x.mean()])

    prior1 = float(model.prior[1])
    rows = []
    per_person = {"id": np.arange(test.n), "impaired": test.x}
    for hi, h in enumerate(horizons):
        clf = train_attacker(features(train.indices, schema, h), train.x, a["seed"])
        q = clf.predict_proba(features(test.indices, schema, h))
        g_trained = gain(q, attack_prior)
        g_bayes = gain(bayes[:, hi], true_prior)
        b = bound[:, hi]
        over_trained = float(np.mean(g_trained > b))
        meter_prior = model.prior
        real_trained = realised_check(q, attack_prior, b, test.x, meter_prior, chk["alpha"])
        real_bayes = realised_check(bayes[:, hi], true_prior, b, test.x, meter_prior, chk["alpha"])
        rows.append({
            "horizon": h,
            "bound_median": float(np.median(b)),
            "bound_p90": float(np.quantile(b, 0.9)),
            "ceiling_impaired_at_median_bound": float(ceiling_on(prior1, np.median(b))),
            "share_bound_says_nothing": float(np.mean(ceiling_on(prior1, b) >= 1.0)),
            "reading_point_fit_median": float(np.median(point[:, hi])),
            "per_claim_sum_median": float(np.median(per_claim[:, hi])),
            "per_claim_sum_share_says_nothing": float(np.mean(ceiling_on(prior1, per_claim[:, hi]) >= 1.0)),
            "trained_auroc": float(roc_auc_score(test.x, q[:, 1])),
            "trained_gain_median": float(np.median(g_trained)),
            "trained_gain_p90": float(np.quantile(g_trained, 0.9)),
            "trained_share_over_bound": over_trained,
            "bayes_auroc": float(roc_auc_score(test.x, bayes[:, hi, 1])),
            "bayes_gain_median": float(np.median(g_bayes)),
            "bayes_share_over_bound": float(np.mean(g_bayes > b)),
            "trained_share_over_point_fit": float(np.mean(g_trained > point[:, hi])),
            "bayes_share_over_point_fit": float(np.mean(g_bayes > point[:, hi])),
            "trained_realised": real_trained,
            "bayes_realised": real_bayes,
            "check_stated_passed": over_trained <= chk["max_share_over_bound"],
            "check_realised_passed": real_trained["passed"],
            "check_passed": (real_trained["passed"] if chk["primary"] == "realised"
                             else over_trained <= chk["max_share_over_bound"]),
        })
        per_person[f"bound_{h}"] = b
        per_person[f"reading_point_fit_{h}"] = point[:, hi]
        per_person[f"per_claim_sum_{h}"] = per_claim[:, hi]
        per_person[f"trained_gain_{h}"] = g_trained
        per_person[f"bayes_gain_{h}"] = g_bayes

    return {
        "twin_odometer_version": __version__,
        "config": cfg,
        "meter_prior_impaired": prior1,
        "test_prevalence": float(test.x.mean()),
        "results": rows,
        "per_person": per_person,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "platform": platform.platform(),
        },
        "seconds": round(time.time() - t0, 1),
    }


def format_table(out: dict) -> str:
    rows = out["results"]
    hs = [f"{r['horizon']} release{'s' if r['horizon'] != 1 else ''}" for r in rows]
    width = 58
    lines = [
        f"{'':{width}}" + "".join(f"{h:>14}" for h in hs),
    ]

    def line(label, key, fmt):
        lines.append(f"{label:{width}}" + "".join(f"{fmt(r[key]):>14}" for r in rows))

    nats = lambda v: f"{v:.3f}"
    pct = lambda v: f"{100 * v:.1f}%"
    real = lambda d: "-" if not d["picked"] else f"{100 * d['actual_rate']:.0f}% / {100 * d['allowed_rate']:.0f}%"
    line("Meter reading (the bound), median, nats", "bound_median", nats)
    line(f"  = ceiling on P(impaired), from a {100 * out['meter_prior_impaired']:.1f}% prior", "ceiling_impaired_at_median_bound", pct)
    line("  persons for whom the bound says nothing", "share_bound_says_nothing", pct)
    line("Per-claim sum (textbook composition), median, nats", "per_claim_sum_median", nats)
    line("  persons for whom it says nothing", "per_claim_sum_share_says_nothing", pct)
    lines.append("Trained attacker (gradient boosting, calibrated)")
    line("  AUROC", "trained_auroc", lambda v: f"{v:.3f}")
    line("  gain, median (nats)", "trained_gain_median", nats)
    line("  persons whose stated belief exceeds the bound", "trained_share_over_bound", pct)
    line("    of them, claim true / most the bound allows", "trained_realised", real)
    lines.append("Bayes-optimal attacker (knows the generator; for information)")
    line("  AUROC", "bayes_auroc", lambda v: f"{v:.3f}")
    line("  gain, median (nats)", "bayes_gain_median", nats)
    line("  persons whose stated belief exceeds the bound", "bayes_share_over_bound", pct)
    line("    of them, claim true / most the bound allows", "bayes_realised", real)
    chk = out["config"]["check"]
    verdict = lambda v: "PASS" if v else "FAIL"
    lines.append("-" * (width + 14 * len(rows)))
    tag = {"stated": "", "realised": ""}
    tag[chk["primary"]] = " [primary]"
    line(f"Check A: stated belief above bound <= {100 * chk['max_share_over_bound']:g}%" + tag["stated"],
         "check_stated_passed", verdict)
    line(f"Check B: claims not true more often than allowed{tag['realised']}", "check_realised_passed", verdict)
    lines.append(f"  (B: one-sided exact test, alpha {chk['alpha']:g}, on the persons in the row above)")
    return "\n".join(lines)


def save(out: dict, out_dir: Path, table: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_person = out.pop("per_person")
    (out_dir / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(out_dir / "per_person.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = list(per_person)
        w.writerow(keys)
        for i in range(len(per_person["id"])):
            w.writerow([f"{per_person[k][i]:.6g}" if k not in ("id", "impaired") else int(per_person[k][i]) for k in keys])
    (out_dir / "results.txt").write_text(table + "\n")
    out["per_person"] = per_person


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=str(ROOT / "experiment.toml"))
    p.add_argument("--out", default=str(ROOT / "results"))
    args = p.parse_args(argv)
    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)

    out = run(cfg, log=lambda s: print(s, file=sys.stderr))
    table = format_table(out)
    print()
    print("Twin Odometer: bound against attack gain (synthetic data only)")
    print(f"Hidden attribute: cognitive impairment, {100 * out['test_prevalence']:.1f}% "
          f"of {len(out['per_person']['id'])} held-out synthetic persons")
    print("Recipient: one caregiver app, one release a day "
          "(sleep, gait speed, medication on time)")
    print()
    print(table)
    print()
    save(out, Path(args.out), table)
    print(f"Saved results to {args.out}/ in {out['seconds']} s.")
    # A failed check is a result, not a software error, so the exit code is 0.
    return 0


if __name__ == "__main__":
    sys.exit(main())
