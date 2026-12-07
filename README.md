<!--
SPDX-FileCopyrightText: 2026 The Twin Odometer contributors
SPDX-License-Identifier: Apache-2.0
-->

# Twin Odometer

A person-held meter for what a health twin's outputs reveal over time.

A personal health twin answers questions: a risk score for a clinician, a daily
summary for a caregiver app, an export for a study. Each answer looks harmless,
but together, over months, they can let the recipient work out something the
person never chose to share. Access logs record what left the device. This
meter estimates what the recipient can now infer, keeps one account per
recipient, and reports a ceiling on how far that recipient's belief about one
hidden attribute can have moved.

This repository is the minimal working version that goes with an application
to the OSF open call 2026/27. **It uses synthetic data only.**

## Run it

One command, on Linux or macOS with Python 3.11 to 3.13:

```sh
make reproduce
```

It creates `.venv/`, installs the pinned dependencies and runs the experiment.
Without `make`:

```sh
python3 -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m twin_odometer.experiment
```

It takes under a minute on a laptop, needs no GPU and no paid service, and
uses the network only to install packages. Results are printed and written to
`results/` (`results.txt`, `results.json`, `per_person.csv`).

Also: `make test` runs the tests, and `make demo` (or
`python -m twin_odometer.demo`) shows the meter moving day by day for one
synthetic person with two recipients and a ceiling.

## What the experiment does

1. **Synthetic people.** Three separate cohorts are generated from fixed seeds:
   6,000 people to fit the meter's population model, 6,000 to train the
   attacker, and 1,000 held-out test people that neither has seen. About 12%
   have the hidden attribute, cognitive impairment, which shifts their
   typical sleep, gait speed and medication timing a little.
2. **Releases.** For each test person, the twin sends a caregiver app one
   release a day for 30 days, made of three typed claims: sleep (0.5 h
   precision), gait speed (0.05 m/s) and whether medication was taken on time.
3. **The meter.** It reads each claim and updates that recipient's account.
   The reading is in nats; with prior p, a reading R means the recipient can
   never have believed "impaired" more than p × e^R.
4. **The attacks.** A gradient-boosted classifier, trained on the separate
   cohort, estimates each test person's attribute from the same releases. A
   Bayes-optimal attacker that knows the generator exactly gives the best any
   attacker could do on this data.
5. **The check.** The meter's bound is compared with each attacker's gain
   after 1 and 30 releases. The thresholds are fixed in `experiment.toml`
   before the run.

## Reference output

```
                                                               1 release   30 releases
Meter reading (the bound), median, nats                            0.150         0.758
  = ceiling on P(impaired), from a 12.5% prior                     14.6%         26.8%
  persons for whom the bound says nothing                           0.0%          1.4%
Per-claim sum (textbook composition), median, nats                 0.176         3.855
  persons for whom it says nothing                                  0.0%         93.1%
Trained attacker (gradient boosting, calibrated)
  AUROC                                                            0.642         0.784
  gain, median (nats)                                              0.039         0.072
  persons whose stated belief exceeds the bound                     9.4%          0.5%
    of them, claim true / most the bound allows                22% / 27%     20% / 21%
Bayes-optimal attacker (knows the generator; for information)
  AUROC                                                            0.648         0.794
  gain, median (nats)                                              0.050         0.088
  persons whose stated belief exceeds the bound                     1.0%          0.4%
    of them, claim true / most the bound allows                10% / 24%     50% / 29%
--------------------------------------------------------------------------------------
Check A: stated belief above bound <= 5%                            FAIL          PASS
Check B: claims not true more often than allowed [primary]          PASS          PASS
  (B: one-sided exact test, alpha 0.05, on the persons in the row above)
```

Small differences in the last digit are possible across platforms.

## How to read it

**The per-claim sum is not usable over time.** The usual way to compose
leakage charges each claim separately and adds the charges up. That is a valid
bound, but it counts every move of the recipient's belief, up and down, so
after 30 days it allows any belief at all for most people. The meter instead
holds the whole ledger and computes the leakage of everything the recipient has
received in one step, keeping the highest value ever reached. That reading
also never goes down and never resets, but it stays meaningful: after 30 days
the median person's ceiling on P(impaired) is about 27%, against a 12.5% prior.

**Two checks, because an attacker can be overconfident.** Check A is the
wording in the draft proposal: the attacker's stated belief may exceed the
bound for at most 5% of people. A tight bound fails that check against any
slightly noisy attacker, even one that knows nothing more: at one release the
trained attacker's stated belief exceeds the bound for about 9% of people,
while the Bayes-optimal attacker's does so for 1%. Check B asks the question
that matters: among the people where the attacker claims more than the bound
allows, is its claim actually true more often than the bound allows? An
exact one-sided test answers it. Check B is the primary check in
`experiment.toml`; setting `primary = "stated"` switches back to A.

## The method in short

For a hidden attribute x and the claims y₁…yₙ one recipient has received,
with p₀ the prior and pₙ(x) = P(x | y₁…yₙ) under the population model:

- **Leakage** (pointwise maximal leakage, Saeidian et al.):
  Lₙ = log maxₓ pₙ(x) / p₀(x). It bounds the recipient's belief in every value of x,
  pₙ(x) ≤ p₀(x)·e^Lₙ, and the gain in guessing any function of x.
- **Reading:** Rₙ = max(L₁, …, Lₙ). It never decreases and never resets.
- **Per-claim sum** (for comparison): the sum of each claim's leakage given
  the claims before it. It is at least Lₙ but becomes very loose.
- **Adaptive releases:** if what is released next is decided only from what
  the recipient already has, the reading stays valid.
- **Withholding safely:** `preview` gives the worst-case reading after the next
  claim, over every value it could take. A decision to withhold based on it
  depends only on what the recipient already has, so it leaks nothing further.
- **Population model:** for each claim type, a small number of latent personal
  profiles per value of x (a latent-class model), fitted by EM. Bootstrap
  refits give the reported bound as the 95th percentile per person, which
  covers estimation error in the model.

The guarantee holds only as far as the population model is right. The
experiment exists to measure how often it is not.

## What this version does not include yet

These are the parts of the proposal that the funded project would add:

- free-text outputs: the claim extractor and the language-model attacker
- 365-day release streams and cohorts from Synthea or the foundation's generators
- colluding recipients (pooling two recipients' streams as an attack)
- the cost in usefulness: frailty-risk discrimination, facts reaching the clinician, releases withheld per year
- coarsening a claim (for example sleep to 1 h) as an alternative to withholding it
- recomputing bounds under a deliberately wrong prior
- reading a FHIR R4 release stream and a disclosure log

## Known limits

- The meter's model is fitted to data from the same generator as the test
  people. Real twins would face a larger gap between model and reality.
- Worst-case withholding is strict. A single "medication not on time" already
  moves P(impaired) from 12.5% to about 22% under the model, so a low ceiling
  stops releases early. Narrow released ranges ("4.5 h or less") help, because
  rare extreme values carry the most information.

## Repository layout

```
experiment.toml           seeds, sizes, precisions and the fixed check thresholds
twin_odometer/claims.py   typed claims and released precisions
twin_odometer/model.py    the meter's population model (latent classes, EM)
twin_odometer/meter.py    leakage, the per-recipient odometer, worst-case preview
twin_odometer/synth.py    synthetic cohort generator and the Bayes-optimal attacker
twin_odometer/attack.py   the trained attacker
twin_odometer/experiment.py  the experiment and the results table
twin_odometer/demo.py     the meter moving for one person
tests/                    tests of the properties the guarantee rests on
```

## Data, licences and AI use

- Synthetic data only. No patient data, no pilot data and no code or data from
  any funded project are used.
- Code: Apache-2.0 (`LICENSE`). Every file carries an SPDX tag.
- The first version of this code was drafted with an AI assistant (Claude,
  Anthropic) and reviewed by the maintainer before publication. Commits made
  with AI assistance carry an `Assisted-by:` trailer.

To cite this software, see `CITATION.cff`.

## References

- S. Saeidian, G. Cervia, T. J. Oechtering, M. Skoglund. Pointwise maximal
  leakage. *IEEE Transactions on Information Theory*, 2023. arXiv:2205.04935.
- R. Rogers, A. Roth, J. Ullman, S. Vadhan. Privacy odometers and filters:
  pay-as-you-go composition. *NeurIPS 29*, 2016, 1921–1929. arXiv:1605.08294.
