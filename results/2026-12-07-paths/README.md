# Useful-path formation and maintenance: local experiment 1

**Maintenance helped adaptation, but the overall efficiency gate failed.** The
learner formed and removed explicit predictive paths in C++, using 15,648 bytes
of peak learning-state payload versus 70,024 bytes for the validation-selected
fixed order-three model: **77.65% less payload**. However, accuracy preservation
failed in five of nine fresh seed/phase comparisons, and its instrumented CPU
time was **38.3–45.5 times the reference's** in these short local runs.

Against the ablation that can grow paths but never remove or replace active ones,
maintenance improved late-phase accuracy by **5.80–7.18 percentage points after
the first change** and **0.82–2.88 points after restoration**. Every prespecified
paired upper bound supported an improvement. This establishes a bounded benefit
of maintenance within this mechanism. It does not establish the most efficient
learning algorithm, superiority to published context-tree methods, or novelty.

All generation, learning, scoring and verification ran on the local machine.
The directory date is UTC; the campaign ran on December 6, 2026 in Chicago.
The [architecture and algorithm guide](../../docs/path-learning.md) explains the
mechanism without assuming knowledge of this project. The original
[speech experiment](../2026-12-06-local/README.md) and its power hooks are preserved.

## Design and frozen decisions

Each example supplies four events and then a binary target. Useful relationships
require one, two or three final events; one branch is intrinsically random.
Three 30,000-example phases change and restore the rules without notifying the
learner. Informative outcomes have 3% label noise. Expected oracle accuracy is
94.0625%. This deliberately sparse synthetic workload tests structural learning;
it is not a speech benchmark, general graph learning, or reinforcement learning.

The [plan](../../experiments/paths/PLAN.md) preceded development scores. Seed 11
was development, seed 23 validation, and seeds 47, 71 and 89 fresh evaluation.
Validation selected fixed order three as the smallest order within one accuracy
point of fixed order four in each phase's last 5,000 predictions. The
[freeze](freeze.json), recorded at **2026-12-07 00:22:19 UTC**, contains source and
binary hashes, settings, hardware and validation evidence. No learning semantics,
parameters or analysis criteria changed after viewing development results or
after freezing. A removal-iterator defect was found and fixed by correctness
tests before the first development stream; that invalid build produced no study
scores. A post-run independent audit was added after scoring, without changing
the frozen outcome analysis.

The primary gate required peak payload at most 50% of the selected reference,
and a one-sided upper 95% paired accuracy-loss bound at most one percentage point
in every seed/phase's last 5,000 examples. Maintenance required a strictly negative
upper loss bound against grow-only in phases B and C for every seed. Each bound
uses 10,000 paired resamples of contiguous 500-example blocks, seed 20261207.
These descriptive bounds are not simultaneous guarantees or universal claims
about dependent streams.

## Primary outcomes

Accuracy and loss are percentage points; positive loss means adaptive is worse.
Each row uses the final 5,000 examples of that phase. Every row passes the memory
condition; the final column combines memory and the accuracy bound.

| Seed | Phase | Adaptive accuracy | Fixed-3 accuracy | Loss | Upper 95% loss | Pass |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 47 | A | 93.22 | 94.36 | 1.14 | 1.48 | No |
| 47 | B, changed | 93.16 | 88.98 | -4.18 | -3.38 | Yes |
| 47 | C, restored | 91.64 | 93.90 | 2.26 | 2.98 | No |
| 71 | A | 92.56 | 94.36 | 1.80 | 2.40 | No |
| 71 | B, changed | 92.92 | 88.76 | -4.16 | -3.12 | Yes |
| 71 | C, restored | 91.56 | 93.22 | 1.66 | 2.26 | No |
| 89 | A | 92.78 | 94.54 | 1.76 | 2.12 | No |
| 89 | B, changed | 92.46 | 89.44 | -3.02 | -2.36 | Yes |
| 89 | C, restored | 93.04 | 93.08 | 0.04 | 0.48 | Yes |

The all-comparisons primary decision is **FAIL**. The adaptive method recovers
better after the first change, but loses stable-regime accuracy and sometimes
relearns slowly after restoration. Phase-specific wins do not satisfy the
predeclared overall criterion.

## Does maintenance earn its cost?

Grow-only uses the same utility gate, candidate budget and updates, but disables
active removal and replacement. Positive improvement means adaptive is better;
the upper loss column uses the opposite sign to match the frozen decision rule.

| Seed | Phase | Adaptive improvement over grow-only | Upper 95% loss vs grow-only |
| --- | --- | ---: | ---: |
| 47 | B | 5.80 | -5.20 |
| 47 | C | 0.82 | -0.08 |
| 71 | B | 7.18 | -6.52 |
| 71 | C | 2.14 | -1.80 |
| 89 | B | 6.66 | -5.82 |
| 89 | C | 2.88 | -2.30 |

The maintenance decision is **PASS**, narrowly for seed 47's restored phase.
This comparison tests the maintenance package (utility removal, inactivity
removal and replacement), not the contribution of each removal rule separately.
It does not establish that every deletion helps. In the first 2,000 restored-phase
examples, adaptive averages 82.35% accuracy versus grow-only's 86.97%: deletion
also creates a cost when old relationships become useful again.

The support-only ablation removes the utility gate as well as active maintenance.
Adaptive beats it in every late window; paired upper loss bounds are negative
throughout. To isolate the gate itself, compare grow-only with support-only:
late-window mean accuracy differs by 0.61 points in A, 0.05 in B, and 0.71 in C.
These are descriptive differences, without a separate predeclared significance
claim. They are much smaller than the maintenance benefit after the first change.

## Acquisition and adaptation costs

These are equal-weight means across the three evaluation seeds. Full-phase
accuracy includes every prediction, including the initially untrained model.

| Model | Full A | Full B | Full C | Last 5,000 A | Last 5,000 B | Last 5,000 C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Root | 49.97 | 49.88 | 50.35 | 49.57 | 50.03 | 50.59 |
| Fixed 1 | 85.37 | 85.29 | 85.26 | 85.30 | 85.06 | 85.44 |
| Fixed 2 | 91.16 | 85.86 | 87.37 | 91.44 | 91.19 | 91.13 |
| Fixed 3 | 94.13 | 85.19 | 91.20 | 94.42 | 89.06 | 93.40 |
| Fixed 4 | 94.06 | 85.41 | 90.24 | 94.42 | 88.57 | 91.77 |
| Adaptive | 90.66 | 90.72 | 89.98 | 92.85 | 92.85 | 92.08 |
| Grow only | 89.12 | 85.06 | 89.14 | 89.95 | 86.30 | 90.13 |
| Support only | 88.66 | 85.23 | 88.62 | 89.35 | 86.25 | 89.42 |

| Model | First 2,000 A | First 2,000 B | First 2,000 C | Full-phase log loss A / B / C, nats |
| --- | ---: | ---: | ---: | --- |
| Fixed 3 | 92.50 | 83.00 | 86.67 | 0.2005 / 0.3403 / 0.2518 |
| Adaptive | 78.50 | 83.88 | 82.35 | 0.2157 / 0.2206 / 0.2317 |
| Grow only | 78.43 | 83.52 | 86.97 | 0.2316 / 0.2885 / 0.2402 |
| Support only | 78.22 | 84.05 | 86.75 | 0.2365 / 0.2882 / 0.2463 |

The full machine-readable [analysis](analysis.json) includes all eight models'
accuracy and log loss for every seed, phase and window.

![Learning and active structure over the three phases](learning.png)

Lines show seed means and shading the seed range, not confidence intervals.
Vertical lines mark the undisclosed rule changes. All learners continue updating
online. Fixed context models retain counts at every suffix through their maximum
order; because decay is per visit, rare old contexts can take a long time to
adapt. This is one reason higher fixed order is not always better after a change.

## What structure was actually formed?

| Evaluation seed | Promotions | Utility removals | Inactivity removals | Replacements | Final active | Candidate evictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 47 | 509 | 208 | 13 | 226 | 62 | 88,722 |
| 71 | 499 | 294 | 13 | 131 | 61 | 88,747 |
| 89 | 542 | 238 | 15 | 225 | 64 | 88,826 |

Promotions count repeated formation, not unique paths. The final active count
equals promotions minus all three active-removal counts. The learner does not
receive labels describing the phase or which context length is relevant.

For example, seed 47 finishes with the simple suffixes `[0]` through `[11]`,
several useful two-event suffixes ending in 12 or 13, and all four three-event
suffixes `[0,0,14]`, `[1,0,14]`, `[0,1,14]`, `[1,1,14]`. These reflect actual
relationships in the restored task. It also retains redundant and low-utility
paths. It is therefore selecting some meaningful structure, not recovering a
minimal sufficient representation. Final counts and utilities for every active
and candidate path are exported in each seed's `models.json`.

About 88,700 candidate evictions in 90,000 examples and 16.9–17.1 million
maintenance-search record visits expose substantial wasted search. This
diagnostic suggests that candidate allocation, evidence retention and search
cost deserve attention. It does not prove which redesign would work best.

## Memory, CPU time and total exposure

| Model | Peak learning-state payload, bytes | Evaluation CPU seconds per 90,000 examples, min–max |
| --- | ---: | ---: |
| Root | 136 | 0.00563–0.00724 |
| Fixed 1 | 392 | 0.00686–0.00693 |
| Fixed 2 | 4,488 | 0.00796–0.00915 |
| Fixed 3 | 70,024 | 0.00925–0.00971 |
| Fixed 4 | 1,118,600 | 0.01028–0.01433 |
| Adaptive | 15,648 | 0.35474–0.44192 |
| Grow only | 15,648 | 0.35198–0.43190 |
| Support only | 15,648 | 0.34676–0.35226 |

Payload counts model objects, complete fixed arrays or hash buckets, active
records and candidates. It excludes allocator bookkeeping, shared inputs,
report buffers and process overhead. It is not process RSS. The adaptive model
uses more memory than fixed orders one and two; the smaller payload claim is
specifically against the validation-selected order-three reference.

CPU measurements use Linux's thread CPU clock around each model's entire loop,
including learning, prediction, searches, maintenance and in-memory reporting.
Stream generation and file writing are outside the interval. These short,
instrumented runs have fixed model order and no controlled affinity or thermal
protocol. Their exact ratios are descriptive, but they provide no evidence of a
speed benefit. Candidate scans, including repeated exponentials, are a clear
implementation cost. No electrical-energy claim is made.

The main study contains **five streams × eight models × 90,000 online updates =
3.6 million model-example updates**, including development and validation. Fresh
evaluation accounts for 2.16 million of those. An additional seed-47 replay
verifies determinism; a separate 3,000-example sanitizer fixture exercises the
runner. Neither supplies new experimental outcomes or parameter choices.
The measured model-loop CPU total is 5.701 seconds for the main study and
1.637 seconds for those two extra runner checks. These totals exclude compilation,
analysis, independent audits and unit tests; all per-model study timings remain
in the published metadata.

## Verification and reproducibility

Release and AddressSanitizer/UndefinedBehaviorSanitizer correctness checks pass.
LeakSanitizer is disabled for the restricted local test environment; this is not
a leak-check claim. Tests cover chronological context encoding, pre-update scoring,
inactive-candidate isolation, invalid-input rejection, XOR context learning,
memory budgets, expiry, utility removal and the growth-only ablation. Three
independent analysis checks cover comparison sign, block pairing and window size.
The original speech implementation's 72 Python tests and native CTest also pass.

The [post-run audit](audit.json) independently replays all five fixed baselines
with chronological tuple keys and checks every probability over all five streams
(2.25 million comparisons). It also reconstructs active sets from event logs,
checks promotion gates and budgets, and verifies final states and counters.
See the [audit source](../../experiments/paths/audit.py). The separate seed-47
replay reproduces predictions, learning curves, events and final model states;
CPU timings are expected to differ.

Reproduction commands and artifact definitions are in the
[implementation guide](../../docs/path-learning.md#build-and-reproduce-locally).
Evidence includes the [development summary](seed-11/summary.json),
[validation summary](validation.json), [freeze](freeze.json),
[analysis](analysis.json), [verification record](verification.json), and
`seed-*/{predictions.csv.gz,events.csv.gz,learning.csv,models.json}`.
[SHA256SUMS.txt](SHA256SUMS.txt) covers the published evidence. Synthetic stimuli
and all predictions are included; no private data or speech audio is added.

## Interpretation and next experiment

The positive finding is specific: **allowing useful paths to be replaced and
retired improves adaptation compared with retaining the first recruited paths**
on this workload. The negative finding is equally specific: this implementation
does not preserve the selected reference's accuracy across regimes and has
expensive candidate search. The primary efficiency objective remains unmet.

A next version should test a cheaper, less wasteful candidate-selection mechanism
and explicitly separate useful evidence retention from keeping a path active.
It should compare against stronger variable-memory/context-tree implementations
and additional workloads, with a new freeze and fresh streams. These evaluation
seeds are now inspected and must not become a tuning-and-retest loop.

The ingredients have substantial [prior art](../../docs/path-learning.md#prior-art-and-what-remains-open).
This study supplies an inspectable mechanism and measured tradeoffs, not a claim
of algorithmic originality, biological validity, general reward learning, or a
replacement for the existing speech recognizer.
