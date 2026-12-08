# Useful paths with bounded work and retained evidence

Version 2 implements the next steps suggested by the first structural experiment:
reduce candidate-search work, limit exploration, direct growth toward errors,
and distinguish an inactive relationship from a forgotten one. All learning and
prediction are C++20. No neural layers, matrix products or backpropagation are
used by this experiment. The speech recognizer and power hooks remain unchanged.

The [completed report](../results/2026-12-08-paths2/README.md) establishes a
2.80–3.25× implementation speedup with identical predictions, and a limited
benefit from remembering old relationships. It also records failures: the
overall efficiency criterion, noise-sensitive recruitment criterion and full
retention criterion all failed. This is a tested research mechanism, not a claim
to the most efficient learner or a new biological theory.

Read the [first mechanism guide](path-learning.md) for the basic prediction and
utility equations. This guide explains what changed and how to reproduce it.

## A path is a relationship, and activity is a separate decision

Given events `8, 3, 0, 12`, the learner can keep relationships for `12`, `0, 12`,
`3, 0, 12`, or the entire sequence. Each relationship predicts a binary outcome.
These are exact suffixes encoded as integers; connections to shorter suffixes
are implicit. They are not arbitrary graph routes or physical water flows.

Two decaying counts summarize a path's experience. Its utility measures whether
its prediction of a newly observed outcome was better than its shorter active
fallback, before incorporating that outcome. Useful candidates can become active;
poor active paths can be retired. The root, which uses no context, always remains.

Version 2 adds a third state:

| State | Used in prediction? | Outcome counts updated? | Purpose |
| --- | --- | --- | --- |
| Candidate | No | On matching examples | Test a newly proposed relationship |
| Active | Yes | On matching examples | Supply a useful prediction |
| Dormant | No | Frozen | Remember an association and test whether it becomes useful again |

```mermaid
flowchart LR
    X[Experience] --> C[Candidate: learn and score]
    C -->|Enough visits and benefit| A[Active: predict and learn]
    A -->|Benefit falls or capacity needed| D[Dormant: freeze counts]
    D -->|New evidence supports old association| A
    C -->|Eviction or expiry| F[Forgotten]
    D -->|Eviction or expiry| F
```

The primary `retained` learner allows 64 active, 128 candidate and 64 dormant
records. Dormant records still occupy memory and incur scoring work when they
match. A record is permanently forgotten only after removal from storage.
This is a concrete, limited expression of the river analogy: prediction follows
existing relationships, while experience determines which relationships persist.

## Separate the engineering change from the learning changes

The experiment evaluates four incremental interventions alongside the untouched
version-1 learner, four fixed-context controls and a context mixture:

| Name | Change from the preceding intervention |
| --- | --- |
| `legacy` | Original version-1 learner |
| `indexed` | Indexed queues replace broad searches for the weakest candidate or active path; original learning policy retained |
| `bounded` | At most one proposal per eight examples; local utility-removal checks and one expiry check per example |
| `directed` | Most proposal opportunities require persistent prediction error; one exploration opportunity per 64 examples remains |
| `retained` | Retire active paths into bounded dormant storage, and score them for reactivation |

This order matters. An exact-prediction control tests implementation cost without
confounding it with a different learning rule. Subsequent variants deliberately
change the rule, so their accuracy must be measured independently.

## Indexed queues and bounded maintenance

Version 1 searches records to select an eviction victim. Version 2 keeps three
min-heaps: one each for candidates, active paths and dormant paths. A fourth
heap orders all records by inactivity expiry. The minimum of a heap is available
without scanning the whole store; a changed priority requires logarithmic repair.

Each record stores its position in its stage heap and expiry heap. Heap entries
cache a stable pointer to the corresponding hash-table record. Erasure detaches
both entries before destroying the record. There are no accumulating stale heap
entries. The invariant checker verifies positions, pointers, ordering, uniqueness,
stage membership and budgets outside measured learning loops.

Candidate priority is `log(c0+c1) + last_seen/4096`, with the smaller key breaking
ties. This preserves the ordering of version 1's age-discounted support in real
arithmetic. Floating-point transformations need not preserve every possible tie:
the claim is exact agreement on every study stream and the parity test, not a
universal bitwise-equivalence theorem. Active priority remains utility.

The `indexed` control still runs the original periodic maintenance scan. The other
three variants check unhelpful active paths only among the current matching
suffixes, and inspect at most one expired record per example. A backlog can delay
expiry; the memory budgets still hold. With depth four, at most four relationships
match an example, regardless of the total stored count. Every heap operation and
candidate or dormant update remains part of the timed learning loop.

The first development implementation stored only keys in heaps. Repeated hash
lookups during heap repair limited its speed gain to about 14–22%. Caching record
pointers removed that overhead. The replay preserved every development probability
and exported semantic record; the extra pointer bytes are charged. Both development
attempts are documented in the [report](../results/2026-12-08-paths2/README.md).

## Recruitment uses previous error evidence

The bounded learner offers one new candidate every eight examples, rotating
preferred suffix length by admission attempt. It skips keys already stored and
evicts the lowest-priority candidate when needed. An opportunity need not produce
a candidate if every matching suffix already exists.

The directed learner maintains one small error probe per possible final token:

```text
error = 0.95 error + 0.05 (predicted_probability - observed_label)^2
```

At an opportunity, the token must have at least 32 previous visits and its
**previous** error must exceed 0.12. Every 64th example permits exploration without
that condition. Admission is decided before this example updates the probe;
the current target cannot choose its candidate. Candidate usefulness is also
scored from pre-update probabilities. These are two separate safeguards against
rewarding a path using information it just learned from the same target.

The probe identifies difficult contexts, not whether they contain learnable
information. Random labels also produce persistent error. This distinction is
central to the failed noise gate: the directed learner proposed almost as many
paths as the bounded learner on noise. Reducing error and reducing wasted search
are different objectives.

## Retention tests an old association prospectively

On retirement, the path's counts are frozen, its utility is reset to zero, and
its dormant-visit counter starts at zero. Matching future examples score the
frozen prediction against the current active fallback. They update utility and
last-seen time, but not the frozen counts. Reactivation needs at least eight
matches and utility greater than the 0.02 rent. The path resumes normal count
updates on later examples after reactivation.

Candidates need 24 visits and the same utility threshold. At active capacity,
either promotion additionally requires utility greater than the weakest active
path's utility plus rent. Active paths become unhelpful after at least 24 visits
since promotion when utility drops below half-rent. Candidate and active inactivity
expiry is 4,096 examples; dormant expiry is 65,536. Dormant eviction uses
`log(c0+c1) + retirement_trial/65536`, fixed until the next retirement.

The implementation handles promotion while both pools are full by detaching the
reactivating dormant record before retiring the active victim. Otherwise eviction
could destroy the very record being reactivated.

Remembered evidence can be wrong for the current regime. A positive short-term
utility estimate can also be accidental. In this study retention helped recovery
of the original rule but hurt the intervening changed rule on some streams. We
have not established a reliable policy for when to trust remembered evidence.

## A stronger, explicitly specified comparison

`mixture` allocates all 69,905 suffix nodes through depth four, including the root.
Each node has two counts and a mixture weight initially 0.5. Prediction starts
at the longest matching suffix and recursively combines the local estimate with
the longer-context estimate:

```text
local = (c1 + 0.5) / (c0 + c1 + 1)
mixed = weight * local + (1 - weight) * longer_context_prediction
```

At the leaf, `mixed = local`. After observing the target, each non-leaf updates
its weight by the local expert's posterior responsibility, then shares weight:

```text
posterior = weight * local_probability_of_target / mixed_probability_of_target
weight = 0.001 + 0.998 * posterior
```

Counts decay by 0.99 on matching visits and receive the target count. All weight
updates use the predictions made before that target's count update. This control
learns which context length to trust, while all its nodes remain allocated. Its
array access is fast on these small problems despite its larger memory footprint.
An independent Python implementation using tuple keys replayed all 1.35 million
published examples with zero observed probability difference.

This is our conditional fixed-share context-mixture control. It is inspired by
context-tree methods, but is **not an implementation of published CTS, Skip-CTS or
Budget SAD**, nor does it inherit their guarantees. Relevant primary work includes
[Context Tree Switching](https://arxiv.org/abs/1111.3182),
[Skip Context Tree Switching](https://proceedings.mlr.press/v32/bellemare14.html)
and [Count-Based Frequency Estimation with Bounded Memory](https://ijcai.org/proceedings/2015/470).
Direct comparisons with those complete algorithms remain open. None of the
ingredients alone establishes originality.

## What is measured

Each of three workloads has 90,000 examples arranged in original-rule,
changed-rule and restored-rule phases. `switch` uses short predictive suffixes;
`gaps` inserts an irrelevant token inside a dependency; `noise` has independent
fair labels. The gap task exposes a limitation of exact suffixes: a relationship
must be duplicated for every intervening token. Version 2 does not implement
skip connections or a learned acoustic representation.

Development uses seed 101; validation uses 211 to select the reference by log loss.
Source, settings, analysis and executable are frozen before evaluation on
307, 401 and 503. Every prediction is made before its label is learned. The
[plan](../experiments/paths2/PLAN.md) specifies full-phase, early and late accuracy
gates and the separate mechanism gates. No evaluation result changes those rules.

Three fresh-model replays, in shuffled model order, measure each full
predict-and-learn loop on one pinned local CPU. Thread CPU time includes common
probability-buffer writes and periodic counters; generation, file I/O and model
construction are excluded. Construction and frozen-final-model prediction replay
are recorded separately. These are instrumented local timings, not deployment
latency, cross-hardware rankings or energy measurements.

Payload includes the model object, hash nodes and buckets, and all reserved heap
capacity, even unused slots. It excludes allocator metadata, fragmentation,
temporary stack frames and the common experiment harness. It is not process RSS.
The `lookups` counter counts explicitly instrumented requests, not every internal
hash operation or a hardware instruction count. Heap comparisons and maintenance
visits are separate diagnostics; elapsed CPU time is the cost comparison.

## Build and reproduce locally

The experiment runner uses Linux affinity and thread CPU clocks. It requires
C++20 and CMake 3.22+, with no BLAS, GPU or external dataset. Analysis needs the
project's NumPy environment; plots additionally need Matplotlib.

```bash
cmake -S experiments/paths2 -B build/paths2 -DCMAKE_BUILD_TYPE=Release
cmake --build build/paths2 --parallel
ctest --test-dir build/paths2 --output-on-failure
python -m pytest -q experiments/paths2/test_analysis.py

build/paths2/paths2_experiment --seed 101 --out runs/paths2-reproduction/seed-101
python experiments/paths2/analyze.py summarize runs/paths2-reproduction/seed-101
build/paths2/paths2_experiment --seed 211 --out runs/paths2-reproduction/seed-211
python experiments/paths2/analyze.py freeze runs/paths2-reproduction
for seed in 307 401 503; do
  build/paths2/paths2_experiment --seed "$seed" --out "runs/paths2-reproduction/seed-$seed"
done
python experiments/paths2/analyze.py evaluate runs/paths2-reproduction
python experiments/paths2/audit.py runs/paths2-reproduction
python experiments/paths2/report.py runs/paths2-reproduction runs/paths2-reproduction/report
python experiments/paths2/analyze.py compress runs/paths2-reproduction
```

Output directories and freeze files cannot be overwritten. Run commands from
the repository root. On this development machine `/usr/bin/ctest` avoids an
unrelated broken wrapper on PATH. Reproduction uses the published seeds to check
the result; a new scientific hypothesis needs new unopened evaluation streams.
Exact timings, executable hashes and standard-library shuffle ordering can vary
with the platform and toolchain.

For sanitizer checks, configure another build with
`-DPATHS_SANITIZERS=ON -DCMAKE_BUILD_TYPE=Debug`. The recorded ASan/UBSan checks
used `ASAN_OPTIONS=detect_leaks=0`; they do not establish leak-detector coverage.
`--phase-trials 1000` supplies a small runner fixture; frozen study analysis
deliberately requires the full 30,000-example phases.

## Source and evidence map

| File | Role |
| --- | --- |
| [paths2.hpp](../native/include/learnedfilter/paths2.hpp), [paths2.cpp](../native/src/paths2.cpp) | Indexed learner, stage transitions and mixture control |
| [test_paths2.cpp](../native/tests/test_paths2.cpp) | Legacy parity, heap integrity, bounded retention, frozen dormant counts and admission checks |
| [experiment.cpp](../experiments/paths2/experiment.cpp) | Workloads, prequential evaluation, timing and exports |
| [analyze.py](../experiments/paths2/analyze.py) | Frozen selection, paired bootstrap and pass/fail rules |
| [audit.py](../experiments/paths2/audit.py) | Independent mixture replay and structural accounting audit |
| [report.py](../experiments/paths2/report.py) | Post-evaluation tables, charts and measured study costs |
| [Published evidence](../results/2026-12-08-paths2/README.md) | All five streams per workload, probabilities, records, costs, source hashes and conclusions |

`models.json` exports inspected path records, not a reloadable checkpoint. Root
counts, error probes, heap positions and some dormant metadata are not serialized.
The mechanism is reproduced by replaying the supplied stimuli and labels.
