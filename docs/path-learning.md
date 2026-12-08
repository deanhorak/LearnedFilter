# Learning which paths deserve to exist

This guide documents version 1 and its unchanged experiment. The
[version-2 guide](path-learning-v2.md) covers indexed maintenance, bounded and
directed recruitment, dormant evidence and the subsequent completed experiment.

LearnedFilter now includes an experiment in **forming, strengthening and removing
predictive relationships**. Its C++ learner stores a small set of useful event
sequences. It predicts an outcome, observes what happened, and changes both its
outcome estimates and the set of sequences it keeps.

This is the project's structural-learning experiment. The earlier speech system
remains a working conventional baseline: FastGRNN trained by backpropagation,
with incremental computation during recognition. It does not establish a new
learning mechanism. The new experiment uses symbolic sequences to make structural
changes observable before tackling the additional problem of representing sound.

Read the [results and limitations](../results/2026-12-07-paths/README.md) alongside
this guide. The [experiment plan](../experiments/paths/PLAN.md) was recorded before
development scores, and the implementation and comparison rules were frozen
before the fresh evaluation streams.

## What a path means here

Imagine receiving four events, `8, 3, 0, 12`, followed by a binary outcome. The
last event alone might be informative. Alternatively, the outcome might depend
on the last two events, `0, 12`, or the last three, `3, 0, 12`.

A path is one of these ordered suffixes, linked to two counts: how often it has
preceded outcome zero and outcome one. It is stored as a compact key in a hash
table. Shorter matching paths provide fallback predictions for longer ones.
The connections between suffixes are implicit; this is not a graph of neurons,
a physical flow simulation, or a general graph-search algorithm.

The learner has a **working set** of active paths and a **candidate set** of paths
under consideration. Candidates accumulate experience but cannot affect the
current prediction. A candidate must predict subsequent outcomes better than its
shorter fallback before it can become active. Both sets consume real memory and
learning time, and both count toward the experiment's cost.

```mermaid
flowchart LR
    X[Recent events] --> P[Predict using active matching suffixes]
    P --> Y[Observe outcome]
    Y --> U[Update counts and prospective usefulness]
    U --> R[Recruit useful candidates]
    U --> D[Remove unhelpful or unused paths]
    R --> N[Structure for the next prediction]
    D --> N
    N --> P
```

This captures a limited version of the river analogy: existing structure guides
prediction; experience changes that structure. It does not claim to reproduce a
biological learning rule or Friston's free-energy principle.

## Prediction and reinforcement

The root is a prediction without any event context. Initially it assigns equal
probability to the two outcomes. For a path with counts `c0` and `c1`, and a
shorter fallback predicting probability `b` of outcome one, its prediction is:

```text
p = (c1 + 2 b) / (c0 + c1 + 2)
```

The two units of prior support prevent an inexperienced path from ignoring its
fallback. Starting at the root, the predictor applies this formula to matching
active suffixes from shortest to longest. Inactive candidates are skipped.

After the target arrives, both counts are multiplied by `0.99`, then one is added
to the count for the observed target. Repeated observations therefore reinforce
an association, while older observations gradually lose influence. Decay occurs
when the path is visited, not on every global trial. A rarely visited path can
retain an outdated association; a separate inactivity rule handles that case.

There are no dense matrix products, neural layers, gradients or backpropagation
in this learner. There are hash lookups, scalar probability calculations, and
searches over candidate records. Avoiding matrix multiplication does **not** by
itself make the resulting implementation faster.

## How usefulness is measured

For each matching path, calculate its probability of the outcome and the
probability assigned by its shorter active fallback **before updating either
with that outcome**. The path earns:

```text
gain = log(path probability of the observed outcome)
     - log(fallback probability of the observed outcome)
utility = 0.95 utility + 0.05 gain
```

For example, if a path assigned the observed outcome probability `0.8` while its
fallback assigned `0.5`, its gain is `log(0.8/0.5)`, about `0.470` nats. If the
outcome instead receives probabilities `0.2` and `0.5`, its gain is about `-0.916`.
Confident mistakes are costly. All matching scores use the same pre-update model,
so this example's target cannot improve the prediction being scored.

The utility estimate is an exponentially weighted local score. It is **not** a
statistical significance test or an exact measure of a path's global contribution.
Changing a shorter path changes the longer path's comparator. Noise can cause
useful paths to be removed or unhelpful candidates to enter; the experiment logs
that churn rather than assuming the rule is optimal.

## Formation, maintenance and budgets

| Rule | Version 1 setting | Purpose |
| --- | --- | --- |
| Context depth | Up to four events from an alphabet of 16 | Define what relationships are representable |
| Active budget | 64 paths | Bound prediction structure |
| Candidate budget | 128 records | Bound the cost of searching for structure |
| Admission | At most one missing matching suffix per trial; rotating depth preference | Give multiple context lengths an opportunity |
| Candidate eviction | Lowest age-discounted count support | Make room when the candidate set is full |
| Promotion | At least 24 visits and utility above 0.02 nats per visit | Require prospective predictive evidence |
| Utility removal | Utility below 0.01 after at least 24 visits since promotion | Retire relationships that cease to help |
| Inactivity removal | Unseen for more than 4,096 trials | Release unused structure |
| Maintenance | Every 64 trials | Amortize removal checks |
| Replacement | At full active budget, candidate must exceed the weakest active utility by 0.02 | Allow the allocation of structure to change |

The utility charge is a **complexity surrogate**. It is not electrical power,
measured CPU cost, a minimum-description-length derivation, or a thermodynamic
objective. Every path pays the same charge regardless of length or frequency.

Candidate support is `(c0+c1) exp(-age/4096)`. The current implementation scans
records to find an eviction victim. Its expected hash-lookup cost is small, but
these repeated scans can dominate learning. That overhead is included in the
reported CPU time. Removing an active path deletes its counts; a future encounter
must build its evidence again. There is no separate long-term memory store.

The feedback in this study is supervised: each full event sequence receives one
binary target before the next example. It tests prediction. It does not yet test
learning from action-dependent rewards, exploration, arbitrarily delayed reward,
or assigning credit across a continuous unsegmented stream.

## The controlled experiment

Each stream contains three phases of 30,000 examples. Most outcomes depend on
one final event. Some require two events; a smaller group requires three. Another
group has a random outcome, so adding structure cannot predict it reliably.
Informative outcomes are flipped with probability 3%. The expected oracle accuracy
is 94.0625%, even with perfect knowledge of the rules.

In phase B the relationships change without warning: some formerly simple
relationships become complex, some complex ones become simple, and the useful
three-event branch moves. Phase C restores phase A. This exposes the cost of
acquisition, adaptation, deletion and relearning.

Controls use the same observations, count decay and smoothing:

- **Root:** predict from outcome frequencies alone.
- **Fixed orders 1–4:** retain every possible suffix through the chosen depth in
  a direct-index table. These are efficient, conventional finite-context models.
- **Adaptive:** the complete formation and maintenance mechanism.
- **Grow only:** usefulness still gates recruitment, but active paths cannot be
  removed or replaced. Candidate eviction remains enabled to keep search bounded.
- **Support only:** the same growth-only control, with recruitment based only on
  24 visits. Thus grow-only versus support-only isolates the utility gate; adaptive
  versus support-only changes both gating and maintenance.

The rules deliberately favor sparse finite-context representations. Success here
would justify testing broader workloads; it would not establish speech-recognition
quality or unrestricted efficiency. The complete original speech study remains
available and its power hooks are preserved.

## What would count as an advantage

Validation chooses the smallest fixed order within one accuracy point of fixed
order four in every phase's last 5,000 examples. That comparison and all parameters
are then frozen. Three new streams test the frozen **learning algorithm**; each
learner continues receiving feedback online.

The primary gate requires at most half the reference's peak learning-state
payload and an upper 95% paired accuracy-loss bound of at most one percentage
point in **all nine** seed/phase comparisons. Maintenance has its own stricter
gate: adaptive must beat grow-only at the upper paired bound in both changed and
restored phases for every seed. Full-phase and early-phase results are also
reported so a late window cannot hide slow acquisition.

The paired analysis resamples ten contiguous 500-example blocks, 10,000 times,
using the frozen seed. The bounds are descriptive for these streams; ten blocks
and three seeds do not establish universal reliability. They are not simultaneous
confidence bands across every reported comparison.

Memory accounting includes the complete model object, hash buckets, all active
and candidate nodes, or the full fixed table. Allocator bookkeeping, shared input,
report buffers and process overhead are excluded for all models. The reported
peak is allocator payload, not process peak RSS. CPU time includes prediction,
learning, candidate searches, maintenance, and in-memory reporting instrumentation;
it excludes generating the stream and writing output files. Model order is fixed,
and runs are too small and uncontrolled to establish a portable speed ratio.

## Build and reproduce locally

The path learner is a standalone CMake project requiring C++20 and CMake 3.22+.
The experiment runner uses Linux's thread CPU clock. It needs neither BLAS nor a
GPU. Python with NumPy analyzes results; Matplotlib draws the learning curves.
Run these commands from the repository root:

```bash
cmake -S experiments/paths -B build/paths -DCMAKE_BUILD_TYPE=Release
cmake --build build/paths --parallel
ctest --test-dir build/paths --output-on-failure
python experiments/paths/test_analysis.py

# Use a new destination; the runner refuses to overwrite existing runs.
build/paths/learnedfilter_paths_experiment --seed 11 --out runs/paths/seed-11
python experiments/paths/analyze.py summarize runs/paths/seed-11
build/paths/learnedfilter_paths_experiment --seed 23 --out runs/paths/seed-23
python experiments/paths/analyze.py freeze runs/paths
for seed in 47 71 89; do
  build/paths/learnedfilter_paths_experiment --seed "$seed" --out "runs/paths/seed-$seed"
done
python experiments/paths/analyze.py evaluate runs/paths
python experiments/paths/analyze.py plot runs/paths
python experiments/paths/analyze.py compress runs/paths
python experiments/paths/audit.py runs/paths
```

The freeze records source and binary hashes, parameters, compiler, hardware,
validation evidence and selected comparator. Analysis checks those hashes before
scoring evaluation streams. A new build on another toolchain needs its own run
directory and freeze; it need not reproduce this machine's binary hash or timings.
Use `-DPATHS_SANITIZERS=ON -DCMAKE_BUILD_TYPE=Debug` in a separate build directory
for AddressSanitizer and UndefinedBehaviorSanitizer checks.

| File | Responsibility |
| --- | --- |
| [`paths.hpp`](../native/include/learnedfilter/paths.hpp) | Settings, counted allocations, learner interface and inspection records |
| [`paths.cpp`](../native/src/paths.cpp) | Prediction, count updates, recruitment, eviction and removal |
| [`experiment.cpp`](../experiments/paths/experiment.cpp) | Identical streams, eight models, CPU accounting and raw outputs |
| [`analyze.py`](../experiments/paths/analyze.py) | Validation selection, freeze, paired analysis and plots |
| [`test_paths.cpp`](../native/tests/test_paths.cpp) | Leakage, budget, context learning and removal checks |
| [`test_analysis.py`](../experiments/paths/test_analysis.py) | Comparison sign, pairing and frozen-window checks |

`predictions.csv.gz` contains every stimulus, target and pre-update probability.
`learning.csv` contains per-1,000-example accuracy/loss and cumulative structural
counts. `events.csv.gz` records active-path promotion/removal/replacement with its
trial, key and utility; candidate creation/eviction is counted but not individually
logged. `models.json` exports final active and candidate records in chronological
event order. Event kinds are 0 promotion, 1 utility removal, 2 inactivity removal,
and 3 removal for replacement. Removed candidates do not count as active removals.

For C++ integration, construct `learnedfilter::paths::Adaptive`, call `predict`
with a span of recent event IDs, then call `learn` with the same span and the
observed binary target. The caller supplies example boundaries and history;
the learner does not maintain a continuous input buffer. Use one learner per
serial stream: prediction also updates instrumentation counters, so concurrent
calls require external synchronization. The JSON export is an inspection record,
not a loadable deployment checkpoint; it omits the root's outcome counts.

## Prior art and what remains open

Variable-memory sequence models, structural learning and pruning are established
ideas. Relevant primary sources include [Ron, Singer and Tishby's variable-memory
Markov models](https://papers.neurips.cc/paper_files/paper/1993/hash/08419be897405321542838d77f855226-Abstract.html),
[Willems, Shtarkov and Tjalkens' context-tree weighting](https://www.cs.cmu.edu/~aarti/Class/10704_Fall16/CTW.pdf),
and [Fritzke's Growing Neural Gas](https://proceedings.neurips.cc/paper_files/paper/1994/hash/d56b9fc4b0f1be8871f5e1c40c0067e7-Abstract.html).
The last is related through structural adaptation, not an equivalent prediction
algorithm. The fixed controls here do not implement those published learners.

The project-specific proposal is the concrete combination of pre-update,
fallback-relative gain, bounded candidate admission, and maintenance under a
fixed active budget. **Originality is unestablished.** A novelty claim would
require a closer comparison with existing mechanisms and a demonstrated advantage
against strong implementations, beyond this synthetic workload.

Further work should examine cheaper candidate search, allocation of candidate
capacity across depths, unnecessary structural churn, harder and longer-range
relationships, and learned event representations. Each changed mechanism needs
a new plan and fresh evaluation streams. The present evidence must remain intact.
