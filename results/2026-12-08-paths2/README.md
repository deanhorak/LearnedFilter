# Useful paths v2: faster maintenance, bounded proposals and dormant evidence

**Completed locally on 8 December 2026.** Indexed queues made the original
learner **2.80–3.25× faster with identical predictions** on every fresh evaluation
stream. Retaining dormant paths helped recovery when an old rule returned, but
did not pass the complete retention criterion. Error-directed recruitment did
not suppress pointless growth on random labels. **Overall efficiency failed.**

The research objective is efficient formation and maintenance of useful
stimulus–outcome relationships. This experiment tests concrete structural rules;
it does not optimize this PC's electrical consumption, demonstrate a general
speech-learning system, or establish originality. The earlier speech recognizer,
power hooks and [version-1 evidence](../2026-12-07-paths/README.md) are unchanged.

The [architecture and algorithm guide](../../docs/path-learning-v2.md) explains
the implementation for readers new to the project. The
[plan](../../experiments/paths2/PLAN.md) states the hypotheses and decision rules.

## What changed

Ten models receive exactly the same examples, predicting before each label is
revealed. `legacy` is the original path learner. `indexed` changes its candidate
and active-victim search to indexed heaps while preserving its learning policy.
`bounded` limits proposals to one every eight examples and removes broad periodic
maintenance scans. `directed` additionally gates most proposals on previous
prediction error, retaining periodic exploration. `retained`, the prespecified
primary model, additionally keeps up to 64 inactive paths with frozen outcome
counts, tests their usefulness on later examples and can reactivate them.

Controls include fixed suffix depths one through four and a fully allocated
conditional context mixture. Validation selected the mixture for all workloads
by mean log loss. It is an explicitly specified local control, not a reproduction
of a published context-tree switching algorithm. All controls are reported in
[the full tables](tables.md); none was selected using evaluation scores.

## Evaluation and pass/fail decisions

Development seed 101 and validation seed 211 preceded the source and executable
[freeze](freeze.json), at **2026-12-08 14:27:39 UTC**, based on commit
`e1e3fafb5b4c723bdf73bb6ec648a7bd3df55554`. Fresh seeds 307, 401 and 503 each run:

- `switch`: original rule A, changed rule B, then restored A;
- `gaps`: the same structure with an irrelevant token inside a dependency;
- `noise`: independent fair outcomes, with no learnable relationship.

Each phase contains 30,000 examples. Models do not reset at changes. Accuracy is
checked for each entire phase, its first 2,000 and its last 5,000 examples.
Paired contiguous-block bootstrap bounds use 10,000 draws: block size 500 for
full/late windows, 200 for early windows. Bounds are descriptive and are not
simultaneous confidence guarantees across all comparisons.

| Prespecified criterion | Result | Evidence |
| --- | --- | --- |
| Indexed implementation: exact predictions and final semantic records; at least 50% less loop CPU in every stream | **Pass** | Identical probabilities and exported records; CPU reduction 64.33–69.22% across all nine fresh workload/seed combinations |
| Directed growth: at least 50% fewer proposals on noise, plus no greater than one-point upper accuracy loss on informative full phases | **Fail** | Noise proposals fall only 0.48–0.50%; the quality condition also fails in 3 of 18 informative full-phase comparisons |
| Retention: demonstrated early restored-rule improvement in every informative stream, plus no greater than one-point full-phase upper loss | **Fail** | Clear early benefit in 5 of 6 streams; two changed-rule comparisons exceed the allowed full-phase loss |
| Primary retained efficiency: preserve accuracy in every window, no slower CPU and no larger payload than validation-selected reference | **Fail** | All nine stream combinations fail; 59 of 81 quality-window bounds exceed one point; retained CPU is 5.92–8.15× reference, although payload is 97.51–97.61% smaller |

The machine-readable [analysis](analysis.json) contains all per-seed values,
paired losses and bounds, including unsuccessful comparisons. On noise, a failed
one-point bound can reflect an imprecise short-window comparison between chance
predictors; it is not evidence that any model learned signal from independent labels.

## What the results teach us

**Search overhead was a real, fixable cost.** Replacing victim scans and repeated
heap hash lookups preserved the original decisions and reduced loop CPU by about
two-thirds. The improvement has a memory cost: on informative streams, indexed
payload is 31,496 bytes versus legacy's 15,648. The indexed learner remains much
slower than the array-based controls. Avoiding dense matrix multiplication does
not make an implementation automatically efficient.

**Fewer proposals do not automatically mean cheaper learning.** On `switch`,
directed recruitment cuts proposals by 75.26–75.79% relative to bounded recruitment.
It improves full-phase accuracy after the change and restoration on all three
seeds. However, scoring the error probe and maintaining existing paths still costs
work; directed loop CPU exceeds bounded CPU on every fresh workload/seed. On noise,
both maintain roughly 11,200 proposals per 90,000 examples. Persistent error alone
cannot distinguish an undiscovered relationship from an unpredictable outcome.

**Remembering is useful, but deciding when to trust memory remains unresolved.**
On `switch`, dormant retention improves accuracy in the first 2,000 examples of
restored A by **3.75–4.20 percentage points** relative to directed deletion. Each
paired bound supports improvement. But during B, it loses **0.48–1.23 points**
over the entire phase; two bounds exceed the permitted one-point loss. On `gaps`,
early restoration improves by 1.00–2.75 points, but the seed-503 bound does not
establish improvement. A dormant record is genuinely inactive: its counts are
frozen, but testing and storing it still consumes resources.

| Workload, seed | Early restored-A retention gain (pp) | Upper 95% accuracy loss, retained vs directed (pp) | Full B retention loss (pp) |
| --- | ---: | ---: | ---: |
| switch, 307 | 4.20 | -3.15 | 1.00 |
| switch, 401 | 3.75 | -2.40 | 1.23 |
| switch, 503 | 3.85 | -2.10 | 0.48 |
| gaps, 307 | 2.75 | -1.70 | 0.05 |
| gaps, 401 | 2.70 | -1.85 | 0.10 |
| gaps, 503 | 1.00 | 0.15 | 0.24 |

Negative upper loss supports an improvement in that comparison. Gains here are
accuracy differences, not speed or energy gains.

**Representation and startup now matter more than queue engineering.** Exact
suffixes duplicate a useful relationship across irrelevant intervening tokens.
The 64-active-path learner does not close the gap to the mixture on `gaps`.
The learning curves also expose a substantial startup penalty from building and
qualifying paths. Late-window accuracy alone would hide that cost.

![Online accuracy on all three workloads](learning.png)

Lines show mean accuracy in nonoverlapping 1,000-example windows across three
fresh seeds; vertical lines mark the phase boundaries. Noise uses a different
vertical scale. Curves are descriptive, with no confidence bands; decisions use
the paired per-seed bounds. `indexed` is omitted because it exactly overlaps legacy.

## Measured costs

The primary learner's payload peaks at 40,176–41,736 bytes; the mixture allocates
1,677,832 bytes. The small fixed controls show why both memory and quality matter:
fixed1 uses only 392 bytes and is fast, but misses dependencies on informative
workloads. [All-model tables](tables.md) include their accuracy and log loss.

![CPU and payload comparisons](costs.png)

CPU values are medians of three complete fresh-model training replays on a pinned
local CPU, then medians across seeds for the chart. Payload bars similarly use
the median of each model's per-seed peak. The tables instead show the maximum
peak across seeds. Axes are logarithmic. Each loop includes prediction, learning,
common buffer writes and periodic instrumentation; construction, generation and
file I/O are excluded. Construction and separate prediction-only replay of the
frozen final model are saved in every `models.json`. That replay is a timing probe,
not a second accuracy evaluation.

Hardware: **Intel Xeon E5-2695 v2 @ 2.40 GHz**, Linux x86-64, GCC 13.3.0, Release
C++20, one available CPU selected through Linux affinity. The frozen environment
is in `freeze.json`; actual selected CPU and repeat-order seed are in run metadata.
These are instrumented local CPU measurements, not deployment latency or energy.

Payload includes all model objects, counted hash nodes/buckets and reserved heap
storage. It excludes allocator overhead, temporary stack frames and the common
harness; it is not RSS. Counters are diagnostics rather than CPU-equivalent units.
Original power hooks remain available; no power measurement or savings are claimed.

The final development, validation and evaluation runs cover **1.35 million
distinct example positions**, ten models and three timing repeats: **40.5 million
training updates** plus 40.5 million frozen prediction replays. Their measured
loop CPU sums to **36.945 seconds**, construction to **0.044 seconds**, and frozen
prediction replay to **4.030 seconds**. These totals exclude the first development
attempt, tests, compilation, generation, export and analysis; they are not total
project compute or wall time. See [study-costs.json](study-costs.json).

## Development amendment and verification

The first development implementation cached only keys in heap entries, repeatedly
looking up records during heap repair. It preserved legacy predictions but missed
the 50% speed gate. The documented engineering amendment caches stable record
pointers. No learning parameters, workload rules or gates changed. All development
probability files and exported semantic records were identical after the change.

The original [source snapshot](development-attempt1-source.zip),
[scores and timing](development-attempt1-summary.json),
[raw-output hashes](development-attempt1-sha256.json) and
[equivalence record](development-equivalence.json) preserve this unsuccessful
attempt. Its extra 8.1 million training updates and prediction replays are outside
the final study cost totals. Original raw attempt files remain in ignored local
`runs/paths2-attempt1/`; the source snapshot and seed reconstruct their predictions.

Verification completed:

- 75 Python tests: the existing 72-test speech/parity suite plus three analysis tests.
- CTest passes for the speech runtime, version-1 paths and version-2 paths.
- Version-2 ASan/UBSan correctness test and complete small runner fixture pass,
  with leak detection disabled; no leak-detector coverage is claimed.
- Every timing repeat reproduces its first repeat's probabilities and exported
  records. Every study stream has exact legacy/indexed agreement.
- Independent Python mixture replay verifies **1,350,000 predictions**, with
  **zero observed absolute difference**. Stage budgets and transition accounting
  also pass; see [audit.json](audit.json).
- Frozen source, executable, validation and development hashes match. Both previous
  studies' checksum manifests still pass. Ruff checks and Python formatting pass.

The tests check heap integrity, reactivation with bounded pools, frozen dormant
counts, invalid targets and admission without current-target selection. They do
not establish universal algorithmic equivalence or statistical optimality.
The exact checks are recorded in [verification.json](verification.json).

## Evidence and reproduction

| Artifact | Contents |
| --- | --- |
| `seed-{101,211,307,401,503}/{switch,gaps,noise}/predictions.csv.gz` | All stimuli, labels and ten pre-update probabilities, losslessly compressed |
| `models.json` beside each prediction file | Three CPU repeats, construction and frozen prediction times, peak payload, counters and final inspected path records |
| `learning.csv` beside each prediction file | Accuracy/log loss and structural counters per 1,000 examples |
| `seed-101/summary.json`, `seed-211/summary.json` | Development and validation scores |
| [freeze.json](freeze.json), [analysis.json](analysis.json) | Source/executable hashes, selection, parameters and all fresh evaluation comparisons |
| [tables.md](tables.md), [charts](learning.svg), [cost chart](costs.svg) | Human-readable summaries of every control and descriptive curves |
| [SHA256SUMS.txt](SHA256SUMS.txt) | Repository-relative checksums for this evidence folder |

Final records are an inspection export, not a reloadable checkpoint; replay the
supplied sequence to reproduce the learner. The
[reproduction guide](../../docs/path-learning-v2.md#build-and-reproduce-locally)
includes build, freeze, evaluation, independent audit and plotting commands. The
post-evaluation audit and presentation scripts do not change the frozen analysis.

## Most promising next hypothesis

Keep the indexed implementation as the engineering control. The next scientific
question should be whether **shared relationships that skip irrelevant context,
admitted by demonstrated predictive improvement**, can earn their full learning
cost. Error can nominate where to look, but evidence of improved future prediction
should decide whether continued search is worthwhile. Retention also needs a
stricter test of when old evidence applies, with the B-phase harm explicitly gated.

Those are hypotheses suggested by these failures, not implemented or validated
features. Compare them against complete published skip/context-tree and bounded
memory methods on newly frozen streams before claiming novelty or moving to
speech. The present experiment provides a faster base, a useful memory effect,
and specific failure cases for that work.
