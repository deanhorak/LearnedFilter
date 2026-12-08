# Useful paths, second experiment: local work and retained evidence

Recorded before development scores. Preserve all version-1 source and evidence.
C++20 learning and prediction; local CPU generation, analysis and verification.

## Interventions

1. `indexed`: same version-1 admission, gain, promotion, maintenance and replacement
   policy, with indexed min-heaps for candidate eviction and weakest active lookup.
   Candidate ordering uses log(count support) + last_seen/4096, algebraically
   equivalent to the original age-discounted support. Floating-point ordering is
   checked empirically against the original on every study stream; do not assert
   universal bitwise equivalence. Periodic removal scans remain in this control.
2. `bounded`: indexed engine, at most one proposal every eight examples, and local
   removal checks on matching paths plus at most one expired record per example.
   Depth preference rotates by actual admission attempt, avoiding periodic aliasing.
3. `directed`: bounded engine, proposals every eight examples only where the last
   event's prior error average exceeds 0.12 after 32 visits. Error is squared
   probability error, EMA rate 0.05. One exploration proposal every 64 examples
   bypasses this condition. Current target does not affect admission eligibility.
4. `retained`: directed learner with at most 64 dormant records. Deactivation
   freezes a path's outcome counts, resets prospective utility, and retains it
   outside prediction. Eight subsequent matching observations and utility >0.02
   can reactivate it. Its frozen distribution is scored against current backoff;
   it is not updated while dormant. This tests remembering old associations,
   not silently training a second model. Dormant eviction prefers the smallest
   log(count support) + retirement_trial/65536; inactivity expiry is 65,536 trials.

Common: 64 active and 128 candidate records; default version-1 counts, smoothing,
minimum 24 candidate visits, utility rate and rent. Every record belongs to one
stage heap and one expiry heap. All allocations, buckets and heap capacities
count. No unbounded lazy heap entries. All semantic variants use the same engine;
no post-test parameter or baseline changes. All candidate, inactive and active
work is charged. Retention is not free and may fail under interference.

Controls: original `legacy`; fixed orders 1..4; and `mixture`, a recursive binary
outcome context mixture. At each suffix it mixes a local decayed Beta(0.5,0.5)
estimator with the next-context prediction, updates the mixture posterior online,
then switches expert mass with probability 0.001. Depth four; all nodes allocated.
This is an explicitly specified conditional fixed-share mixture control, inspired
by context-tree weighting/switching. It is NOT a reproduction of published CTS,
Skip-CTS, Budget SAD or their guarantees. Further comparisons to those complete
published algorithms remain open; no state-of-the-art or novelty claim follows.

## Workloads and freezing

Each workload has three 30,000-example phases, four tokens from alphabet 16:
- `switch`: the original A/B/A generative rules, with fresh random streams.
- `gaps`: same A/B/A rules, but two-event branches use third-from-last parity,
  leaving the intervening token uniformly random. The three-event special branch
  remains as before. This stresses irrelevant context and the limits of exact
  suffix representation. It may exceed the active budget's representational capacity.
- `noise`: independent fair labels in every phase; no useful relationship exists.
Informative labels in switch/gaps flip with probability 0.03. Generate identical
stimuli for every learner; predict before exposing each label. Models are reset
between workloads, never at phase changes.

Development seed 101, validation seed 211, fresh evaluation seeds 307,401,503.
No reuse of inspected version-1 evaluation seeds for scientific decisions.
Any parameter/semantic amendment after development scores must be explicit.
Validation picks a single quality comparator per workload from fixed1..4 and
mixture: smallest mean full-stream log loss, ties by lower memory then name.
Freeze source, parameters, validation, reference, executable and seeds BEFORE
running evaluation. Report every control even if it is not selected.

## Criteria and cost measurement

Primary candidate is retained, selected by hypothesis, not test scores. On each
workload and each fresh seed require upper one-sided 95% accuracy-loss <=1 pp vs
selected reference in every full phase, first 2,000 and last 5,000 examples; total
loop CPU median <=reference and peak model payload <=reference. All conditions
must pass for an overall efficiency claim. Report quality, time and memory
separately if any condition fails. Include log loss throughout.

Specific mechanism checks:
- indexed vs legacy: exact output probabilities and final semantic records must
  match on all streams; median loop CPU must fall by at least 50% in every seed
  and workload for the implementation-speed gate. Heap comparisons, lookups and
  maintenance visits are separate counters, not interchangeable time measures.
- directed vs bounded: at least 50% fewer proposals in noise for every seed,
  without >1 pp upper loss on informative workloads' full phases.
- retained vs directed: upper paired loss <0 in each informative workload's
  first 2,000 restored-phase examples for every seed, and no >1 pp full-phase loss.
These are narrow tests, not proof of universality. Report failures as results.

Pair correctness and resample contiguous blocks: 500 for full-phase/tail windows,
200 for first-2,000 windows; 10,000 draws, RNG seed 20261208, linear 95th percentile.
Bounds are descriptive, not simultaneous guarantees across every comparison.

Time three complete fresh-model replays per model/stream, shuffled model order
per repeat with seed derived from stream seed. Pin to one available CPU locally.
Use thread CPU clock outside the full loop, include prediction/learning and common
probability-buffer writes, exclude file I/O, source generation and construction.
Record construction CPU separately. No per-example clocks. Median of three loop
runs is descriptive local timing, not a portable performance or energy result.
Only the first repetition supplies scoring; verify repeat probabilities agree.
Save per-example probabilities once, timing repeats, final records, counters and
per-1,000 learning curves. Also measure prediction-only replay with frozen final
state, clearly separate from online quality, with identical instrumentation.

All prior raw evidence remains unchanged. Publish compressed new evidence,
source hashes, checksums, tests, defects/amendments and conclusions. Working runs
are under ignored runs/; selected complete study records are published in results/.

## Development amendment 1: implementation cost only

The first development run (seed 101) preserved legacy predictions but the indexed
control reduced CPU time only about 14–22%, failing the planned 50% speed gate.
Heap maintenance repeatedly looked up records in the hash map. Replace heap key
entries with key + stable record-pointer entries, keeping the identical ordering,
policy and arithmetic. No learning parameter, workload or assessment criterion
changes. Replay seed 101 and require every probability and exported semantic
record to match the first development attempt. Preserve its source snapshot,
scores, timing and raw-output hashes. This is an implementation optimization,
not a new scientific candidate selected on evaluation. Fresh evaluation is still
unopened. The pointer entries' extra bytes count in the memory comparison.
