# Useful-path experiment, version 1

Recorded before running development or evaluation streams. This is a new
mechanism experiment; the 2026-12-06 speech study is a conventional baseline.
All processing is local. Core learning and prediction are C++20.

## Question and mechanism

Can explicit, variable-length event paths be recruited according to their
prospective predictive benefit, reinforced by labeled experience, and removed
when their benefit no longer pays a complexity charge? Does this retain accuracy
with less total learning-state memory than fixed-order context models?

A path is a suffix of a discrete event sequence, up to length four, linked to
two outcome counts. Counts decay by 0.99 per visit and the observed outcome
receives one count. The predictor uses active paths from shortest to longest,
with each path smoothed toward the preceding active backoff prediction using
prior strength two. It predicts before receiving the current outcome.

Each matching candidate or active path earns a paired pre-update log-score
gain against its shorter active backoff. An exponential average (rate 0.05)
tracks this gain. A candidate needs 24 visits and gain above 0.02 nats/visit
to become active. This charge is a complexity surrogate, not measured energy.
Active paths with at least 24 visits since promotion and gain below 0.01 can be
removed. When the active budget is full, a qualified candidate may replace the
lowest-utility active path only if its utility exceeds that path by another rent
charge. Unused paths expire after 4,096 trials. Maintenance runs every 64 trials.
There are at most 64 active and 128 candidate records. Candidate admission is
limited to one new path per trial, rotating the depth search; when full, the
least supported age-discounted candidate is evicted. Every search and all
candidate storage count toward reported costs. No weights or gradients pass
through a dense neural network in this arm.

This is supervised delayed feedback: the full sequence arrives, a prediction
is made, then the binary target arrives. It is not scalar-reward reinforcement
learning, arbitrary-delay credit assignment, active inference or a speech system.
The context representation is supplied; learning an acoustic representation is
future work. Only ordered suffix relationships within four events are expressible.

## Prior art and novelty boundary

Variable-memory sequence models and structure selection have substantial prior
art: [Ron, Singer and Tishby](https://papers.neurips.cc/paper_files/paper/1993/hash/08419be897405321542838d77f855226-Abstract.html),
[context-tree weighting](https://www.cs.cmu.edu/~aarti/Class/10704_Fall16/CTW.pdf),
and, for adaptive graph structure, [Growing Neural Gas](https://proceedings.neurips.cc/paper_files/paper/1994/hash/d56b9fc4b0f1be8871f5e1c40c0067e7-Abstract.html).
The proposed combination of prospective backoff-relative gain, bounded candidate
search and maintenance is a hypothesis to evaluate, not an established invention.
The fixed context controls below are not implementations of CTW or the published
PST learner. Beating them does not demonstrate superiority to that literature.

## Workload and comparators

Generate four-event histories from alphabet 0..15. For phase A, final events
0..11 determine the outcome by parity; 12/13 require the preceding event's parity;
14 requires the third-from-last event's parity, with its two preceding events
restricted to 0/1; 15 has an independent fair outcome. Informative outcomes flip
with probability 0.03. Thus the expected oracle accuracy is 94.0625%.

Phase B makes 0/1 depend on the previous event, 12/13 become single-event rules,
14 becomes uninformative, and 15 becomes the three-event rule. Other rules remain.
Phase C returns to A. Rule changes are not revealed to the learner. Each phase
has 30,000 examples. This deliberately sparse, finite-memory workload is a
mechanism test, not evidence for unrestricted real-world efficiency.

Compare on identical streams: root-only outcome counts; fixed context orders
1, 2, 3 and 4; full adaptive paths; growth without removal/replacement; and
support-only recruitment without the gain gate or removal. Every model uses
the same count decay and smoothing. Fixed models use all suffix levels through
their maximum order, updated online, with a dense direct-index count table.

Development stream seed 11 may diagnose defects; any semantic or parameter
change after inspecting it must be recorded as an amendment, never hidden.
Validation seed 23 selects the smallest fixed order within 1 percentage point
of fixed order four on each phase's last 5,000 predictions. Freeze implementation,
plan, parameters, validation evidence and reference before fresh evaluation
streams 47, 71 and 89. Do not tune on those streams. All feedback is online;
fresh evaluation refers to the stream and frozen learning algorithm, not frozen
model weights.

## Measurements and decision rules

Publish all prequential predictions and per-1,000-trial learning curves, phase
accuracy/log loss, promotions, utility removals, stale removals, candidate evictions,
active/candidate occupancy, counted allocator bytes, per-model CPU time, and
formation/removal logs. Use the same serial local process and report timing as
descriptive; it is not a controlled hardware speed benchmark.

The primary efficiency claim requires, in each fresh seed and each phase's final
5,000 examples: upper one-sided 95% accuracy-loss bound <=1 pp versus the selected
fixed reference, and peak learning-state payload <=50% of that reference. Pair
predictions and resample contiguous 500-example blocks within each phase, 10,000
draws with seed 20261207. These descriptive block-bootstrap bounds do not establish
universal validity under arbitrary dependent streams. Also report full-phase and
first-2,000-after-switch accuracy to expose acquisition and adaptation costs.

Payload includes the entire model object and live/reserved container allocations,
including candidate records and hash buckets; allocator metadata, shared stream,
report buffers, code and process overhead are excluded for all models. Report peak
as well as final bytes. Do not equate fewer active paths with less total memory.

Maintenance has a demonstrated predictive benefit only if adaptive accuracy loss
relative to grow-only is below zero at its upper 95% paired bound in phases B and
C for every evaluation seed. Recruitment benefit versus root and support-only is
reported separately. A failed criterion is a result; do not silently choose a
different threshold, baseline or assessment window. No claim of most-efficient
learning, biological mechanism, speech improvement or algorithmic novelty follows
from this one experiment.
