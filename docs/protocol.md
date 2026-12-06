# Speech experiment protocol

**Scope clarification, 2026-12-06:** the project owner clarified that the objective
is to demonstrate a working learned filter, motivated by biological principles,
not to optimize electrical power on this particular machine. Recognition,
learning, recurrent stability and fidelity of incremental execution are now the
primary outcomes. Electrical measurements below describe an optional extension;
they are not completion gates for this campaign. No wall-power campaign is planned.

The owner's river analogy motivates two coupled timescales: rapid activity follows
the current recurrent structure, while experience gradually reshapes that structure.
Here hidden-state evolution is the fast process and supervised weight training is
the slow process. The present train/freeze/evaluate experiment tests learned
responses and incremental execution. It does not yet test continuous deployment-time
plasticity, unsupervised self-organization, or Friston's free-energy objective.
The owner explicitly confirmed that a separate training phase is acceptable for
this first experiment. Continuous adaptation is a later, separately tested arm.

This document translates sections 3-6 of the linked white paper into an
implementation contract. It is a proposed experiment, not a record of findings.
The executable implementation is described in the README; experiment status and
deferred extensions are tracked in the roadmap.

## Workload and signal path

- Original Speech Commands v0.02, all 35 spoken words, official speaker-aware
  train/validation/test lists; no background-noise class or synthetic silence class.
- One resident model and one stream, batch size one, one inference thread, CPU.
- Mono 16 kHz signed PCM, normalized by 32768, right-padded or truncated to 16,000
  samples. Window length 400, hop 160, FFT length 512, 40 mel channels spanning
  20-7,600 Hz; natural log of power with floor 1e-6. No centered padding.
- Exactly 98 complete frames. Frame 0 uses samples [0,400); frame 97 uses
  [15520,15920). The final 80 samples do not form another complete frame.
- Normalize channels with population mean/SD over training frames only. Publish
  those vectors and the exact filter/window arrays; use them for every family.

The paper leaves several numerical conventions open. Version 1 resolves them
explicitly: periodic Hann, HTK mel spacing, triangular filters defined in Hz at
FFT-bin frequencies, peak normalization without area normalization, unscaled
forward FFT power, no pre-emphasis, no augmentation in the initial reference fit.
These choices are project decisions, not quotations from the paper. FFT/power
calculation initially uses double precision; stored features and model inference
are FP32. Any frontend change requires new artifact hashes and parity checks.

## Training and threshold selection

Use one leaky recurrent layer with widths 64 and 128, leak 0.5, and a 35-class
linear readout at the final frame. Train by full-clip backpropagation and final
cross-entropy: Adam, learning rate 0.001, batch size 64, gradient norm clip 1,
at most 30 epochs. Check validation each epoch and stop after five checks without
improvement. Select highest validation accuracy, breaking ties with lower
validation cross-entropy. That tie rule is an explicit implementation choice.
Training seeds are 11, 23, and 47.

The first final-frame fits proved inadequate on validation. The subsequent
[validation repair plan](../results/2026-12-06-local/REPAIR_PLAN.md) tests temporal
pooling and shared-affine FastGRNN before freezing held-out evaluation. The initial
fits remain diagnostic evidence, not a test of the usefulness of learned filters.

With weights frozen, estimate population SD for each coordinate of `[x; h_previous]`
from dense training traces. Constant coordinates use scale 1. Thresholds are
lambda times these SDs, for lambda in {0, 0.05, 0.1, 0.2, 0.4}. Calibrate on
training; select lambda and execution crossover on validation only. A later
threshold-aware training candidate must have its own recorded training cost.

Validation accuracy must use the candidate's evolving hidden state. Applying a
mask to an immutable dense trace does not evaluate the approximate recurrent
predictor. The current validation command therefore recomputes on accepted q
while evolving the candidate independently, and exports dense traces separately
for kernel development.

## Required comparators

| Family | Requirement |
| --- | --- |
| Feature-summary linear | Time mean + SD of the identical features |
| Matched dense recurrent | Identical weights, optimized native dense execution |
| Smaller recurrent | Width 64 and 128; include supported INT8 and conversion costs |
| Compact temporal CNN | Causal depthwise-separable convolutions, pooling and buffers counted |
| LIF spiking arm | Secondary; same dynamics for clock-driven/event-driven implementations |

Recurrent FP32, summary-linear and causal CNN training/native inference are
implemented. The first local campaign fixes the auxiliary architectures in its
[analysis plan](../results/2026-12-06-local/PLAN.md), with no architecture search.
INT8 and LIF remain pending. Do not claim the cheapest eligible baseline before
the required primary families and energy boundary have been measured. FastGRNN
is an optional comparator if the simple recurrence is insufficient. All families
share the maximum data-exposure and epoch budgets; actual early stopping and
total tuning expense must be reported separately.

## Correctness gates before timing

Compare zero-threshold FP32 states/logits with a float64 dense oracle on silence,
slow ramps, alternating large changes, deterministic random inputs, and real
clips. Current unit-test absolute tolerance is 1e-5 for states/logits/accumulators;
native frontend parity uses atol=3e-6 and rtol=1e-6. Log discrepancies and every
prediction disagreement. A failure blocks timing until explained; do not silently
widen tolerances for a failing model.

Force sparse and accepted-dense execution on identical accepted values, check
`a = b + M q` after each frame, verify strict threshold comparison and cumulative
small changes, test quiet hidden evolution, and verify clip independence after
reset. Preserve these checks for each new compiler/kernel/build mode. The local
exact-arithmetic bound `abs(M(u-q))[i] <= sum_j abs(M[i,j]) * threshold[j]` is
not a bound on recurrent trajectory error or classification accuracy.

## Optional deployment timing and energy study

The following boundary is retained for future use. It is not part of the current
recognition study's success criteria.

Primary: timestamp-paced replay with one-second clip periods. Frame availability
is at 25 ms + t*10 ms for t=0..97 relative to each clip start. Use the same clock,
timer and sleep policy for every model. Latency starts at scheduled availability,
so wakeup delay counts. Include feature extraction, recurrent work, resets, and
final readout in the appropriate processing interval; record reset cost explicitly
and include it in PCM-to-label totals. Record p50/p99, all deadline misses and
delivered clip counts. Final readout belongs to the last frame. Predeclare the
empirical percentile convention before collecting results.

Secondary: replay identical resident PCM as fast as possible. Report throughput
and energy separately. File decoding and cold model load are recorded separately.
Core-only runs are explanatory ablations, not the primary end-to-end result.
The current single-clip CLI is not this harness: model load, file decode, and
process startup must not accidentally become its measured interval.

Measure the tower's AC input with an integrating wall meter, excluding the
display. Control OS/devices, power profile, frequency policy, background load,
thread affinity, thermal state and room conditions. For laptops verify a stable
battery with no material charging/discharging. Warm each model to a stable
thermal regime. Record idle power with the same system conditions.

Use at least ten randomized paired blocks per candidate/reference comparison,
identical clip order and equal completed work within each pair, and runs of at
least three minutes. Extend runs until meter resolution is small relative to the
claimed difference. Save randomization seed, actual times, meter accuracy,
calibration and raw timestamped readings. Record CPU package counters separately
with named domains and rollover handling. Package-only evidence cannot establish
whole-PC savings.

Gross energy is `E/N` J/clip; incremental energy is `(E - P_idle*T)/N` with
uncertainty. Idle draw remains part of primary gross paced energy. Never infer
energy savings from MAC counts, CPU time, or the fast-mode result alone.

## Frozen selection and decision

For the current recognition study, use the
[recognition analysis plan](../results/2026-12-06-local/RECOGNITION_PLAN.md): select
the recurrent family by validation, choose the largest common sparse threshold
whose upper 95% accuracy-loss bound is at most one percentage point across seeds,
freeze every artifact/configuration, then evaluate the held-out speakers. Report
the selected candidate separately from the complete threshold ablations. The
accuracy criterion is tested across all three seeds. Numerical audit failures
remain explicit; no timing or energy claim follows merely from recognition.

The remaining decision contract applies **only to a future energy study**:

Before opening test scores, choose the best dense FP32 validation quality reference.
For each family choose the lowest-energy validation configuration within one
absolute accuracy point of it and within p99 10 ms/frame. Select the lowest-energy
eligible baseline as primary energy comparator. Lock weights, hashes, thresholds,
crossover, seeds, frontend, meter settings, machine/build, ordering, tuning budget,
and statistical choices. Keep all baselines in the report, including ineligible ones.

The primary candidate claim requires all of the following on the same test clips:

1. Upper 95% confidence bound on accuracy loss versus the quality reference <= 0.01.
2. p99 frame processing time <= 10 ms, with misses still reported.
3. Upper 95% confidence bound on candidate/comparator gross **paced** energy ratio <= 0.80.
4. The comparator passes test quality and timing constraints too.
5. The decision agrees across seeds 11, 23, and 47 for an unqualified claim.

Pair correctness outcomes by clip and bootstrap speakers, preserving each sampled
speaker's full group of clips. Bootstrap complete paired run blocks for energy,
recomputing the ratio of total joules for equal work. Declare resample counts,
seed, and one-sided 95% upper-bound construction in the locked analysis plan.
Report meter systematic error separately; do not hide it inside sampling
confidence intervals. Uncertainty crossing a threshold means inconclusive.

## Stress tests and ablations

Keep clean clips primary. Use a fixed held-out stress list, seeded additive noise
at 10 dB SNR, and a separate gain-0.25 condition applied before feature extraction.
The configured noise seed is an implementation choice; noise distribution, zero-RMS
handling and clipping policy must be fixed before stress evaluation. Report
per-class recall and paired errors.

Required ablations: raw dense versus zero-threshold incremental; accepted-dense
versus sparse on the same q; sparse versus hybrid over controlled and natural
activity; core-only versus PCM-to-label; clean versus noisy/attenuated clips.
Record changed-coordinate histograms, fallback frequency, detection/dispatch/
kernel/frontend/readout stage times and memory usage.

Publish accuracy, absolute reference accuracy, p50/p99, misses, clips/s, gross and
incremental J/clip, training joules, peak RSS, weight bytes, activity, source/build
revision, libraries, CPU/cache/ISA/RAM, affinity, model weights, per-clip predictions,
and raw meter data. Shared training is charged once per deployment alternative.
If extra preparation joules and per-clip savings are positive, break-even clip
volume is extra preparation joules divided by per-clip inference savings. Positive
preparation cost cannot be repaid by zero or negative inference savings.
