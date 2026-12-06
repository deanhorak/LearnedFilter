# Recognition study: analysis plan before held-out evaluation

This plan is recorded and frozen locally before test scoring. It is published
with the completed results, rather than registered in an external registry.

The primary objective is a working learned recurrent filter and an empirical test
of incremental execution. Electrical optimization is out of scope. The power
hooks remain available for later work. Biological motivation and the river
analogy do not make this supervised experiment a test of active inference.

Use Speech Commands v0.02, all 35 words, official speaker-disjoint splits and the
audited, training-normalized frontend. Training has 84,843 clips, validation 9,981,
and held-out test 11,005. Only validation scores guide the choices below.

## Model selection and costs

Retain the initial leaky final-frame fits (64/128, seeds 11/23/47), summary linear
fits, and compact causal CNN fits as recorded in PLAN.md. The recurrent repair
is defined in REPAIR_PLAN.md and configs/recurrent_repair.toml. Compare the full
three-seed groups for FastGRNN mean versus final-frame readout using their mean
best-checkpoint validation accuracy, then mean cross-entropy. The pooled leaky
pilot diagnoses readout behavior. Publish every attempted fit's validation
history, selected epoch and elapsed cost, including unsuccessful pilots and
interrupted setup attempts. These are not equal total architecture-search budgets.

Export the selected H=128 recurrent design for each seed, plus the existing
summary and CNN models. Native inference is C++20/FP32 with CBLAS. Record compiler,
BLAS, binary and artifact hashes. Preserve the original FP64 oracle tolerance of
1e-5; publish any failures and prediction disagreements. Numerical audit failures
must be explained and do not silently receive a wider tolerance.

## Incremental configurations

Estimate joined-input population SD from dense training traces only. Evaluate
dense raw execution, accepted-value dense execution and incremental column updates.
For each latter mode use lambda in {0, .05, .1, .2, .4}. All states evolve on their
own trajectories, including quiet frames; resets include temporal pooling.
The first comparison uses no periodic rebuild and no machine-tuned hybrid crossover.
There are 33 recurrent configurations and six auxiliary configurations across seeds.

For each seed, the highest native dense validation accuracy among the selected
recurrent, summary and CNN models defines the quality reference. Choose one common
primary sparse lambda: the largest value whose one-sided 95% upper accuracy-loss
bound is <=1 percentage point against each seed's quality reference. If no value
qualifies, record no primary candidate; do not substitute a test-selected value.
Freeze weights, frontend, scales, all configurations, source and binary hashes,
reference identities, validation predictions and selection before opening test scores.

## Held-out evaluation and inference

Evaluate all 39 frozen configurations, keeping the validation-selected primary
candidate distinct from the threshold ablations. Report absolute accuracy, paired
loss versus the quality reference, loss versus matched dense recurrence, and
sparse-versus-accepted disagreements. Report mean changed-coordinate fractions,
quiet frames, dense fallbacks, class recall and model/state sizes. No per-clip
selection or tuning follows test inspection.

Accuracy intervals resample speakers, preserving every sampled speaker's complete
clip group and pairing predictions. Use 10,000 multinomial bootstrap draws, seed
20261206; the one-sided upper bound is the 95th percentile and two-sided bounds
are the 2.5th/97.5th percentiles. The primary preservation claim requires the
1-point bound for all three independently trained seeds. Other per-configuration
intervals are descriptive, not a license to choose a favorable test result.
Also publish the common-speaker maximum-centered-deviation lower band across all
33 recurrent settings, as implemented in statistics.py.

Keep clean speech primary. Without tuning, evaluate all settings on gain .25 and
Gaussian noise at 10 dB expected SNR, using padded-signal RMS, seed 20261206,
audited clip order, clipping to [-1,1], no PCM requantization, and no added noise
for zero-RMS input. Retain the clean training normalization and thresholds.

Any local timing is descriptive and separate from the recognition conclusion.
No watts, joules, whole-PC savings, biological efficiency or Friston-style free
energy are inferred from accuracy, activation counts or CPU time.

## Numerical diagnostic recorded before test scoring

The first completed gated mean-readout fit exceeds the existing 1e-5 FP64 gate
in both dense and sparse FP32 execution, with no label flips in the audit sample.
Retain that failure. For each selected final model, also run the identical
zero-threshold audit with a rebuild every eight frames to quantify accumulated
roundoff. This diagnostic does not alter any of the 39 recognition configurations
or select a rebuild interval; their interval remains zero. Report dense reduction
error and additional incremental accumulation error separately. A label-preservation
result is not a claim of bitwise or 1e-5 state equivalence. No controlled timing
campaign is included in this recognition study.

Also verify the full native frontend on all held-out resident PCM clips for the
three selected dense recurrent models and the three primary sparse settings
(if a primary threshold qualifies on validation). Compare their labels with the
corresponding frozen feature-corpus predictions. This is an end-to-end execution
check, with no threshold or model changes based on its results.

Independent accuracy configurations may be evaluated concurrently on local CPU
workers. Each native engine still uses one thread and one clip stream, with its
own state. Concurrency is recorded in the output metadata. Evaluation elapsed
times include corpus/file work and are not controlled latency benchmarks.
