# Local campaign declared before test evaluation

This campaign follows the 35-class speech protocol and uses only the local PC for
training, inference, analysis, and verification. GitHub receives source and result
artifacts after completion; no hosted runner performs this campaign's computation.

The machine is an Intel Xeon E5-2695 v2 (12 physical cores, AVX, 30 MiB shared L3)
with approximately 64 GiB RAM. The local GPU is unavailable because its driver and
NVML library disagree. Six independent dense fits use separate physical CPU cores,
one compute thread each, and niceness 10. Inference timing will begin only after
training stops and use a fixed physical core and one BLAS thread.

Training remains widths 64/128, seeds 11/23/47, Adam 0.001, batch 64, clip norm 1,
30 epochs maximum, and patience five. Epoch checkpoints preserve optimizer,
shuffle-generator and CPU RNG state for exact continuation. No hyperparameters
will be chosen from test scores. Normalization and threshold scales use training
data. The five threshold scales remain 0, 0.05, 0.1, 0.2 and 0.4.

Validation selects configurations and measured crossovers. A frozen machine-readable
selection record will be written before opening held-out prediction scores.
The primary mechanism comparison is incremental versus optimized dense execution
of identical weights. Additional model-family results are identified separately.
All declared configurations and unsuccessful outcomes will remain visible.

Whole-PC energy requires an integrating AC wall meter. The user confirmed that
no wall meter is available. Netdata exposes live one-second Intel RAPL-derived
package/core/DRAM power. These readings can support an explicitly scoped package
energy study; they cannot establish the paper's whole-PC claim. Raw samples,
measurement intervals, background-load limitations, and missing domains will be
retained. No energy value will be inferred from instruction counts or runtime.

Accuracy inference uses 10,000 paired speaker-cluster bootstrap resamples, seed
20261206, with the 95th percentile as the one-sided upper loss bound. Runtime and
energy comparisons use complete randomized paired blocks, equal work, and report
95% bootstrap intervals. Latency uses the empirical nearest-rank p99. Paced runs
include wakeup delay and the final readout. Positive quality and energy claims
require the protocol gates and agreement across all three training seeds.

The result may be negative: a reliable slowdown, a measured quality loss, or the
absence of an eligible incremental configuration is actionable. An unresolved
energy claim will remain unresolved, even if accuracy/runtime evidence is conclusive.

Before fitting auxiliary comparators, the feature-summary linear model is fixed
to the 80 time means/population SDs, with no extra normalization. The causal CNN
uses a 40-to-32 pointwise projection and ReLU, two blocks of 32-channel depthwise
causal convolution (kernel five) followed by a 32-to-32 pointwise projection and
ReLU, global time-mean pooling, and a 35-class linear readout. There is no batch
normalization, dropout, augmentation, or architecture search. Both use the same
three seeds, Adam settings, clipping, batch size, epoch budget and validation
stopping rule as the recurrent models. These choices precede all held-out scores.

The first decisive question is the quality gate against the best dense FP32
family within each seed. All predeclared thresholds will be frozen and tested,
including ineligible ones; there will be no test-based threshold selection.
If the entire recurrent family falls outside the one-point quality budget, that
is a conclusive rejection of these fitted candidates under this training recipe.
It does not require an energy measurement and does not reject all possible learned
filters. The full energy claim still requires a wall meter and eligible baselines.

Stress evaluation will use every official test clip, with gain 0.25 and separately
additive white Gaussian noise at 10 dB expected SNR. RMS uses the padded one-second
clip. Noise uses NumPy's generator with seed 20261206 in audited clip order; after
addition samples are clipped to [-1,1] without PCM requantization. Zero-RMS clips
remain silent. Training normalization remains unchanged. Stress scores will not
select or retune any configuration.

For a family-wide negative quality conclusion, also calculate a one-sided joint
95% lower band across all 36 recurrent settings (dense and five accepted thresholds,
two widths, three seeds). Use the same 10,000 speaker resamples for all columns;
subtract the 95th percentile of the maximum centered bootstrap deviation from
each observed loss. This supplements the predeclared pointwise upper quality gate
and avoids selecting an isolated confidence interval after observing test scores.

If candidate quality or numeric gates fail, descriptive reference-only deployment
measurements may still be collected: one fast pass over all test PCM and one paced
180-clip replay per seed, 30 seconds of matched-mode warmup, CPU 2, one thread,
clip-order seed 20261206. Shuffle seed order with Python Random(20261206). These
are not ten-block paired comparisons and cannot establish a speedup or energy
saving. Preserve this distinction in the report. Only audited references are timed.

Also freeze six unrestricted zero-threshold sparse runs (two widths, three seeds)
as numerical diagnostics. Evaluate their prediction disagreements and accuracy
against matched dense execution, including when the oracle gate fails. They do
not enter the 36-setting joint quality band and remain ineligible for performance
claims if they fail the numerical gate. This addition precedes test scoring.
