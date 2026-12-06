# Staged implementation plan

The repository is prepared to implement and test the experiment. It does not yet
contain a completed experimental campaign. Status below distinguishes working
code from empirical evidence still to collect.

| Milestone | Status | Completion criterion |
| --- | --- | --- |
| M0: reproducible foundation | Implemented and locally tested | C++ library/CLI, offline package, audited data path, config, CI, invariant/oracle tests |
| M1: fit and inspect activity | Tools implemented; full-data run pending | Six dense fits (two widths x three seeds), training-only scales, validation traces and accuracy/activity curves |
| M2: optimize native execution | Initial C++/CBLAS paths implemented; profiling pending | Forced 0-100% activity sweep, natural trace measurements, detection/dispatch costs, validation-frozen crossover |
| M3: eligible baselines | Pending except recurrent FP32 | Summary-linear, causal DS-TCNN, small dense/INT8 paths with fair budgets and native execution |
| M4: measurement harness | Pending | Resident-PCM paced/fast replay, absolute timestamps, stage/latency logs, power adapters, paired randomized blocks |
| M5: locked evaluation | Pending | Frozen manifest, speaker/block resampling, quality/energy/timing decision for each seed, all artifacts |
| M6: extensions | Deferred | Second CPU if justified; optional LIF arm and separate language-transfer study |

## Immediate next work

1. Obtain and audit the full dataset, reserve disk space, and record the target
   CPU/cache/ISA and inference thread affinity.
2. Run the dense 64/128 x 11/23/47 training matrix. Capture training energy if a
   meter is available; leave it missing rather than estimate it from runtime.
3. Calibrate on training traces; plot validation accuracy and accepted-coordinate
   histograms at the five declared thresholds. Verify real-clip zero-threshold
   parity in C++ as well as Python.
4. If quality-preserving thresholds still activate nearly every coordinate,
   report that result before investing in sparse SIMD work.
5. Build the native controlled-activity/trace microbenchmark. Compare the current
   compiler-vectorized column loop with CBLAS and any proposed SIMD specialization.
   Include detection in hybrid costs. Never transfer a guessed crossover between
   CPUs, layouts, build flags or precisions.

## Baseline and harness implementation tasks

- Summary baseline: train linear logits on time mean and population SD of the
  shared features; native streaming accumulators and final readout.
- CNN: select a compact causal depthwise-separable topology using a recorded
  validation allowance; implement streaming buffers, pooling and native kernels.
- INT8: select a supported backend and document calibration from training only,
  scales, saturation and conversion costs. Treat any unavailable backend as a
  reported limitation, not an invisible omitted competitor.
- Harness: predecode and retain identical clips, warm up, use absolute steady-clock
  timestamps for paced replay, include wakeup delay, record final-readout timing,
  count overruns, and implement fast replay as a distinct mode.
- Meter adapter: retain raw readings and calibration, use integrating wall energy,
  align start/end and clip counts, support idle records, and add optional Linux
  RAPL domain/rollover handling without substituting it for wall energy.
- Analysis: paired speaker bootstrap, paired-block ratio bootstrap, per-seed gates,
  separate systematic-meter uncertainty, per-class stress errors and break-even
  calculations. Lock all choices before test evaluation.

## Decisions to record before the measured campaign

The exact target PC, wall meter/interface, operating conditions, core affinity,
baseline tuning allowances, CNN topology, INT8 backend, warmup stability rule,
confidence-bound construction and noisy-copy definition are still open. These do
not prevent preparing or testing the project. Record them in the run plan when
hardware and baseline implementations are available.

## Deferred scientific arms

LIF: same mel inputs; specify signed change encoding, leak, reset, threshold,
substeps, surrogate-gradient training and readout. Compare clock/event execution
of identical trained dynamics and include encoding/fan-out costs.

Language: a separate versioned, document-disjoint open corpus; learned byte
embeddings, 256-way next-byte readout, score every byte, reset at document
boundaries. Compare smoothed byte n-gram, recurrent dense/incremental and a compact
causal Transformer with KV cache under matched exposure. Report bits/byte, J/byte
and p99 latency by context length; predeclare a margin such as 0.02 bits/byte.
Add a separate long-range retrieval test. Speech results do not establish this arm.
