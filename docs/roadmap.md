# Experiment status and next work

The research objective is **a new high-accuracy learned filter that outperforms
strong existing algorithms in computational cost on ordinary computers**.
The [research direction and prior-art audit](research-direction.md) supersedes
the earlier suggestion to adopt a context mixture as the research destination.
Known algorithms remain controls. The immediate research milestone is a specific,
distinguishable learning rule with a falsifiable advantage, not another implementation
of familiar sparse relationships or conditional computation.

The completed structural work studies formation and maintenance of useful paths.
The [second structural experiment](../results/2026-12-08-paths2/README.md) is complete:
indexed queues preserve decisions and cut CPU by 64–69%; bounded recruitment,
directed growth and dormant retention have been tested against fixed-context and
conditional context-mixture controls. Retention helps returning rules but can
harm intervening ones; error alone does not suppress wasted search on noise.
The overall efficiency criterion still fails. The
[mechanism guide](path-learning-v2.md) explains the concrete C++ rules and prior art.
Originality and overall efficiency remain unestablished.

The first local 35-word speech experiment is complete. Its
[report](../results/2026-12-06-local/README.md) establishes clean-speech recognition
and accuracy preservation while omitting about 60% of coordinate updates.
Electrical optimization is an optional later study; power hooks remain in the code.

| Work | Status | Evidence or next step |
| --- | --- | --- |
| Dataset and frontend | Complete | Original archive and every clip audited; official speaker-disjoint splits; training-only normalization; native/Python frontend parity |
| Native runtime | Implemented and tested | Leaky and shared-affine gated recurrence, mean/final readout, dense/accepted/sparse/hybrid execution, preallocated state and clip resets |
| Conventional controls | Fitted | Three seeds each for feature-summary linear and compact causal CNN, with native inference |
| Recurrent learning | Complete | Final-frame H128 FastGRNN selected on validation; all 19 completed fits and three aborted setup attempts retained |
| Held-out recognition | Complete; clean criterion passed for all seeds | 39 clean and 78 stress evaluations; sparse clean accuracy 89.39–90.24%; worst upper 95% loss bound 0.333 percentage points |
| Full native audio path | Verified | Dense and primary sparse labels match feature-corpus labels on all 11,005 clips for all three seeds |
| Noise robustness | Inadequate | Sparse accuracy 56.37–66.19% at 10 dB expected SNR; the one-point preservation bound fails for every seed under noise |
| Fitted-model numerical fidelity | Strict gate failed; discrepancy documented | FP32 sparse accumulation exceeds the original 1e-5 absolute tolerance; rebuilding every eight frames reduces drift but does not pass |
| Measurement hooks | Implemented | Resident PCM, paced/fast replay, stage timing, activity sweeps, paired blocks and qualified local RAPL adapter |
| Electrical efficiency | Deferred | No wall meter; no machine-power objective or energy-savings conclusion in this study |
| Symbolic online structural learning | Implemented and evaluated | Explicit suffix relationships, decayed outcome counts, prospective utility, bounded recruitment, removal and replacement; three fresh streams |
| Maintenance benefit | Passed within the symbolic workload | Adaptive beats grow-only in both post-change late windows for every seed |
| Overall structural efficiency | Failed | 77.65% smaller payload than selected fixed context model, but accuracy criterion fails in five of nine comparisons and measured CPU time increases |
| Indexed maintenance | Passed v2 implementation gate | 2.80–3.25× faster than original with exact study probabilities and final exported records; additional heap memory charged |
| Bounded and directed recruitment | Implemented; directed gate failed | Fewer proposals on structured data, but only 0.48–0.50% reduction on noise; error-probe work also costs CPU |
| Dormant evidence | Implemented; full retention gate failed | Early recovery of returning rules improves, but changed-rule harm and one inconclusive restoration comparison remain |
| Overall structural efficiency v2 | Failed | 97.51–97.61% smaller payload than selected mixture; 5.92–8.15× CPU and accuracy bounds fail |
| Online speech adaptation | Deferred | The symbolic mechanism does not yet learn acoustic representations or adapt the working speech recognizer |

The [path experiment plan](../experiments/paths/PLAN.md) defines structural-study
decision rules. The [recognition plan](../results/2026-12-06-local/RECOGNITION_PLAN.md)
and [local campaign guide](local-campaign.md) document the speech experiment and
its commands. Preserve unsuccessful fits and total search costs alongside successful
models. Do not use held-out scores to choose the architecture or thresholds.

## Follow-on experiments

- Test shared relationships that can skip irrelevant context, using demonstrated
  future predictive improvement to decide whether exploration earns its cost.
  Version 2 shows that high error alone is inadequate and exact suffixes waste
  capacity on irrelevant tokens. Compare against complete published skip/context-tree
  and bounded-memory methods, not just our conditional-mixture control.
- Test when retained evidence should be trusted, explicitly guarding against the
  intervening-rule harm found in version 2. Preserve both failed efficiency results;
  changed mechanisms require new frozen choices and unopened streams. Startup,
  change and restoration all belong in the gate before transfer to speech or
  action-dependent rewards.
- Test noise augmentation and threshold-aware training using fresh validation
  decisions and a new held-out evaluation. Charge extra training costs and compare
  against the same dense weights. The published test set has already been inspected.
- Extend structural adaptation to a speech representation with an explicit learning
  signal, adaptation schedule, stability criterion and retained-speaker evaluation.
  The current symbolic test and conventional speech fit do not establish this.
- Resolve any fitted-weight FP64 tolerance failures before making timing claims.
  Compare compensated or higher-precision accumulators and periodic rebuilds,
  preserving accepted values and accounting for their costs.
- Measure native crossover and end-to-end latency only after background training
  stops. An optimized dense baseline and actual measurements are required for a
  speed claim. Activity reduction alone is insufficient.
- Add a supported INT8 backend, with training-only calibration and conversion
  costs, before claiming the cheapest inference implementation.
- Use a calibrated integrating wall meter only if a future study explicitly asks
  about tower energy. Package telemetry remains a separate, qualified signal.

LIF dynamics and byte-level language modeling remain separate scientific arms.
Speech classification does not establish either. Each needs a versioned workload,
matched comparators, frozen validation choices and its own held-out evaluation.
