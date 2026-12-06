# LearnedFilter: first local recognition experiment

**The learned filter recognizes speech, and incremental execution preserves its
clean-speech accuracy while omitting about 60% of coordinate updates.** This result
holds across all three training seeds on 11,005 held-out clips from 250 speakers.
It is a 35-word, one-second classification experiment. Continuous dictation,
unknown-word rejection and online adaptation are outside this result.

The selected model is a 128-unit, shared-affine FastGRNN with a final-frame
readout, trained separately and then frozen. Its C++20 runtime accepts PCM audio,
computes log-mel features and produces a word. The biological motivation and river
analogy inform the project; this supervised experiment does not test active
inference, a free-energy objective or self-organizing plasticity.

## Primary held-out result

The common threshold, **lambda = 0.1**, was selected on validation before test
scoring. Each seed's quality reference was its own dense recurrent model.
Positive loss means the incremental model is less accurate. All values below
are percentages or absolute percentage points (pp), not relative error changes.

| Training seed | Dense accuracy | Incremental accuracy | Accuracy loss (pp) | One-sided upper 95% loss bound (pp) | Coordinate updates omitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 | 89.40% | 89.39% | 0.009 | 0.177 | 59.74% |
| 23 | 89.56% | 89.39% | 0.173 | 0.333 | 60.15% |
| 47 | 90.29% | 90.24% | 0.045 | 0.263 | 59.68% |

**All three pass the prespecified upper-bound limit of 1 pp.** The corresponding
compact CNN controls reached 86.18%, 86.57% and 86.84%; the feature-summary linear
controls reached 40.86%, 40.77% and 40.65%. These are fixed, small controls with
less total architecture-search effort, so the comparison does not establish
general superiority over CNN speech recognizers.

Activity measures the fraction of the 168 joined input/hidden coordinates that
trigger a column update, on each candidate's own recurrent trajectory. No primary
candidate had a completely quiet frame. Hidden state still advances every frame;
60% fewer coordinate updates does not mean 60% fewer instructions or lower power.

![Dense model accuracy and incremental coordinate activity](accuracy-and-activity.png)

The left panel shows dense model point estimates; symbols denote seeds 11, 23
and 47. The right panel shows the complete frozen threshold sweep. Larger
thresholds omit more updates but eventually harm recognition.

![Incremental accuracy loss across frozen thresholds](incremental-accuracy-loss.png)

Error bars here are **two-sided** 95% paired speaker-bootstrap intervals. The
decision table uses the **one-sided** 95th percentile. Thresholds other than 0.1
are descriptive ablations and were not selected using these test scores.

## Data, selection and uncertainty

Speech Commands v0.02 uses all 35 words and the official speaker-disjoint splits:
84,843 training clips / 2,112 speakers; 9,981 validation clips / 256 speakers;
11,005 test clips / 250 speakers. The original archive and every clip were
audited. The frontend uses 16 kHz audio, 400-sample windows, 160-sample hops,
512-point FFTs and 40 log-mel channels, producing 98 frames. Normalization and
coordinate scales use training data only. There was no training augmentation.

FastGRNN final-frame readout won the declared comparison by mean best-checkpoint
validation accuracy: **91.033% versus 90.292%** for mean pooling. Epochs 29, 30
and 27 were selected for seeds 11, 23 and 47. Lambda 0.1 was the largest common
threshold meeting the validation criterion; lambda 0.2 exceeded the 1 pp upper
bound in every seed. Weights, configuration, analysis sources and executable
hashes were frozen at **2026-12-06 18:51:51 UTC**, before held-out scoring.

The [recognition plan](RECOGNITION_PLAN.md) was recorded locally before scoring
and is published with these results; it was not externally preregistered.
All 39 clean configurations and all 78 stress configurations were evaluated.
Intervals use 10,000 paired speaker resamples, seed 20261206, retaining all clips
from each sampled speaker. They describe sampling uncertainty conditional on the
trained models. A [simultaneous descriptive band](simultaneous-quality-band.json)
for all 33 recurrent settings is also included. No model, seed or threshold was
changed after opening test results.

## Robustness and end-to-end execution

| Condition | Seed 11 dense / incremental | Seed 23 dense / incremental | Seed 47 dense / incremental |
| --- | ---: | ---: | ---: |
| Clean | 89.40% / 89.39% | 89.56% / 89.39% | 90.29% / 90.24% |
| Gain 0.25 | 88.01% / 87.92% | 87.85% / 87.52% | 88.53% / 88.51% |
| Gaussian noise, 10 dB expected SNR | 58.19% / 56.37% | 66.85% / 66.19% | 60.95% / 60.05% |

Attenuation retains the one-point preservation bound in all three seeds. Under
noise the upper bounds are **2.203, 1.011 and 1.203 pp**: every seed fails that
bound, and absolute recognition degrades substantially. Noise robustness needs
further work. Noise uses padded-signal RMS, seed 20261206, clipping to [-1,1], no
PCM requantization and no added noise for zero-RMS clips. Clean normalization and
thresholds remain fixed. These secondary conditions did not guide tuning.

The full native PCM frontend plus recurrence was checked on every clean test clip
for dense and primary incremental execution in all three seeds. **All 66,030
predictions matched the feature-corpus path.** The standalone WAV demo also
recognizes the first audited validation clip as `backward` in both modes; its
selection and hashes are in [native-demo.json](native-demo.json).

## Numerical limitation

The original **1e-5 absolute FP64 audit tolerance remains unchanged and is not
met by the fitted incremental models**. On four synthetic sequences plus 128
validation clips, maximum sparse state errors were 8.34e-5 to 1.06e-4, logit errors
1.21e-4 to 2.12e-4, and affine-invariant errors 1.61e-4 to 2.87e-4. Dense FP32 itself
slightly exceeded the logit tolerance for seeds 11 and 23 (1.04e-5 and 1.78e-5);
seed 47 passed. There were zero FP64-oracle label disagreements in this sample.
The raw-dense invariant field's zero is a not-applicable sentinel, not a measured
zero affine error.

A predeclared validation-only rebuild every eight frames reduced sparse drift
but still failed the strict gate. The primary recognition configurations retain
rebuild interval zero. Across the full clean test, zero-threshold sparse and dense
labels matched for all seeds; validation had one zero-threshold disagreement for
seed 47. At lambda 0.1, sparse versus accepted-value dense execution disagreed on
1, 2 and 0 test labels. Sparse versus raw dense disagreed on 182, 220 and 188 labels,
despite nearly equal aggregate accuracy. Recognition preservation therefore does
not imply identical predictions, trajectories or bitwise computation.

All six auxiliary-model FP64 audits passed. The native frontend's 32-clip
validation audit passed, with maximum absolute feature error 5e-9. The fitted
recurrent audit failure is separate from the passing synthetic regression tests.
No controlled inference timing or electrical savings are claimed. Power and
timing hooks remain in the code for later work.

## Training history, cost and reproducibility

The initial fixed-leak final-frame recipe reached only 27.74–32.63% validation
accuracy. A pooled leaky pilot reached 84.12%; shared-affine gating produced the
working recognizer. All **19 completed fits and three aborted setup attempts**
are retained, including unsuccessful weights, histories and CPU continuation
checkpoints. This makes the extra recurrent search effort visible.

![All completed recurrent fits and CNN controls](training-repair.png)

Each fit allowed at most 30 epochs, batch size 64, Adam at 0.001 and gradient
norm clipping at 1. Early stopping and checkpoint selection used validation.
The sum of recorded per-fit elapsed times was **10.481 hours**, including
validation, checkpoints and compilation. Concurrent fits overlap; this sum is
neither campaign wall time nor CPU-hours. Three aborted setup attempts consumed
527.64 CPU-seconds separately. Data preparation took approximately 364 seconds.
No training energy was measured.

All processing was local: Xeon E5-2695 v2, 64 GiB RAM, and an RTX 3050 8 GB for
continuing the repair fits. Existing CPU checkpoints preserved optimizer and
shuffle states; continuation did not reset the epoch budget. CUDA used FP32,
TF32 disabled and deterministic algorithms. A process-local matching NVIDIA
library resolved a driver/userspace mismatch without installing a system driver.
The [runtime record](training-history/cuda-runtime.json) and
[continuation check](training-history/cuda-continuation-check.json) document it.
CPU and GPU training are not claimed to be bitwise identical.

Inference used GCC 13.3, OpenBLAS 0.3.26 and one BLAS thread per native engine.
Independent accuracy jobs ran concurrently; their elapsed times are not latency
benchmarks. Each selected model has **26,277 parameters**, **105,108 FP32 weight
bytes**, a **148,852-byte native bundle**, and **6,220 bytes of recurrent state
buffer payload**. The state count excludes frontend buffers, weights, allocator
overhead and process/library memory.

The [main README](../../README.md) shows how to build and recognize a WAV file;
the [campaign guide](../../docs/local-campaign.md) gives the reproduction steps.
The final source was an uncommitted working tree based on revision `2ba73b9`
during execution; frozen source and binary hashes identify what ran. The public
commit includes the completed source and report, not a claim that it existed
before the measurements.

| Evidence | Files |
| --- | --- |
| Selection and provenance | [Family selection](family-selection.json), [frozen selection](frozen-selection.json), [dataset](dataset-summary.json), [build](build-environment.json), [environment](environment.json) |
| Clean results | [Accuracy and paired comparisons](accuracy.json), [CSV](accuracy.csv), [per-class recall](per-class-recall.json), [test predictions](test-predictions.csv.gz), [validation predictions](validation-predictions.csv.gz) |
| Stress results | [Accuracy](stress-accuracy.json), [per-class recall](stress-per-class-recall.json), [gain predictions](gain-predictions.csv.gz), [noise predictions](noise-predictions.csv.gz) |
| Full audio verification | [PCM verification](pcm-verification.json), [PCM predictions](pcm-predictions.csv.gz), [frontend audit](frontend-audit.json) |
| Models and numerical audits | [Model manifest](models/manifest.json), [seed 11](models/h128-s11/), [seed 23](models/h128-s23/), [seed 47](models/h128-s47/) |
| Training and unsuccessful attempts | [Complete history manifest](training-history/manifest.json), [training curves](training-curves.png), [repair plan](REPAIR_PLAN.md) |
| Repository checks and artifact integrity | [Verification](verification.json), [SHA-256 manifest](SHA256SUMS.txt) |

Raw audio, the source white paper and NVIDIA binaries are not redistributed.
Project code uses MIT; dataset attribution and third-party notices remain intact.
