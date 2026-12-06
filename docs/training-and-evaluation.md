# How the model learns, and how the experiment is judged

[Documentation index](README.md) · Previous: [Algorithms](algorithms.md) ·
Next: [Architecture](architecture.md)

Training finds the weights that make a recognizer useful. Evaluation asks whether
those weights work on new speakers and whether incremental execution preserves
their quality. This guide explains the method; the
[campaign guide](local-campaign.md) provides commands, and the
[completed report](../results/2026-12-06-local/README.md) provides measurements.

## Keep three groups of recordings separate

| Split | Clips | Speakers | Permitted role in the completed experiment |
| --- | ---: | ---: | --- |
| Training | 84,843 | 2,112 | Fit weights, feature normalization and coordinate scales |
| Validation | 9,981 | 256 | Choose checkpoints, recurrent family and threshold |
| Test | 11,005 | 250 | Score frozen choices once and report the result |

A speaker belongs to only one split. This matters because a recognizer can exploit
voice characteristics; testing a new recording from a familiar speaker is a
different question from testing a new speaker. The official Speech Commands v0.02
lists define membership. The project checks speaker separation and hashes the
archive, split lists and individual clips. The vocabulary is all 35 word labels,
with background-noise recordings excluded as a class.

Feature means and standard deviations use training frames only. Test audio may
be converted into features in advance with that fixed transform, but its scores
must not guide learning or selection. Details are in [Dataset preparation](data.md).

## Learn from labeled examples

Each training recording has a target word. Initially the model's scores are not
useful. A training step runs a batch of recordings through the dense recurrent
model and measures how strongly it scores each correct word relative to the others.

The loss is **cross-entropy**. Conceptually, if `s_y` is the target word's score:

```text
probability_of_target = exp(s_y) / sum_k exp(s_k)
loss = -log(probability_of_target)
```

The implementation uses PyTorch's numerically stable `CrossEntropyLoss`; it does
not calculate that exponential ratio naively. A confident wrong choice receives
a large penalty. Lowering this loss encourages correct scores to exceed competing
scores. It does not train an electrical-power objective.

**Backpropagation through time** computes how changing each parameter would
change the loss, following the dependence through all 98 frames. **Adam** uses
those gradients and running gradient statistics to adjust the parameters. The
model starts each clip with zero hidden state; gradients connect frames within
the clip, not separate recordings.

| Setting | Value and meaning |
| --- | --- |
| Batch size | 64 recordings contribute to a training update |
| Learning rate | 0.001, the optimizer's configured step-size parameter |
| Gradient clipping | Total gradient norm limited to 1 to control large updates |
| Epoch budget | At most 30 passes through the training split per fit |
| Validation | Evaluated after each epoch, without gradient updates |
| Checkpoint selection | Highest validation accuracy; ties use lower validation cross-entropy |
| Early stopping | Five unsuccessful validation checks for the initial recipe; eight for the recurrent repair |
| Seeds | 11, 23 and 47 control initialization and training shuffle |
| Precision | FP32 training; CUDA continuation disables TF32 |

The selected cell learns the joined matrix `M`, candidate and gate biases, two
gate-related scalar parameters, and the final readout matrix and bias. The first
study trains the ordinary dense recurrence. Thresholds are calibrated afterward;
there is no gradient through acceptance decisions and no threshold-aware loss.

The implementation is in [training.py](../src/learnedfilter/training.py).
[Initial settings](../configs/speech_commands.toml) and
[repair settings](../configs/recurrent_repair.toml) preserve the distinction
between the two phases of development.

## Understand the repair campaign

The original fixed-leak, final-frame recognizer was inadequate on validation.
The subsequent repair compared a pooled leaky pilot and two gated readouts.
These changes were made before the held-out scores were opened.

| Group | Completed fits | Purpose |
| --- | ---: | --- |
| Leaky final-frame, widths 64 and 128 | 6 | Initial recurrence, three seeds at each width |
| Summary-linear and compact causal CNN | 6 | Three seeds for each fixed conventional control |
| Leaky mean pooling, width 128 | 1 | Diagnose whether an aggregate readout helps |
| FastGRNN mean and final-frame, width 128 | 6 | Compare complete three-seed gated families |

The total is 19 completed fits, plus three aborted setup attempts recorded
separately. FastGRNN final-frame readout won by mean best-checkpoint validation
accuracy across all three seeds, with mean validation loss as the tie-breaker.
The study retained all three selected models. It did not pick the best seed on
test or combine them into an ensemble.

The CNN received less total architecture-search effort than the recurrent family.
Its lower measured accuracy therefore does not establish that recurrence is
intrinsically better than convolution. Retaining unsuccessful fits makes that
search cost visible instead of reporting only the eventual successful run.

## Calibrate and select incremental execution

Once weights are fixed, the model processes the training features densely. The
calibrator observes every coordinate of `[current features; previous hidden state]`
and computes its population standard deviation using double-precision running
moments. A constant coordinate receives scale one. These are the `s_j` values
used by `threshold_j = lambda * s_j`.

Candidate multipliers are **0, 0.05, 0.1, 0.2 and 0.4**. A large multiplier makes
acceptance less frequent; it does not prescribe an activity percentage. Each
candidate runs its own recurrent trajectory on validation, rather than merely
counting changes in a fixed dense trace.

Within each seed, the most accurate dense validation model among the selected
recurrent model and controls becomes the quality reference. In the completed
study, all three references were recurrent. A single common sparse threshold is
then chosen: the largest whose upper 95% accuracy-loss bound is at most one
percentage point for **every seed**. Lambda 0.1 qualified; 0.2 failed that bound
for all three. The next step freezes these decisions and their artifact hashes.

## Measure paired accuracy loss and uncertainty

Accuracy is the fraction of clips classified correctly. The paired loss is
`reference accuracy - candidate accuracy`, measured on identical clips. A positive
value means the candidate is worse. One **percentage point** means, for example,
90% becoming 89%, not a one-percent relative change in error rate.

Similar accuracy does not imply identical predictions. A candidate can lose some
correct answers and gain others. The results therefore include both accuracy
loss and the number of label disagreements.

The bootstrap estimates sampling uncertainty as follows:

1. Sample speakers with replacement, drawing as many speakers as the original set.
2. Include all clips for each sampled speaker, retaining repeated draws.
3. Apply that same sample to reference and candidate predictions.
4. Recompute the clip-weighted accuracy difference.
5. Repeat 10,000 times with random seed 20261206.

Sampling whole speakers retains the relationship among recordings from one
person. Pairing the two models ensures their comparison uses the same resampled
speech. Speakers have equal chances to be drawn, while accuracy within a draw
still counts individual clips.

The 95th percentile is the **one-sided upper bound** used for the decision. The
2.5th and 97.5th percentiles form the **two-sided interval** used in the main
threshold figure. These intervals describe uncertainty from the sampled speakers
conditional on the fitted models and method. They are not guarantees for all
voices, languages or recording conditions.

The clean primary claim requires the upper bound to be no more than one point
in all three seeds. Other threshold results and the simultaneous descriptive
band are reported without selecting a new threshold from test. See
[statistics.py](../src/learnedfilter/statistics.py) for the exact calculations.

## Check more than one kind of correctness

| Check | Question it answers |
| --- | --- |
| Native and Python regression tests | Does the implementation obey reset, threshold, fallback and state-update rules on controlled cases? |
| FP64 fitted-model audit | How far do FP32 internal values drift from a higher-precision reference on synthetic and real inputs? |
| Frontend parity | Do native and Python transforms agree within their declared tolerance? |
| Full native PCM check | Do full audio processing and the prepared-feature path give matching held-out labels? |
| Clean held-out accuracy | Does the fixed model recognize new speakers, and is incremental accuracy preserved? |
| Fixed stress conditions | What happens when the same test clips are attenuated or given added noise? |

The completed study passed the clean quality criterion and the full PCM label
check. Its strict fitted-model incremental FP64 tolerance gate failed. Its noise
condition also failed the one-point preservation bound. Passing one row does not
erase a failure in another. The report publishes them together.

Stress conditions were fixed in advance: gain 0.25 and Gaussian noise at 10 dB
expected signal-to-noise ratio. They retain clean-training normalization and
thresholds. No test result triggered retraining or a new threshold choice.

## Make the work reproducible

The frozen record includes model and data hashes, validation predictions,
configuration, implementation sources and the native executable hash. The plan
was recorded locally before scoring, then published with the results; it was
not registered in an external registry.

Training checkpoints preserve model and Adam state, shuffle/RNG state, completed
epochs, best-model selection and history. Resuming continues the existing epoch
allowance. Some repair fits continued from CPU onto the local GPU; the handoff
checkpoints and runtime phases are retained. Different devices are not promised
to reproduce bitwise-identical training.

Training costs include failed approaches. The recorded sum of per-fit elapsed
times was 10.481 hours, but concurrent fits overlap: this is not the duration of
the campaign or a count of CPU-hours. There is no conversion of those times into
joules. Inference timings also cannot be inferred from parallel accuracy runs.

All raw data and active run directories stay local and ignored by Git. A curated
publication contains weights, predictions, audits, metadata and checksums. To
verify its files from the repository root:

```bash
sha256sum --check results/2026-12-06-local/SHA256SUMS.txt
```

For an independent new experiment, use a fresh run directory and a new analysis
plan. The published test results are already known; using them to guide the next
model and presenting the same set as untouched evidence would overstate the
strength of the next evaluation. Follow the [roadmap](roadmap.md) for open work.
