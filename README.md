# LearnedFilter

C++ experiments in learning useful predictive paths and incremental speech recognition,
based on [A learned filter for a standard PC](https://drive.google.com/file/d/1b8DwH6WYjKXo9hqXewyhRhuuGL2ptPFm/view).

The research goal is **a new learning mechanism that achieves high accuracy with
less computation than strong existing algorithms on ordinary computers**.
Biological computation supplies hypotheses; familiar algorithms and optimized
reimplementations serve as controls. The [research direction](docs/research-direction.md)
records the owner's clarification, the prior-art audit and the narrower question
now under investigation. No breakthrough has been demonstrated.

The completed structural experiments study **formation and maintenance of useful
paths**. Experience reinforces outcome associations, recruits paths
that improve later predictions, and removes paths whose benefit no longer
justifies their complexity charge. The learner is C++20, using explicit event
contexts and bounded candidate storage. It has no neural layers or backpropagation.
Biological efficiency motivates the project; minimizing this PC's electrical
consumption is not its goal.

**New to this work?** Start with the [research direction](docs/research-direction.md),
[implemented path-learning guide](docs/path-learning-v2.md)
and [documentation index](docs/README.md). They explain the mechanism, its prior
art, and what the experiments do and do not establish.

**Second useful-path experiment complete.** Indexed queues made the original
learner **2.80–3.25× faster with identical predictions**. Bounded recruitment,
error-directed growth and dormant-path retention are implemented and evaluated
locally. Retention improves early recovery of a returning rule by **3.75–4.20
percentage points** on the original symbolic workload, but sometimes harms
adaptation to the intervening rule. Error-directed growth does not suppress
wasted proposals on random labels. The overall efficiency criterion **failed**:
the primary learner uses about **97.5% less payload** than the validation-selected
context-mixture reference, but takes **5.92–8.15× its loop CPU time** and fails the
accuracy-preservation requirement. See the
[complete report and evidence](results/2026-12-08-paths2/README.md).

**First useful-path experiment.** On fresh synthetic streams, maintenance
improved late accuracy over a grow-only control by **5.80–7.18 percentage points
after a rule change** and **0.82–2.88 points after restoration**. Peak learning-state
payload was **77.65% smaller** than the validation-selected fixed-context model.
However, the overall efficiency gate **failed**: accuracy preservation failed in
five of nine phase/seed comparisons, and instrumented CPU time was **38.3–45.5×
the reference's**. Candidate search is expensive. These results support further
study of the mechanism; they establish neither overall efficiency nor originality.
See the [complete report, predictions and event logs](results/2026-12-07-paths/README.md).

Build and run the standalone structural learner locally, without BLAS or a GPU:

```bash
cmake -S experiments/paths2 -B build/paths2 -DCMAKE_BUILD_TYPE=Release
cmake --build build/paths2 --parallel
ctest --test-dir build/paths2 --output-on-failure
build/paths2/paths2_experiment --seed 17 --phase-trials 1000 --out runs/paths2-demo
```

The Linux runner uses CPU affinity and thread CPU clocks. The
[reproduction guide](docs/path-learning-v2.md#build-and-reproduce-locally) includes
validation, freezing, fresh-stream evaluation and analysis. This controlled
symbolic experiment does not yet learn an acoustic representation or improve
speech recognition. All experimental processing is local.

## Working speech baseline

The first experiment recognizes 35 spoken words from one-second audio and tests
incremental updates to cached weighted sums. It is a conventional FastGRNN and
incremental-inference baseline, not evidence for a new learning algorithm.
Its [plain-language introduction](docs/introduction.md),
[algorithm walkthrough](docs/algorithms.md) and [model guide](docs/using-models.md)
remain available, along with the trained models and power-measurement hooks.

**First local experiment complete.** Across three training seeds, the C++
incremental recognizer achieved **89.39–90.24% accuracy** on 11,005 held-out clips
while omitting **59.68–60.15% of coordinate updates**. Every seed passed the
prespecified accuracy-preservation criterion: the upper 95% bound on loss against
its dense model was below one percentage point (worst bound: **0.333 points**).

The [full report](results/2026-12-06-local/README.md) includes trained models,
all predictions, controls and unsuccessful training attempts. Added noise remains
a substantial weakness, and fitted-model FP32 audits exceed the original `1e-5`
absolute tolerance. Recognition preservation does not establish exact numerical
equivalence, faster execution or energy savings. All experimental processing ran
on the local machine.

## Build the speech runtime

Requirements: a C++20 compiler, CMake 3.22+, and an LP64 BLAS library with CBLAS
headers. Ubuntu packages are `build-essential`, `cmake`, and `libopenblas-dev`.
No GPU or Python is needed for inference. Run commands from the repository root.

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ctest --test-dir build/release --output-on-failure
```

For a dependency-free correctness build, add `-DLEARNEDFILTER_USE_BLAS=OFF`.
Its portable dense loop is not an optimized performance baseline.
`-DLEARNEDFILTER_NATIVE=ON` enables this CPU's instruction set; binaries built
that way are not portable. Fast-math is disabled. Inference uses one BLAS thread.

## Recognize a WAV file

Published model bundles are under `results/2026-12-06-local/models/`.
A bundle includes the weights, frontend arrays, training normalization and
calibrated thresholds. The native executable performs the complete WAV-to-label
path:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 build/release/learnedfilter infer \
  results/2026-12-06-local/models/h128-s11/model.lf path/to/word.wav \
  --mode dense --labels results/2026-12-06-local/models/labels.txt
```

For the validation-selected incremental configuration, replace `--mode dense`
with `--mode sparse --lambda 0.1`. Seeds 23 and 47 have their own bundles beside
seed 11; no seed was selected using test accuracy.

Input is mono 16 kHz, 16-bit PCM WAV, padded or truncated to one second. The
output is JSON with the word, logits, frame counts and state-buffer size. This
is closed-set isolated-word recognition: it always chooses one of the 35 words.
It is not a general dictation system or a speech/silence detector.

Execution modes share the same learned weights:

- `dense`: recompute on every current input and hidden state.
- `accepted`: recompute using the most recently accepted coordinate values.
- `sparse`: update only changed weight columns; set `--lambda VALUE`.
- `hybrid`: choose dense fallback above an explicit `--crossover N`.

`--rebuild N` optionally rebuilds the accumulator every N frames. Hidden state
continues to evolve on quiet frames, and each clip resets all recurrent and
pooling state. Choose thresholds on validation; measure a crossover before
claiming a speed benefit.

## Reproduce the experiment

Python 3.11+ supplies offline training, preparation, analysis and an independent
numeric oracle. PyTorch 2.8+ is used for training; a GPU is optional.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[train,dev,analysis]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m learnedfilter verify
LEARNEDFILTER_NATIVE_BIN="$PWD/build/release/learnedfilter" python -m pytest -q
```

Obtain the original full Speech Commands v0.02 archive following
[the dataset instructions](docs/data.md), then audit and prepare it:

```bash
python -m learnedfilter manifest --data data/speech_commands_v0.02 \
  --archive data/speech_commands_v0.02.tar.gz --out artifacts/dataset.json
python -m learnedfilter prepare --data data/speech_commands_v0.02 \
  --manifest artifacts/dataset.json --out data/prepared
```

Follow the [local campaign guide](docs/local-campaign.md) to train the recurrent
variants and controls, calibrate on training traces, select on validation, freeze
hashes and evaluate held-out speakers. The initial final-frame leaky recipe was
inadequate; its fits remain diagnostic records. The
[repair plan](results/2026-12-06-local/REPAIR_PLAN.md) compares shared-affine
FastGRNN with final-frame and mean readouts across seeds 11, 23 and 47.

The preservation criterion is an upper 95% paired speaker-bootstrap bound of at
most one percentage point accuracy loss, for every seed. Clean speech is primary;
fixed gain and additive-noise conditions test robustness. Model weights, per-clip
predictions, failed attempts and training costs accompany the results.

## Implementation and scope

The runtime includes leaky and gated recurrence, temporal pooling, contiguous
FP32 weight columns, CBLAS dense/readout kernels, preallocated buffers, a native
FFT/log-mel frontend, and summary-linear and causal CNN controls. Audits compare
native execution with Python and FP64 oracles. Synthetic tests establish code
behavior; fitted-model audits and held-out results establish empirical behavior.

Paced/fast replay, timing, activity sweeps and power-measurement hooks remain
available for later studies. No energy savings are inferred from update counts
or runtime. There is no wall meter in the current experiment.

See the [documentation index](docs/README.md) for reading paths, the
[training and evaluation guide](docs/training-and-evaluation.md),
[architecture](docs/architecture.md), [glossary](docs/glossary.md),
[protocol](docs/protocol.md), [measurement](docs/measurement.md),
[roadmap](docs/roadmap.md), and [source attribution](docs/source.md).

MIT-licensed project code; see [third-party notices](THIRD_PARTY_NOTICES.md).
The dataset and white paper retain their own rights and are not redistributed.
