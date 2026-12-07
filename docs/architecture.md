# Implementation architecture

[Documentation index](README.md) · [Algorithm walkthrough](algorithms.md) ·
[Using the models](using-models.md)

This guide covers the speech baseline. The separate
[path-learning guide](path-learning.md) documents the current structural learner,
whose learning and prediction both run in C++20.

The speech inference path is C++20. Python is an offline research tool and independent
reference implementation. There is no Python dependency in the native executable.

The published recognizer has 40 input features, a 128-unit FastGRNN recurrent
cell and a 35-class final-frame readout. There is one recurrent layer, no
attention mechanism and no language model. A model bundle contains the learned
parameters and the frontend needed to interpret them. Three separately trained
bundles are published; inference uses one bundle at a time, not an ensemble.

## Two connected pipelines

```mermaid
flowchart TD
    A["Audited speech archive"] --> B["Fixed log-mel features"]
    B --> C["Training-only normalization"]
    C --> D["Dense PyTorch training"]
    D --> E["Training-only coordinate scales"]
    E --> F["Native export, audits and validation selection"]
    F --> G["Freeze model, thresholds and analysis"]
    G --> H["C++ inference on held-out audio"]
    H --> I["Predictions and activity"]
    I --> J["Local statistical analysis and report"]
```

The upper stages are offline work. Deployment needs a bundle and the C++
runtime; it does not need the dataset, optimizer or Python. Validation executes
each candidate recurrent trajectory. Test scoring begins after selection is
frozen. The [training guide](training-and-evaluation.md) explains that separation.

## Native components and responsibilities

| Component | Inputs and outputs | Responsibility and source |
| --- | --- | --- |
| `load_bundle` / `Bundle` | Binary model → weights, frontend arrays, scales | Validate and load inference artifacts; [bundle.cpp](../native/src/bundle.cpp) |
| `read_wave` | PCM WAV → 16,000 normalized samples | Validate format and pad/truncate; [audio.cpp](../native/src/audio.cpp) |
| `Frontend::frame` | Resident audio + frame index → 40 standardized features | Window, FFT, power, mel, log, normalization; [audio.hpp](../native/include/learnedfilter/audio.hpp) |
| `Filter::step` | 40 features → next internal hidden state | Detection, affine calculation, gate and state update; [filter.cpp](../native/src/filter.cpp) |
| `Filter::logits` | Current final/pooled state → class scores | Linear readout; returned span refers to internal storage |
| `Baseline` | Same features → summary-linear or CNN scores | Conventional controls; [baselines.cpp](../native/src/baselines.cpp) |
| `learnedfilter` executable | One model + one WAV → JSON | User-facing inference and feature export; [main.cpp](../native/src/main.cpp) |
| `learnedfilter_experiment` executable | Model + resident corpus → measurements | Calibration, corpus evaluation, numerical audit, activity sweep and benchmark; [experiment.cpp](../native/src/experiment.cpp) |

The model and frontend parameters are immutable during recognition. `Filter`
and `Frontend` contain mutable working storage. One filter instance represents
one independent stream; applications can share immutable weights but need
separate state for concurrently processed streams.

## Recurrent invariant

Let `u = [x; h_previous]`, with `h` of width H and x of width 40. Dense execution
forms `a = b + M u`, then applies the selected recurrent cell. The final state
produces `V h + c`. Incremental execution stores q, the last accepted values,
and a, with the exact-arithmetic invariant `a = b + M q`. The
[worked example](algorithms.md#a-worked-example) derives this identity.

For every coordinate, compute `d[j] = u[j] - q[j]`. Accept it only when
`abs(d[j]) > threshold[j]`. Set `q[j] = u[j]`, then add `M[:,j] * d[j]` in
ascending coordinate order. A small change is compared with q, not the preceding
frame, so accumulated small changes eventually trigger an update.

| Mode | Matrix input | Detection | Execution |
| --- | --- | --- | --- |
| dense | Raw u | None | CBLAS matrix-vector product |
| accepted | Cached q | Every frame | CBLAS recomputation |
| sparse | Cached q | Every frame | Changed columns |
| hybrid | Cached q | Every frame | Columns when k <= crossover; CBLAS otherwise |

Dense fallback must use q. Using u there would change the predictor. Hidden state
advances on every frame, even if no coordinate is accepted. Clip reset sets h/q
to zero and a to b. The library supports periodic rebuild from q. Clip resets bound
the accumulation length, but do not guarantee a numerical tolerance: fitted weights
and real clips must pass the oracle audit. Rebuild cost belongs in measured work.

Sparse/hybrid execution caches `tanh(a)` when no coordinate changes and no dense
rebuild occurs. This is an exact reuse of the unchanged affine value; hidden state
continues to evolve every frame. Any affine update or reset invalidates the cache.
The activation buffer is included in reported state bytes.

## Supported recurrent cells and readouts

The original leaky cell uses
`h = (1-alpha) h_previous + alpha tanh(a)`, with fixed alpha 0.5 in the study.
It remains available for the initial diagnostic experiments.

The leaky cell can pool every hidden state: `r = sum_t h_t / T`, then `V r + c`.
This preserves information from earlier speech frames without requiring the final
state to remember everything through trailing silence. Pooling adds preallocated
sum/readout buffers and is reset independently for each clip.

The full-rank FastGRNN variant shares the same `a = b_h + M q` accumulator:

```
z = sigmoid(a + b_z - b_h)
h = z * h_previous + (zeta * (1-z) + nu) * tanh(a)
```

`zeta` and `nu` are trained scalar sigmoid parameters, exported after sigmoid.
The gate and candidate share M, so there is still one cached affine update.
Both nonlinearities may be reused on quiet frames, while h and temporal pooling
must advance. The exported gate bias is absolute b_z, not its difference from b_h.
These are supervised discriminative models, not active-inference implementations.

The river analogy separates fast activity from slower changes to the structure.
The first experiment learns M and the other parameters offline, then freezes them
while h evolves. A future plasticity arm must also update the affine cache when
weights change: holding q fixed, `a_new = a + delta_b + delta_M * q`. Rebuilding
`b_new + M_new * q` is another valid option. Changing weights while keeping the
old cache would violate the invariant; cached nonlinearities must be invalidated
as well. An online learning rule and its stability/forgetting tests are separate
from the current experiment.

The matrix is stored once, column major. Readout is row major. Native per-frame
operations reuse allocated buffers; the library contains no per-frame vector
allocation. BLAS may maintain its own scratch space, which must be included in
measurement. No SIMD-specific sparse kernel or assumed crossover is hardcoded.
The initial sparse inner loop is contiguous and available to compiler vectorization.

At D=40, H=128, C=35, recurrent and readout weight arrays total 103,936 bytes
(101.5 KiB), excluding biases, states, frontend, and library memory. The native
CLI reports engine state-buffer bytes; total RSS still needs external measurement.

For the selected gated model, including both recurrent biases, readout bias and
two scalar parameters gives 26,277 parameters / 105,108 FP32 bytes. The native
bundle is 148,852 bytes including frontend arrays and scales. Its state-buffer
payload on the measured 64-bit build is 6,220 bytes. These describe different
boundaries; none is a measurement of total process memory.

## State lifecycle and embedding

Construction allocates buffers. `reset()` sets hidden state and accepted values
to zero, sets the affine accumulator to its bias, clears pooling and counters,
and invalidates cached activations. Call it before every independent clip.
`step()` advances one frame; `logits()` computes a readout without resetting state.
Calls to `update_affine()` alone are intended for controlled kernel measurements:
they do not advance the hidden state and are not a substitute for `step()`.

This small C++ function demonstrates the inference API. It deliberately includes
loading for clarity; a service can keep its bundle, frontend and filter resident
across calls, resetting the filter for each independent clip.

```cpp
#include "learnedfilter/bundle.hpp"
#include <algorithm>
#include <cstddef>
#include <filesystem>

std::size_t recognize(const std::filesystem::path& model_path,
                      const std::filesystem::path& wav_path) {
    namespace lf = learnedfilter;
    auto bundle = lf::load_bundle(model_path);
    auto thresholds = bundle.threshold_scales;
    for (float& value : thresholds) value *= 0.1F;
    lf::Frontend frontend(bundle.frontend);
    lf::Filter filter(bundle.weights, lf::Mode::Sparse, thresholds);
    const auto pcm = lf::read_wave(wav_path);
    lf::Frame features{};
    filter.reset();
    for (std::size_t t = 0; t < 98; ++t) {
        frontend.frame(pcm, t, features);
        filter.step(features);
    }
    const auto scores = filter.logits();
    return static_cast<std::size_t>(
        std::max_element(scores.begin(), scores.end()) - scores.begin());
}
```

Link against the CMake target `learnedfilter_native`. The returned index uses
the model's label order. Do not retain a score span after its filter is destroyed
or treat it as an independent copy. The bundle must outlive the frontend and
filter because they reference its arrays. Invalid files throw exceptions; a
hosting application should handle them at its input boundary.

## Native frontend

The initial native frontend uses a preallocated radix-2 512-point FFT and
precomputed twiddles. Windowed samples, model weights, and model state are FP32;
FFT and power accumulation use double precision to match the NumPy reference.
Its exported coefficients are shared byte-for-byte with training. This is a
correct native starting point; optimizing the FFT or mel reduction is a later
measurement-driven change and must preserve documented numeric tolerances.

`Filter::step` assumes finite standardized inputs and a live immutable `Weights`
object. Weights and native bundles are validated on load. Library callers must
validate custom input streams at their boundary. `Frontend` similarly holds a
reference to parameters that must remain alive. A filter instance is one stream;
do not share mutable state across streams or threads.

## Model interchange: LFLT0001

The binary format is little-endian, with IEEE-754 float32 values and no pickle.
The 24-byte header is 8-byte ASCII `LFLT0001`, uint32 D/H/C, then float32 alpha.
The payload is ordered as follows:

| Array | Number of floats | Layout |
| --- | ---: | --- |
| M | H(D+H) | Column major |
| b | H | Vector |
| V | CH | Row major |
| c | C | Vector |
| Feature mean, feature scale | D each | Vectors |
| Hann window | 400 | Vector |
| Mel filters | 40 x 257 | Row major |
| Threshold SD scales | D+H | Vector |

D must equal 40 in version 1. Dimensions, length, finite values, leak, and positive
scales are checked by the loader. The JSON sidecar carries label order, bundle
hash, and provenance hashes; the runtime needs only the binary. Compare its
SHA-256 with the sidecar when moving artifacts. Export refuses to overwrite an
existing bundle. The format contains threshold scales, not a tuned lambda or
crossover: those belong to the later frozen run configuration.

`LFLT0002` extends this format for temporal pooling and FastGRNN. Its header is
40 bytes: the version-1 fields followed by uint32 cell (0=leaky, 1=FastGRNN), uint32
pooling (0=last, 1=mean), and float32 zeta/nu. The version-1 payload follows, then
H gate-bias floats for cell 1 only. The loader accepts both versions, validates
flags, scalar ranges and exact byte count, and rejects non-finite values.

The selected FastGRNN bundles use `LFLT0002`. The retained alpha header field is
used only for a leaky cell. Threshold scales are stored in the binary; the
validation-selected lambda 0.1 is supplied separately. Labels are in `model.json`
and the published `labels.txt`, rather than in the binary weight payload.

Auxiliary models use `LFBAS001`: an 8-byte signature, uint32 family (0=summary,
1=CNN), uint32 class count and FP32 arrays in the order defined by
[the baseline exporter](../src/learnedfilter/baselines.py). They use the same
frontend supplied by a recurrent bundle. Evaluation corpora use `LFCORP01` and
carry labels followed by resident PCM or feature arrays; accompanying metadata
records the split and content hashes. These internal research formats are not
general audio or model interchange standards.

## Controls and measurement hooks

The summary-linear control concatenates the time mean and population standard
deviation of the 40 feature channels, then maps those 80 numbers to 35 scores.
It loses frame ordering. The compact CNN projects 40 channels to 32, applies two
causal depthwise/pointwise convolution blocks with five-frame depthwise kernels
and ReLU activations, averages over time, then produces 35 scores. Causal here
means that each convolution uses the current and preceding frames. The native
CNN maintains ring buffers instead of storing the entire intermediate sequence.

Timing and energy instrumentation surrounds the native pipeline rather than
participating in prediction. The benchmark supports paced or fast replay and
records stages, resets, activity and latency. Python's
[energy adapter](../src/learnedfilter/energy.py) and
[paired benchmark script](../scripts/paired_benchmark.py) retain the optional
measurement path. These hooks were not used to establish speed or energy savings
in the recognition study; see [measurement boundaries](measurement.md).

## Directory map

| Path | Responsibility |
| --- | --- |
| `native/include/learnedfilter/` | C++ public inference API |
| `native/src/` | C++ recurrent/baseline kernels, audio, model/corpus I/O and measurement CLI |
| `native/tests/` | Release-active native oracle and invariant checks |
| `src/learnedfilter/` | Offline training, artifacts, dataset and NumPy oracle |
| `tests/` | Data isolation, exact training resume, parity, frozen workflow and analysis checks |
| `configs/` | Executable fitting settings and declared measurement protocol |
| `docs/` | Protocol, architecture, staged implementation and measurement records |
| `artifacts/`, `data/`, `runs/` | Generated local outputs, ignored by Git |
| `results/2026-12-06-local/` | Curated, committed models, predictions, audits and completed study |

For training behavior, start with [training.py](../src/learnedfilter/training.py).
For native correctness, start with [test_filter.cpp](../native/tests/test_filter.cpp)
and [test_native_experiment.py](../tests/test_native_experiment.py). The
[verification record](../results/2026-12-06-local/verification.json) distinguishes
passing implementation checks from the failed fitted-model FP64 tolerance gate.
