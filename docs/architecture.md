# Implementation architecture

The inference path is C++20. Python is an offline research tool and independent
reference implementation. There is no Python dependency in the native executable.

```text
Original WAV archive -> split/speaker/hash audit -> frozen log-mel preparation
                                                    |
                                  train-only mean/SD + dense PyTorch fit
                                                    |
                              train-only dense trace SD -> thresholds
                                                    |
                           validation trace/accuracy study -> model export
                                                    |
              C++ resident PCM -> frontend -> recurrent kernel -> final logits
                                                    |
                        native evaluation -> recognition and update fidelity
```

## Recurrent invariant

Let `u = [x; h_previous]`, with `h` of width H and x of width 40. The reference is
`a = b + M u`, `h = (1-alpha) h_previous + alpha tanh(a)`; alpha starts at 0.5.
The final frame produces `V h + c`. The incremental implementation stores q,
the last accepted values, and a, with invariant `a = b + M q`.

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

## Recurrent repair variants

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
