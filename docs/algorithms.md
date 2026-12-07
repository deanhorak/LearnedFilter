# How the recognition and update algorithms work

[Documentation index](README.md) · Previous: [Introduction](introduction.md) ·
Next: [Training and evaluation](training-and-evaluation.md)

The current [structural-learning mechanism](path-learning.md) is documented
separately. This guide starts with the ordinary speech recognizer and derives incremental
execution. The equations describe the implementation in
[filter.cpp](../native/src/filter.cpp); the independent NumPy version is in
[model.py](../src/learnedfilter/model.py). The explanation uses exact arithmetic
first, then discusses floating-point error.

## Notation

A *vector* is a list of numbers, a *matrix* is a rectangular table of numbers,
and a *coordinate* is one position in a vector. Multiplying a matrix by a vector
forms one weighted sum per matrix row. A *bias* is a learned offset added to a sum.

| Symbol | Meaning | Selected model size |
| --- | --- | --- |
| `t` | Frame number, starting at zero | 0 through 97 |
| `x_t` | Standardized sound features for this frame | 40 numbers |
| `h_previous`, `h_t` | Hidden state before and after this frame | 128 numbers each |
| `u_t = [x_t; h_previous]` | Current features followed by previous state | 168 numbers |
| `M` | Learned matrix joining input and recurrent weights | 128 rows × 168 columns |
| `b_h`, `b_z` | Candidate and gate biases | 128 numbers each |
| `a` | Weighted sum plus candidate bias | 128 numbers |
| `q` | Last accepted value for every joined coordinate | 168 numbers |
| `s_j`, `theta_j` | Training-derived scale and acceptance threshold | One per joined coordinate |
| `V`, `c` | Final word-score matrix and bias | 35 × 128 and 35 |

Square brackets with a semicolon mean concatenation, not addition. `M[:, j]`
means column `j`. Multiplication between vectors in the cell equations below
is coordinate by coordinate; matrix products use the usual weighted sums.

## 1. Convert audio to model inputs

For each frame, the frontend:

1. Reads 400 consecutive audio samples, starting at `160 * t`.
2. Multiplies them by a periodic Hann window, which tapers the frame edges.
3. Pads the windowed frame to 512 values and applies a real Fourier transform.
4. Squares and sums the real and imaginary parts to obtain power at 257 bins.
5. Sums those powers through 40 triangular mel filters spanning 20–7,600 Hz.
6. Takes the natural logarithm, after flooring band power at `1e-6`.
7. Subtracts each channel's training mean and divides by its training population
   standard deviation. A constant training channel uses scale one.

The result is `x_t`. The window, mel coefficients, means and scales are stored
in the model bundle, so inference uses the same transform as training. The
frontend is fixed during model fitting; its window and mel filters are not
gradient-trained. See [features.py](../src/learnedfilter/features.py) and
[audio.cpp](../native/src/audio.cpp) for the two implementations.

## 2. Compute the dense recurrent response

The dense mode forms the current joined vector and recomputes the full sum:

```text
u_t = concatenate(x_t, h_previous)
a_t = b_h + M u_t
```

For the selected FastGRNN cell:

```text
candidate_t = tanh(a_t)
z_t         = sigmoid(a_t + b_z - b_h)
h_t         = z_t * h_previous + (zeta * (1 - z_t) + nu) * candidate_t
```

`tanh` maps a number into the range (-1, 1); `sigmoid(v) = 1 / (1 + exp(-v))`
maps it into (0, 1). Each gate value `z_t` controls the contribution of the
corresponding previous-state coordinate. `zeta` and `nu` are two learned scalar
parameters, each passed through sigmoid before use. The candidate coefficient
is not necessarily `1 - z_t`, so this is not simply a convex average.

Both the candidate and gate use `M u_t`. The subtraction of `b_h` in the gate
expression removes the candidate bias before adding the gate's own bias `b_z`.
One large matrix product therefore supplies both paths. The weights remain
dense; this implementation does not prune the matrix or factor it into low-rank
matrices.

The earlier leaky cell, retained for comparison, uses a simpler update:

```text
h_t = (1 - alpha) * h_previous + alpha * tanh(a_t)
```

Its fixed `alpha = 0.5` mixes old state and new response equally. It was not the
successful selected architecture in the completed experiment.

## 3. Convert state to word scores

After 98 frames, the selected model computes:

```text
logits = V h_final + c
prediction = index of the largest logit
```

The alternative *mean-pooling* readout replaces `h_final` with the average of
all 98 hidden states. Both variants were compared on validation. Final-frame
FastGRNN was selected. The word order is supplied by the exported labels file.
Inference needs no softmax to choose the largest score; training uses
cross-entropy, explained in [Training and evaluation](training-and-evaluation.md).

## 4. Decide which changes to accept

Instead of always using `u_t`, incremental execution maintains `q`, the last
accepted joined input. For each coordinate `j`:

```text
delta_j = u_t[j] - q[j]
accept j if abs(delta_j) > theta_j
```

The comparison is strictly **greater than**. A change equal to its threshold
is held back. An accepted coordinate replaces `q[j]` with `u_t[j]`; a rejected
coordinate leaves `q[j]` alone. Comparison with `q`, rather than the preceding
frame, prevents cumulative drift from being missed just because each individual
frame-to-frame change is small.

Thresholds are `theta_j = lambda * s_j`, where `s_j` is the population standard
deviation of that coordinate in dense training traces. These include hidden-state
coordinates as well as audio features. The multiplier `lambda` controls how much
change is required; it is not a percentage of inputs to drop. The completed study
selected the common value `lambda = 0.1` using validation.

The hidden portion of `u_t` always comes from **this mode's own** previous hidden
state. A sparse run is not a mask laid over a prerecorded dense trajectory.

## 5. Update the cached weighted sum

The key bookkeeping relationship is:

```text
a = b_h + M q
```

If only coordinate `j` changes, then `q_new = q_old + delta_j` at that coordinate,
and linearity gives:

```text
a_new = a_old + M[:, j] * delta_j
```

If several coordinates change, add one such contribution for each accepted
coordinate. The bias stays in the existing accumulator and is not added again.
The implementation processes accepted columns in ascending coordinate order.

### A worked example

Use two outputs and three inputs so the arithmetic fits on a page. This example
illustrates the affine cache only, not a trained speech model:

```text
M = [ 2  -1   3 ]       b_h = [ 1 ]       q = [1, 2, 0]
    [ 1   4  -2 ]             [-2 ]

a = b_h + M q = [1, 7]
```

Let every threshold be 0.25, and keep the second and third inputs unchanged:

| Observed first input | Difference from accepted value 1 | Action | Stored first coordinate | Stored `a` |
| ---: | ---: | --- | ---: | --- |
| 1.125 | 0.125 | Hold | 1 | `[1, 7]` |
| 1.250 | 0.250 | Hold; equality does not pass | 1 | `[1, 7]` |
| 1.375 | 0.375 | Accept | 1.375 | `[1.75, 7.375]` |

On the last row, the adjustment is `0.375 * [2, 1] = [0.75, 0.375]`. Adding it
to the old `[1, 7]` gives the same result as recomputing `b_h + M [1.375, 2, 0]`
in exact arithmetic. Looking only at each frame-to-frame change of 0.125 would
have missed the accumulated change.

## 6. Choose an execution mode

| Mode | Values used in the sum | How the sum is computed | Purpose |
| --- | --- | --- | --- |
| `dense` | Current raw `u_t` | Full matrix-vector product every frame | Ordinary model reference |
| `accepted` | Thresholded `q` | Full product every frame | Separate threshold effects from incremental summation |
| `sparse` | Thresholded `q` | Add contributions from changed columns | Incremental candidate |
| `hybrid` | Thresholded `q` | Sparse updates up to a supplied change-count crossover; full product above it | Future measured dispatch tradeoff |

Here *sparse* describes the set of updates. It does not mean the stored weight
matrix has mostly zero entries. Hybrid fallback must recompute from **`q`**.
Switching to raw `u_t` on a busy frame would change the approximation being tested.
The first recognition study did not select a hybrid crossover.

### Frame algorithm, including reset and rebuild

```text
at the start of each clip:
    h = zeros
    q = zeros
    a = b_h
    frame_count = 0
    clear temporal-pooling sums and invalidate cached nonlinearities

for each standardized feature frame x:
    u = concatenate(x, h)
    frame_count += 1

    if mode is dense:
        a = b_h + M u
        invalidate cached nonlinearities
    else:
        changed = empty list
        for j in ascending coordinate order:
            delta[j] = u[j] - q[j]
            if abs(delta[j]) > threshold[j]:
                q[j] = u[j]
                append j to changed

        if mode is accepted,
           or hybrid has more changes than its crossover,
           or a requested periodic rebuild is due:
            a = b_h + M q
            invalidate cached nonlinearities
        else:
            for j in changed:
                a += M[:, j] * delta[j]
            if changed is not empty:
                invalidate cached nonlinearities

    compute tanh(a) and, for FastGRNN, the gate if not already cached
    advance h using the chosen recurrent cell and the current h
    add h to the pooling sum if mean pooling is enabled

return word scores from the final state or temporal mean
```

Rebuilds recompute the sum from accepted values to limit accumulated roundoff.
`--rebuild 0` disables them and is the published primary setting. Rebuilding
does not accept previously rejected coordinates or reset the hidden state.

### Why quiet frames still matter

An unchanged `a` allows reuse of its `tanh` and gate, but the state equation still
uses the evolving previous state. For example, with a leaky cell, `alpha = 0.5`
and a fixed candidate response of 0.8, a state starting at zero advances to
0.4, then 0.6, then 0.7. Skipping these state updates would implement a different
model. In a full run, changes in hidden state can themselves trigger future
coordinate acceptance. No completely quiet frames occurred at the primary
threshold in the completed clean test.

## 7. Distinguish approximation from numerical drift

**Threshold approximation** intentionally holds some values back. In exact
arithmetic, immediately after acceptance decisions, `abs(u[j] - q[j]) <= theta_j`.
For an individual weighted-sum output `i`, this gives the local bound:

```text
abs((M (u - q))[i]) <= sum_j abs(M[i, j]) * theta_j
```

This compares two sums at the current joined input. It does not bound divergence
between recurrent trajectories or guarantee a word will remain unchanged.

**Floating-point drift** arises because FP32 addition and multiplication round
their results. Repeated column updates can accumulate different rounding errors
from a full matrix product. Even at `lambda = 0`, sparse and dense arithmetic
are not guaranteed bitwise identical. Accepted and sparse modes may consequently
develop slightly different states and future acceptance decisions.

The fitted-model audits retained their original absolute tolerance of `1e-5`
and failed it for the selected incremental models. The completed clean accuracy
result still passed its separately defined statistical criterion. These are
different claims; neither should be substituted for the other. The
[report's numerical section](../results/2026-12-06-local/README.md#numerical-limitation)
records the errors and label disagreements.

## 8. Understand the potential cost reduction

Write `N = D + H` and let `k` be the number of accepted coordinates. A full affine
product uses roughly `H * N` multiply-and-add contributions. Incremental execution
scans `N` coordinates, then applies roughly `H * k` contributions. At `D = 40`
and `H = 128`, the full matrix has 21,504 entries.

Actual elapsed time also includes detection, memory traffic, nonlinearities,
frontend processing, state evolution and final readout. Dense BLAS kernels can
be very efficient. Consequently, an activity reduction is a useful observation,
but a speed claim requires controlled end-to-end measurements. Energy requires
its own measurements too. Neither follows from this arithmetic count alone.
