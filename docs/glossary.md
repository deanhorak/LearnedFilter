# Glossary

[Documentation index](README.md)

| Term | Meaning in LearnedFilter |
| --- | --- |
| Accepted value (`q`) | The most recent value of a coordinate whose change passed its threshold |
| Affine calculation | A matrix-vector product plus a bias: `b + M q` |
| Accumulator (`a`) | The stored result of that affine calculation, maintained through column updates |
| BLAS / CBLAS | A numerical linear-algebra library and its C interface; the dense path uses a single-precision matrix-vector routine |
| Bootstrap | Repeated resampling used to estimate sampling uncertainty; this experiment resamples speakers |
| Bundle | Binary inference artifact containing weights, frontend coefficients and threshold scales |
| Checkpoint | Saved training state that can resume a fit, including optimizer and random-generator state |
| Class / label | One of the 35 output words |
| Closed set | An output vocabulary with a fixed list of choices and no automatic unknown-input rejection |
| Coordinate | One number in a vector, such as a sound feature or hidden-state component |
| Crossover | The accepted-coordinate count above which hybrid execution switches to a full matrix product |
| Dense execution | Recomputing the full weighted sum from current inputs on every frame |
| Epoch | One pass through the training examples |
| FP32 / FP64 | 32-bit / 64-bit floating-point arithmetic; the latter is used for higher-precision reference checks |
| Frame | One short overlapping audio window; 25 ms long with 10 ms between starts here |
| Frontend | The fixed audio-to-feature transformation before the learned recurrent model |
| Gate | A learned control value used to regulate contributions to the recurrent state |
| Gradient | A derivative describing how a parameter change affects the training loss |
| Hidden state (`h`) | The model's numerical memory of the current clip; reset between independent clips |
| Inference | Applying fixed trained weights to an input to obtain a prediction |
| Invariant | A relationship the algorithm is designed to maintain; here `a = b + M q` in exact arithmetic |
| Lambda | A common multiplier applied to per-coordinate training scales to obtain thresholds |
| Log-mel features | Logarithmic energy measurements in mel-spaced frequency bands |
| Logit | An unnormalized class score; the largest determines the predicted word |
| Loss | The quantity minimized during training, here cross-entropy; “accuracy loss” in the report instead means reference accuracy minus candidate accuracy |
| Oracle | An independent reference calculation used to check implementation behavior |
| Paired comparison | Evaluating candidate and reference on the same recordings and resampled speakers |
| Percentage point (pp) | An absolute difference between percentages; 90% minus 89% is one point |
| Population SD | Standard deviation using all observed values with denominator N, rather than a sample-estimation correction |
| Readout | The final transformation from hidden or pooled state to word scores |
| Rebuild | Recompute `b + M q` from accepted values; this does not reset recurrent memory |
| Recurrent | Each time step depends on both new input and a state carried from previous steps |
| Seed | A number controlling pseudorandom initialization and shuffle; different seeds produce separate fitted models |
| Sparse update | Updating only the matrix columns whose input coordinates were accepted; the stored weights are still dense |
| Speaker-disjoint | No speaker appears in more than one training/validation/test split |
| Temporal pooling | Combining states across time, here by taking their mean |
| Threshold | Minimum change magnitude that must be exceeded before a coordinate is accepted |
| Trajectory | The sequence of hidden states produced as a particular model processes a clip |
| Validation | Data used to make model and configuration choices before held-out testing |
| Weights / biases | Learned numerical parameters that stay fixed during recognition in the first experiment |

For a connected explanation rather than individual definitions, start with the
[Introduction](introduction.md) and [Algorithms](algorithms.md).
