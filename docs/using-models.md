# Use a published model

[Documentation index](README.md) · [Introduction](introduction.md) · [Architecture](architecture.md)

The repository includes three trained recurrent models. You can recognize a WAV
file without installing Python, downloading the training dataset or training
anything. Inference runs locally in C++ on the CPU.

## Get the code and build

```bash
git clone https://github.com/deanhorak/LearnedFilter.git
cd LearnedFilter
```

Use a C++20 compiler, CMake 3.22+ and an LP64 CBLAS library. On Ubuntu the relevant
packages are `build-essential`, `cmake` and `libopenblas-dev`. From the repository
root:

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ctest --test-dir build/release --output-on-failure
```

For a correctness-only build without BLAS, configure a separate directory with
`-DLEARNEDFILTER_USE_BLAS=OFF`. Its portable matrix loop is not the optimized
performance reference. The project's recorded build and measurements were on
Linux; a cross-platform build is not itself evidence of identical numerical
results on every platform.

## Supply a suitable recording

The input must be **mono, 16,000 samples/second, uncompressed 16-bit PCM WAV**.
Export your recording in that format. Renaming an MP3 or a stereo file to `.wav`
does not convert its encoding. The CLI rejects unsupported formats and does not
resample audio. It pads shorter recordings and keeps only the first second of
longer recordings, so place the word within that interval.

Supported labels are listed in
[labels.txt](../results/2026-12-06-local/models/labels.txt). The model always chooses
one. It has no unknown-word, silence or background-noise output class.

## Run dense and incremental inference

Replace `path/to/word.wav` with your actual file. Start with the ordinary dense
model:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  build/release/learnedfilter infer \
  results/2026-12-06-local/models/h128-s11/model.lf path/to/word.wav \
  --mode dense --labels results/2026-12-06-local/models/labels.txt
```

Run the same weights with the validation-selected incremental setting:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  build/release/learnedfilter infer \
  results/2026-12-06-local/models/h128-s11/model.lf path/to/word.wav \
  --mode sparse --lambda 0.1 \
  --labels results/2026-12-06-local/models/labels.txt
```

`h128` means 128 hidden-state coordinates; `s11` identifies training seed 11.
The `h128-s23` and `h128-s47` directories contain the other independently trained
models. Seed 11 is used here as a consistent example, not because test results
selected it as the best model. The six summary/CNN control bundles use a separate
format consumed through the experiment executable's `--baseline` option.

## Interpret the output

The program returns JSON. The following fields are an excerpt from the actual
[published sparse demo](../results/2026-12-06-local/native-demo.json); its logits
array is omitted here:

```json
{
  "label_index": 0,
  "label": "backward",
  "frames": 98,
  "dense_backend": "cblas_sgemv",
  "dense_frames": 0,
  "state_bytes": 6220,
  "accepted_coordinates": 6982
}
```

| Field | Meaning |
| --- | --- |
| `label_index`, `label` | Winning class index and its word; `label` appears only when `--labels` is supplied |
| `logits` | All class scores in label-file order; larger wins, values are not probabilities |
| `frames` | Number of audio frames processed |
| `accepted_coordinates` | Total accepted coordinate changes across all frames; a coordinate can be counted repeatedly; `null` in raw dense mode because that mode does no detection |
| `dense_frames` | Frames using a full recurrent affine recomputation, including requested rebuilds; this does not count the final readout or frontend |
| `dense_backend` | Compiled backend available for dense matrix operations; it may say CBLAS even when recurrent updates are sparse |
| `state_bytes` | Engine buffer payload, excluding weights, frontend storage, allocator and process/library overhead |

For this H128 model, there are `98 * (40 + 128) = 16,464` possible coordinate
updates per clip. Divide `accepted_coordinates` by that number for this clip's
acceptance fraction. It is not a runtime or energy measurement. The demo's
recording belongs to the separately obtained dataset and is not bundled here.

## Other useful options

| Option | Use |
| --- | --- |
| `--mode accepted --lambda 0.1` | Recompute from thresholded values every frame; compare with sparse execution to examine summation effects |
| `--mode sparse --lambda 0` | Accept every nonzero change; useful as a numerical diagnostic, not a guarantee of bitwise dense equivalence |
| `--rebuild N` | Recompute from accepted values every N frames; zero disables it |
| `--mode hybrid --lambda VALUE --crossover N` | Choose full recomputation when more than N coordinates change; N must be supplied explicitly and should be measured for the intended workload |
| `features` in place of `infer` | Emit the model's 98 × 40 standardized frontend features as JSON |

The published primary setting is sparse lambda 0.1 with rebuild disabled. Changing
an option creates a different configuration; the report's quality claim does not
automatically transfer to it. Refer to [Algorithms](algorithms.md) for the rules.

## Common problems

| Symptom | What to check |
| --- | --- |
| CMake cannot find BLAS or `cblas.h` | Install the CBLAS development package, or use a separate portable correctness build |
| WAV rejected | Check actual sample rate, channel count, PCM encoding and bit depth |
| Output has an index but no word | Supply the matching `models/labels.txt` file |
| Label count differs from the model | Use the exported vocabulary in its original order |
| Quiet input or an unrelated word still produces a label | This is expected for the current closed-set classifier; rejection has not been implemented |
| Noisy speech performs poorly | The published stress test demonstrates this limitation; the initial training used no augmentation |
| Sparse and dense choose different words | Approximation can change individual predictions even when aggregate accuracy is close; floating-point drift is also possible |
| `model.lf` is missing | Use a complete repository checkout including the committed results directory |

For integration into an application, see the C++ example and lifetime rules in
[Architecture](architecture.md#state-lifecycle-and-embedding). For retraining,
follow [Training and evaluation](training-and-evaluation.md) and the
[local campaign guide](local-campaign.md).
