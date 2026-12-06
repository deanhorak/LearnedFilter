# LearnedFilter

C++ experiments in energy-efficient recurrent inference on an ordinary CPU.

LearnedFilter implements the experimental foundation for
[A learned filter for a standard PC](https://drive.google.com/file/d/1b8DwH6WYjKXo9hqXewyhRhuuGL2ptPFm/view)
(December 2026). The first task is 35-class, one-second speech recognition using
Speech Commands v0.02. The question is whether updating cached weighted sums only
when inputs or hidden states change can save **whole-PC energy**, while preserving
accuracy and frame deadlines.

**Status: runnable research foundation; no trained speech result or energy claim.**
The primary inference implementation is C++20. Python/PyTorch supplies offline
training, dataset audits, trace analysis, model export, and an independent oracle.
The full benchmark campaign is staged in [the roadmap](docs/roadmap.md).

## Build the C++ runtime

Requirements: C++20 compiler, CMake 3.22+, an LP64 BLAS library with CBLAS headers.
On Debian/Ubuntu, the development packages are `build-essential`, `cmake`, and
`libopenblas-dev`. No GPU is needed.
Run the following commands from the repository root.

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ctest --test-dir build/release --output-on-failure
```

For a dependency-free correctness build, add `-DLEARNEDFILTER_USE_BLAS=OFF`.
Its portable dense loop is not an eligible optimized baseline for performance
claims. `-DLEARNEDFILTER_NATIVE=ON` enables the local CPU instruction set; record
that choice and do not distribute that binary as a portable build. Fast-math is
not enabled. All inference comparisons start with one thread.

## Set up the offline tools

Python 3.11+ is required only for preparation, training, and analysis.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[train,dev]'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m learnedfilter verify --out artifacts/oracle.json
LEARNEDFILTER_NATIVE_BIN="$PWD/build/release/learnedfilter" python -m pytest -q
```

`.[dev]` suffices for the NumPy/core tests; training tests skip when PyTorch is
absent. C++/Python parity tests skip unless `LEARNEDFILTER_NATIVE_BIN` is set.
The synthetic checks establish implementation correctness only. They do not
establish speech accuracy, latency, or energy efficiency.

## First experiment workflow

Download and extract the **original full v0.02 archive**, following
[the dataset instructions](docs/data.md). The separate test-set archive and the
12-class keyword/silence/unknown task are different protocols.

```bash
python -m learnedfilter manifest \
  --data data/speech_commands_v0.02 \
  --archive data/speech_commands_v0.02.tar.gz --out artifacts/dataset.json
python -m learnedfilter prepare \
  --data data/speech_commands_v0.02 --manifest artifacts/dataset.json \
  --out data/prepared
python -m learnedfilter train --prepared data/prepared \
  --hidden 128 --seed 11 --out runs/h128-s11
python -m learnedfilter calibrate --prepared data/prepared \
  --model runs/h128-s11 --out runs/h128-s11-calibration
python -m learnedfilter validate --prepared data/prepared \
  --model runs/h128-s11 --calibration runs/h128-s11-calibration \
  --save-traces --out runs/h128-s11-validation
python -m learnedfilter export --prepared data/prepared \
  --model runs/h128-s11 --calibration runs/h128-s11-calibration \
  --out artifacts/h128-s11.lf
```

Train widths 64 and 128 with each seed 11, 23, and 47, using separate output
directories. The configuration is [speech_commands.toml](configs/speech_commands.toml).
An `--epochs 1` run is a development check, not a completed fit.
No command automatically downloads the multi-gigabyte dataset or starts training.
Preparation fits normalization on training clips only. Calibration uses dense
training traces. Threshold exploration opens validation features only. The
held-out test set is reserved for the later locked evaluation.

Run a clip entirely through C++ (replace the path with an actual dataset clip):

```bash
build/release/learnedfilter infer artifacts/h128-s11.lf path/to/clip.wav --mode dense
build/release/learnedfilter infer artifacts/h128-s11.lf path/to/clip.wav \
  --mode sparse --lambda 0.1
```

`accepted` always recomputes on accepted values; `hybrid` additionally requires
an explicit `--crossover N`. Measure that value before using hybrid results as
evidence. The label index maps to the exported bundle's `.json` sidecar. This
single-clip CLI is a correctness/integration tool; it is not the paced energy
benchmark harness.

## What is implemented

- C++ WAV-to-logits inference: preallocated recurrent buffers, contiguous FP32
  weight columns, CBLAS dense/readout kernels, sparse updates, hybrid dispatch,
  clip resets, and optional periodic accumulator rebuilds through the library API.
- A native 512-point FFT/frontend sharing the exported mel filters, Hann window,
  and normalization with Python; no Python runs inside native inference.
- Official partition audits, speaker separation, archive/clip/artifact hashes,
  training-only normalization, dense training, threshold calibration, validation
  activity histograms, and optional dense input/state traces.
- Float64 oracle checks, native tests, C++/Python parity tests, CI, and artifact
  conventions. Training joules remain `null` until actually measured.

## The decision we will test

The paper proposes an upper 95% confidence bound of at most **1 percentage point**
accuracy loss, p99 frame processing at most **10 ms**, and an upper 95% bound of
at most **0.80** on gross paced energy relative to the cheapest eligible baseline.
All three training seeds must agree for an unqualified claim. A dense-baseline
win or an inconclusive result is a valid outcome.

See [protocol](docs/protocol.md), [architecture](docs/architecture.md),
[measurement record](docs/measurement.md), and [roadmap](docs/roadmap.md).
MIT-licensed project code; the dataset and linked white paper retain their own
rights and are not redistributed here.
