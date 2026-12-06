# Contributing

Keep the inference path in C++ and offline research tools in Python. Changes to
the signal path, splits, thresholds or execution semantics must update the
protocol and artifact version where applicable. Preserve the accepted-state
invariant and clip reset behavior. Performance claims need measured evidence.

Build Release and run CTest. Then run the Python suite with the native executable
configured, plus lint/format checks:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
ctest --test-dir build/release --output-on-failure
LEARNEDFILTER_NATIVE_BIN="$PWD/build/release/learnedfilter" python -m pytest -q
ruff check .
ruff format --check .
```

For memory/undefined-behavior checks, configure a separate Debug build with
`-DLEARNEDFILTER_SANITIZERS=ON -DLEARNEDFILTER_USE_BLAS=OFF` and run CTest.
Do not enable fast-math by default. Record compiler/ISA changes for measured runs.

No dataset downloads, long training jobs, benchmarks, model weights, or machine
credentials belong in unit-test fixtures or ordinary pull requests. Use small
synthetic fixtures and distinguish their output from empirical findings. Native
test assertions must remain active in Release builds. CI has read-only repository
permissions and does not need secrets.
