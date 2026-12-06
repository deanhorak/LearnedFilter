# Running the local experiment campaign

All training, feature processing, C++ inference, bootstrap analysis and figures
run on the local machine. A GPU is not required. The scripts use the official
35-class split and the settings in `configs/speech_commands.toml`.
The completed experiment is described in the
[results report](../results/2026-12-06-local/README.md). The final section below
gives the repair and recognition sequence; the earlier commands preserve the
initial diagnostic campaign.

## Training and continuation

After the manifest and feature preparation in the README:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
python scripts/run_training_campaign.py --cores 2,4,6,8,10,11
```

The CPU IDs are specific to the current PC; inspect `lscpu -e` before using them
elsewhere. Select distinct physical cores and leave resources for desktop work.
The launcher runs six fits at niceness 10 and writes per-model logs and a status
JSON. Each epoch saves the optimizer, shuffle-generator and CPU RNG states.
Restart the launcher to resume interrupted fits. Individual runs also accept
`python -m learnedfilter train ... --resume`. The epoch allowance is a total,
not an additional budget when resuming.

Auxiliary comparators use the same training function and budget:

```bash
python scripts/train_baselines.py --family summary --seed 11 --out runs/campaign-20261206/summary-s11
python scripts/train_baselines.py --family cnn --seed 11 --out runs/campaign-20261206/cnn-s11
```

Repeat for seeds 23 and 47. The CNN architecture and stress settings are fixed in
the campaign's [recorded analysis plan](../results/2026-12-06-local/PLAN.md). There is no
architecture or hyperparameter search for these auxiliary controls. The recurrent
repair below incurred additional search effort, which is reported separately.

## Native resident corpora and validation

Build with BLAS enabled and `-DLEARNEDFILTER_NATIVE=ON` for this PC. Record the
compiler, BLAS kernel, flags and executable hash. Do not enable fast-math.

```bash
python scripts/export_corpus.py --split train --out data/native/train.corpus
python scripts/export_corpus.py --split validation --out data/native/validation.corpus
python scripts/export_corpus.py --split validation --pcm-root data/speech_commands_v0.02 \
  --out data/native/validation-pcm.corpus
python scripts/prepare_evaluation.py
```

The export checks all prepared hashes. Standardized feature corpora support core
accuracy/calibration; PCM corpora exercise the native frontend too. Native
calibration scans dense training traces with double-precision Welford moments.
Validation evaluates each threshold with its own evolving recurrent state.
The unrestricted sparse oracle audit is retained even when it fails. A synthetic
unit-test pass does not replace auditing fitted weights and real clips.

`learnedfilter_experiment` has `evaluate`, `calibrate`, `audit`, `sweep`, and
`benchmark` commands. Every option is a `--key value` pair. Evaluation writes
per-clip CSV predictions and JSON activity counts; `--logits 1` includes logits.
The optional `--baseline MODEL.bin` replaces the recurrent engine with the fixed
summary or CNN engine while retaining the identical frontend.

## Freeze and held-out evaluation

```bash
python scripts/freeze_selection.py
python scripts/evaluate_test.py
python scripts/analyze_results.py
```

The frozen record locks all model, validation-prediction, data and native-binary
hashes before test scoring. The quality reference is the best dense FP32 family
on validation within each seed. Every predeclared threshold is evaluated on test;
no test result selects a threshold. The primary uncertainty calculation resamples
speakers 10,000 times with seed 20261206. Final accuracy JSON includes comparisons
with both the quality reference and the matched recurrent dense model.

Clean, stress and full-PCM evaluation accept `--workers N` for independent local
configurations. Each native process still uses one inference/BLAS thread. These
parallel accuracy runs are not latency measurements.

## Timing and package power

Wait for **all** training and heavy background work in this campaign to stop
before timing. The controlled sweep uses randomized complete blocks and measures
the real detection, dispatch and affine-update path:

```bash
python scripts/measure_kernels.py --cpu 2
taskset -c 2 build/release/learnedfilter_experiment benchmark \
  --model runs/campaign-20261206/h128-s11/model.lf \
  --data data/native/validation-pcm.corpus --mode dense \
  --paced 1 --clips 180 --warmup 30 --out runs/paced-example.json
```

The benchmark loads models/data and allocates buffers before timing. Paced frame
latency begins at scheduled availability, includes wakeup delay and final readout,
and uses nearest-rank percentiles. Reset and PCM copy costs are recorded separately
and included in total elapsed and CPU time. The final idle part of each one-second
clip period is included. Raw latency files are little-endian float64 seconds.
Peak RSS includes the resident corpus and process/library memory, not just the
model. Native model-state bytes are reported separately.

Pair identical clip orders and completed work; randomize model order within each
block. Use at least ten paired blocks and 180 seconds per energy run. Core-only
runs and short kernel sweeps are explanatory measurements, not whole-PC evidence.
A measured crossover must also pass the final-weight numeric audit. Periodic
rebuilds, if used, must appear in both the frozen settings and measured workload.

The local PC's existing Netdata service exposes Intel RAPL-derived one-second
package/core/DRAM rates. `learnedfilter.energy` retrieves only those charts and
rejects missing, aggregated, negative or implausible samples. Raw samples must be
retained. Boundary sensitivity and unknown systematic calibration are reported
outside the sampling confidence intervals. Core is part of package and must not
be added to it. Other desktop activity contributes to these domain measurements.
Raw hardware counters are not readable by the current account; normalized rates
cannot reconstruct hardware rollover intervals independently. The collector's
source reads the maximum range but does not apply it to the counter before
forwarding values to Netdata's incremental-rate algorithm. This further limits
the telemetry to an explicitly qualified estimate, not a calibrated energy gate.
See the [version 2.13.0 collector source](https://github.com/netdata/netdata/blob/v2.13.0/src/collectors/debugfs.plugin/module-devices-powercap.c).
The [collector documentation](https://learn.netdata.cloud/docs/collecting-metrics/collectors/hardware-and-sensors/power-capping)
describes its powercap source. These readings cannot establish tower AC energy;
the user confirmed that no wall-power meter is available for this campaign.

`scripts/paired_benchmark.py` automates the randomized paired replay from a JSON
plan containing `reference` and `candidate` native option dictionaries. It saves
raw power samples, frame latencies, per-run boundaries and complete paired blocks.
Its bootstrap intervals describe sampling variation only; they do not absorb
unknown RAPL systematic or rollover error.

Summary/CNN native interchange uses `LFBAS001`: 8-byte magic, uint32 family
(0=summary, 1=CNN), uint32 class count, then little-endian FP32 arrays in the
exporter's documented order. Resident corpora use `LFCORP01`, uint32 clip count,
length and dimensions, uint32 labels, then contiguous float32 values. All formats
are length-checked and reject nonfinite weights/features. Corpus label metadata
and model hashes remain in the accompanying JSON files.

## Recurrent repair and local GPU continuation

The initial fixed-leak final-frame classifier was inadequate. The recorded
[repair plan](../results/2026-12-06-local/REPAIR_PLAN.md) compares temporal pooling
and shared-affine FastGRNN using validation only. Train each FastGRNN readout with
seeds 11, 23 and 47, and the pooled leaky diagnostic with seed 11:

```bash
python scripts/train_recurrent_variant.py --family fastgrnn_mean --seed 11 \
  --out runs/repair-20261206/fastgrnn_mean-h128-s11
```

On a working local CUDA installation, add `--device cuda --compile` and set
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. Remove the CPU-only `CUDA_VISIBLE_DEVICES` override.
Add `--resume` to continue a complete epoch checkpoint; keep its matching best
`weights.npz`. The trainer records CPU/GPU phases, uses FP32 with TF32 disabled,
and includes compilation in elapsed fit time. CPU and GPU training need not be
bitwise identical. The local driver workaround used here is an experiment-specific
process configuration, not an installation prerequisite or a repository action.

The selection script compares the complete three-seed recurrent families on
validation and stages the winner plus six auxiliary fits in a fresh root. Run
the locked recognition study:

```bash
python scripts/select_recurrent_family.py
python scripts/prepare_evaluation.py --root runs/recognition-20261206 \
  --hidden-sizes 128 --sparse-thresholds
python scripts/audit_baselines.py --root runs/recognition-20261206
python scripts/audit_frontend.py --model runs/recognition-20261206/h128-s11/model.lf \
  --out runs/recognition-20261206/frontend-audit.json
python scripts/audit_rebuild.py --root runs/recognition-20261206
python scripts/freeze_selection.py --root runs/recognition-20261206 \
  --hidden-sizes 128 --sparse-thresholds \
  --plan results/2026-12-06-local/RECOGNITION_PLAN.md
python scripts/evaluate_test.py --root runs/recognition-20261206
python scripts/verify_pcm.py --root runs/recognition-20261206
python scripts/analyze_results.py --root runs/recognition-20261206
python scripts/evaluate_stress.py --root runs/recognition-20261206
python scripts/publish_training_history.py
python scripts/plot_results.py
```

Cached native validation outputs require matching model, executable and corpus
hashes. Use a fresh output root when those inputs change. The recognition plan
supersedes the initial diagnostic campaign for the primary scientific result.
The power adapters remain available but are not used as a completion criterion.
The published accuracy run used six local workers for clean scoring, four for
stress scoring and three for full PCM verification. Each native engine used one
BLAS thread. No controlled timing or electrical campaign was run.
