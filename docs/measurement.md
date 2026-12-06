# Measurement records and publication artifacts

Power measurement is an optional future experiment. At the owner's request,
retain the native timing harness, paired-run driver, RAPL-rate reader, raw-data
formats and analysis hooks. They are not success criteria for the current
recognition study and are not run automatically by training or inference.

This is the contract for the full energy campaign. The native paced/fast harness
and local RAPL-rate adapter are implemented; an integrating AC wall-meter adapter
is still pending. Current commands and output formats are described in
[the local campaign guide](local-campaign.md). A run without measured energy must
carry `null` or an explicit missing value, never zero. Files under `runs/` stay
local until deliberately selected for publication.

## Locked run plan

Write a versioned JSON record containing experiment ID, git SHA/dirty state,
compiler and exact flags, binary SHA-256, BLAS/version/thread settings, CPU/cache/
ISA/RAM, core affinity, OS/power/frequency policy, resident working-set/RSS, dataset
manifest hash, model/frontend/scales hashes, seed, lambda, crossover, mode,
baseline identities, validation selection evidence, quality reference,
statistical choices and randomization schedule. Record all duplicated weight
layouts or library packing buffers. Keep the raw environment capture as an
attachment; machine-specific metadata need not enter source control.

The measurement sections of `configs/speech_commands.toml` declare this plan's
values. Native measurement commands currently take explicit options; the paired
driver enforces the minimum block count and duration.

## Suggested raw tables

Use UTF-8 CSV with headers, SI units, stable identifiers and explicit missing
values. The harness should validate joins and equal work before analysis.

| File | Required columns |
| --- | --- |
| `predictions.csv` | run_id, seed, model_id, clip_id, speaker_id, true_label, predicted_label, condition |
| `frames.csv` | run_id, clip_id, frame_index, available_ns, start_ns, complete_ns, deadline_missed, changed_count, used_dense, feature_ns, detection_ns, kernel_ns, readout_ns |
| `energy_blocks.csv` | pair_id, order_in_pair, model_id, seed, mode, clip_order_hash, clips_completed, start_ns, end_ns, duration_s, gross_j, idle_w, energy_domain, meter_id |
| `meter_samples.csv` | run_id, timestamp_ns, cumulative_j, power_w, domain, rollover_j |
| `training.csv` | model_id, seed, fit_id, duration_s, measured_j, domain, shared_fit_id, tuning_j |

For primary paced comparisons require at least ten complete pairs and at least
180 seconds per run, identical work/order within pairs, the same measurement
boundary, and no dropped observations. Log failed or interrupted runs with a
reason and rerun the complete pair under the declared exclusion policy. Do not
selectively discard slow candidate runs.

## Meter/system record

Record manufacturer/model/serial if appropriate, firmware, sample/integration
interval, resolution, accuracy specification, calibration date/reference,
uncertainty, clock alignment, plugged devices, idle measurement, warmup history,
room conditions, laptop battery checks if applicable, and background-load
observations. Select the physical meter and adapter when hardware is known.

Package counters are optional supporting evidence. Name each energy domain and
its counter range, handle wraparound, avoid double-counting overlapping domains,
and scope any counter-only conclusion to those domains.

## Results package

For each seed and each mode, publish the frozen run plan, all eligible and
ineligible baseline rows, absolute reference accuracy, paired outcomes, confidence
bounds, per-class recall, deadline misses, throughput, gross/incremental J/clip,
training cost, peak RSS, weight bytes, activity histograms, source/build metadata,
model/normalization/filter artifacts, and raw readings. Keep clean, noisy,
attenuated, core-only, paced and fast results distinguishable. Include negative
and inconclusive findings with the same detail as a positive result.
