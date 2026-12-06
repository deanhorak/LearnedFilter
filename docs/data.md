# Dataset and preparation

Use the original Speech Commands v0.02 archive:

- [Archive](https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz)
- [Dataset paper](https://arxiv.org/abs/1804.03209)
- [TensorFlow checksum record](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/speech_commands/checksums.tsv)
- [Official torchaudio loader and archive checksum](https://github.com/pytorch/audio/blob/main/src/torchaudio/datasets/speechcommands.py)

Expected archive size: 2,428,923,189 bytes. SHA-256:

```text
af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58
```

Allow about 12 GB for archive, extraction, and prepared features, plus space for
traces and checkpoints. Download is deliberately a separate operation:

```bash
mkdir -p data/speech_commands_v0.02
curl --fail --location --retry 3 \
  https://download.tensorflow.org/data/speech_commands_v0.02.tar.gz \
  --output data/speech_commands_v0.02.tar.gz
python -c 'from pathlib import Path; from learnedfilter.io import sha256; from learnedfilter.dataset import ARCHIVE_SHA256; assert sha256(Path("data/speech_commands_v0.02.tar.gz")) == ARCHIVE_SHA256'
tar -xzf data/speech_commands_v0.02.tar.gz -C data/speech_commands_v0.02
```

Verify the checksum before extraction. Preserve the archive's license, attribution,
README, `validation_list.txt`, and `testing_list.txt` locally. The published
Speech Commands data are distributed under CC BY 4.0; verify the accompanying
archive terms before redistribution. Project MIT licensing does not replace them.

The label vocabulary is the alphabetically sorted set of all 35 word directories.
`_background_noise_` is excluded. Validation/test membership comes directly from
the released lists; training is the complement. Speaker ID is the filename prefix
before `_nohash_`. Any speaker spanning partitions, duplicate list entry, unknown
label, missing listed clip, unexpected archive digest, or changed clip is an error.

The manifest records the archive digest, both split-file digests, and SHA-256 for
each included WAV. It intentionally uses relative paths. Feature preparation
rechecks every clip hash, writes memory-mapped raw log-mel arrays for each split,
and fits population mean/SD only over training frames. Constant channels use a
scale of one. The frontend export includes the exact mel matrix, Hann window,
mean, and scale. Each prepared artifact receives its own hash.

Test features can be prepared ahead of time with the frozen training transform;
their scores are not used by training, calibration, or validation commands.
The CLI requires archive verification; small test fixtures may call the library
without an archive and are explicitly marked `archive_verified=false`.

Feature preparation and training are offline work. Prepared features must not
replace the PCM frontend in the end-to-end energy comparison. Full trace export
can occupy hundreds of MB per model; use `--save-traces` intentionally. Raw audio,
models, traces, run outputs, and prepared data in the working directories are
ignored by Git. The curated [published results](../results/2026-12-06-local/README.md)
include selected models and evidence, while excluding the audio archive and clips.
