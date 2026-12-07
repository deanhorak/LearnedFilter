# Source and provenance

Primary design source: **A learned filter for a standard PC**, subtitle
“White paper and experimental blueprint”, December 2026, seven pages.

- [User-provided white paper](https://drive.google.com/file/d/1b8DwH6WYjKXo9hqXewyhRhuuGL2ptPFm/view)
- Retrieved on 2026-12-06 as `efficient-learned-filters.pdf`.
- Drive-reported size: 79,122 bytes.
- Drive-reported MD5: `d02e8ffd96d2c5248cb126cd3c8a1e7e`.
- Drive-reported modification: 2026-12-06T15:35:49.883Z.

The PDF is linked rather than redistributed. This repository's protocol is an
implementation interpretation; numerical choices absent from the paper are
identified explicitly. Proposed percentage targets are engineering criteria,
not reported benchmark findings.

| Source section | Project destination |
| --- | --- |
| 3: recurrence, accepted state and fallback | C++ `Filter`, NumPy oracle, invariant tests |
| 4: training, thresholds and competitors | TOML configuration, training/calibration tools, baseline roadmap |
| 5: dataset, frontend, timing and power | Dataset audit, shared frontend, measurement contract |
| 6: selection, confidence bounds and ablations | Protocol decision gates and locked-evaluation milestone |
| 7: first milestone and extensions | Trace tools and staged roadmap |

Supporting implementation sources:

- [Speech Commands paper](https://arxiv.org/abs/1804.03209)
- [Official torchaudio archive/split implementation](https://github.com/pytorch/audio/blob/main/src/torchaudio/datasets/speechcommands.py)
- [NumPy real FFT conventions](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html)
- [CMake BLAS discovery](https://cmake.org/cmake/help/latest/module/FindBLAS.html)
- [Netlib BLAS and CBLAS interfaces](https://www.netlib.org/blas/)
- [PyTorch gradient clipping](https://docs.pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)

The paper also motivates Delta Networks, FastGRNN, optional spiking models and
Linux power counters. The recurrent repair implements the full-rank FastGRNN
equations and initialization described by
[Microsoft EdgeML](https://github.com/microsoft/EdgeML/blob/master/pytorch/edgeml_pytorch/graph/rnn.py)
(MIT-licensed), adding an optional temporal mean readout. This is not a claim to
reproduce the authors' benchmark results.

The owner clarified that the least-power principle is biological motivation,
not a request to minimize this PC's electrical consumption. Friston's
[free-energy formulation](https://discovery.ucl.ac.uk/id/eprint/10085950/3/Friston%20Free%20energy%20chapter.pdf)
concerns a variational statistical objective; it is not interchangeable with
watts measured at a power socket. The supervised recurrent speech experiment
does not itself implement active inference or test the free-energy principle.

The subsequent [useful-path experiment](path-learning.md) follows the owner's
request to study formation, reinforcement and removal of predictive relationships.
Its exact utility, admission and maintenance rules are project choices, not rules
attributed to the white paper or to Friston. They are closely related to established
variable-memory sequence models and structural adaptation; the guide cites the
relevant primary literature. Algorithmic originality remains unestablished.
