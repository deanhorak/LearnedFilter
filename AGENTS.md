# LearnedFilter development guidance

- Read README.md and docs/protocol.md before changing experiment semantics.
- C++20 is the primary inference implementation. Python/PyTorch is for offline
  training, data preparation, artifact analysis and independent numeric checks.
- Preserve a = b + M q. Dense fallback uses accepted q, never raw u.
- Compare changes with the last accepted value; advance hidden state every frame.
- Fit normalization and threshold scales on training only. Tune on validation.
  Do not use test performance to choose configurations.
- Use preallocated native frame buffers and contiguous weight columns. Require
  measurement before choosing a crossover or claiming speed/energy improvements.
- Test native changes with CTest and the Python parity suite. Keep assertions
  active in optimized builds. Test new scientific failure modes, not boilerplate.
- Never invent accuracy, joules, speedups, confidence intervals, or hardware data.
- Keep raw data, fitted models, traces, local environment captures and generated
  run outputs in ignored data/, artifacts/ or runs/ directories.
- Do not start full-data downloads, long training or energy campaigns merely to
  validate a code edit. Use synthetic fixtures unless a campaign is requested.
