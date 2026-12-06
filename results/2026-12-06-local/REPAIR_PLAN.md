# Validation-only recurrent model repair

The initial fixed-leak, final-frame recurrent recipe learned only about 30% of
validation labels, versus about 87% for the causal CNN. Those fits diagnose an
inadequate reference; they cannot establish whether a useful learned filter works.
No held-out test scores have been opened.

Before choosing the final recurrent architecture, fit three H=128, seed=11
validation pilots: the original leaky cell with mean temporal pooling, full-rank
FastGRNN with final-frame readout, and FastGRNN with mean temporal pooling. The
shared-affine FastGRNN equations and initializations follow Microsoft's EdgeML
implementation (MIT license):
https://github.com/microsoft/EdgeML/blob/master/pytorch/edgeml_pytorch/graph/rnn.py
The two biases share one matrix, so the accepted-value invariant remains b+Mq.
Mean pooling uses all evolving hidden states and adds one H-element accumulator.

Use the existing audited features, training normalization, and official splits.
No augmentation, label changes, or test-driven choices. Training settings are
configs/recurrent_repair.toml: Adam .001, batch 64, clip norm 1, up to 30 epochs,
patience 8, one local CPU thread; TorchScript removes Python dispatch overhead.
Select by validation accuracy, tie-break with validation cross-entropy. Preserve
and charge the earlier failed fits and all pilot costs. Establish a competent
recurrent reference before freezing test configurations or drawing conclusions
about incremental execution. Replicate a successful design with seeds 23 and 47.

After the first validation epoch, FastGRNN mean pooling reached 60.73% and
FastGRNN final-frame readout 47.60%; the pooled leaky cell reached 42.99%.
Both gated variants are therefore replicated with seeds 23 and 47 concurrently
on other local physical cores. Choose between their complete three-seed groups
using mean best-checkpoint validation accuracy, tie-breaking by mean validation
cross-entropy. Keep the leaky mean fit as a diagnostic of the readout change.
All seven repair fits and their costs will be reported. No test scores are used.

This amendment supersedes the old plan's fixed final-frame architecture for the
next campaign. The old plan and models remain an explicitly labeled diagnostic
campaign. The energy boundary is unchanged: without a wall meter the whole-PC
energy hypothesis cannot be decided. The owner's subsequent scope clarification
removes electrical optimization from the primary objective: this campaign tests
recognition and incremental dynamics. No wall-power or power-minimization campaign
will be conducted. Any CPU timing is descriptive implementation evidence.

## Local CUDA continuation amendment (before test evaluation)

A driver-library mismatch initially prevented use of this PC's RTX 3050. A
matching Ubuntu driver library extracted under /tmp restores access for individual
processes without changing the installed driver. A synthetic forward/backward
probe found that `torch.compile(mode="reduce-overhead", dynamic=False)` removes
most of the launch overhead for these small recurrent operations.

Continue the seven fits from their next complete CPU epoch checkpoints on that
local GPU after a synthetic CPU/CUDA continuation check. Preserve model weights,
Adam moments/step counts, CPU shuffle state and completed history. The stopping
budget and selection rules above remain unchanged. Keep a copy of every CPU
handoff checkpoint and best weights, report device phases and compilation time,
and separately record interrupted setup/partial-epoch costs. GPU FP32 arithmetic
can change the trajectory relative to continued CPU training; no bitwise identity
across devices is claimed. TF32 and mixed precision remain disabled, deterministic
algorithms enabled, with CUBLAS_WORKSPACE_CONFIG=:4096:8. Zero-pad short batches
only to keep the compiled shape fixed; exclude padding from loss and validation.
These models have no batch-dependent normalization or cross-example operations.
All processing remains local, and all recognition evaluation remains C++ on CPU.
