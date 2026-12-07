# A first look at LearnedFilter

[Documentation index](README.md) · Next: [Algorithms](algorithms.md)

This guide covers the conventional speech baseline. For the current structural
learning experiment, start with [Learning which paths deserve to exist](path-learning.md).

The speech baseline asks whether a small neural network can recognize spoken words
while reusing calculations that have changed very little. The first experiment
does two things: it trains a working recognizer, then checks how much of its
internal updating can be omitted without materially reducing accuracy.

You can use the published model to give a one-second recording to a C++ program
and receive a word such as `left`, `stop` or `backward`. The vocabulary contains
35 words. The program always chooses one of them: it does not transcribe sentences,
identify arbitrary words, locate word boundaries or decide that an input is silence.
Those would require additional modeling and evaluation.

## What is a learned filter?

A filter transforms an incoming signal into a useful response. A conventional
audio filter might suppress certain frequencies using settings supplied by its
designer. Here, examples of labeled speech determine the parameters of the
transformation. The output is evidence for a word, rather than a cleaned audio
waveform.

The model is **recurrent**: it keeps a small numerical memory while processing
a recording. The current sound features and that memory jointly determine the
next memory state. This lets earlier parts of a word affect the eventual choice.
The memory is called the *hidden state* because it is internal to the model, not
because it is secret or a stored transcript.

Two kinds of quantities change on different timescales:

| Quantity | Role | When it changes in this experiment |
| --- | --- | --- |
| Weights and biases | Learned rules for combining signals and memory | During the separate training phase |
| Hidden state | The model's current response to this particular recording | Every audio frame during recognition |
| Accepted values and cached sums | Bookkeeping for incremental execution | When coordinate changes exceed thresholds, or a sum is rebuilt |

The river analogy describes the distinction well: activity follows the current
structure, while learning gradually reshapes that structure. This first study
performs those processes in separate phases. During recognition, the structure
is fixed and only the activity and bookkeeping evolve. It does not yet implement
learning from new speech while the recognizer is in use.

## Follow one recording through the system

```mermaid
flowchart TD
    A["One second of audio"] --> B["98 overlapping frames"]
    B --> C["40 sound features per frame"]
    C --> D["Recurrent filter"]
    D --> E["128-number memory"]
    E -->|"Previous memory on the next frame"| D
    E -->|"After the final frame"| F["35 word scores"]
    F --> G["Highest-scoring word"]
```

### 1. Read the sound

A microphone recording is a sequence of pressure measurements represented as
numbers. The current file interface requires mono, 16 kHz, 16-bit PCM WAV.
There are 16,000 samples in one second. Shorter recordings are padded with zeros;
longer recordings are truncated. The model does not automatically resample files.

### 2. Describe short pieces of sound

The frontend examines 25 milliseconds at a time and advances by 10 milliseconds.
Adjacent frames overlap. For each frame it measures energy in 40 frequency bands,
takes a logarithm, and normalizes the result using statistics learned from the
training recordings. This representation is called a *log-mel feature vector*.

The frequency bands are more finely spaced at lower frequencies. They provide a
compact description of the sound spectrum, not a handcrafted spelling of the
word. A clip produces 98 vectors of 40 numbers. The last 80 audio samples do not
form another complete frame under the chosen framing rule.

### 3. Combine the new evidence with memory

The recurrent filter receives 40 current features and its previous 128-number
hidden state. It forms weighted sums of those 168 input values. Learned gates
control how the old state and new response contribute to the next state.

The selected cell is called **FastGRNN**. A gate is simply a learned numerical
control, with values between zero and one. In this implementation the gate and
new response share the same large matrix calculation. That shared calculation
is where incremental execution can reuse work.

### 4. Choose a word

After the last frame, a smaller learned transformation converts the hidden state
into 35 scores, one for each vocabulary word. These scores are called *logits*.
The largest score determines the output. A score is not itself a probability or
a calibrated confidence estimate.

The next recording starts with fresh hidden state and fresh caches. The published
experiment does not allow memory from one test recording to influence another.

## The idea behind incremental execution

Imagine maintaining the total price of a shopping basket. If one item's quantity
changes, you can adjust the previous total by that item's price times the quantity
change. You do not need to add every item again.

The model's weighted sum works similarly, except that it maintains 128 totals at
once. Each input value contributes one column of a weight matrix. When a value
changes enough, the program updates those totals using that column and the change.

Very small changes can be postponed. The program remembers the **last accepted
value** for each coordinate and compares future observations with that value.
Several small changes can therefore accumulate until an update is needed. The
threshold is relative to that coordinate's observed variation during training.

This introduces two distinct questions:

1. **Model quality:** does postponing small changes alter recognition enough to
   matter? This is answered with held-out speech and paired accuracy comparisons.
2. **Numerical fidelity:** does updating a stored sum introduce floating-point
   drift compared with recomputing it? This is checked with independent numerical
   references and separate audits.

A quiet update step does not freeze the network's memory. Even if the cached
weighted sum is unchanged, the recurrent state continues to evolve. The
[algorithm guide](algorithms.md) shows the exact rule and a small worked example.

## What the first experiment establishes

Across three separately trained models, incremental recognition reached
**89.39–90.24% accuracy** on **11,005 held-out clips from 250 speakers**, while
omitting about **60% of coordinate updates**. All three passed the declared
accuracy-preservation criterion relative to their own dense models.

This is evidence for preserving clean-speech recognition with less updating in
this model and workload. It is not a general speech-recognition benchmark win.
The initial simple recurrent recipe performed poorly; the recorded repair
campaign established a functioning gated recognizer before the held-out test.

There are meaningful limits. Added noise reduced incremental accuracy to
56.37–66.19%. Fitted-model numerical errors exceeded the original strict absolute
tolerance, even though the sampled numerical audit had no label disagreements.
Fewer column updates have not yet been shown to make the complete program faster
or reduce measured energy. The [report](../results/2026-12-06-local/README.md)
gives the evidence and qualifications together.

## How the biological motivation fits

The project takes inspiration from the idea that efficient adaptive systems
develop useful responses through experience. That motivation does not require
electrical optimization of this particular PC. Power-measurement hooks remain
available for later studies, but the first study evaluates recognition and
incremental computation.

The current learning algorithm is supervised gradient-based training. It does
not implement a Friston-style free-energy objective, active inference or a
biological learning mechanism. Studying continuous plasticity would require an
explicit learning rule and tests for adaptation, stability and forgetting.

Continue with [Algorithms](algorithms.md), or try a recording using
[Using the models](using-models.md). Definitions are collected in the [glossary](glossary.md).
