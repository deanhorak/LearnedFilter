# LearnedFilter documentation

LearnedFilter seeks a new learning mechanism with a demonstrated accuracy and
computation advantage on ordinary computers. Start with the
[research direction and prior-art audit](research-direction.md) for the clarified
goal. Its useful-path studies and earlier speech recognizer remain experimental
evidence and controls; neither establishes a breakthrough.
You do not need to have read the white paper to follow either experiment.

Read [Useful paths with bounded work and retained evidence](path-learning-v2.md)
for the implemented mechanism: indexed maintenance, directed recruitment, dormant
relationships and a stronger context-mixture comparison. The
[second structural experiment](../results/2026-12-08-paths2/README.md) reports an
exact-prediction implementation speedup, a limited retention benefit and the
failed overall efficiency criterion. The
[first mechanism guide](path-learning.md) explains the underlying count and
utility rules; its [original results](../results/2026-12-07-paths/README.md) remain fixed.
The remaining guides below primarily document the speech baseline.

## Start here

| Your question | Read |
| --- | --- |
| What is this project, and how does it recognize a word? | [Introduction](introduction.md) — a walkthrough without equations |
| How do I use a trained model? | [Using the models](using-models.md) — commands, output fields and troubleshooting |
| How does the incremental calculation work? | [Algorithms](algorithms.md) — definitions, equations, pseudocode and a worked example |
| How does the model learn, and how was it evaluated? | [Training and evaluation](training-and-evaluation.md) — the experimental method in plain language |
| Where is each part implemented? | [Architecture](architecture.md) — components, interfaces, memory and file formats |
| What do the technical terms mean? | [Glossary](glossary.md) |

For a first reading, follow **Introduction → Algorithms → Training and evaluation**.
For hands-on use, start with **Using the models**, then consult **Architecture**
when integrating the C++ library.

## Evidence and detailed reference

| Document | Purpose |
| --- | --- |
| [Useful-path v2 report](../results/2026-12-08-paths2/README.md) | Indexed speedup, directed growth, retention, irrelevant context, noise and complete fresh-stream evidence |
| [Useful-path v2 plan](../experiments/paths2/PLAN.md) | Prespecified interventions and gates, including the documented development optimization |
| [Useful-path experiment report](../results/2026-12-07-paths/README.md) | Structural learning, memory and CPU costs, ablations and all synthetic predictions |
| [Useful-path plan](../experiments/paths/PLAN.md) | Mechanism and decision rules recorded before development scores |
| [Speech experiment report](../results/2026-12-06-local/README.md) | Measured results, limitations, models and per-clip predictions |
| [Dataset preparation](data.md) | Original archive, checksum, audio conventions and split audit |
| [Local campaign guide](local-campaign.md) | Commands for training, exporting, freezing and evaluating |
| [Recognition analysis plan](../results/2026-12-06-local/RECOGNITION_PLAN.md) | Rules recorded before held-out scoring |
| [Protocol](protocol.md) | Detailed experimental contract, including optional future timing/energy work |
| [Measurement](measurement.md) | Measurement boundaries and what the available hooks can establish |
| [Roadmap](roadmap.md) | Completed work and open research questions |
| [Sources](source.md) | White paper and implementation attribution |

The published studies are completed, fixed experiments. The guides explain them;
they do not change their frozen settings. Project code
uses the [MIT license](../LICENSE), with [third-party notices](../THIRD_PARTY_NOTICES.md).
