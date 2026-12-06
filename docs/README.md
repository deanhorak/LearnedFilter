# LearnedFilter documentation

LearnedFilter explores a small learned speech recognizer whose internal weighted
sums can be updated when values change, instead of being recomputed in full at
every time step. These guides explain both the recognizer and that update rule.
You do not need to have read the white paper.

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
| [Completed experiment report](../results/2026-12-06-local/README.md) | Measured results, limitations, models and per-clip predictions |
| [Dataset preparation](data.md) | Original archive, checksum, audio conventions and split audit |
| [Local campaign guide](local-campaign.md) | Commands for training, exporting, freezing and evaluating |
| [Recognition analysis plan](../results/2026-12-06-local/RECOGNITION_PLAN.md) | Rules recorded before held-out scoring |
| [Protocol](protocol.md) | Detailed experimental contract, including optional future timing/energy work |
| [Measurement](measurement.md) | Measurement boundaries and what the available hooks can establish |
| [Roadmap](roadmap.md) | Completed work and open research questions |
| [Sources](source.md) | White paper and implementation attribution |

The published study is a completed, fixed experiment. The guides explain it;
they do not change its frozen settings or add new measured results. Project code
uses the [MIT license](../LICENSE), with [third-party notices](../THIRD_PARTY_NOTICES.md).
