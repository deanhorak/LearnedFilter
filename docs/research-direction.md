# Research objective: a new accuracy–computation advantage

Updated 8 December 2026 following the project owner's clarification.

LearnedFilter seeks a learning mechanism that outperforms strong existing
algorithms: high recognition accuracy with low computational cost on ordinary
off-the-shelf computers. Biological computation is a source of hypotheses.
Implementing a familiar algorithm, giving it biological terminology, or speeding
up our own weak implementation does not meet that objective.

The completed speech and path experiments remain useful controls and evidence.
Neither establishes a breakthrough. The context mixture that beat our path learner
is another comparator, not the proposed research destination. Small memory alone
does not compensate for worse accuracy and greater CPU cost on a desktop PC.

## What the prior-art check ruled out

This is a targeted research review, not an exhaustive novelty certification.
The following broad ideas are already represented in primary literature. Their
combination is not automatically a new learning principle.

| Tempting proposal | Relevant existing work | Consequence for this project |
| --- | --- | --- |
| Learn small Boolean relationships and visit only relevant ones | [Tsetlin Machine clause indexing](https://arxiv.org/abs/2004.03188) | Indexed sparse conjunctions are not our novelty |
| Share useful relationships across outputs | [Coalesced Multi-Output Tsetlin Machines](https://arxiv.org/abs/2108.07594) | Sharing clauses and learning their output weights is established |
| Replace matrix products with learned bitwise operations | [Convolutional Differentiable Logic Gate Networks](https://proceedings.neurips.cc/paper_files/paper/2024/hash/db988b089d8d97d0f159c15ed0be6a71-Abstract-Conference.html) | Boolean inference and shared logic trees require direct comparison, not rediscovery |
| Learn the connections between logic gates | [Fully Trainable Deep Differentiable Logic Gate Networks and Lookup Table Networks](https://arxiv.org/abs/2607.09399) | Learned connectivity alone is also insufficient |
| Recruit computation according to predictive improvement divided by cost | [SpeedBoost](https://proceedings.mlr.press/v22/grubb12.html) | This objective already appears in budgeted prediction; it is not a distinguishing rule |
| Learn cheap shortcuts around expensive inference | [GATI: learned caches](https://arxiv.org/abs/2101.07344) | Learned reuse and temporal locality have explicit prior art |
| Recompute only what changed | [Self-adjusting computation](https://www.cs.cmu.edu/afs/cs.cmu.edu/Web/People/guyb/papers/ABBHT09.pdf) | Dependency tracking, memoization and invalidation are established |
| Tune learned logic for latency | [Inference Latency-Aware Tsetlin Machine Training](https://arxiv.org/abs/2610.35304) | Accuracy-constrained latency optimization is already explored; this paper reports simulated ARM results, not our PC's measurements |

More recent logic-gate work also addresses training cost and discretization;
see [Light Differentiable Logic Gate Networks, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6d8910336fe8a0eee83f2fa660347147-Abstract-Conference.html).
An old or deliberately weak baseline cannot support a claim about today's methods.
Paper accuracy, gate counts, FPGA resources and simulated latency are not directly
interchangeable with measured CPU recognition time.

**Review outcome:** the general sketch “shared sparse paths, selective execution,
and benefit per cost” fails novelty screening. No new learner is claimed here.

## Biological findings that can guide the search

The following distinctions keep measured biology separate from our software
interpretation. None of these studies demonstrates that its abstraction will be
faster on a conventional CPU.

| Primary finding | Software hypothesis to investigate | Existing boundary |
| --- | --- | --- |
| Correlated inputs can engage local dendritic nonlinearities, and branch transmission can change independently: [Losonczy, Makara & Magee, 2008](https://www.nature.com/articles/nature06725) | Small detectors can learn selected feature combinations and their influence separately | [Legenstein & Maass, 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC6623094/) already models local branch plasticity and competition |
| Electric-fish neurons learn complementary inputs that cancel predictable sensory responses: [Bastian, 1996](https://pubmed.ncbi.nlm.nih.gov/8899621/) | Learned expectations might prevent repeated downstream work while retaining the expected contribution | Prediction residuals and adaptive cancellation are established; cancellation that still visits every unit saves no software work |
| Mouse visual prediction-error responses involve selective amplification through thalamic and cortical disinhibitory circuitry: [Furutachi et al., 2024](https://www.nature.com/articles/s41586-024-07851-w) | Context and input together can determine which extra computations are enabled | Surprise is not proof of learnable information; our noise experiment already demonstrates that distinction |
| Dopamine acts on recently stimulated spines within a specific experimental time window: [Yagishita et al., 2014](https://pubmed.ncbi.nlm.nih.gov/25258080/) | Local participation records can connect delayed outcomes to recent activity | Eligibility traces and three-factor learning are known; a biological timing constant is not a software design constant |

The useful research direction is selective computation shaped by experience.
Detailed membrane simulation, spikes, sparsity, inhibition, Hebbian updates and
Friston-related terminology do not independently establish a new algorithm or
an efficiency advantage. A serial CPU also pays for memory access, indexing and
dispatch that a biological analogy can obscure.

## A narrower question to investigate

**Can learning shape relationships so that their combined influence can be bounded
cheaply, allowing most of them to remain unevaluated without changing the decision?**

This asks for more than a predictor followed by an independently trained routing
model. The research target is a specific local update rule that jointly produces:

1. Reusable relationships between selected stimulus features and outcomes.
2. A cheap bound on the combined contribution of relationships not evaluated yet.
3. A shared execution structure whose checking and maintenance cost is smaller
   than the work it avoids.

This is a **candidate research question**, not an originality claim or a completed
algorithm. Lazy ensemble evaluation, decision diagrams, safe screening, conditional
computation, learned caches and incremental computation are additional closest
comparisons. A proposed rule must be distinguished from them before it earns a
large implementation or training campaign.

### A precise requirement for a candidate mechanism

For illustration, let a fully evaluated classifier have class scores

```text
F_c(x) = b_c + sum_r w[r,c] * phi_r(x)
```

where `phi_r` is a learned relation. This additive notation is a test fixture,
not a required final architecture or a novel model. Let `S_c` include only the
relations already evaluated, and let `U` be the unevaluated set. If a cheap
calculation produces a valid bound

```text
sum_(r in U) (w[r,d] - w[r,c]) * phi_r(x) <= B[c,d](x)
```

then it is safe to select class `c` when, for every competing class `d`,

```text
S_c - S_d > B[c,d](x).
```

The inequality is elementary bounding, not the proposed contribution. It gives
a falsifiable requirement: skipped work cannot overturn the result of the fully
evaluated model. It does not prove that model's prediction is correct in reality.
The unresolved research problem is a learning rule that makes these bounds tight,
cheap and reusable while learning accurate relationships in the first place.

Three failure cases must be handled before a performance claim:

- **Combined influence:** if class A leads B by 1.0, two omitted relationships
  each adding 0.6 to B overturn the result together. Checking each independently
  would be wrong. If the model guarantees they cannot both fire, their combined
  bound can be 0.6 instead of 1.2. Learning useful structure with cheaply verifiable
  constraints is the hypothesis; assuming non-cooccurrence from a finite sample
  is not a proof.
- **Changing evidence:** updating a weight from 0.6 to 1.2 can invalidate a previous
  bound. Parameter or structure changes must update the affected bound or force
  evaluation. A stale certificate cannot silently survive learning. A separate
  training phase followed by frozen deployment remains acceptable and simpler.
- **Shared cost:** two relationships can share an expensive feature extraction.
  Adding their isolated costs double-counts that work. Conversely, a sparse
  representation can introduce costly routing. Measure the whole computation,
  including bounds, features, lookup and maintenance.

An approximate version must explicitly measure its disagreement and accuracy
cost; it cannot borrow the exact version's guarantee. A model with trivial bounds
that evaluates everything also satisfies the inequality and provides no advantage.

## Research discipline and evidence required

The next milestone is an explicit update rule and a minimal experiment capable
of rejecting it. A long architecture description without that rule is not progress.
For each candidate, record the nearest existing algorithm, the exact mathematical
or operational difference, and a prediction that distinguishes the two. Discard
renamings and implementation-only changes as breakthrough candidates; retain them
only where useful for controls or deployment.

Use the existing 35-word recognition application as the real accuracy target.
Small symbolic examples can expose broken invariants and unnecessary work; success
on them is not a substitute for recognition accuracy. Reuse official implementations
for competitors where practical, rather than spending research effort rebuilding
them. Refresh the comparator survey when an experiment is frozen, including strong
quantized conventional models and relevant logic, conditional and sparse methods.
Do not assume our FastGRNN or context mixture represents the current frontier.

Compare accuracy and actual computation on the same task, data, hardware and
measurement boundary. For speech, the 35-class official speaker-aware split must
not be compared directly with 12-class results or random clip splits. Charge raw
audio preprocessing and routing as well as the final classifier. Measure batch-one
latency, tail latency, throughput, model memory, and the full cost of learning and
candidate search. Any additional preparation cost needs an explicit amortization
curve over deployment volume.

Choose settings and an accuracy requirement on training/validation evidence,
then freeze them before evaluation. The already inspected test set cannot become
a development set; claims beyond reproduction need an untouched evaluation source.
Demonstrate a meaningful improvement in accuracy at matched cost, or cost at
matched high accuracy, against strong competitors. Include an ablation that
removes the proposed new mechanism while keeping the rest of the model fixed.

All experimental processing stays local, with C++20 for the native mechanism.
Power hooks remain available but electrical optimization is not the objective.
Biological plausibility is motivation; measured superiority and a defensible
mechanistic distinction are the criteria for a contribution.

**Current status:** prior-art screening and a concrete research requirement are
documented. The narrower question remains open. There is no new performance result,
validated novel update rule, or breakthrough claim in this document.
