# GraphAudit scoring interface

Run these commands from the repository root with Python 3.10+ and NumPy. They read the saved scores and perform no training. They do not require PyTorch, GPU access, network access or raw graphs.

```bash
python -m graphaudit
python -m graphaudit --graphs
python -m unittest discover -s tests -v
```

The first command summarizes the main FT20 experiment at full random substitution and fixed input. The second includes the sample-specific bounds for each graph. To read a copy at another path, pass `--scores /path/to/scores.csv`. The tests accept the same path through the environment variable `GRAPHAUDIT_SCORES`. The input is the original `data/primary_scores.csv` with one row per candidate, method, view, job and substitution level. The CLI aligns jobs by graph and run ID, checks the calibration flag and filters the fixed-input random-substitution panel. It never uses the executed-set digest as a feature.

| Rule | Macro AUROC | Wrong passes | Correct rejections | Only correct passes in pair |
|---|---:|---:|---:|---:|
| `cos_S` | 0.7717 | 58 | 5 | 58 |
| `l1_test` | 0.6785 | 101 | 9 | 10 |
| `centered_l1_test` | 0.8404 | 35 | 10 | 75 |
| `centered_l1_S` | 0.8346 | 43 | 6 | 71 |

Each count uses 120 requests. AUROCs and rates average three graphs equally. A correct-only pass means that the correct output passed and its substitute failed, with each judged separately. These values are frozen checks. Do not optimize new rules on them and claim confirmatory performance.

## Example with a new updater

The following synthetic example shows every input. It creates an artificial movement in class probabilities so the expected cosine is easy to verify. For an actual study, replace the four matrices with aligned posterior predictions from the specified models.

```python
import numpy as np
from graphaudit import draw_request, keep_masks, score_candidate

n = 20
train, test = np.arange(16), np.arange(16, n)
arcs = np.array([np.arange(n), np.roll(np.arange(n), -1)])
job = draw_request(n, train, np.random.default_rng(72))

# Trusted driver only. Send the masks to the updater.
deleted = job.executed(1.0)
loss_mask, arc_mask = keep_masks(n, train, arcs, deleted)
updated_arcs = arcs[:, arc_mask]
correct = set(deleted) == set(job.requested)

# Scorer inputs. No execution mask, substitute set, paired output or test labels.
p = np.full((n, 2), 0.5)
q, r1, r2 = p.copy(), p.copy(), p.copy()
ids = list(job.requested)
q[ids], r1[ids], r2[ids] = [0.65, 0.35], [0.7, 0.3], [0.6, 0.4]
scores = score_candidate(p, q, r1, r2, requested=ids, train_ids=train, test_ids=test)
assert np.isclose(scores["cos_S"], 1.0)
assert scores["floor_fraction"] == 0
```

The score can be high even when the driver injected a wrong set. This toy example supplies arbitrary predictions. No score proves which nodes the updater saw.

### Driver contract

- Use one `draw_request` per independent job. The default size is `n_nodes // 10`. Supply `size=` for other positive sizes. To reuse known IDs, initialize `Request(tuple(S), tuple(U))` with ordered disjoint training lists.
- Reuse the same job for fractions 0, 0.25, 0.5, 0.75 and 1. The rounded number of replacements is `floor(rho*m+0.5)`. At small sizes this can produce duplicates. Record the realized count and skip duplicate levels when defining wrong examples. Classify by the executed IDs.
- The boolean loss mask retains labeled training nodes. The arc mask retains directed edges unless either endpoint was removed. Keep all feature rows and node IDs. Pass `edges=False` for supervision-only removal, `supervision=False` for edge-only removal, or both flags false for neither intervention. Configure any self-loop insertion in your model explicitly.
- For a matched pair, hold the base checkpoint, reference retrains, request, seed, split and scoring code fixed. Train the two references independently for the requested deletion S. Keep IDs, class order and the original inference graph aligned across base, candidate and both references.
- Supply dense probability arrays of shape `(n_nodes, n_classes)`. Missing predictions must be reported as unavailable. The API rejects invalid probability rows. Never pad unavailable rows to reveal the edit. Keep the driver and scorer separated in any external system. This API does not isolate untrusted code.

### Scoring contract

- `score_candidate` computes the 13 original rules for a single candidate. It needs both probe sets for the complete panel. TC alone needs the requested nodes. `cos_S` averages cosines after averaging the two reference posteriors. `drift` averages the per-node Euclidean changes on S. Both `*_diff` scores subtract the average on training nodes outside S.
- `gap_near` is the negative absolute difference between the node AUROC and 0.5. Its negative probes are the first |S| sorted test IDs. When comparing two such scores, the paper calls a wrong-minus-correct gain over 1e-12 a reversal. This tolerance is separate from the exact half-tie rule in AUROC.
- Scores beginning with `l1_`, `sq_`, `js_` and `disagree_` negate the mean distance to the two references. Distances use sums over classes for L1 and squared Euclidean distance, natural logarithms with a ratio stabilizer of 1e-30 for Jensen–Shannon divergence, and argmax disagreement for the discrete rule. Suffixes identify requested or test nodes.
- Eight `centered_` scores subtract the base score using the same probes and references. These are exploratory extensions. `floor_fraction` is a diagnostic fraction of requested nodes with norm product strictly below 1e-12. It requires posterior access. A scalar archived cosine alone cannot recover it.
- Arithmetic here uses NumPy float64. The predictions, inference conditions, node ordering and numerical precision of a new updater remain the caller's responsibility. Do not rely on exact equality to archived training-time results for a new implementation.

## Aggregation after scoring

```python
from graphaudit import DriftGate, cutoff, graph_macro, offset_bounds, outcomes, rankings

a, b = [0.6, 0.9, 0.8], [0.4, 0.7, 0.9]
result = rankings(a, b)
assert abs(result["auc"] - (result["within"] + 2 * result["across"]) / 3) < 1e-12
print(offset_bounds(a, b))
print(graph_macro([result, rankings([0.8, 0.9], [0.5, 0.4])]))

# Toy calibration values. Replace with held-out correct outputs on the same graph.
t = cutoff([0.1, 0.3, 0.5, 0.6], order=2)
gate = DriftGate.fit([0.1, 0.3, 0.5, 0.6], [0.04, 0.05, 0.02, 0.1], order=2)
passed = gate.accepts(a, [0.06, 0.1, 0.05])
substitute_passed = gate.accepts(b, [0, 0.07, 0.2])
print(outcomes(passed, substitute_passed))
```

- Compute each graph separately. Align vectors by request. A score tie gets half credit. Use `graph_macro` on rate dictionaries only. Sum raw counts separately.
- `offset_bounds` returns the sharp universal bound on absolute AUROC change and the sample-specific outer interval after subtracting a shared scalar from both outputs of each request. The endpoints of the latter need not be attainable. A new rule changing paired margins falls outside that bound.
- Fit each rule on 20 held-out correct jobs per graph and updater. Order 2 is the primary cutoff. Equality passes. Reuse the same thresholds across substitution levels. A drift gate requires both tests to pass. Under exchangeability, one fixed criterion has marginal false rejection at most 2/21, and the two-gate union bound is 4/21. Order 1 gives 2/21 for the two-gate bound. No such bound controls false acceptance or guarantees conditional performance after calibration.
- A small drift can occur on legitimate updates. The archived dual-gate results concern FT20. GIF-R has no calibrated thresholds here. Record numerical precision, norm-product floor fraction, graph view and per-updater calibration in any new analysis.

The included driver supplies deterministic scoring and evaluation given its inputs. It does not fit models, recover missing predictions, certify deletion compliance or authorize access to any original data.

## Submit a new scalar rule from a CSV

This local benchmark accepts a single high-is-better score per candidate on the full-substitution, fixed-input FT20 panel. It reads 300 candidates across Cora, CiteSeer and Photo. Each graph has 20 correct calibration jobs plus 40 pairs of test returns. The demo reproduces the post hoc centered squared distance on requested nodes.

```bash
python -m graphaudit.submit --demo
python -m graphaudit.submit --export-features candidates.csv
```

The export creates a new file and refuses to overwrite an existing file. The 300 rows include an opaque join key, the 13 archived candidate scores, and eight base distance scores prefixed by `base_`. The driver retains the graph, request, role and execution assignments. It joins them only after the scores are returned. These deterministic IDs are for alignment. The source archive is public, so they cannot enforce a blind test or provide privacy.

Here is a complete scoring example. Replace the expression for `value` with your own function of one candidate. Keep the ID out of the score and process each row independently.

```bash
python - <<'PY'
import csv

with open("candidates.csv", newline="") as src, open("my_scores.csv", "x", newline="") as dst:
    writer = csv.writer(dst)
    writer.writerow(["candidate_id", "score"])
    for row in csv.DictReader(src):
        value = float(row["sq_S"]) - float(row["base_sq_S"])
        writer.writerow([row["candidate_id"], value])
PY
python -m graphaudit.submit my_scores.csv
```

The submission header must be exactly `candidate_id,score`. Provide a finite numeric score for each ID, in any order, with no extra columns. The driver rejects unknown, missing or duplicate IDs. Use `--scores /path/to/scores.csv` to select a matching copy of the source archive for any of the three commands. The example matches `--demo` with AUROC 0.8314583, paired win rate 0.85, 40 false accepts, seven false rejects and 74 correct-only passes. The driver calibrates a separate cutoff on each graph from the second-smallest correct calibration score. The returned JSON separates graph means of rates, summed test counts and graph-specific diagnostics.

These scalar features support functions of the saved summaries only. A rule requiring new node-level probabilities or an alternative updater must use independently obtained predictions and the candidate API above. Reusing this public panel for rule selection makes the result exploratory.
