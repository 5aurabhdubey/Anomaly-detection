# Anomaly Detection Service

A FastAPI service that fits an unsupervised anomaly detector on a numeric
dataset and exposes per-record anomaly flags/scores through an API, plus an
endpoint to score a single new record against a previously fitted model.

## TL;DR

- **Dataset:** [NAB (Numenta Anomaly Benchmark)](https://github.com/numenta/NAB) —
  three `realAWSCloudwatch` series (`ec2_cpu_utilization_24ae8d`,
  `ec2_cpu_utilization_53ea38`, `ec2_network_in_257a54`), included in `data/`
  along with NAB's labeled anomaly windows (`combined_windows.json`).
- **Model:** IsolationForest over an engineered feature matrix (rolling
  mean/std, first difference, robust rolling z-score, cyclical time
  features), plus a simple robust-z baseline reported alongside it.
- **API:** FastAPI, 4 endpoints (`/detect`, `/detect/upload`, `/score`,
  `/models/{id}`), see [API](#api) below.
- **Evaluation:** `scripts/evaluate.py` checks model output against NAB's
  ground truth. The model detects **5/5** labeled anomaly windows across the
  three files (it never misses an actual incident), though point-level
  precision is modest — see [Evaluation results](#evaluation-results) for
  why, and what I'd do about it with more time.
- **A synthetic-data generator is also included** (`scripts/generate_synthetic_data.py`)
  as a bonus, even though NAB was the primary choice — see
  [Why NAB instead of synthetic data](#why-nab-instead-of-synthetic-data).

## Quickstart

```bash
pip install -r requirements.txt

# run the API
uvicorn app.main:app --reload
# -> http://127.0.0.1:8000/docs for interactive Swagger UI

# run the test suite
pytest tests/ -v

# evaluate against NAB ground truth
python scripts/evaluate.py --all

# regenerate the detection plots in scripts/plots/
python scripts/plot_detection.py --all

# (optional) regenerate the synthetic dataset
python scripts/generate_synthetic_data.py
```

## Problem framing

"Anomalous" is ambiguous until you pick a definition, so I made these
decisions explicit up front:

1. **Unsupervised, not supervised.** The brief says the service should work
   on "a numeric dataset" without assuming labels exist. NAB *does* ship
   labels, but I only use them for **evaluation**, never for training — the
   model itself sees only raw values. This also means the same code path
   works for the synthetic / "any server metrics" option with zero changes.
2. **Both point and contextual anomalies matter.** A CPU reading of 95% is
   not unusual in absolute terms for some machines, but a sudden jump from a
   stable 13% baseline is. I treat both as legitimate anomaly types and
   engineer features for each (see [Feature engineering](#feature-engineering)).
3. **Works for single series or multivariate tabular data.** NAB's CSVs are
   one numeric column (`value`) + `timestamp`. The synthetic generator
   produces three correlated columns (`cpu_pct`, `mem_pct`, `latency_ms`).
   The API auto-detects all numeric columns (or accepts an explicit list via
   `value_cols`), and rolling/z-score features are computed per-column, so
   one code path handles both cases — verified by tests for each.

## Feature engineering

For each numeric column, every row gets:

| Feature | Why |
|---|---|
| `value` | Raw point-anomaly signal. |
| `rolling_mean`, `rolling_std` (window, causal) | Local context — lets the model judge a value relative to its recent neighborhood, not just the global distribution. |
| `diff` (first difference) | Catches sudden jumps directly, independent of the rolling stats. |
| `robust_z` = `|value - rolling_median| / (1.4826 * rolling_MAD)` | A **median/MAD**-based z-score instead of mean/std, because mean/std are themselves dragged around by the very anomalies we're trying to detect (a single 100x spike inflates `rolling_std` and can hide itself). MAD is robust to that. |
| `hour_sin/cos`, `dow_sin/cos` (only if `timestamp` present) | Cyclical encoding of time-of-day / day-of-week, so "high CPU at 2pm on a weekday" and "high CPU at 2am" aren't treated identically if the data has daily seasonality. |

All rolling computations are **strictly causal** (no look-ahead): row *i*'s
features only use rows ≤ *i*. This matters because the service is meant to
also score *new, incoming* records one at a time (`/score`), and a model
trained with look-ahead features would behave inconsistently between batch
and streaming use — this is covered by a regression test
(`test_engineer_features_no_lookahead`).

**Edge case I found and fixed while testing:** when a window is locally flat
(e.g. CPU sitting at a constant 13% for an hour — very common in real
metrics), `rolling_MAD` is exactly 0. Naively, dividing by zero (or filling
the resulting `NaN` with `0`) makes any spike off that flat baseline score
as "perfectly normal" — which is exactly backwards, since a flat baseline
makes a spike *more* surprising, not less. I floor the MAD at 1% of the
local rolling mean (with a tiny absolute floor for series whose mean is
itself ~0) so a genuine deviation from a flat window still produces a large,
finite z-score. There's a dedicated regression test for this
(`test_robust_zscore_flags_catches_spike_off_flat_baseline`).

## Model choice: IsolationForest + a robust-z baseline

**Primary: IsolationForest**, fit on the engineered feature matrix (after
`StandardScaler`).

Why IsolationForest over alternatives I considered:

- **vs. a single global z-score / 3-sigma rule:** too simplistic on its own
  — it can't express "this looks fine for the whole series but is unusual
  given the last hour," and breaks down on non-Gaussian or multimodal data
  (e.g. a metric that legitimately has two stable regimes, like business
  hours vs. overnight). I do still report this as a `baseline_*` field
  precisely because it's cheap and interpretable, just not sufficient alone.
- **vs. a local outlier method (e.g. LOF):** LOF is also a reasonable
  choice and conceptually similar, but doesn't give as natural a path to
  scoring a *single new point* cheaply — LOF's notion of "local density"
  is awkward to extend to one new point without re-running over a
  neighborhood. IsolationForest's trees, once built, score a new point in
  O(log n) with no further reference to the training set, which maps
  directly onto the assignment's "score a single new record" requirement.
- **vs. an autoencoder / reconstruction-error approach:** would likely do
  *better* on larger, more complex multivariate data, but is overkill for a
  one-week take-home and harder to explain/defend quickly — and with only
  ~4,000 rows per series, a tree ensemble is a more appropriate amount of
  model for the amount of data.
- **Why IsolationForest specifically, not just "some tree ensemble":** it's
  unsupervised by construction (isolates points via random recursive
  partitioning rather than needing a target), handles multivariate input
  natively, needs no distributional assumptions, and exposes a continuous
  anomaly score (path length to isolation) rather than just a binary label
  — all of which line up with what the assignment is asking for.

**Score normalization:** IsolationForest's raw score is min-max normalized
against the *training* score distribution to land roughly in `[0, 1]`
(0 = as normal as the most normal training point, 1 = as anomalous as the
most anomalous training point). Scores above 1 are possible and intentional
— they mean "more extreme than anything seen during training," which is
useful information, not a bug.

**Threshold:** set at the `1 - contamination` quantile of training scores,
matching sklearn's own `contamination` semantics, so a user who says
"I expect about 5% of this data to be anomalous" gets a threshold consistent
with that statement.

## Trade-offs and limitations (honest assessment)

- **Refit-per-request, no persistence.** `/detect` fits a fresh model and
  caches it in an in-memory dict keyed by `model_id`. This is appropriate
  for the assignment's scope but wouldn't survive a process restart or scale
  across multiple API instances. A real deployment would persist the
  fitted model (pickle to S3 / a model registry) and probably separate
  "train" and "serve" into different endpoints/services entirely.
- **No retraining/drift handling.** `/score` extends the *trailing window*
  of history so a single new point still gets meaningful rolling features,
  but the IsolationForest itself is never updated. Over time, as the data
  distribution drifts, the model would need periodic retraining — out of
  scope here but worth flagging as a real production concern.
- **Contamination is a hyperparameter the caller must guess.** This is a
  fundamental limitation of unsupervised anomaly detection without any
  labels: there's no objective way to pick "what % of this data is
  anomalous" without some ground truth. I expose it as a tunable parameter
  with a sensible default (5%) rather than hiding the assumption.
- **Point-level NAB precision is modest (see below) — recurring benign
  spikes look identical to genuine incidents** without longer historical
  context or domain rules (e.g. "this CPU spike happens every day at backup
  time, so it's expected"). A real system would likely add a longer-history
  seasonal baseline (e.g. compare against the same time-of-day over the
  past N days) to suppress these.

## Evaluation results

`scripts/evaluate.py` compares model output against NAB's labeled anomaly
windows. I report two views, because they tell different stories:

- **Point-level precision/recall:** treats every individual flagged row as a
  prediction and every row inside a labeled window as ground truth. Strict,
  but penalizes the model for flagging genuine local spikes that simply
  happen to fall outside NAB's (often hours-wide) labeled window.
- **Window-level recall:** "did we flag *at least one* point inside each
  labeled window?" — closer to what actually matters operationally (did we
  catch the incident at all), and closer in spirit to NAB's own official
  scoring (which uses a time-decayed reward function I did not reimplement
  here — noted as a simplification, not the official NAB metric).

```
=== ec2_cpu_utilization_24ae8d.csv ===
point-level   precision=0.158  recall=0.080  f1=0.106
window-level  detected 2/2 labeled anomaly windows

=== ec2_cpu_utilization_53ea38.csv ===
point-level   precision=0.332  recall=0.167  f1=0.222
window-level  detected 2/2 labeled anomaly windows

=== ec2_network_in_257a54.csv ===
point-level   precision=0.208  recall=0.104  f1=0.139
window-level  detected 1/1 labeled anomaly windows

Summary: 5/5 labeled anomaly windows detected across all three files.
```

**Why point-precision looks low despite 5/5 window detection:** see
`scripts/plots/ec2_cpu_utilization_24ae8d.png`. The series has frequent
*recurring* CPU spikes that are a normal pattern for this particular
instance (visible throughout the whole plot), and the model — correctly,
given no other information — flags all of them as locally unusual. Only two
of these spikes fall inside NAB's specific labeled incident windows, so most
flagged points count as point-level "false positives" even though the model
behaved exactly as a contextual/local-anomaly detector should. This is a
genuine limitation (see [Trade-offs](#trade-offs-and-limitations-honest-assessment)),
not a bug — and it's the kind of thing I'd want to discuss further: is
"flags every spike of this shape" actually the wrong behavior, or is NAB's
labeling just narrower than what a real on-call engineer would want flagged?

## Why NAB instead of synthetic data

I chose NAB because it's the harder, more honest test: real metrics are
noisy, sometimes locally flat, sometimes have organic-looking recurring
spikes that aren't anomalies — exactly the conditions that expose a model's
actual weaknesses (like the MAD=0 edge case described above) rather than
weaknesses a synthetic generator might never produce. It also comes with
genuine ground truth, so I can report real precision/recall numbers instead
of just asserting the model "looks reasonable."

I still built `scripts/generate_synthetic_data.py` (multivariate: CPU%,
memory%, latency, with a CPU spike, a gradual memory-leak ramp, a
latency-only contextual anomaly that's decoupled from CPU, and a few
scattered point outliers) so the same API can be exercised against
multivariate tabular data too — this is checked by
`test_multivariate_tabular_request_without_timestamp` in the test suite.
Run `python scripts/generate_synthetic_data.py` to regenerate it
deterministically (seeded).

## API

Interactive docs at `/docs` (Swagger) once the server is running. Summary:

### `POST /detect`
JSON body: `{"records": [...], "value_cols": null, "contamination": 0.05, "rolling_window": 12}`.
`records` is a list of flat dicts (same shape as one row of a CSV — include
a `timestamp` field if your data is time-ordered). Fits a model on the data
and returns per-record results plus a `model_id` for later use with
`/score`.

### `POST /detect/upload`
Same as above, but the dataset is a CSV file upload (`multipart/form-data`),
for the "file upload" half of the assignment's requirement. Query params
mirror the JSON body's optional fields.

### `POST /score`
`{"model_id": "...", "record": {"timestamp": "...", "value": 12.3}}` — scores
one new record against a previously fitted model, extending that model's
trailing history so rolling features stay meaningful.

### `GET /models/{model_id}`
Returns the fitted model's metadata (contamination, rolling_window, columns
used, threshold, training set size) — useful for debugging/auditing which
model a given `model_id` actually refers to.

Full request/response validation (types, required fields, sane ranges for
`contamination`/`rolling_window`) is enforced via Pydantic — see
`app/schemas.py`. Bad input (unknown columns, non-numeric data, too few
records, unknown `model_id`) returns a clear 4xx with an explanatory message
rather than a 500 — covered in `tests/test_api.py`.

## Project structure

```
app/
  detector.py   - AnomalyDetector: fit / score_batch / score_single
  features.py   - feature engineering (rolling stats, robust z-score)
  schemas.py    - Pydantic request/response models
  store.py      - in-memory model_id -> fitted detector cache
  main.py       - FastAPI app and endpoints
data/
  *.csv                  - NAB series used for evaluation
  combined_windows.json  - NAB's ground-truth labeled anomaly windows
  synthetic_metrics.csv  - generated by scripts/generate_synthetic_data.py
scripts/
  evaluate.py                 - precision/recall/F1 vs. NAB ground truth
  plot_detection.py           - visualize flags vs. labeled windows
  generate_synthetic_data.py  - reproducible synthetic dataset generator
tests/
  test_features.py  - feature engineering unit tests (incl. the MAD=0 fix)
  test_detector.py  - AnomalyDetector unit tests (fit/score/edge cases)
  test_api.py       - FastAPI integration tests (all endpoints, error paths)
```

## Tests

```bash
pytest tests/ -v
```

28 tests covering: feature engineering correctness and causality
(no-look-ahead), the MAD=0 edge case regression, detector fit/score
consistency, single-record scoring against extreme vs. typical values, all
four API endpoints' happy paths, and validation error paths (bad
contamination, unknown columns, non-numeric data, missing fields, unknown
`model_id`, too-few-records).

## If I had another week

- Reimplement NAB's actual scoring profile (time-decayed window reward) for
  an apples-to-apples comparison with published NAB results.
- Add a longer-horizon seasonal baseline (e.g. "compare to the same hour
  over the past 7 days") to cut down on recurring-but-benign-spike false
  positives.
- Persist fitted models (pickle to disk/S3) instead of an in-memory dict, and
  add a `/retrain` endpoint.
- Add an ensemble/agreement view in the response (e.g. flag confidence
  weighted by IsolationForest + robust-z agreement), rather than reporting
  them as two separate fields and leaving the synthesis to the caller.
