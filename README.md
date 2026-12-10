# Fraud Detection System — PostgreSQL + Python + Machine Learning

An end-to-end fraud detection pipeline built on 283,726 real card transactions:
rule-based detection, machine learning, cost-sensitive optimisation and explainability.
Every decision is priced in euros rather than argued in F1 points, and every test-set
figure carries a confidence interval.

**[→ Read the findings](FINDINGS.md)**

---

## The Problem

Fraud detection is a cost-optimisation problem disguised as a classification problem.
Catching more fraud is trivial: flag everything. The hard part is catching fraud
without burying an operations team in false positives.

Most treatments stop at "the model scores 0.95 ROC-AUC." This project asks the questions
that come after. *What does a missed fraud actually cost? What does a false alarm cost?
Which threshold follows from that? Does any of it survive contact with time, and with an
honest evaluation?*

| Stage | Notebook | What it adds |
|---|---|---|
| 0 | EDA | Data quality (1,081 duplicates), imbalance, feature separation |
| 1 | Rule-based detection | Fast, explainable, auditable, and measured standalone |
| 2 | Machine learning | Patterns nobody wrote down; why ROC-AUC misleads |
| 3 | Automated reporting | Period reports and flag-rate alerts in PostgreSQL |
| 4 | Cost optimisation | Replaces F1 with expected cost in euros |
| 5 | Temporal validation | Time-ordered evaluation; deployment and walk-forward simulation |
| 6 | Rule optimisation | Prices each rule; selects on marginal value |
| 7 | Explainability | Makes the model as reviewable as the rules |

---

## Headline Results

Test split: 56,746 transactions, 95 frauds. Thresholds and rule cutoffs were chosen on
training data only.

| Approach | Flagged | Fraud caught | Cost, € [95% CI] |
|---|---|---|---|
| Do nothing | 0 | 0% | 14,766 |
| Original three rules | **100%** | 100% | **170,238** |
| Cost-tuned rule (`V10 < −2.75 OR V4 > 4.75`) | 371 | 75% | 4,454 [1,967 – 7,783] |
| Model at default threshold 0.50 | 67 | 69% | 6,337 [2,262 – 11,547] |
| **Model at cost-optimal threshold 0.065** | **95** | **81%** | **4,071 [1,410 – 7,590]** |

![Rules vs model, priced identically on the test split](docs/img/rules_vs_model_cost.png)

Four findings worth the click:

- **A naive rule system cost 11× more than switching it off.** The velocity rule flags
  every transaction at a lift of exactly 1.0. With no customer identifier, "velocity"
  measures the clock, not a customer.
- **ROC-AUC ranks the models backwards.** Logistic Regression scores the higher ROC-AUC
  (0.965 vs 0.930). The Random Forest has the higher PR-AUC (0.812 vs 0.675) and far better
  precision at every recall up to 80%.
- **A well-tuned rule is a strong baseline.** At €3 per review, the model's saving over the
  cost-tuned rule is €384, with an interval spanning zero. Its decisive advantage is the
  queue: a quarter of the reviews at four times the precision. At €8+ per review it saves
  €1,700+.
- **The threshold must be tuned on held-out data.** Tuned on in-sample scores, it looked like
  it "drifted" and cost 78% above optimal (an earlier claim of this project, now
  corrected). Tuned on a validation period, it matched the hindsight optimum on the main
  cut and landed 13–43% above it across walk-forward folds.

---

## Dataset

**[Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)**

- 284,807 transactions from European cardholders over 48 hours (September 2013)
- **1,081 exact duplicate rows removed** (19 of them fraud). Left in, a shuffled split puts
  copies of the same transaction in both train and test.
- After de-duplication: 283,726 transactions, 473 frauds (**0.167%**, about 599:1)
- Features: `Time`, `V1–V28` (PCA-anonymised), `Amount`, `Class`. `Time` is not used as a
  model feature: it only says *when* within these 48 hours a row sits.

> Not included in the repo. `kagglehub` downloads it automatically on first run.

---

## Key Results

### Rule-based layer (full dataset, each rule standalone)

| Rule | Flagged | Caught | Precision | Recall | Lift vs 0.167% base |
|---|---|---|---|---|---|
| Anomalous features (`V14 < -5 OR V4 > 5 OR V12 < -5`) | 1,037 | 340 | **32.8%** | **71.9%** | **197×** |
| High value (`Amount > €365`, 95th pct) | 14,187 | 42 | 0.30% | 8.9% | 1.8× |
| Velocity (another transaction within 60s) | 283,726 | 473 | 0.17% | 100% | 1.0× |

V14, V4 and V12 are the three features that best separate fraud on their own (notebook 00).
Re-tuned against cost on the training split, with conditions selected on *marginal* value,
the rule becomes `V10 < −2.75 OR V4 > 4.75`. All seven candidate conditions were profitable
on their own, but only two earned a place.

### Machine learning layer (test split, threshold 0.5)

| Model | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Logistic Regression (balanced) | 0.056 | 0.874 | **0.965** | 0.675 |
| Random Forest (balanced) | **0.985** | 0.695 | 0.930 | **0.812** |
| Random Forest @ 0.285 (F1-optimal, chosen out-of-fold) | 0.933 [0.873–0.986] | 0.737 [0.642–0.821] | | |

Precision at 0.5 flatters the forest unfairly: `class_weight='balanced'` inflates Logistic
Regression's scores, so 0.5 is a much lower bar for it. The threshold-free comparison is the
honest one, and there ROC-AUC and PR-AUC disagree. With roughly 600 legitimate transactions
per fraud, ROC-AUC's false-positive-rate axis barely moves when hundreds of false alarms are
added. PR-AUC charges for every one of them, so it ranks the models the way an analyst
would experience them.

![ROC and precision-recall curves](docs/img/roc_pr_curves.png)

**Gradient boosting doesn't change the picture.** LightGBM edges the forest on PR-AUC
(0.819 vs 0.812) but costs €77 more at its own cost-optimal threshold, range [41, 115].
That is real but negligible, so the forest stays.

**The forest's scores are not probabilities.** It overstates risk at low scores and
understates it in the middle. Isotonic calibration fixes that without changing the ranking,
so calibrated scores are what an analyst should see.

*Reproduce: `scripts/run_all.sh`. Full evaluation in `02-machine-learning.ipynb`.*

---

## How the evaluation is kept honest

- **De-duplicated before splitting**, so no transaction appears in both train and test.
- **Thresholds and rule cutoffs are chosen on training data only**: out-of-fold
  predictions, or a validation period for the time-ordered split. The test set is used once.
- **No preprocessing leakage.** The scaler sits inside the Logistic Regression pipeline.
- **Choose for euros, not F1.** Cost-optimal and F1-optimal thresholds differ, as the cost
  curve shows:

  ![Expected cost against threshold](docs/img/cost_curve.png)
- **Time-ordered checks.** Walk-forward folds show how much a threshold chosen on the past
  is worth on the future:

  ![Walk-forward deployment simulation](docs/img/walk_forward.png)
- **Uncertainty is reported.** Stratified bootstrap intervals cover every test-set cost and
  rate, and paired bootstraps cover the differences between strategies.
- **Earlier claims that didn't survive these checks are corrected in the open**
  (see [FINDINGS §6](FINDINGS.md#6-generalising-across-time--and-correcting-an-earlier-claim)).

---

## Project Structure

```
cost-sensitive-fraud-detection/
├── 00-eda.ipynb                  # Data quality, imbalance, feature separation
├── 01-stored-procedure.ipynb     # Rules in PostgreSQL; standalone measurement; stored procedure
├── 02-machine-learning.ipynb     # LR vs RF; ROC-AUC vs PR-AUC; out-of-fold threshold; calibration
├── 03-automated-reports.ipynb    # Sargable self-join; period reports; flag-rate alerts
├── 04-cost-optimisation.ipynb    # Expected-cost thresholds, sensitivity, alert budget, LightGBM
├── 05-temporal-validation.ipynb  # Time-ordered split; deployment + walk-forward simulation
├── 06-rule-optimisation.ipynb    # Rules priced in euros; greedy marginal selection; rules vs model
├── 07-explainability.ipynb       # SHAP; consistency with EDA; analyst-facing alert queue
├── src/fraud/                    # Shared code: data, splits, costs, rules, models, evaluation, db
├── tests/                        # pytest suite for src/fraud (synthetic data, no download needed)
├── scripts/run_all.sh            # Execute every notebook in order
├── docs/img/                     # Key charts embedded in this README
├── FINDINGS.md                   # Stakeholder-facing summary, no code
├── requirements.txt              # Exact versions the committed outputs were produced with
├── pyproject.toml                # Package, pytest and ruff config
├── .env.example                  # Database settings template
└── .github/workflows/ci.yml      # Lint + tests on every push / PR
```

The notebooks are the narrative. `src/fraud` is the single implementation of everything they
share: the cost model, splits, rules, out-of-fold scoring, bootstrap intervals and the
database connection.

---

## Setup

### Prerequisites
- Python 3.12 (tested)
- PostgreSQL 14+ (notebooks 01, 03 and 06; the others can run without it)
- A free Kaggle account

### 1. Kaggle credentials

```bash
# kaggle.com → profile → Settings → API → Create New Token
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
```

### 2. Environment

```bash
git clone https://github.com/guiarpi/cost-sensitive-fraud-detection.git
cd cost-sensitive-fraud-detection
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Database

```bash
psql -U postgres -c "CREATE DATABASE fraud_detection;"
cp .env.example .env      # then set DB_PASS (and anything else that differs)
```

Credentials are read from `.env` by `fraud.db.get_engine()`. No notebook contains a
connection string.

### 4. Run

```bash
scripts/run_all.sh                 # all notebooks, in order (needs PostgreSQL)
SKIP_DB=1 scripts/run_all.sh       # only 00, 02, 04, 05, 07 — no database required
pip install pytest ruff && pytest -q && ruff check   # tests and lint
```

Order matters for the database notebooks: `01` creates the tables, `02` writes
`ml_predictions`, and `03` and `06` read them. `04`, `05` and `07` are self-contained.

---

## Skills Demonstrated

| Area | Specifics |
|---|---|
| **SQL** | Stored procedures, self-joins, CTEs, indexing, sargability (timed: three orders of magnitude on a slice), idempotent alerting |
| **Python** | pandas, scikit-learn, LightGBM, SHAP, SQLAlchemy, a tested shared package, CI |
| **Machine Learning** | Imbalance, PR-AUC vs ROC-AUC, out-of-fold threshold selection, calibration, cost-sensitive evaluation, explainability |
| **Evaluation** | Leakage control (duplicates, preprocessing, threshold), temporal and walk-forward validation, bootstrap intervals |
| **Data Analysis** | EDA, expected-value modelling, sensitivity analysis, capacity planning |
| **Judgement** | Negative results reported; assumptions stated; own earlier errors found and corrected |

---

## What I'd Do Next

Ordered by expected value:

- **Measure the real analyst review cost.** It decides between model and rule: close at
  €3, while the model saves €1,700+ at €8 or more.
- **Scheduled threshold recalibration on enough data.** Use longer or smoothed validation
  windows; walk-forward shows single windows are noisy.
- **Second-order costs**: churn from false declines, chargeback fees. All raise the cost
  of a false positive.
- **Serve calibrated scores** in the alert queue (the calibration exists in notebook 02;
  it isn't wired into `ml_predictions` yet).
- **Orchestration (Airflow/Dagster)** to replace cron, with dependency management, retries
  and visibility.

---

## Related Projects

- [Olist Data Platform](https://github.com/guiarpi/olist-data-platform) — ELT pipeline + dbt data modelling with DuckDB
- [Customer Churn Prediction](https://github.com/guiarpi/customer-churn-prediction) — similar ML pipeline applied to retention modelling
- [Data Quality AI Framework](https://github.com/guiarpi/data-quality-ai-framework) — anomaly detection with LLM-based reasoning layer

---

*Built as part of a data analytics portfolio. Dataset: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).*
