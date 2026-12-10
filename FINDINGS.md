# Fraud Detection — Findings

> Analysis of 283,726 card transactions (473 confirmed frauds, 0.167%), after removing
> 1,081 exact duplicate rows from the original 284,807.
> Every figure comes from an executed notebook. Every assumption is stated. Test-set
> figures carry a 95% bootstrap interval, because the test set holds only 95 frauds.

---

## Summary for a decision-maker

A naive rule-based fraud system cost **over 11× more than switching it off entirely** (14× on the full dataset). Rebuilt
around expected cost, it flags under 1% of traffic. A cost-tuned rule and a cost-tuned
model then land within noise of each other in euros. The model's clear advantage is the
review queue: **a quarter of the reviews at four times the precision**.

| Approach (test split: 56,746 transactions, 95 frauds) | Flagged | Fraud caught | Cost, € [95% CI] |
|---|---|---|---|
| Do nothing | 0 | 0% | 14,766 [9,097 – 21,578] |
| Original three rules | 100% | 100% | **170,238** |
| Original anomaly rule (±5 cutoffs) | 192 | 68% | 7,616 [3,783 – 12,895] |
| Cost-tuned rule (`V10 < −2.75 OR V4 > 4.75`) | 371 | 75% | 4,454 [1,967 – 7,783] |
| Model, default threshold 0.50 | 67 | 69% | 6,337 [2,262 – 11,547] |
| **Model, cost-optimal threshold 0.065** | **95** | **81%** | **4,071 [1,410 – 7,590]** |

Thresholds and rule cutoffs were all chosen on the training split. The test split was
used once, to produce this table.

---

## 1. The original rule system cost more than it saved

Each rule measured on its own, across the full dataset:

| Rule | Flagged | Precision | Lift over base rate | Net value vs doing nothing |
|---|---|---|---|---|
| Anomalous features (V14/V4/V12) | 1,037 | 32.8% | 197× | **+€31,889** |
| High value (> 95th pct) | 14,187 | 0.30% | 1.8× | −€8,282 |
| Velocity (60s window) | 283,726 | 0.17% | **1.00×** | **−€792,587** |

The velocity rule flagged **every transaction**, at exactly the base fraud rate, so it
carried no information. The cause is structural. A velocity check asks whether a
*specific customer* is transacting unusually often, but this dataset has no customer
identifier. The rule therefore collapses into "did anyone transact within 60 seconds?",
and at ~1.6 transactions per second the answer is always yes. Every window from 1 to 300
seconds gives a lift of 0.92–1.00. **Retired**, and the condition for reinstating it is
documented in the stored procedure.

## 2. The typical fraud is tiny

| | Value |
|---|---|
| Median fraud | **€9.82** (legitimate: €22.00) |
| Mean fraud | €123.87 |
| Largest fraud | €2,125.87 |
| Share of test-set fraud value in its 10 largest cases | 62.8% |

High-confidence alerts are dominated by €1-scale transactions, which is consistent with
**card testing**. That explains why the high-value rule fails, and it is why the cost model
weights each missed fraud by its *own* amount rather than by an average.

## 3. Rules must be chosen on marginal value, not standalone value

Seven candidate conditions were each tuned on the training split: the three original
anomaly features, the next three from the EDA ranking (V11, V10, V3), and high value.
**All seven were profitable on their own; greedy forward selection kept two.** For
example, V14 is the single strongest feature, yet adding it after V10 and V4 *raised*
training cost by €1,274. Once other conditions already catch its frauds, what it adds is
mostly extra reviews.

## 4. Optimising for cost, not F1

At a €3 review cost and a mean fraud of €116, a missed fraud costs about **39× a false
alarm**. F1 treats the two as equal.

| Threshold (chosen on out-of-fold training scores) | Caught / 95 | Test cost, € [95% CI] |
|---|---|---|
| 0.50 — default | 66 | 6,337 [2,262 – 11,547] |
| 0.285 — maximises F1 | 70 | 6,086 [2,117 – 11,241] |
| **0.065 — minimises cost** | **77** | **4,071 [1,410 – 7,590]** |
| 0.185 — hindsight optimum on test (not achievable) | 75 | 4,035 |

The threshold chosen on training data lands **within 1% of the hindsight optimum**. The
saving against the default is €2,267, with an interval of [−38, 6,160]. That is
suggestive but not conclusive: a few large frauds dominate the loss on a 95-fraud test set.

*Assumption:* review cost is €3, the only invented figure. The test below re-chooses the
threshold for each review cost from €1 to €20. Holding the €3 threshold instead costs at
most **5.8%** more (at €20). The cost curve is flat near its minimum.

## 5. Review capacity is the more useful frame

Rank by score and review the top *k* (test split):

| Reviews | Fraud caught | Precision | Fraud value recovered |
|---|---|---|---|
| 25 | 26% | 100% | 7% |
| 50 | 52% | 98% | 21% |
| 75 | 74% | 93% | 60% |
| **100** | **82%** | **78%** | **74%** |
| 1,000 | 85% | 8% | 74% |

**80% of fraud is reached by reviewing 83 transactions, 0.15% of traffic.** Beyond about
100 reviews, returns collapse. 13 of the 95 test frauds score exactly 0, tied with 55,536
legitimate transactions. Reaching them by score would mean reviewing essentially
everything.

## 6. Generalising across time — and correcting an earlier claim

Evaluated in strict time order (train on the first 70% of the 48 hours, test on the
last 30%), the model's ranking quality holds. PR-AUC is 0.820 temporal vs 0.813
shuffled. The differences in precision and recall at 0.5 sit inside the bootstrap
intervals.

**Correction.** An earlier version of this analysis reported that the cost-optimal
threshold "drifted from 0.375 to 0.055", leaving a deployed system 78% above achievable
cost. That was a method error. The threshold had been tuned on the Random Forest's
*in-sample* training scores, which separate the classes perfectly (every fraud ≥ 0.51,
every legitimate ≤ 0.40), so any threshold in between looked optimal. Done properly, by
tuning on a held-out validation period from the past:

| Deployment simulation (future 30%, 107 frauds) | Threshold | Cost, € [95% CI] |
|---|---|---|
| Default 0.50 | 0.500 | 4,916 [2,055 – 8,705] |
| Tuned on in-sample scores (the error) | 0.520 | 4,913 |
| **Tuned on a validation period** | **0.035** | **2,766 [830 – 5,576]** |
| Hindsight optimum | 0.035 | 2,766 |

Across four walk-forward folds, the past-tuned threshold lands **13–43% above hindsight
(mean 26%)**. It beats the default in 3 of 4 folds. Threshold drift is real but noisy, not
catastrophic: each validation window holds only a few dozen frauds.

## 7. Feature evidence is consistent across methods

| Feature | EDA rank (univariate AUC) | SHAP rank (model) | In a rule |
|---|---|---|---|
| V14 | 1 | 1 | original |
| V12 | 2 | 2 | original |
| V4 | 3 | 3 | original + tuned |
| V10 | 5 | 4 | tuned |

Rank correlation between the EDA and SHAP orderings is 0.81, and the two top-6 lists match
exactly. This is **consistency, not independent confirmation**: both methods are computed
from the same transactions and labels.

## 8. A better learner and calibrated scores change little

- **LightGBM vs Random Forest** (each at its own out-of-fold cost-optimal threshold):
  PR-AUC 0.819 vs 0.812. LightGBM costs €4,148 vs €4,071, a paired difference of €77
  [41 – 115]. It is real but negligible, so the learner is not the bottleneck.
- **Calibration.** The forest's scores are miscalibrated in both directions: in the 0.01–0.05
  band they average ~1.3% while ~0.4% are fraud, and in the 0.2–0.5 band they average ~31%
  while over half are fraud. Isotonic calibration fixes this with almost no change to the ranking
  (PR-AUC 0.812 → 0.802; Brier 0.00048 → 0.00045). Raw scores drive decisions, and
  calibrated scores are what an analyst reads as a probability. Both are stored in
  `ml_predictions` (`fraud_probability`, `calibrated_probability`); on the stored rows the
  calibrated score averages 0.166% against a true fraud rate of 0.167%.

## 9. Data quality: duplicates

The raw file contains **1,081 exact duplicate rows (19 fraud)**. In a shuffled 80/20 split,
344 test rows have an identical copy in training, including 8 of the test frauds. All
figures above are computed after de-duplication.

---

## Limitations

- **Review cost is assumed**, not measured. It is sensitivity-tested, but it is still an input.
- **Small fraud counts.** The test split has 95 frauds; intervals are wide and a few large
  frauds dominate euro figures.
- **Second-order costs are ignored**: churn from false declines, chargeback fees,
  regulatory exposure. All of them raise the cost of a false positive.
- **Recovery is assumed perfect.** A flagged fraud is treated as fully prevented.
- **No customer identifier**, so behavioural and velocity features are impossible.
- **Features are PCA-anonymised.** SHAP can say which latent signal fired, never what it means.
- **48 hours of data.** That is enough to show threshold noise, not to study long-run drift.

## Recommended next steps

1. **Measure the real review cost.** At €3 the model and the tuned rule are close in euros;
   at €8 or more the model saves €1,700+ on the test split. That one input decides between them.
2. **Recalibrate the threshold on a schedule, with enough data**, using a longer or
   smoothed validation window rather than chasing each window's noise.
3. **Obtain a customer identifier.** It unlocks behavioural features and makes velocity
   checks meaningful.
