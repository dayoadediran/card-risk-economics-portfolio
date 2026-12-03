# Card Risk Economics Portfolio

## Background
A credit card portfolio makes money on interchange fees and interest from good cardholders, and loses money when borrowers stop paying or when fraudsters hit an account. Running card risk well means making five connected decisions over an account's life: deciding who to approve at application, spotting fraud during live card swipes, watching early behavior for signs of trouble or **bust-out** (where an account builds trust, maxes out its credit limit, and walks away without paying), forecasting how many current accounts will slip into late payments (**roll rates**), and balancing losses against customer inconvenience.

## Objective
This repository works through five self-contained card and consumer-credit modules on large public datasets, tying every model to an explicit business decision and dollar outcome (**net value** = losses prevented minus review/challenge costs minus customer-attrition cost from false alarms) rather than stopping at a ranking score.

**Read this first.** This is a personal portfolio, not employer work. Where a dataset is synthetic or a label is a proxy, I say so in the module. Dollar costs and margins are my own labeled assumptions, so trust model rankings and tradeoffs more than absolute dollar amounts. I report mixed and negative results as they came out.

| # | Module | Facet of card risk | Methods | Data |
|---|---|---|---|---|
| 1 | `m1_roll_rates` | Delinquency roll rates, forecasting, balance at risk | Markov chains (stale, walk-forward, segmented) vs direct XGBoost | Home Credit card balances, 3.84M monthly rows, 104k cards (real) |
| 2 | `m2_scorecard` | Underwriting, approval cutoff, profit | WoE and information value, logistic scorecard, reason codes, calibration, PSI, XGBoost challenger | Home Credit applications, 307k (real) |
| 3 | `m3_txn_fraud` | Real-time fraud decisioning (approve, step-up, decline) | Hand-written rules, Isolation Forest, XGBoost with velocity features, two-threshold policy | Sparkov card transactions, 1.85M (**synthetic**) |
| 4 | `m4_bust_out` | Early-warning and behavior archetypes | Transparent bust-out rule, K-means, DBSCAN, supervised early-warning model | Home Credit card balances, 48.8k accounts with 24 months of history (real) |
| 5 | `m5_early_default_loans` | First-party style early default, model selection by net value | SQL, decision tree on top XGBoost features, class-weighted and dollar-weighted XGBoost | Lending Club, 1.57M loans (real, loans not cards) |


## Headline charts

<p align="center"><img src="m1_roll_rates/outputs/roll_rates.png" alt="Roll rates and balance at risk" width="760"></p>
<p align="center"><img src="m2_scorecard/outputs/scorecard.png" alt="Scorecard calibration and information value" width="760"></p>
<p align="center"><img src="m3_txn_fraud/outputs/txn_fraud.png" alt="Transaction fraud capacity and net value" width="760"></p>
<p align="center"><img src="m4_bust_out/outputs/bust_out.png" alt="Early-warning archetypes and methods" width="760"></p>
<p align="center"><img src="m5_early_default_loans/outputs/model_selection_curves.png" alt="Early-default model selection by net value" width="760"></p>

## Module 1: roll rates and balance at risk
**Question:** how many currently good accounts will become delinquent in 6 months, and how much balance is exposed?

A **roll rate** is the share of accounts that move from one payment status (such as current) into a worse delinquency bucket (such as 30+ days past due) over time.
- A Markov transition chain estimated once on old data and never refreshed forecast **8.3x** the actual 6-month first-delinquency rate (20.0% vs 2.4%) and ranked accounts no better than chance (**AUC 0.50**, where 0.50 is random guessing and 1.00 is perfect separation). Transition matrices drift, so they have to be re-estimated on a rolling recent window.
- Walk-forward estimation (each origin month uses only the prior 12 months) plus segmenting by credit utilization and recent delinquency history lifted ranking AUC from 0.59 to **0.85**.
- A direct XGBoost challenger on behavior features reached AUC **0.89**, so the chain is useful for transparent roll-rate reporting and the direct model is better at ranking.
- Calibration (whether predicted percentages match actual bad rates) stayed off for every method (forecasts 1.6x to 2.1x actual), consistent with delinquency falling over the window. Ranking transfers well, level does not, which is why you recalibrate on recent outcomes before using a forecast for reserves.
- Top drivers of the direct model: utilization and number of delinquent months in the prior 6.

## Module 2: scorecard and approval cutoff
**Question:** who do we approve, and where is the profit-maximizing cutoff?

Before fitting the logistic scorecard, features are transformed using **Weight of Evidence (WoE)**, which groups values into bins and scores each bin by its log-odds of good vs bad loans. Banking scorecards then map those odds onto a readable point scale: **`600 points at 50:1 odds, 20 points to double odds`** means an applicant scoring 600 has 50 good outcomes for every 1 bad outcome, and every +20 points cuts default odds in half.
- Scorecard performance is measured with three standard ranking metrics: **AUC** (overall separation), **Gini** (`2 x AUC - 1`, scaling from 0 = chance to 1 = perfect), and **KS (Kolmogorov-Smirnov, the largest gap between true bads caught and good accounts flagged across all score cutoffs)**.
- WoE logistic scorecard: test AUC **0.748**, Gini 0.496, KS 0.371, predicted vs actual bad rate 1.01. XGBoost challenger: AUC 0.760, Gini 0.520, KS 0.386. The gain from the black box is about 1 AUC point, so the explainable scorecard is a defensible champion.
- Reason codes come straight from the scorecard (largest point shortfall vs the best bin), which is what legal decline explanations need.
- Cutoff chosen on expected profit (assumed 12% lifetime margin if good, 60% loss on exposure if bad): approving ~88% of applicants beats approving everyone by **+7.8%** (scorecard) and **+9.3%** (XGBoost) in profit, with the approved bad rate falling from 8.0% to about 5.6 to 5.8%.
- Gender and similar attributes are excluded on purpose.
- **Limits:** the data only contains booked loans, so it has no reject inference. **PSI (Population Stability Index, measuring how much scores or inputs shifted over time, where under 0.10 means stable)** came out near 0 only because application dates in this copy look assigned (equal counts per year), so the time split and PSI are not evidence of real-world stability. Scores are dominated by three external bureau-style scores.

## Module 3: transaction fraud and decision economics
**Question:** how do you turn a fraud score into approve, step-up (extra verification challenge), and decline actions that maximize net value?
- Test AUC: rules 0.840, Isolation Forest (an unsupervised anomaly detector) 0.907, XGBoost **0.999**. The XGBoost number is a warning sign about the data, not a boast: Sparkov is simulated and its fraud patterns are far cleaner than real fraud. Use it to show method and economics, not real-world performance.
- The decision policy matters more than the model. With XGBoost on 2020 test data, a **two-threshold policy** (step-up in the middle, decline at the top) gave net value of about **$714K**, vs $667K for decline-only and $616K for step-up-only, on $734K of fraud. It steps up 1.4% of good transactions and declines under 0.05%.
- Isolation Forest (no labels) is decent for triage but hurts as a decline tool: decline-only netted just $101K because it declines too many good customers. Unsupervised scores belong in step-up or review, not auto-decline.
- Assumptions: 1.8% interchange, $0.60 per step-up, 85% of fraud stopped by step-up, 4% abandonment, $25 attrition per false decline. Thresholds are chosen on validation and reported on test.

## Module 4: early-warning and archetypes
**Question:** what does early account behavior say about later delinquency, and does a textbook **bust-out** rule (building credit trust, spiking utilization to the limit, and stopping payments) work?
- Features come from the first 12 months only. Outcome is delinquency in months 13 to 24, a fixed window for every account (an earlier version used open-ended follow-up and produced a censoring artifact, which I fixed).
- **The hand-written bust-out rule failed:** a ramp from low to maxed-out utilization with falling payments had AUC 0.50 and no lift. This book has no confirmed bust-out, so I report it as a hypothesis that did not hold.
- K-means clustering found 6 behavior archetypes (AUC 0.73). The riskiest is high-utilization accounts that were already delinquent in their first 12 months (51% later delinquency, 2.75x lift).
- The supervised early-warning logistic model was best (AUC **0.77**): its top 10% of test accounts had 3.8x the base delinquency rate. DBSCAN density outliers (2.5% of a test sample) also showed about 3.8x lift. Early delinquency history and utilization are the strongest signals.
- Older accounts show much higher later-delinquency rates than newer ones (the test base rate is about 4.3% vs 18.5% overall), another sign of drift over calendar time.

## Module 5: early default on 1.57M loans
Described in `m5_early_default_loans/README.md`. Headline: the best-AUC model was not the most profitable one. A dollar-weighted XGBoost made about $4.9M more than plain XGBoost on the 2017 test set and won in all 5 cost scenarios.

## Themes that run through all five
1. **Pick models on business value.** AUC, Gini, and KS rank. Net value, approval rate, step-up rate, and review workload decide.
2. **Drift is the default.** Stale roll-rate matrices were off by 8x; delinquency base rates moved across cohorts; calibrate on recent data.
3. **Match the tool to the action.** Unsupervised scores for review, supervised scores for decline, scorecards where you must explain.
4. **Two actions beat one.** A step-up lane captured fraud that a decline-only policy could not without hurting good customers.
5. **State the limits.** Proxy labels, synthetic data, no reject inference, assumed costs.

## Reproduce
```bash
pip install duckdb pandas numpy scikit-learn xgboost matplotlib pyarrow
# Home Credit (modules 1, 2, 4): https://huggingface.co/datasets/mohameddhameem/home-credit-default-risk
#   credit_card_balance/*.parquet -> data/ccb0.parquet, data/ccb1.parquet ; application_train_dated -> data/app.parquet
# Sparkov (module 3): https://huggingface.co/datasets/tripathyShaswata/ledgerfm-demo-sparkov -> data/sparkov.parquet
python m1_roll_rates/roll_rate_model.py
python m2_scorecard/scorecard_and_cutoff.py
python m3_txn_fraud/txn_fraud_decisioning.py
python m4_bust_out/bust_out_clustering.py
```
Raw data is not committed. Home Credit amounts are in local currency units, not dollars.

## License
MIT. See the LICENSE file. Data sources keep their own licenses.
