# Early-Default Fraud Strategy on 1.57M Loans

A personal portfolio project. I took a large public loan book, defined an early-default (never-pay style) outcome, found where it concentrates with SQL, and compared three models on how much money each one makes the business, not just on AUC.

**What this is not:** it is not my employer's data or work, and Lending Club loans are unsecured personal loans, not cards. There is no confirmed fraud label in this data. "Early default" is a proxy for first-party fraud and bust-out behavior (borrowers who stop paying within months of funding). I use it because the strategy questions are the same: who to pend, how many, and what it costs.

## The data
Lending Club accepted loans, 2007 to 2018 Q4 (2.26M rows, CC0 license): <https://huggingface.co/datasets/codesignal/lending-club-loan-accepted>

Modeling population: individual-application loans issued Jan 2012 to Sep 2017, which gives **1,569,729 loans** and **35,882 early defaults (2.29%)**. Every loan has at least 12 months of seasoning, so the outcome is fully observed.

**Target:** `early_default` = charged off and the last payment was within 6 months of issue (includes loans that never paid).

**Features:** origination-time fields only (loan size, rate, term, grade, income, DTI, FICO at application, inquiries, credit history length, loan-to-income, and so on). No payment history or post-origination fields, to avoid leakage. State and ZIP are excluded on purpose.

## Method
1. **SQL** (`sql/`, run with DuckDB): vintage trend, segment concentration with lift, a first-party "signature" test, and a window-function loss ranking.
2. **Time-based split, no shuffling:** train 2012 to 2015 (844k), validate 2016 (426k), test Jan to Sep 2017 (300k).
3. **Three approaches, plus one variant:**
   - M0 incumbent: Lending Club's own interest rate as the score
   - M1 decision tree: depth 4, built on the top 8 XGBoost features, so the rules are explainable
   - M2 XGBoost: native class weighting (`scale_pos_weight` about 49)
   - M3 XGBoost, dollar-weighted: same, with bad loans also weighted by loss size
4. **Model selection by net value, not AUC.** Action modeled: pend an application for enhanced verification. Net value = loss prevented minus review cost minus friction cost on good customers. The pend rate is chosen on the 2016 validation set, then that same cutoff is applied to 2017 test data.

Cost assumptions (my own, adjustable at the top of `src/02_model_and_strategy.py`): $40 per review, $150 per good customer pended, and a review prevents 50% of the loss on a bad loan.

## Results (2017 test set)
| Model | AUC | Pend rate | Detection rate | False positive rate | Net value |
|---|---|---|---|---|---|
| M0 incumbent (LC rate) | 0.714 | 26.2% | 54.9% | 25.5% | $13.5M |
| M1 decision tree | 0.711 | 19.0% | 46.1% | 18.3% | $13.6M |
| M2 XGBoost | 0.731 | 25.3% | 56.5% | 24.4% | $13.4M |
| **M3 XGBoost, dollar-weighted** | 0.699 | 22.2% | 48.5% | 21.5% | **$18.3M** |

![curves](outputs/model_selection_curves.png)

## What I found
- **The best AUC is not the best business model.** M2 has the highest AUC, but M3, which is dollar-weighted and has a lower AUC, makes about $4.9M more on the same test set. It pends fewer good customers and concentrates on the larger losses. This is the same logic as choosing a model on PTI-style value (bads caught in dollars, good customers affected, review workload) instead of a ranking metric.
- **The winner holds under different costs.** M3 comes out on top in all 5 cost scenarios I tested (`outputs/sensitivity_net_value_usd_m.csv`).
- **The incumbent score is already strong.** XGBoost's top features are Lending Club's own grade and rate. The incremental lift from my models over the incumbent is modest, and I would say so plainly.
- **Early default is rising.** It runs about 1.5 to 2.3% in 2012 to 2014 vintages and about 2.4 to 2.8% from 2016 on, with loss dollars growing with volume.
- **The first-party signature is weak by itself.** Applicants hitting 3 of 4 signals (thin file, high loan-to-income, inquiry-heavy, unverified income) have about 4.2% early default (1.8x), but they are only 0.6% of the book. A single rule would not move losses, which is an argument for a score plus a few targeted rules.
- **Verified-income loans default early more often than unverified ones** (2.97% vs 1.55%). That is selection: the lender verified the loans it already considered risky. A good reminder not to read a control as a cause.
- **Drift:** out-of-time AUC for M3 ranges from 0.68 to 0.72 across quarters (`outputs/xgb_stability_by_quarter.csv`), so I would monitor it and plan a refresh.

## Limits
- Proxy label, not confirmed fraud. Unsecured installment loans, not cards.
- The dollar cost assumptions are mine and drive the absolute numbers. The ranking of models is what I would trust, not the dollar amounts.
- The incumbent rate is partly a function of the same information, so this is a challenger-versus-incumbent comparison, not a from-scratch build.
- Pend rates of 20% or more are high because the assumed review is cheap relative to a $12k average loss. With real review capacity limits the optimum would be lower.

## Reproduce
```bash
pip install duckdb pandas xgboost scikit-learn matplotlib pyarrow
# download accepted_2007_to_2018Q4.csv from the Hugging Face link above
python src/01_build_dataset.py accepted_2007_to_2018Q4.csv data/loans.parquet
python src/run_sql.py data/loans.parquet
python src/02_model_and_strategy.py data/loans.parquet
```
