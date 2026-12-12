# GridWatch with one model: logistic regression, improved step by step

**Question.** At 2 PM today, what is the probability that each hour of tomorrow is a price spike? A spike is a real-time price at or above the 99th percentile of training prices: $111/MWh in MISO and $329/MWh in ERCOT.

**Model.** Logistic regression, the only model used here. Reproduce with `python scripts/one_model.py --test`.

## 1. What the data shows

| | Train | Validation | Test |
|---|---|---|---|
| Dates | to Jun 2024 | Jul 2024 – Jun 2025 | Jul 2025 – Oct 2026 |
| MISO spike hours (share of hours) | 132 (1.0%) | 178 (2.0%) | 473 (4.0%) |
| ERCOT spike hours (share of hours) | 285 (1.0%) | 17 (0.2%) | 26 (0.2%) |

1. **Spikes are rare.** Always predicting "no spike" is 96% accurate on MISO test and useless, so we use PR-AUC. Random guessing scores the spike share, 0.040 on MISO test.
2. **The two grids moved in opposite directions.** MISO spike hours rose from 83 (2023) to 365 (Jan–Oct 2026). ERCOT's fell from 132 (2023) to 8 (2025), with 25 in Jan–Oct 2026.
3. **Spikes have a season and a time of day.** MISO's most common month is January and its most common hours start at 4–7 PM, with a smaller morning group at 6 AM. ERCOT's peak month is August, mostly 3–8 PM.
4. **The day-ahead price is the strongest signal.** On MISO test, 45% of hours with a day-ahead price above the spike threshold did spike, against 2.3% of the other hours.
5. **That signal changed over time.** The share of MISO spikes the day-ahead market had already priced above the threshold went from 6% (train) to 30% (validation) to 45% (test).

## 2. Why logistic regression
- It is in the course's linear-models unit, and it outputs a probability, which is what the task asks for.
- With 132 MISO training spikes, a simple model is less likely to overfit.
- Its weights show what it relies on.
- It had the best MISO validation score in our earlier comparison.

## 3. Improving it with course ideas
Each step changes one decision. The penalty strength C was chosen by time-ordered cross-validation on train. A step was kept only if it raised MISO **validation** PR-AUC. ERCOT has too few validation spikes to select on, so it uses the MISO recipe.

| Step | Course idea | Problem it addresses | MISO val | Kept | MISO test |
|---|---|---|---|---|---|
| 1. Plain model: weather, load, calendar | linear classifier | starting point | 0.113 | yes | 0.124 |
| 2. Add market prices | feature design | the strongest signal was missing | 0.275 | yes | 0.272 |
| 3. Class weights | weighted loss | 99% of training hours are normal | 0.318 | yes | 0.348 |
| 4. L2 penalty | regularization, cross-validation | 39 correlated features, few spikes | 0.334 | yes | 0.375 |
| 5. L1 instead of L2 | sparsity, feature selection | many features add noise | 0.345 | yes | 0.403 |
| 6. Log of prices | feature transform | a few extreme prices dominate | 0.352 | yes | **0.466** |
| 7. Prices relative to last week | feature transform | price levels drift | 0.345 | **no** | 0.459 |
| 8. Retrain monthly | distribution shift | the market keeps changing | **0.358** | yes | 0.448 |

![Ladder](visuals/12_one_model_ladder.png)

**Final model:** steps 1–6 plus 8. Scores are turned into probabilities with Platt scaling, which is itself a one-input logistic regression. In step 8, the calibration and alert threshold are also updated monthly from the previous 12 months of out-of-sample predictions.

- **Overall gain on MISO test: 0.124 → 0.448.** The final model is significantly better than each of steps 1–5 (paired day-block bootstrap, p < 0.002).
- **Monthly retraining did not help ranking on test.** It scored slightly below step 6 (0.448 vs 0.466, p = 0.004). We kept it because validation chose it; switching now would be selecting on test.
- **It did change the alerts.** Precision rose from 15% to 22% and false alarms fell from 5.3 to 3.8 a week, while recall fell from 90% to 76%.
- Validation gains in steps 4–8 are small (0.01–0.02 each), so their exact order should not be over-read.

## 4. Prediction results

| Final model, test period | MISO | ERCOT |
|---|---|---|
| PR-AUC [95% CI] | 0.448 [0.33, 0.55] | 0.242 [0.01, 0.42] |
| Random guess | 0.040 | 0.002 |
| Recall / precision at the alert threshold | 76% / 22% | 54% / 3% |
| Events warned about | 135 of 184 (73%) | 4 of 11 |
| False alarms per week | 3.8 | 1.6 |
| PR-AUC on our curated weather windows | 0.638 | 0.372 |

![Precision-recall and calibration](visuals/14_one_model_pr_calibration.png)

- **The proposal target is only half met.** MISO recall reaches the 70–80% goal, but precision is 22%, not 40–50%. At 40% precision, recall is about 50%.
- **The probabilities are usable in MISO.** In the highest-risk tenth of hours, predicted and observed spike rates are both about 28%.
- **ERCOT is inconclusive.** With 11 test events the interval is too wide to support a claim.

## 5. The most important finding: the market price does most of the work
Ranking hours by tomorrow's day-ahead price, with no other features, is a strong reference.

| MISO test | PR-AUC | Precision | Recall | Brier (lower is better) |
|---|---|---|---|---|
| Final logistic regression | 0.448 | 22% | 76% | 0.0291 |
| Day-ahead price alone, fixed threshold | 0.467 | 14% | 90% | 0.0323 |
| Day-ahead price alone, same monthly updates | 0.451 | 20% | 80% | 0.0308 |

- **The final model does not beat this reference on ranking** (p = 0.052 against the fixed version, p = 0.66 against the monthly one).
- **The weights agree.** L1 kept 8 of 39 MISO features, and the target hour's day-ahead price has by far the largest weight (1.47; the next is 0.22 in size).
- **So most of the improvement in section 3 is the model learning to use this price well,** rather than finding information the market lacks.
- **What the model adds** is a somewhat lower Brier score (not tested for significance).

![Weights](visuals/13_one_model_weights.png)

**Where it fails.** In MISO it caught all 211 spike hours the market had priced above the threshold, but 56% of the 262 "surprise" spike hours. On hours the market had not flagged, it ranks worse than the day-ahead price alone (0.148 vs 0.188, p = 0.002).

## 6. Conclusion and limits
Course techniques more than tripled the MISO score of a plain logistic regression. The result matches the day-ahead market's own signal but does not exceed it. Beating it would need information the market may not fully reflect, such as generator outages or wind and solar forecast errors.

- **The test period was not fully unseen.** The team had already scored earlier models on it. The steps here were selected on train and validation only, but the list of ideas to try was informed by those earlier results.
- **MISO has only 18 months of training data**, because its public price files start in 2023.
- **MISO price timing.** Our MISO table uses ex-post day-ahead prices, which can be posted after 2 PM Central. Refitting with ex-ante prices, posted at 12:30 PM, gives the same result (0.449 vs 0.448; `scripts/exante_check.py`).
