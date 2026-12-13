# GridWatch: Day-Ahead Early Warning for Power-Price Spikes in ERCOT and MISO

*CS441 Applied Machine Learning, Fall 2026, final project report*  
*Team: Omkar Chougule, Trupti Reddy, Ayush Shukla, Avni Wadhwani. Code: https://github.com/omkarchougule19/gridwatch*

## Abstract
Electricity prices are calm most of the time and then, occasionally, very much not. GridWatch tries to warn about those moments a day early. Every day at 2 PM Central it gives the probability of a real-time price spike for each hour of the next day in two US grids, ERCOT (Texas) and MISO (the central US). We call an hour a spike if its price is at or above the region's 99th percentile of training-period prices, which is $329/MWh in ERCOT and $111/MWh in MISO.

We put together about 49k hours of data for ERCOT and 34k for MISO, covering load, load forecasts, hub prices and weather forecasts as they were issued. We then compared eight course methods, from a simple rule to the Chronos-2 foundation model, on a held-out 16-month test period and on extreme-weather windows that we designed ourselves.

In MISO, logistic regression was the best model we trained, with a test PR-AUC of 0.34 [0.25, 0.45], about 8.5 times the 4% base rate. It was significantly better than every other method except an MLP (paired day-block bootstrap, p ≤ 0.002). However, simply ranking hours by tomorrow's day-ahead market price, with no learning at all, scores 0.47, which is significantly better than our model (p < 0.002). Adding log prices, an L1 penalty and monthly retraining brought our model up to 0.45. That closes most of the gap, but it does not beat the market price (section 4.9).

The model catches nearly all the spike hours in headline events such as Winter Storm Fern, but only 62% of the spikes that the day-ahead market did not see coming. In ERCOT we cannot say which model is best. Spikes there became much rarer after 2023 (132 hours in 2023, 8 in 2025 and 25 in Jan–Oct 2026), which fits the growth of battery storage, and the test period has only 11 events.

## 1. Problem
Wholesale electricity usually costs $20–50/MWh, but the price can jump to thousands during a heat wave, a cold snap or a supply shortfall. A day of warning is useful to several groups: grid operators can line up reserves, large consumers can shift their load, and traders can hedge.

Our forecast is made at 14:00 Central on day D-1. For each of the 24 hours of day D, 10 to 33 hours ahead, we predict the probability that the real-time hub price will reach the region's 99th percentile of **training** prices. Using only training prices means the label never depends on future data. We also considered a fixed $1,000/MWh cutoff, but it would leave MISO with no training spikes at all. We raise an alert when the probability passes a threshold, which we tune on the validation year to catch at least 70% of spikes.

Three things make this hard. Spikes are rare (0.2% of ERCOT test hours and 4% in MISO), they come in clusters of several hours, and the market itself changes over time (section 4.8). In our proposal we aimed for 70–80% recall at 40–50% precision. Section 4.2 shows how close we got.

## 2. Data
None of these sources is packaged as an ML dataset; the pipeline is in `src/gridwatch/data/ingest.py`.

| Source | What | Why |
|---|---|---|
| EIA-930 [1] | Hourly load and the operator's day-ahead load forecast | Demand and the operator's expectation |
| ERCOT (HB_HUBAVG) and MISO (ILLINOIS.HUB) market data, via `gridstatus` [2] | Hourly real-time and day-ahead prices | Label and price features |
| NOAA GFS via the Open-Meteo *Previous Runs* archive [3] | Temperature forecasts **as issued the day before**, for 4 ERCOT and 5 MISO cities | Weather as seen at 2 PM, not hindsight |
| `holidays` package | US federal holidays | Calendar effects |

The ERCOT data runs from April 2021 to October 2026 (48,960 hours). MISO starts in January 2023 (33,600 hours), because its public daily price files are not available before then. The archived weather forecasts begin in about April 2021, so our training data does not include Winter Storm Uri. Figure 2 shows the prices and the spike threshold in both regions.

We split the data by time and never shuffled it. In the table, spike hours less than 6 hours apart count as one event.

| | Train: to Jun 2024 (events / spike hours) | Validation: Jul 2024–Jun 2025 (events) | Test: Jul 2025–Oct 2026 (events / spike hours) |
|---|---|---|---|
| ERCOT (≥ $329) | 105 / 285 | 11 | 11 / 26 |
| MISO (≥ $111) | 101 / 132 | 89 | 184 / 473 |

**Features.** We use about 50 features: calendar variables, lagged and rolling prices and load, the last values known at the issue time, forecast temperature and degree-days, the load forecast, and the day-ahead price for the target hour. We also built scale-free price ratios (`rel_*`), but only for the experiment in section 4.4.

**Avoiding leakage.** Every input has to be known at 2 PM on day D-1 (Figure 1). That allows price and load history up to the issue time, lags of at least 48 hours, and forecasts and day-ahead prices that have already been published. Unit tests (`tests/test_core.py`) check this for load, weather and the scale-free price features.

![What is known at the 2 PM issue time](visuals/06_what_is_known_when.png)

*Figure 1: What is known at the 2 PM issue time.*

**A timing problem we found in MISO.** ERCOT posts its day-ahead prices at about 13:30 CT, before our issue time. MISO posts two versions: *ex-ante* prices at 12:30 CT and *ex-post* prices between 12:30 and 15:30 CT [4]. Our MISO table holds the ex-post version, which can appear after 2 PM. To see whether this mattered, we downloaded the ex-ante prices for all 1,400 days and refitted the key models. The two versions differ by a median of only $0.01/MWh, and MISO test PR-AUC barely moves: 0.343 → 0.347 for logistic regression, 0.448 → 0.449 for the improved version, and 0.467 → 0.468 for the day-ahead price alone. All other MISO numbers in this report use the ex-post prices.

**Our own evaluation set.** Alongside the continuous test period, we built a set of curated windows (`data/external/test_events.csv`) using a rule we fixed before looking at any model output. For each region we took the 10 hottest and 10 coldest forecast days, grouped them into windows, and paired each window with a normal-weather control of the same length within 4 weeks. Windows that overlap documented emergencies, namely Winter Storm Fern [5], [6] and the September 2026 MISO heat dome [7], are tagged with their source. We chose the windows by weather and never by price, so extreme days without spikes stay in as difficult negatives. Two team members (Ayush and Avni) each reviewed every row. They kept five controls that fall in a different month from their event, and these are flagged in the file.

![Daily maximum real-time price, with the spike threshold and data splits](visuals/01_prices_and_threshold.png)

*Figure 2: Daily maximum real-time price, with the spike threshold and data splits.*

## 3. ML approach
All models are course topics [8], implemented with scikit-learn [9] unless noted.

| Model | Course topic | Notes |
|---|---|---|
| Rule baseline | baseline | Forecast max ≥ 100 °F or min ≤ 15 °F, **and** load forecast ≥ train 95th percentile |
| k-nearest neighbours | instance-based | k ∈ {15, 50}, distance-weighted |
| Logistic regression | linear models | L2, C ∈ {0.01, 0.1, 1}, class-balanced |
| Gaussian Naive Bayes | probabilistic | |
| Random forest | trees and ensembles | 300 trees, depth ∈ {8, 16, none}, balanced subsampling |
| XGBoost [10] | boosting | depth ∈ {3, 6}, learning rate ∈ {0.03, 0.1}, `scale_pos_weight` |
| MLP | neural networks | (64, 32), early stopping, α ∈ {1e-4, 1e-2}, balanced sample weights |
| Chronos-2, zero-shot and fine-tuned [11], [12] | foundation models | Price quantiles 34 h ahead from 512 h of price history, converted to P(price ≥ threshold) |

**Training.** Every scikit-learn and XGBoost model went through the same steps. We filled missing values with the median, standardized the features, and tuned hyperparameters on the training period with `TimeSeriesSplit(4)`, scored by average precision. Class or sample weights handle the imbalance; without them the MLP collapsed on MISO. We then calibrated the probabilities with isotonic regression on the validation year and picked the highest alert threshold that still reached 70% recall there. The rule baseline has nothing to tune and uses a threshold of 0.5. We fine-tuned Chronos-2 for 1,000 steps (learning rate 1e-5) on training-period prices only, and then calibrated it the same way.

**Choosing a model.** We picked one model per region on validation, before touching the test set: logistic regression without the `rel_*` features in MISO (validation PR-AUC 0.322) and the MLP in ERCOT (0.107).

**Metrics.** Because spikes are so rare, our main metric is PR-AUC (average precision). We also report precision and recall at the alert threshold, false-alarm episodes per week, and event-level recall, where an event counts as caught if we issued an alert in the 34 hours before it started. For significance we use a paired day-block bootstrap with 1,000 resamples. It resamples whole days, because hours within a day are correlated, and gives 95% confidence intervals and two-sided p-values.

## 4. Experiments and results

### 4.1 Main comparison (test period, Jul 2025–Oct 2026)

| Test PR-AUC [95% CI] | MISO (184 events, base rate 4.0%) | p vs logreg | ERCOT (11 events, base rate 0.2%) |
|---|---|---|---|
| Rule baseline | 0.070 [0.05, 0.10] | < 0.001 | 0.003 |
| *Day-ahead price alone (no ML)* | *0.467 [0.36, 0.58]* | < 0.001 | *0.256* |
| kNN | 0.190 [0.12, 0.30] | < 0.001 | 0.229 * |
| Naive Bayes | 0.157 [0.12, 0.21] | < 0.001 | 0.090 |
| **Logistic regression** | **0.343 [0.25, 0.45]** | — | **0.238** [0.00, 0.45] |
| Random forest | 0.076 [0.06, 0.09] | < 0.001 | 0.182 |
| XGBoost | 0.052 [0.04, 0.07] | < 0.001 | 0.080 |
| MLP | 0.305 [0.23, 0.40] | 0.21 | 0.114 |
| Chronos-2 zero-shot | 0.199 [0.13, 0.28] | < 0.001 | 0.016 * |
| Chronos-2 fine-tuned | 0.214 [0.15, 0.29] | 0.002 | 0.021 * |

\* Alerts on every hour at the validation-tuned threshold, so the model has no usable operating point.

In MISO, the model we picked on validation was also the best learned model on test. It is significantly better than all the others except the MLP, but significantly worse than the day-ahead price alone (Figure 3).

In ERCOT, every learned model beats the rule, but the confidence intervals are so wide that no difference among the learned models is significant. Our validation pick, the MLP, was not the best on test. We kept it as our pick, since re-selecting on test would defeat the purpose of holding it out.

![Test PR-AUC of all models and the day-ahead price alone](visuals/08_model_comparison_test.png)

*Figure 3: Test PR-AUC of all models and the day-ahead price alone.*

### 4.2 Operating point vs the proposal's target
At its alert threshold, the MISO logistic regression catches 77% of spike hours, but only 17% of its alerts are right. It catches 78% of events and raises about 5.8 false-alarm episodes per week. Moving the threshold gives about 40% precision at 40% recall, or 60% precision at 20% recall. So the precision we proposed is reachable, but not together with 70–80% recall. The highest probabilities are also overconfident, because the test period is much spikier than the year we calibrated on. Figure 4 shows the model during a spike-heavy week.

![The MISO test week with the most spikes: actual price and predicted probability](visuals/07_example_test_week.png)

*Figure 4: The MISO test week with the most spikes: actual price and predicted probability.*

### 4.3 Ablations: what carries the signal
Each run retrains MISO logistic regression with one feature group removed.

| Removed | nothing | day-ahead price | all price features | weather forecast | load forecast | calendar |
|---|---|---|---|---|---|---|
| Test PR-AUC | 0.343 | **0.151** | **0.135** | 0.343 | 0.345 | 0.340 |
| p vs full model | — | < 0.001 | < 0.001 | 0.98 | 0.30 | 0.71 |

Most of the signal comes from the day-ahead price. Weather and load add nothing on top of it, plausibly because the market has already priced them in. Without any price information, the model still scores roughly double the rule baseline. ERCOT points the same way (0.238 → 0.039 without the day-ahead price), but with 11 events we only describe that result and do not test it.

### 4.4 Why trees fail in MISO
The tree models were competitive in cross-validation and then collapsed on validation and test. The main clue is that the strongest feature drifted (Figure 5). In training, only 6% of MISO spike hours had a day-ahead price that was already above the threshold. That share rose to 30% in validation and 45% in test, and 177 test hours had day-ahead prices higher than anything in training. Trees cannot extrapolate beyond the range they were trained on, while a linear model can.

We tested that explanation with scale-free price features, which bring the prices back into range. They did not rescue the trees (random forest 0.073 → 0.076, XGBoost 0.062 → 0.052), and they hurt logistic regression (0.343 → 0.186), so we left them out. Range alone therefore does not explain the failure. The more likely cause is that the link between day-ahead prices and spikes changed.

![Day-ahead vs real-time price, training and test periods](visuals/04_dayahead_vs_realtime.png)

*Figure 5: Day-ahead vs real-time price, training and test periods.*

### 4.5 Chronos-2: does a foundation model help?
Chronos-2 sees only the history of real-time prices. Without any training on our data it already beats the rule in MISO (0.199 vs 0.070). Fine-tuning helped a little, but not significantly (+0.015, p = 0.18), and it stays well behind logistic regression (p ≤ 0.002). This agrees with the ablation: price history alone misses what the day-ahead market knows.

### 4.6 Team-designed curated windows

| Curated PR-AUC | MISO (28 events, base rate 13%) | ERCOT (4 events) |
|---|---|---|
| Rule | 0.178 (p < 0.001) | 0.015 |
| kNN | 0.462 (p = 0.06) * | 0.397 * |
| Naive Bayes | 0.353 (p = 0.006) | 0.140 |
| **Logistic regression** | **0.568** [0.31, 0.77] | 0.349 |
| Random forest | 0.220 (p < 0.001) | 0.262 |
| XGBoost | 0.156 (p < 0.001) | 0.163 |
| MLP | 0.473 (p = 0.32) | 0.196 |
| Chronos-2 zero-shot | 0.333 (p = 0.03) | 0.045 * |
| Chronos-2 fine-tuned | 0.325 (p = 0.06) | 0.049 * |

\* Alerts on every hour at the validation-tuned threshold in that column. With 4 events, no ERCOT ranking is meaningful.

These windows contain more spikes than normal, so the scores should only be compared with each other. The MISO logistic regression caught 69 of 70 spike hours in the documented emergencies and 15 of 19 in other extreme heat, but only 33 of 51 on the normal-weather days. Spikes in mild weather are harder to see coming. ERCOT's hottest test week (Aug 17–24, 2026, with forecasts up to 109 °F) had only one spike hour, and the model correctly stayed mostly quiet.

### 4.7 Where the model succeeds and fails
To see where the model struggles, we split the MISO test spike hours by whether the day-ahead price was already above the threshold. When the market had already priced in trouble (211 hours), the model caught 97% of the spikes, including all 69 hours of Winter Storm Fern. When it had not (262 hours), the model caught only 62%. These surprise spikes probably come from sudden outages, wind or solar falling short of forecast, and evening ramps that nobody expected, none of which our inputs cover.

### 4.8 Trends and the news behind them
**In ERCOT, spikes became rare while demand grew.** In our data, average load rose about 17% from 2023 to 2026. Over the same years, spike hours fell from 132 (2023) to 24 (2024) and 8 (2025), then recovered partly to 25 in Jan–Oct 2026. Battery storage is probably part of the reason. The fleet nearly doubled in 2025 (7.8 → 13.9 GW) [13], [14], the market monitor credits storage with fewer price spikes [15], [16], and industry analysis describes weak battery revenues that year [17]. Our training years, in contrast, include the heat-driven scarcity of 2022 and 2023 [18]–[21].

**In MISO, spikes grew every year,** from 83 hours in 2023 to 102, 233 and then 365 in 2026. Over the same period reserve margins shrank [22]–[24], capacity prices hit a record ($666.50/MW-day for summer 2025/26, up from $30) [22], [23], and gas prices rose [25], [26]. The largest episodes line up with documented emergencies: the June 2025 heat wave [27], Winter Storm Fern [6], [28] and the September 2026 heat dome [7].

Figure 6 marks these events. The explanations fit our data, but we did not test them causally.

![Monthly spike hours and the events behind them](visuals/10_spikes_and_news.png)

*Figure 6: Monthly spike hours and the events behind them.*

### 4.9 Does the model beat the day-ahead price itself?
Since the day-ahead price carries most of the signal, we had to ask whether machine learning adds anything to it. As a reference, we ranked hours by tomorrow's day-ahead price and nothing else, and tuned its alert level on validation.

| PR-AUC | MISO val | MISO test | MISO curated | ERCOT test |
|---|---|---|---|---|
| **Day-ahead price alone** | 0.343 | **0.467** [0.36, 0.58] | **0.650** | 0.256 |
| Logistic regression (section 4.1) | 0.322 | 0.343 [0.25, 0.45] | 0.568 | 0.238 |
| Improved logistic regression | 0.358 | 0.448 [0.33, 0.55] | 0.638 | 0.242 |

Our section 4.1 model is significantly worse than the price alone, both on the MISO test period and on the curated windows (p < 0.002 for both). We think there are two reasons. With few training spikes and about 40 correlated inputs, the other features add noise, and on the raw price scale a few extreme values dominate.

We then improved the logistic regression one decision at a time, judging each step on MISO validation (Figure 7; details in `docs/report_one_model.md`). This closed most of the gap, and the improved model is no longer significantly different from the price alone (p = 0.052). In ERCOT there is no significant difference either way, with only 11 events.

The alerts behave differently, though. On MISO test, the price alone reaches 90% recall at 14% precision, and the improved model reaches 76% recall at 22% precision. Much of that difference comes from updating the threshold every month: with the same updates, the price alone reaches 80% recall at 20% precision.

![Logistic regression improved one decision at a time](visuals/12_one_model_ladder.png)

*Figure 7: Logistic regression improved one decision at a time.*

Our conclusion is that by 2 PM the day-ahead market already sums up most of what our public inputs say about tomorrow's spikes. Our model turns that price into a spike probability, but we have no evidence that it ranks risk better than the market does. We added this comparison after seeing the main test results, so we did not use it to select a model. The improved model's warning for every test hour, using ex-ante MISO prices, is in `reports/predictions_final.csv`.

## 5. Discussion, limitations and future work
The main limitation is that we did not beat the market price. Doing so probably needs information the market does not fully reflect, such as generator outages, wind and solar forecasts, or gas prices. Those inputs would also target the surprise spikes we miss now.

The second difficulty is drift. The two regions moved in opposite directions, and a single fixed split can only show that, not adapt to it. Re-evaluating with a window that rolls forward in time is a natural next step. ERCOT also has too few test events at the 99th percentile. Lowering the threshold to the 98th (about 34 events) or pooling the regions would give more statistical power.

Two things we planned are not finished: a second label based on operator alerts, and fine-tuning Chronos-2 with the day-ahead price as an input known in advance.

Anyone using a system like this should also think about the cost of its mistakes. A missed warning can leave a grid unprepared, and frequent false alarms teach people to ignore it. Where to set the alert threshold is a policy choice, and it should reflect the operator's own costs.

## 6. Conclusion
Using public information from the day before, a logistic regression can warn of MISO price spikes with a test PR-AUC of 0.34, about 8.5 times chance. It catches almost every hour of the headline weather emergencies, and it clearly outperforms tree ensembles and a time-series foundation model. It does not outperform the day-ahead price used on its own (0.47), although an improved version reaches 0.45 and roughly matches it. What remains hard is the surprise spike that the market itself did not foresee. ERCOT, meanwhile, shows how quickly a market can change under a model.

## Group contributions
We split the project between the four of us and made the main decisions together.

| Member | Area | Contributions |
|---|---|---|
| Omkar | Code | Shared the code equally with Ayush: data pipeline, features, model training, evaluation and predictions. |
| Ayush | Code | Shared the code equally with Omkar: data pipeline, features, model training, evaluation and predictions. |
| Avni | Report, slides | Led the report, including the references and the review of the curated test windows. Made all the slides. |
| Trupti | Approach | Led the modelling approach and fine-tuning. |

## Code and reproducibility
The repository README lists the commands to rebuild the data, train and evaluate every model, and redraw the figures. `scripts/da_price_reference.py`, `scripts/one_model.py --test`, `scripts/exante_check.py` and `scripts/predict.py` reproduce section 4.9 and the MISO timing check. Chronos-2 runs in `notebooks/chronos_colab.ipynb`, and `DECISIONS.md` logs our decisions.

**Data.** All raw data come from the public sources in section 2 and are downloaded by `scripts/download/` and `src/gridwatch/data/ingest.py`. The processed hourly tables are not committed, but the README commands rebuild them. Our own evaluation set, the curated test windows with their controls and reviewer checks, is committed as `data/external/test_events.csv`.

## Acknowledgements
We thank the CS441 course staff for their feedback on our proposal and for meeting with us during the project. We also thank the providers of the public data and tools we built on: the U.S. Energy Information Administration for EIA-930 [1], Grid Status for the `gridstatus` library [2], Open-Meteo for its archive of past weather forecasts [3], ERCOT and MISO for their market data, and the authors of scikit-learn [9], XGBoost [10] and Chronos-2 [12]. We ran Chronos-2 on Google Colab.

## References
All online sources accessed Nov. 26, 2026, except [4], accessed Dec. 12, 2026.

[1] U.S. Energy Information Administration, "Hourly electric grid monitor (Form EIA-930)," API v2, dataset electricity/rto/region-data. [Online]. Available: https://www.eia.gov/electricity/gridmonitor/

[2] Grid Status, *gridstatus: Python library for electricity market data*, ver. 0.37.0. [Software]. Available: https://github.com/gridstatus/gridstatus

[3] Open-Meteo, "Previous Runs API" (NOAA GFS, model `gfs_seamless`). [Online]. Available: https://open-meteo.com/en/docs/previous-runs-api

[4] MISO, *Energy and Operating Reserve Markets Business Practices Manual*, BPM-002-r23, effective Sep. 30, 2022. [Online]. Available: https://psc.ky.gov/pscecf/2022-00402/rick.lovekamp@lge-ku.com/06092023010851/09-PSC_DR4_LGE_KU_Attach_to_Q04(b)_-_MISO_BPM_002_-_Attach_6.pdf

[5] Electric Reliability Council of Texas (ERCOT), "Winter Storm Fern – January 2026: Post-event report," Jan. 28, 2026. [Online]. Available: https://www.ercot.com/files/docs/2026/01/28/ERCOT-Post-Event-Report-Winter-Storm-Fern.pdf

[6] Midcontinent Independent System Operator (MISO), "Overview of Winter Storm Fern," presented to the Reliability Subcommittee, Feb. 17, 2026. [Online]. Available: https://cdn.misoenergy.org/20260217%20RSC%20Item%2005%20Winter%20Storm%20Fern%20Report741721.pdf

[7] A. Durish Cook, "MISO enters emergency in early Sept. heat, breaks demand record," *RTO Insider*, Sep. 3, 2026. [Online]. Available: https://www.rtoinsider.com/142336-miso-enters-emergency-in-early-sept-heat/

[8] D. Forsyth, *Applied Machine Learning*. Cham, Switzerland: Springer, 2019.

[9] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[10] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min. (KDD)*, San Francisco, CA, USA, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[11] A. F. Ansari *et al.*, "Chronos: Learning the language of time series," *Trans. Mach. Learn. Res.*, 2024. [Online]. Available: https://arxiv.org/abs/2403.07815

[12] A. F. Ansari *et al.*, "Chronos-2: From univariate to universal forecasting," 2025, *arXiv:2510.15821*.

[13] Modo Energy, "ERCOT annual buildout report: Battery capacity reaches 14 GW entering 2026," Feb. 2, 2026. [Online]. Available: https://modoenergy.com/research/en/ercot-battery-buildout-2025-annual-report

[14] C. Rose, "ERCOT's battery storage boom: A strategic opportunity for utilities, IPPs, and developers," Yes Energy, Jun. 20, 2025. [Online]. Available: https://www.yesenergy.com/blog/ercots-battery-storage-boom

[15] J. McDonald, "Independent Market Monitor (IMM) report," Potomac Economics, presented at the ERCOT Board of Directors Meeting, Sep. 22–23, 2025. [Online]. Available: https://www.ercot.com/files/docs/2025/09/15/8.1-Independent-Market-Monitor-IMM-Report.pdf

[16] D. Wamsted and S. Feaster, "Despite record summer demand, solar, storage kept ERCOT prices low," Institute for Energy Economics and Financial Analysis (IEEFA), 2026. [Online]. Available: https://ieefa.org/resources/despite-record-summer-demand-solar-storage-kept-ercot-prices-low

[17] L. Hotz, "Why were ERCOT battery revenues so low in 2025?," Modo Energy, Feb. 3, 2026. [Online]. Available: https://modoenergy.com/research/why-were-ercot-battery-revenues-so-low-in-2025-weather-energy-arbitrage-builodout

[18] Ascend Analytics, "Can ERCOT's energy supply keep pace with soaring demand appetite?," Jul. 31, 2026. [Online]. Available: https://www.ascendanalytics.com/blog/ercot-market-outlook-scarcity-pricing-load-growth

[19] ERCOT, "ERCOT issues conservation appeal to Texans and businesses," press release, Jul. 13, 2022. [Online]. Available: https://www.ercot.com/news/release/2022-07-13-ercot-issues-conservation

[20] ERCOT, "ERCOT has initiated Energy Emergency Alert Level 2 (EEA 2), conservation is critical," press release, Sep. 6, 2023. [Online]. Available: https://www.ercot.com/news/release/2023-09-06-ercot-has-initiated

[21] A. Bennitt, "ERCOT south wind contributed to EEA2 event," Yes Energy, Nov. 15, 2023. [Online]. Available: https://www.yesenergy.com/blog/ercot-south-wind-contributed-to-eea-2-event

[22] Voltus, "MISO's 2025 PRA: Why high prices are likely here to stay & how you can benefit," May 8, 2025. [Online]. Available: https://www.voltus.co/blog/miso-2025-pra

[23] Enel North America, "MISO's 2025 capacity auction results: Summer prices soar," May 14, 2025. [Online]. Available: https://www.enelnorthamerica.com/insights/blogs/miso-2025-capacity-auction-results

[24] Enverus, "PJM and MISO winter outlook: A mild season with thin margins," Nov. 9, 2026. [Online]. Available: https://www.enverus.com/blog/pjm-and-miso-2026-winter-outlook-thin-margin/

[25] C. Milton, "IMM quarterly report: Spring 2025," Potomac Economics, presented to the MISO Market Subcommittee, Jul. 10, 2025. [Online]. Available: https://www.potomaceconomics.com/wp-content/uploads/2025/06/IMM-Quarterly-Report_Spring-2025-MSC.pdf

[26] C. Milton, "IMM quarterly report: Winter 2026," Potomac Economics, presented to the MISO Markets Committee of the Board of Directors, Mar. 24, 2026. [Online]. Available: https://cdn.misoenergy.org/20260324%20Markets%20Committee%20of%20the%20BOD%20Item%2009%20IMM%20Quarterly%20Report746764.pdf

[27] D. B. Patton, "IMM quarterly report: Summer 2025," Potomac Economics, presented to the MISO Market Subcommittee, Sep. 30, 2025. [Online]. Available: https://www.potomaceconomics.com/wp-content/uploads/2025/11/IMM-Quarterly-Report_Summer-2025-MSC.pdf

[28] A. Durish Cook, "MISO enters Max Gen emergency in arctic blast," *RTO Insider*, Jan. 24, 2026. [Online]. Available: https://www.rtoinsider.com/124096-miso-enters-max-gen-emergency-in-arctic-blast/
