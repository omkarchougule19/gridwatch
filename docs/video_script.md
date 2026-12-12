# Video script and slide corrections (target about 5:30, limit 5-6 min)

**Use this as a draft.** Each speaker should reword their part so it sounds like them. The course does not allow AI-generated slides or video, so the team builds the slides and records the video. `GridWatch.pptx` (shared in the team zip, not in git) holds the corrected facts to build from. Check with course staff if it is unclear whether a drafted script is allowed.

## Script

Words per speaker: Omkar 145, Ayush 202, Trupti 219, Avni 167.

### Omkar: introduction (slides 1-3)
Electricity usually costs 20 to 50 dollars per megawatt-hour. During a heat wave or a winter storm it can jump into the thousands. A day of warning lets grid operators line up reserves, large consumers shift their load, and traders hedge.

GridWatch gives that warning. Every day at 2 PM it predicts, for each hour of tomorrow, the probability of a price spike in two grids: ERCOT in Texas, and MISO in the central US. A spike is an hour at or above the 99th percentile of training prices: 329 dollars in ERCOT, 111 dollars in MISO.

### Ayush: data and protocol (slides 4-7)
We combined hourly load, market prices, weather forecasts and holidays: about 49 thousand hours for ERCOT and 34 thousand for MISO. Spikes are rare: 4 percent of test hours in MISO and only 0.2 percent in ERCOT. So we don't use accuracy. We use precision-recall AUC, where random guessing scores the spike rate.

The main rule is no peeking at the future. We use weather forecasts as they were issued, not the weather that happened. We also found a timing problem: our MISO day-ahead prices can be published after 2 PM. We refitted the key models with prices published at 12:30, and the results barely changed.

We compared eight methods from the course, from a simple rule to a time-series foundation model. We split by time: train to mid-2024, validate on the next year, and test on July 2025 to October 2026. We never shuffle the hours, because that would let the model learn from the future. To check whether a difference is real, we resample whole days a thousand times, since hours within a day are related. We also built our own test windows: the hottest and coldest days, matched with normal days, chosen only on weather and never on price.

### Omkar: main result (slide 8)
In MISO, logistic regression was the best learned model. It scored 0.34, about eight and a half times random guessing.

Then we asked a harder question: does it beat the market's own forecast? It does not. Ranking hours by tomorrow's day-ahead price, with no machine learning, scores 0.47.

### Trupti: improving the model (slide 9)
So we improved logistic regression one step at a time, using ideas from the course: class weights, regularization, an L1 penalty, log prices and monthly retraining. That raised it from 0.34 to 0.45, which roughly matches the market price but does not beat it. The final model catches 76 percent of spike hours, but only 22 percent of its alerts are right.

Here is a real example: Winter Storm Fern, January 26, 2026, in MISO. At 2 PM the day before, the model gave its highest risk, about 95 percent, to 6 and 7 AM. At 7 AM the price reached 171 dollars, a spike. But it also shows the weakness. The model raised an alert for all 24 hours, and only 8 of them were spikes.

### Avni: what carries the signal, trends and news (slides 10-12)
Removing the day-ahead price from the original model cuts its score by more than half. Removing weather or load changes almost nothing, probably because the market already prices them in.

The two grids moved in opposite directions. ERCOT went from 132 spike hours in 2023 to just 8 in 2025, even though demand grew, with a small rebound to 25 by October 2026. That fits its battery boom: capacity went from about 8 to 14 gigawatts in 2025 alone.

MISO went the other way, from 83 spike hours in 2023 to 365 by October 2026, as reserve margins shrank. The biggest clusters match real emergencies, such as Winter Storm Fern in January 2026 and the September 2026 heat dome. This matters for the model too. In training, the day-ahead market had already priced in only 6 percent of MISO spikes. In the test period it was 45 percent. So the relationship the model learns keeps changing, which is why we tried retraining it every month. The news links are correlations; we did not prove the causes.

### Trupti: limits and close (slides 13-14)
The hard part is the surprise spike. When the market had already priced in a spike, our original model caught 97 percent of those hours. When it had not, it caught 62 percent. Better predictions probably need new information, such as plant outages and wind and solar forecasts. And ERCOT had only 11 test events, too few to compare models.

Our takeaway: public information at 2 PM can warn of most MISO price spikes, with many false alarms, and most of that signal is already in the day-ahead price. Thanks for watching.

## What was wrong in the original deck (original slide numbers)

All of these are fixed in the current `GridWatch.pptx`.

| Slide | Change | Correct fact |
|---|---|---|
| 6 | "Every input is known at 2 PM" | MISO prices used can post until 3:30 PM CT; a refit with 12:30 PM prices gives 0.347 instead of 0.343 |
| 7 | "TEST, ONCE" | "TEST" |
| 8 | "logistic regression wins" | Best learned model (0.34); the day-ahead price alone scores 0.47 |
| 8 | "Significantly better than all but the MLP" | Applies to the other learned models and the rule only |
| 8 | ERCOT: "also tops (0.24)" | Day-ahead price alone 0.26; no significant difference |
| 8 | Chart | Use `docs/visuals/08_model_comparison_test.png` |
| 8 | Notes: 0.25-0.44 | 0.25-0.45 |
| after 8 | Add the improvement steps | `docs/visuals/12_one_model_ladder.png`; 0.34 to 0.45 |
| 9 | Trees fail because prices exceed the training range | Range is only part of it; the link between day-ahead prices and spikes also changed |
| 12 | 97% and 62% | Label as the original logistic regression (the improved model: 100% and 56%) |
| 13 | Headline and "8.5x chance" | Add: many false alarms, and it does not beat the day-ahead price alone |

Everything else in the original deck matches the report and data.
