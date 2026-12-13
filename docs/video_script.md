# GridWatch: video script (5–6 min)

**Target length:** about 5:30, roughly 800 spoken words at a normal pace (~145 words/min).
**Source:** `docs/report_draft.md` (all numbers come from there; if the report changes, update the lines marked ⚑).
**Recording:** each person records their own segment and sends it to Trupti by **Dec 3**. Speak over the slides listed for your segment; keep to your time budget.

| # | Segment | Speaker | Slides | Figures | Time |
|---|---|---|---|---|---|
| 1 | Intro: the problem | Omkar | 1–3 | – | 0:00–0:45 |
| 2 | Data and "what is known at 2 PM" | Ayush | 4–6 | 01, 06 | 0:45–2:00 |
| 3 | Models and results | Omkar | 7–9 | 08, 09 | 2:00–3:30 |
| 4 | Trends and news | Avni | 10–11 | 10, 11 | 3:30–4:45 |
| 5 | Limitations and close | Trupti | 12–13 | – | 4:45–5:30 |

---

## 1. Intro: the problem (Omkar, ~45 s, ~110 words)

**[Slide 1: title]**
Hi, we're [team name]: Omkar, Ayush, Avni and Trupti. This is GridWatch, a day-ahead early warning system for electricity price spikes.

**[Slide 2: why spikes matter]**
Wholesale power usually costs twenty to fifty dollars a megawatt-hour. But during heat waves, cold snaps or supply shortfalls it can jump to thousands. A warning the day before lets grid operators line up reserves, lets large consumers shift load, and lets traders hedge.

**[Slide 3: the task]**
So our task is this: every day at 2 PM Central, for each hour of tomorrow, give the probability that the real-time price spikes. We do this for two grids: ERCOT in Texas, and MISO in the central US.

---

## 2. Data and "what is known at 2 PM" (Ayush, ~75 s, ~180 words)

**[Slide 4: what a spike is (Figure 01)]**
First, what counts as a spike. We use each region's 99th percentile of training-period prices: 329 dollars in ERCOT and 111 dollars in MISO. We use a percentile instead of a fixed thousand dollars because MISO never went above a thousand in training. As you can see, spikes are rare excursions above that line: 0.2 percent of ERCOT test hours and 4 percent of MISO's.

**[Slide 5: the data]**
None of this came packaged as an ML dataset. We assembled about 49 thousand hours for ERCOT and 34 thousand for MISO from public sources: EIA grid load and the operators' own load forecasts, hub prices from both markets, and archived weather forecasts exactly as they were issued the day before.

**[Slide 6: no peeking (Figure 06)]**
That last point matters. Our key rule is no peeking: every input must be known at 2 PM the day before. That means price and load history up to the issue time, weather and load forecasts already published, and tomorrow's day-ahead market price, which both markets post before 2 PM. ⚑ *[Ayush: once the MISO posting time is verified, you can say "ERCOT posts at about 1:30 and MISO at about ___".]* Unit tests enforce this for every feature.

---

## 3. Models and results (Omkar, ~90 s, ~220 words)

**[Slide 7: models and protocol]**
We compared eight methods from the course, from a simple weather rule up to the Chronos-2 time-series foundation model, all under one protocol: tune on 2021 to mid-2024, calibrate on the next year, and evaluate once on a held-out 16-month test period. Splits are by time, never shuffled.

**[Slide 8: main result (Figure 08)]**
Here's the headline. In MISO, logistic regression is best, with a test PR-AUC of 0.34, about eight and a half times the 4 percent base rate. A paired day-block bootstrap shows it's significantly better than the rule, the tree models, Naive Bayes and Chronos-2. Only the MLP is close. At our alert threshold it catches 77 percent of spike hours and 78 percent of spike events, at 17 percent precision.

In ERCOT, every learned model beats the rule, but with only 11 test events the confidence intervals overlap, so we can't separate the models there.

**[Slide 9: what carries the signal (Figure 09)]**
Why does a simple linear model win? The ablation answers it. Remove tomorrow's day-ahead price and PR-AUC falls from 0.34 to 0.15. Remove weather or load and nothing changes: the day-ahead market has already priced them in. And the trees fail because MISO's day-ahead prices in the test year went beyond anything seen in training. Trees can't extrapolate; a linear model can.

---

## 4. Trends and news (Avni, ~75 s, ~180 words)

**[Slide 10: spikes and the news behind them (Figure 10)]**
The data also tells a story about the grids themselves, and they moved in opposite directions. The biggest spike clusters line up with documented emergencies: ERCOT's July 2022 conservation appeals and its September 2023 grid emergency, and in MISO the June 2025 heat wave, Winter Storm Fern in January 2026, and the September 2026 heat dome, when MISO set its highest-ever September peak.

**[Slide 11: load vs spikes by year (Figure 11)]**
In ERCOT, average load rose about 17 percent from 2023 to 2026, yet spike hours fell from 132 to just 8 in 2025. The likely reason is a battery boom: ERCOT's battery fleet nearly doubled in 2025 alone, from 7.8 to 13.9 gigawatts, and its market monitor credits storage with fewer spikes.

MISO went the other way. Spike hours grew every year, from 83 to 365, as reserve margins shrank with plant retirements and capacity prices jumped from 30 to over 666 dollars per megawatt-day. These explanations are correlational, but they explain why ERCOT has so few test events, and why the day-ahead price became MISO's dominant signal.

---

## 5. Limitations and close (Trupti, ~45 s, ~120 words)

**[Slide 12: where it fails: surprise spikes]**
So where does GridWatch fall short? When the day-ahead market already sees a spike coming, the model catches 97 percent of those hours in MISO, including all 69 hours of Winter Storm Fern. But for "surprise" spikes, where the day-ahead price stayed low, it catches only 62 percent. Those come from sudden plant outages, wind or solar falling short, or evening ramps nobody priced in. Adding outage data, renewable forecasts and gas prices is the natural next step. ERCOT is also underpowered with only 11 test events.

**[Slide 13: takeaways]**
To sum up: using only what's public at 2 PM the day before, a calibrated logistic regression warns of MISO price spikes at eight and a half times chance, and the day-ahead market price is the key input. Thanks for watching.

---

## Recording notes
- Record in a quiet room; 1080p screen capture of the slides plus your voice is enough (camera optional).
- Leave about 1 second of silence at the start and end of your clip so the cuts are clean.
- File name: `segN_name.mp4` (for example, `seg2_ayush.mp4`). Send to Trupti by Dec 3.
- If you go more than 10 seconds over your budget, trim your lines rather than talking faster.
