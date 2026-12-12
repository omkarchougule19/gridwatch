# GridWatch

**Day-ahead early warning for electricity price spikes in ERCOT (Texas) and MISO (central US).**

Every day at 2 PM Central, GridWatch estimates the probability that each hour of the next day will be a real-time price spike. A spike is an hour at or above the region's 99th percentile of training prices: $329/MWh in ERCOT and $111/MWh in MISO.

CS 441 Applied Machine Learning, Fall 2026 final project by Omkar Chougule, Trupti Reddy, Ayush Shukla and Avni Wadhwani.

**[Read the report (PDF)](docs/report_final.pdf)** · [Figures](docs/visuals/README.md) · [Final predictions](reports/predictions_final.csv) · [Decision log](DECISIONS.md)

## Results

Test period: July 2025 to October 2026, never used for training or model selection. The score is PR-AUC, where random guessing gives 0.04 in MISO and 0.002 in ERCOT.

| Model | MISO (184 events) | ERCOT (11 events) |
|---|---|---|
| Rule baseline | 0.070 | 0.003 |
| XGBoost | 0.052 | 0.080 |
| Random forest | 0.076 | 0.182 |
| Naive Bayes | 0.157 | 0.090 |
| kNN | 0.190 | 0.229 |
| Chronos-2 (zero-shot / fine-tuned) | 0.199 / 0.214 | 0.016 / 0.021 |
| MLP | 0.305 | 0.114 |
| Logistic regression | 0.343 | 0.238 |
| **Improved logistic regression** | **0.448** | **0.242** |
| *Day-ahead market price alone, no ML* | *0.467* | *0.256* |

![Test PR-AUC of the eight methods and the day-ahead price alone](docs/visuals/08_model_comparison_test.png)

- **Logistic regression is the best of the eight methods in MISO**, significantly better than all the others except the MLP.
- **It does not beat the market.** Ranking hours by tomorrow's day-ahead price alone scores higher. Log prices, an L1 penalty and monthly retraining close most of that gap (p = 0.052 for what remains).
- **Surprise spikes are the hard part.** The first logistic regression catches 97% of MISO spike hours the market had already priced in, but 62% of those it had not.
- **Many alerts are false alarms.** The improved model catches 76% of MISO spike hours at 22% precision.
- **ERCOT is inconclusive**, with only 11 test events.

## How it works

1. **Data:** hourly load and load forecasts (EIA-930), real-time and day-ahead hub prices (ERCOT and MISO), and temperature forecasts as they were issued the day before (NOAA GFS via Open-Meteo).
2. **Features:** about 50, including calendar, lagged prices and load, forecasts, and tomorrow's day-ahead price. Unit tests check for leakage past the 2 PM issue time.
3. **Training:** tuned with time-series cross-validation on data up to June 2024, then calibrated and thresholded on July 2024 to June 2025.
4. **Evaluation:** a continuous 16-month test period plus weather-selected windows that we designed, with significance from a paired day-block bootstrap.

MISO's day-ahead prices in the main table can be posted after 2 PM. Refitting the key models with the version posted at 12:30 PM gives nearly the same scores ([`reports/exante_check.csv`](reports/exante_check.csv)), and the final predictions use that version.

## Setup

Tested with Python 3.13 on Windows.

```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest
```

The tests need no data. To rebuild the data, copy `.env.example` to `.env` and add a free [EIA API key](https://www.eia.gov/opendata/).

## Reproduce the results

The data and trained models are not in the repository. All results CSVs are in `reports/`.

**1. Download the data** (slow; run in Git Bash or another POSIX shell):

```bash
mkdir -p data/interim/chunks
while read -r region start end; do
  python scripts/download/fetch_chunk.py $region $start $end data/interim/chunks
done < scripts/download/chunks.txt
python scripts/download/assemble.py        # builds data/processed/{ERCOT,MISO}.parquet
python scripts/download/miso_exante.py     # MISO prices posted at 12:30 PM
```

**2. Train and evaluate:**

```bash
for m in rule knn naive_bayes random_forest xgboost mlp; do python scripts/train.py --model $m; done
python scripts/train.py --model logreg --drop rel_      # the selected MISO model, saved as logreg-no_rel
```

For the two Chronos-2 models, zip the project as `gridwatch_colab.zip`, with everything inside a top-level folder named `AMLProject` (`pyproject.toml`, `configs/`, `src/`, `scripts/`, `data/external/` and `data/processed/`; leave out `.env` and `.venv`). Run [`notebooks/chronos_colab.ipynb`](notebooks/chronos_colab.ipynb) on a Colab GPU, upload the zip when asked, and put the downloaded files in `models/`. Then:

```bash
python scripts/evaluate.py --tag final --models logreg-no_rel rule knn naive_bayes random_forest xgboost mlp chronos-zeroshot chronos-finetuned
```

**3. Improved model and final predictions:**

| Command | Result |
|---|---|
| `python scripts/da_price_reference.py` | Day-ahead price alone vs the trained models (uses the saved models) |
| `python scripts/one_model.py --test` | Logistic regression improved one step at a time |
| `python scripts/exante_check.py` | MISO price-timing check |
| `python scripts/predict.py` | Warnings for every test hour, in `reports/predictions_final.csv` |
| `python scripts/predict.py --region MISO --date 2026-01-26` | The same, and prints one day's 24-hour warning |

## Repository layout

```
configs/default.yaml     regions, label threshold, splits and model settings
src/gridwatch/           data loading, features, labels, splits, models and metrics
scripts/                 training, evaluation, predictions and figures
scripts/download/        data download and assembly
notebooks/               Chronos-2 zero-shot and fine-tuning (Colab)
data/external/           curated test windows, reviewed by two team members
reports/                 metrics, significance tests and predictions
docs/                    report, figures and supporting notes
tests/                   label, leakage, split and metric tests
```

## More detail

- [`docs/report_one_model.md`](docs/report_one_model.md): how logistic regression was improved step by step
- [`docs/trends_and_news.md`](docs/trends_and_news.md): the grid events behind the spikes, with sources
- [`PROGRESS.md`](PROGRESS.md): what was completed and what was not

Data comes from the U.S. Energy Information Administration, ERCOT, MISO (through [gridstatus](https://github.com/gridstatus/gridstatus)), and NOAA GFS through [Open-Meteo](https://open-meteo.com/). Full references are in the report.
