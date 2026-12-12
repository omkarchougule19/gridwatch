# Project status (December 12, 2026)

The analysis, report and final predictions are complete. The reasoning behind each choice is in [DECISIONS.md](DECISIONS.md).

## Completed
- Hourly dataset for ERCOT (Apr 2021 to Oct 2026) and MISO (Jan 2023 to Oct 2026)
- Eight methods compared under one protocol, including Chronos-2 zero-shot and fine-tuned
- Feature ablations and scale-free price features (DECISIONS.md sections 21 to 23)
- Curated extreme-weather windows, reviewed by two team members (section 26)
- Improved logistic regression and the comparison with the day-ahead price alone (section 27)
- MISO price-timing check (section 28)
- Final predictions for every test hour (`scripts/predict.py`)
- Final report (`docs/report_final.pdf`, source in `docs/report.md`)

## Not completed
- **Operator-alert label:** the code supports it, but `data/external/alerts.csv` was never filled in, so no results use it.
- **Chronos-2 with the day-ahead price as an input:** left as future work.
- **More regions or a lower ERCOT threshold:** we kept the 99th percentile definition, so ERCOT has only 11 test events.
