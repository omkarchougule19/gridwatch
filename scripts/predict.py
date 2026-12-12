"""Final predictions: the improved logistic regression (docs/report_one_model.md), one 24-hour warning per day.

Each month is predicted by a model fitted, calibrated and thresholded only on data from before that month. MISO uses the
EX-ANTE day-ahead price for the target hour, so every input is public at 14:00 CT the day before.

Usage: python scripts/predict.py                                    # all test days -> reports/predictions_final.csv
       python scripts/predict.py --region MISO --date 2026-01-26    # also print one day's warning
Needs data/processed/*.parquet and, for MISO, data/interim/miso_da_exante.parquet (scripts/download/miso_exante.py).
"""
import argparse
import warnings

import pandas as pd

from _common import prepare
from gridwatch.config import load_config
from one_model import BASE, logits, measure, operate

FINAL = {**BASE, "prices": True, "balanced": True, "penalty": "l1", "log": True, "monthly": True}
C = 0.003  # chosen by time-series CV on train, both regions (reports/one_model_ladder_val.csv)


def predict(region, cfg):
    d = prepare(region, cfg)
    if region == "MISO":
        d["X"]["da_price_target"] = pd.read_parquet("data/interim/miso_da_exante.parquet")["da_exante"].reindex(d["X"].index)
    z, _ = logits(d, FINAL, C, "test")
    p, thr = operate(d, z, True, cfg["evaluation"]["min_recall"])
    r = measure(d, p, thr, cfg["label"]["event_merge_gap_hours"])
    print(f"{region}: PR-AUC {r['pr_auc']:.3f}, recall {r['recall']:.1%}, precision {r['precision']:.1%}, "
          f"events {r['events_caught']}/{r['n_events']}")
    return pd.DataFrame({
        "region": region,
        "issued_local": d["issue_time"][p.index].dt.tz_convert(d["tz"]).dt.strftime("%Y-%m-%d %H:%M"),
        "hour_local": p.index.tz_convert(d["tz"]).strftime("%Y-%m-%d %H:%M%z"),
        "p_spike": p.round(5), "alert_threshold": thr.round(5), "alert": (p >= thr).astype(int),
        "actual_price": d["df"]["rt_price"][p.index].round(2), "actual_spike": d["y"]["y_price"][p.index],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", choices=["ERCOT", "MISO"])
    ap.add_argument("--date", help="local day to print, within the test period (2025-07-01 to 2026-10-31)")
    a = ap.parse_args()
    if bool(a.region) != bool(a.date):
        ap.error("use --region and --date together")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    cfg = load_config()
    out = pd.concat([predict(r, cfg) for r in cfg["regions"]])
    out.to_csv(cfg["paths"]["reports"] / "predictions_final.csv", index=False)
    if a.date:
        day = out[(out.region == a.region) & out.hour_local.str.startswith(a.date)]
        if day.empty:
            ap.error(f"no predictions for {a.date}")
        print(day.drop(columns="region").to_string(index=False))


if __name__ == "__main__":
    main()
