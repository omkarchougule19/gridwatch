"""Reference without ML: rank hours by the target hour's day-ahead price. Compared with the report's saved models.

Usage: python scripts/da_price_reference.py      -> reports/da_price_reference.csv
"""
import pickle

import pandas as pd
from sklearn.metrics import average_precision_score

from _common import prepare
from gridwatch.config import load_config
from gridwatch.evaluate import paired_bootstrap, pick_threshold
from gridwatch.models import score

REF = "da_price_alone"
cfg, rows = load_config(), []
for region in cfg["regions"]:
    d = prepare(region, cfg)
    y_all, da = d["y"]["y_price"], d["X"]["da_price_target"].fillna(0)
    val = d["masks"]["val"]
    cut = pick_threshold(y_all[val].values, da[val].values, cfg["evaluation"]["min_recall"])  # $/MWh, tuned on validation
    for view in ("val", "test", "curated"):
        m = d["masks"][view]
        y, preds = y_all[m], {REF: da[m]}
        alert = {REF: da[m] >= cut}
        for name in ("logreg-no_rel", "mlp"):
            with open(cfg["paths"]["models"] / f"{name}_{region}_y_price.pkl", "rb") as f:
                s = pickle.load(f)
            X = d["X"][m].drop(columns=s["dropped"])
            preds[name] = pd.Series(score(s["model"], X), index=y.index)
            alert[name] = preds[name] >= s["threshold"]
            # isotonic calibration creates ties, so also score the model before calibration
            raw = s["model"].calibrated_classifiers_[0].estimator
            preds[name + " (uncalibrated)"] = pd.Series(score(raw, X), index=y.index)
        b = paired_bootstrap(y, preds, ref=REF)
        for n, p in preds.items():
            a = alert.get(n)
            rows.append({"region": region, "view": view, "model": n, "pr_auc": average_precision_score(y, p),
                         **b.loc[n].to_dict(), "precision": y[a].mean() if a is not None else None,
                         "recall": a[y == 1].mean() if a is not None else None, "da_alert_usd": cut if n == REF else None})
out = pd.DataFrame(rows)
out.to_csv(cfg["paths"]["reports"] / "da_price_reference.csv", index=False)
print(out.round(3).to_string(index=False))
