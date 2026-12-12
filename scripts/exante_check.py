"""Timing check: do the MISO results hold when tomorrow's day-ahead price is the EX-ANTE one (posted 12:30 CT, before the
14:00 issue time) instead of EX-POST (posted 12:30-15:30 CT)? Everything is refitted; nothing is re-selected.

Usage: python scripts/download/miso_exante.py; python scripts/exante_check.py   -> reports/exante_check.csv
"""
import warnings

import pandas as pd
from sklearn.metrics import average_precision_score

from _common import prepare
from gridwatch.config import load_config
from gridwatch.evaluate import evaluate, paired_bootstrap, pick_threshold
from gridwatch.models import get_model, score
from one_model import BASE, logits, operate
from train import calibrate, fit

warnings.filterwarnings("ignore", category=DeprecationWarning)
cfg = load_config()
ev, gap = cfg["evaluation"], cfg["label"]["event_merge_gap_hours"]
FINAL, C = {**BASE, "prices": True, "balanced": True, "penalty": "l1", "log": True, "monthly": True}, 0.003
exante = pd.read_parquet("data/interim/miso_da_exante.parquet")["da_exante"]

preds, rows = {}, []
for kind in ("ex-post", "ex-ante"):
    d = prepare("MISO", cfg)
    y, m = d["y"]["y_price"], d["masks"]
    if kind == "ex-ante":
        new = exante.reindex(d["X"].index)
        used = m["train"] | m["val"] | m["test"]
        gaps = used & new.isna() & d["X"]["da_price_target"].notna()
        diff = (new - d["X"]["da_price_target"])[used].abs()
        print(f"hours without an ex-ante price (left missing, imputed): {int(gaps.sum())}; "
              f"|ex-ante - ex-post| median {diff.median():.2f}, p99 {diff.quantile(.99):.2f}, max {diff.max():.2f}")
        d["X"]["da_price_target"] = new
    p, thr = {}, {}
    X = d["X"][[c for c in d["X"] if not c.startswith("rel_")]]
    base = calibrate(fit(get_model("logreg", cfg), cfg["models"]["logreg"], X[m["train"]], y[m["train"]], ev),
                     X[m["val"]], y[m["val"]], ev["calibrate"])
    pv = score(base, X[m["val"]])
    p["logreg (section 4.1)"] = pd.Series(score(base, X[m["test"]]), index=X.index[m["test"]])
    thr["logreg (section 4.1)"] = pick_threshold(y[m["val"]].values, pv, ev["min_recall"])
    z, _ = logits(d, FINAL, C, "test")
    p["improved logreg"], thr["improved logreg"] = operate(d, z, True, ev["min_recall"])
    da = d["X"]["da_price_target"].fillna(0)
    p["DA price alone"], thr["DA price alone"] = da[m["test"]], pick_threshold(y[m["val"]].values, da[m["val"]].values, ev["min_recall"])
    for n in p:
        preds[f"{n}, {kind}"] = p[n]
        r = evaluate(y[p[n].index], (p[n] >= thr[n]).astype(float), d["issue_time"][p[n].index], 0.5, gap)
        rows.append({"model": n, "da_price": kind, "precision": r["precision"], "recall": r["recall"],
                     **{f"{v}_pr_auc": average_precision_score(y[m[v]], p[n][m[v][m[v]].index]) for v in ("test", "curated")}})
yt = y[m["test"]]
for ref in ("DA price alone, ex-ante",):
    b = paired_bootstrap(yt, preds, ref=ref)
    print(b.round(3).to_string())
out = pd.DataFrame(rows)
out["lo"], out["hi"], out["p_vs_exante_da_alone"] = (b.loc[[f"{a}, {k}" for a, k in zip(out.model, out.da_price)], c].values for c in ("pr_auc_lo", "pr_auc_hi", "p_value"))
for n in out.model.unique():
    s = paired_bootstrap(yt, {k: preds[f"{n}, {k}"] for k in ("ex-post", "ex-ante")}, ref="ex-post")
    print(n, "ex-ante minus ex-post:", s.loc["ex-ante"].round(3).to_dict())
    out.loc[(out.model == n) & (out.da_price == "ex-ante"), "p_vs_expost"] = s.loc["ex-ante", "p_value"]
out.to_csv(cfg["paths"]["reports"] / "exante_check.csv", index=False)
print(out.round(3).to_string(index=False))
