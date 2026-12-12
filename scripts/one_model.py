"""One model, improved step by step: logistic regression (CS441 linear-models unit).

Each step changes ONE design decision. C is chosen by time-series CV on train; a step is kept only if it improves
MISO validation PR-AUC (ERCOT has 17 validation spike hours, too few to select on, so it reuses the MISO recipe).

Usage: python scripts/one_model.py            # validation only: the ladder and which steps are kept
       python scripts/one_model.py --test     # also scores the test period + curated windows, writes CSVs and figures
"""
from __future__ import annotations

import argparse
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _common import prepare
from gridwatch.config import PROJECT_ROOT, load_config
from gridwatch.evaluate import evaluate, paired_bootstrap, pick_threshold

NO_REG = 1e6
GRID = {"l2": [0.001, 0.01, 0.1, 1.0], "l1": [0.003, 0.01, 0.03, 0.1]}
BASE = dict(prices=False, balanced=False, penalty=None, log=False, rel=False, monthly=False)
# (name, course idea, the change made on top of the steps kept so far)
STEPS = [
    ("1 Plain logistic regression", "linear classifier", {}),
    ("2 + market price features", "feature design", dict(prices=True)),
    ("3 + class weights", "loss weighting for rare classes", dict(balanced=True)),
    ("4 + L2 penalty", "regularization, cross-validation", dict(penalty="l2")),
    ("5 + L1 instead of L2", "sparsity / feature selection", dict(penalty="l1")),
    ("6 + log prices", "feature transform", dict(log=True)),
    ("7 + relative prices", "feature transform", dict(rel=True)),
    ("8 + monthly retraining", "distribution shift, more data", dict(monthly=True)),
]


def features(X, o):
    X = X[[c for c in X if (o["rel"] or not c.startswith("rel_")) and (o["prices"] or "price" not in c)]].copy()
    if o["log"]:
        cols = [c for c in X if "price" in c and not c.startswith("rel_")]
        X[cols] = np.sign(X[cols]) * np.log1p(X[cols].abs())
    return X


def make(C, o):
    l1 = {"solver": "liblinear", "l1_ratio": 1, "random_state": 0} if o["penalty"] == "l1" else {}
    return Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler()),
                     ("model", LogisticRegression(C=C, class_weight="balanced" if o["balanced"] else None, max_iter=5000, **l1))])


def choose_C(X, y, o):
    """Mean average precision over the time-ordered folds that contain spikes."""
    def cv(C):
        return np.mean([average_precision_score(y.iloc[b], make(C, o).fit(X.iloc[a], y.iloc[a]).decision_function(X.iloc[b]))
                        for a, b in TimeSeriesSplit(4).split(X) if y.iloc[a].any() and y.iloc[b].any()])
    grid = [NO_REG] if o["penalty"] is None else GRID[o["penalty"]]
    s = {C: cv(C) for C in grid}
    best = max(s, key=s.get)
    return best, s[best]


def month_of(index, tz):
    return index.tz_convert(tz).tz_localize(None).to_period("M")


def logits(d, o, C, which):
    """Out-of-sample scores for validation + (optionally) test. Static: one fit on train. Monthly: refit before each
    month on everything older than 48 h before it starts (the first forecast of a month is issued 10 h before it)."""
    X, y, m = features(d["X"], o), d["y"]["y_price"], d["masks"]
    known = m["train"] | m["val"] | m["test"]
    target = m["val"] if which == "val" else m["val"] | m["test"]
    idx = X.index[target]
    if not o["monthly"]:
        model = make(C, o).fit(X[m["train"]], y[m["train"]])
        return pd.Series(model.decision_function(X.loc[idx]), index=idx), model
    out, mo = [], month_of(idx, d["tz"])
    for p in mo.unique():
        t = idx[mo == p]
        past = known & (X.index < t[0] - pd.Timedelta(hours=48))
        model = make(C, o).fit(X[past], y[past])
        out.append(pd.Series(model.decision_function(X.loc[t]), index=t))
    return pd.concat(out), model


def platt(z_fit, y_fit, z):
    """Platt scaling: a 1-D logistic regression that turns scores into calibrated probabilities."""
    lr = LogisticRegression(C=NO_REG).fit(z_fit.to_numpy()[:, None], y_fit)
    return pd.Series(lr.predict_proba(z.to_numpy()[:, None])[:, 1], index=z.index)


def operate(d, z, monthly, min_recall):
    """Calibrated test probabilities and alert flags. Static: calibrate and set the threshold on validation.
    Monthly: do both on the preceding 12 months of out-of-sample scores."""
    y, m = d["y"]["y_price"], d["masks"]
    zt = z[m["test"].reindex(z.index)]
    groups = month_of(zt.index, d["tz"]) if monthly else np.zeros(len(zt))
    P, T = [], []
    for g in pd.unique(groups):
        t = zt[groups == g]
        if monthly:
            end = t.index[0] - pd.Timedelta(hours=48)
            past = z[(z.index < end) & (z.index >= end - pd.DateOffset(months=12))]
        else:
            past = z[m["val"].reindex(z.index)]
        P.append(platt(past, y[past.index], t))
        T.append(pd.Series(pick_threshold(y[past.index].values, platt(past, y[past.index], past).values, min_recall), index=t.index))
    return pd.concat(P), pd.concat(T)


def measure(d, p, thr, gap):
    # evaluate() takes one threshold, so feed it alert flags for the decision metrics and p for the rest
    y, it = d["y"]["y_price"][p.index], d["issue_time"][p.index]
    r = evaluate(y, (p >= thr).astype(float), it, 0.5, gap)
    return {**r, "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p), "threshold": float(thr.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    cfg = load_config()
    gap, min_recall = cfg["label"]["event_merge_gap_hours"], cfg["evaluation"]["min_recall"]
    data = {r: prepare(r, cfg) for r in cfg["regions"]}

    # ---- selection: train CV + validation only ----
    kept, best, rows, runs = dict(BASE), -1.0, [], []
    for name, idea, change in STEPS:
        o = {**kept, **change}
        row = {"step": name, "course_idea": idea}
        Cs = {}
        for r, d in data.items():
            y, m = d["y"]["y_price"], d["masks"]
            Cs[r], cv = choose_C(features(d["X"], o)[m["train"]], y[m["train"]], o)
            z, _ = logits(d, o, Cs[r], "val")
            row |= {f"{r}_C": Cs[r], f"{r}_cv": cv, f"{r}_val": average_precision_score(y[z.index], z)}
        row["kept"] = row["MISO_val"] > best
        if row["kept"]:
            best, kept = row["MISO_val"], o
        rows.append(row)
        runs.append((name, o, Cs, row["kept"]))
    ladder = pd.DataFrame(rows)
    print(ladder.round(3).to_string(index=False))
    for r, d in data.items():
        v = d["masks"]["val"]
        print(f"{r} reference, DA price alone: val {average_precision_score(d['y']['y_price'][v], d['X']['da_price_target'][v].fillna(0)):.3f}")
    print("final recipe:", kept)
    if not args.test:
        return

    # ---- test: every step is scored once, with the recipe already fixed ----
    metrics, sig, final = [], [], {}
    for r, d in data.items():
        y, m = d["y"]["y_price"], d["masks"]
        preds, thrs = {}, {}
        for name, o, Cs, k in runs:
            z, model = logits(d, o, Cs[r], "test")
            preds[name], thrs[name] = operate(d, z, o["monthly"], min_recall)
            if k:
                last = name
                final[r] = dict(name=name, model=model, p=preds[name], thr=thrs[name], cols=list(features(d["X"], o).columns))
        z = d["X"]["da_price_target"][m["val"] | m["test"]].fillna(0)
        ref = "Reference: DA price alone"
        preds[ref], thrs[ref] = operate(d, z, False, min_recall)
        # same monthly recalibration and threshold as the final model, so the operating points compare fairly
        preds[ref + ", monthly"], thrs[ref + ", monthly"] = operate(d, z, True, min_recall)
        for view in ("test", "curated"):
            ix = y.index[m[view]]
            for n in preds:
                metrics.append({"region": r, "view": view, "step": n, **measure(d, preds[n][ix], thrs[n][ix], gap)})
            sig.append(paired_bootstrap(y[ix], {n: p[ix] for n, p in preds.items()}, ref=last)
                       .rename(columns={f"diff_vs_{last}": "diff_vs_final"}).assign(region=r, view=view).rename_axis("step").reset_index())
    metrics, sig = pd.DataFrame(metrics), pd.concat(sig)
    rep = cfg["paths"]["reports"]
    ladder.to_csv(rep / "one_model_ladder_val.csv", index=False)
    metrics.to_csv(rep / "one_model_metrics.csv", index=False)
    sig.to_csv(rep / "one_model_significance.csv", index=False)
    print(metrics[["region", "view", "step", "pr_auc", "precision", "recall", "alert_rate", "event_recall", "false_alarms_per_week", "brier"]].round(4).to_string(index=False))
    print(sig.round(3).to_string(index=False))

    # extra value over the market: the same comparison only on hours the day-ahead market did NOT price as a spike
    for r, d in data.items():
        da = d["X"]["da_price_target"]
        ix = final[r]["p"].index[(da[final[r]["p"].index] < d["price_threshold"])]
        yy = d["y"]["y_price"][ix]
        b = paired_bootstrap(yy, {"final": final[r]["p"][ix], "DA price alone": da[ix]}, ref="final")
        print(f"{r} hours with DA below threshold (base rate {yy.mean():.4f}): final {average_precision_score(yy, final[r]['p'][ix]):.3f}, "
              f"DA alone {average_precision_score(yy, da[ix]):.3f}, p={b.loc['DA price alone', 'p_value']:.3f}")

    d, f = data["MISO"], final["MISO"]
    y, p, da = d["y"]["y_price"][f["p"].index], f["p"], d["X"]["da_price_target"][f["p"].index]
    hit, high = p >= f["thr"], da >= d["price_threshold"]
    for lab, g in (("anticipated (DA already above threshold)", high), ("surprise (DA below threshold)", ~high)):
        s = (y == 1) & g
        print(f"MISO {lab}: {int(s.sum())} spike hours, {hit[s].mean():.1%} caught")
    for r, g in final.items():
        w = pd.Series(g["model"]["model"].coef_[0], index=g["cols"])
        w = w[w != 0].sort_values(key=abs, ascending=False)
        g["w"] = w
        print(f"{r}: {len(w)} of {len(g['cols'])} weights non-zero\n{w.head(12).round(3).to_string()}")
    figures(metrics, sig, ladder, final["MISO"], y, PROJECT_ROOT / "docs" / "visuals")


def figures(metrics, sig, ladder, f, y, out):
    from make_visuals import BLUE, GRAY, MUTED, ORANGE  # also applies the shared plot style

    t = metrics[(metrics.region == "MISO") & (metrics["view"] == "test") & ~metrics.step.str.endswith(", monthly")].merge(sig, on=["region", "view", "step"])
    keep = dict(zip(ladder.step, ladder.kept))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    pos = np.arange(len(t))[::-1]
    col = [GRAY if s.startswith("Ref") or not keep[s] else BLUE for s in t.step]
    ax.barh(pos, t.pr_auc, color=col, height=0.62)
    ax.errorbar(t.pr_auc, pos, xerr=[t.pr_auc - t.pr_auc_lo, t.pr_auc_hi - t.pr_auc], fmt="none", ecolor=MUTED, lw=1)
    for a, v, hi in zip(pos, t.pr_auc, t.pr_auc_hi):
        ax.text(hi + 0.008, a, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(t.base_rate.iloc[0], color=ORANGE, ls="--", lw=1)
    ax.set_yticks(pos, [s if s.startswith("Ref") or keep[s] else s + " (rejected)" for s in t.step])
    ax.set_xlabel("MISO test PR-AUC, 95% day-block bootstrap CI (dashed: random guess)")
    ax.set_title("One model, improved one decision at a time")
    ax.grid(axis="y", visible=False)
    fig.savefig(out / "12_one_model_ladder.png"); plt.close(fig)

    w = f["w"].head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(w.index, w, color=[ORANGE if v > 0 else BLUE for v in w], height=0.62)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("weight per standard deviation (orange raises spike odds, blue lowers)")
    ax.set_title("MISO: largest weights of the final model"); ax.grid(axis="y", visible=False)
    fig.savefig(out / "13_one_model_weights.png"); plt.close(fig)

    p = f["p"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    pr, rc, _ = precision_recall_curve(y, p)
    a.plot(rc, pr, color=BLUE); a.axhline(y.mean(), color=ORANGE, ls="--", lw=1)
    hit = p >= f["thr"]
    a.plot((hit & (y == 1)).sum() / y.sum(), y[hit].mean(), "o", color=ORANGE, label="alert setting in use")
    a.set(xlabel="recall", ylabel="precision", title="MISO test: precision vs recall", ylim=(0, 1.02)); a.legend()
    obs, pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    top = max(obs.max(), pred.max()) * 1.05
    b.plot([0, top], [0, top], color=GRAY, ls="--"); b.plot(pred, obs, "o-", color=BLUE)
    b.set(xlabel="predicted probability", ylabel="observed spike rate", title="MISO test: calibration")
    fig.tight_layout(); fig.savefig(out / "14_one_model_pr_calibration.png"); plt.close(fig)


if __name__ == "__main__":
    main()
