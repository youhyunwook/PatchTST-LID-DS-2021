"""python -m ppe report -> report/rows.csv, report/per_scenario.csv, SUMMARY.md"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .__main__ import ROOT, EXP, FOLDS, SOURCES

G2F = FOLDS[1:]
VARS = ("top3", "mil_valcv_nolen")


def f3(x):
    return "–" if x is None or pd.isna(x) else f"{x:.3f}"


def macro(pred, y):
    from sgraph.report import f1
    return f1(pred, y)


def report(cfg):
    from loso.folds import table
    from sgraph.report import select_threshold
    prep = cfg["paths"]["prepared"]
    scen_v, vy = table(prep, "val")
    scen_t, ty = table(prep, "test")
    N = ty == 0
    rows, per = [], []
    srcs = [(s, ROOT / "runs") for s in SOURCES] + [("lstm_syscall", EXP / "loso_unseen_attack" / "runs")]
    for src, base in srcs:
        for fold in FOLDS:
            for sd in (42, 43, 44):
                d = base / src / fold / f"seed_{sd}"
                if not (d / "results.json").exists():
                    continue
                for v in VARS:
                    z = np.load(d / f"preds_{v}.npz")
                    vp, tp = z["val_p"], z["test_p"]
                    keep = np.ones(len(vy), bool) if fold == "ALL_SEEN" else ~((scen_v == fold) & (vy == 1))
                    thr = select_threshold(vy[keep], vp[keep], float(cfg["loso"]["max_fpr"]))
                    r = {"source": src, "fold": fold, "seed": sd, "aggr": v}
                    q99 = np.quantile(tp[N], 0.99)
                    if fold == "ALL_SEEN":
                        r.update({f"seen_{k}": x for k, x in macro(tp >= thr, ty).items()})
                        r["seen_auroc"] = float(roc_auc_score(ty, tp))
                        r["seen_tpr@1%"] = float((tp[ty == 1] > q99).mean())
                        for s in np.unique(scen_t):
                            A = (scen_t == s) & (ty == 1)
                            per.append({"source": src, "seed": sd, "aggr": v, "scenario": s,
                                        "seen_recall": float((tp[A] >= thr).mean()), "seen_tpr@1%": float((tp[A] > q99).mean())})
                    else:
                        A = (scen_t == fold) & (ty == 1)
                        m = scen_t == fold
                        r.update({"recall": float((tp[A] >= thr).mean()), "tpr@1%": float((tp[A] > q99).mean()),
                                  "auroc_in": float(roc_auc_score(ty[m], tp[m])),
                                  "auroc_all": float(roc_auc_score(np.r_[np.ones(A.sum()), np.zeros(N.sum())], np.r_[tp[A], tp[N]])),
                                  "fpr": float((tp[N] >= thr).mean())})
                    rows.append(r)
    df = pd.DataFrame(rows)
    pf = pd.DataFrame(per)
    rep = ROOT / "report"
    rep.mkdir(exist_ok=True)
    df.to_csv(rep / "rows.csv", index=False)
    pf.to_csv(rep / "per_scenario.csv", index=False)
    run_min = {}
    for src in SOURCES:
        ts = [json.loads((p / "results.json").read_text())["runtime_total_s"] for p in (ROOT / "runs" / src).glob("*/seed_*") if (p / "results.json").exists()]
        run_min[src] = (np.mean(ts) / 60 if ts else np.nan, len(ts))

    S = df[df.fold == "ALL_SEEN"].groupby(["aggr", "source"])
    Sm, Ss, Sn = S.mean(numeric_only=True), S.std(numeric_only=True), S.seed.nunique()
    U = df[df.fold != "ALL_SEEN"].groupby(["aggr", "source", "seed"]).mean(numeric_only=True).groupby(["aggr", "source"])
    Um, Us = U.mean(), U.std()
    order = ["pt_mean", "pt_lin", "pt_lin_p4", "pt_lin_ov", "mamba", "lstm_syscall"]
    pm = lambda M, Sd, k, key: f"{f3(M.loc[k, key])}" + ("" if pd.isna(Sd.loc[k, key]) else f" ± {Sd.loc[k, key]:.3f}")
    md = ["# P2 결과: PatchTST patch 임베딩 (자동 생성, `python -m ppe report`)", "",
          "설계와 사전 고정은 [README.md](README.md)에 있습니다. 칸은 seed 평균 ± seed 표준편차(괄호 = seed 수). `lstm_syscall`은 loso_unseen_attack의 기존 결과(참고)입니다.", "",
          "## 실행", "", "| 소스 | 끝난 run | run당 시간 |", "|---|---|---|"]
    md += [f"| `{s}` | {run_min[s][1]} | {run_min[s][0]:.0f}분 |" for s in SOURCES]
    for agg in VARS:
        md += ["", f"## 집계 `{agg}`", "", "### 본 공격 (ALL_SEEN, test)", "",
               "| 소스 | seed | AUROC | macro-F1 | 재현율 | 오탐률 | TPR@1% |", "|---|---|---|---|---|---|---|"]
        for s in order:
            k = (agg, s)
            if k in Sm.index:
                md.append(f"| `{s}` | {Sn.loc[k]} | {pm(Sm, Ss, k, 'seen_auroc')} | {pm(Sm, Ss, k, 'seen_macro_f1')} | {f3(Sm.loc[k, 'seen_recall'])} | "
                          f"{f3(Sm.loc[k, 'seen_fpr'])} | {pm(Sm, Ss, k, 'seen_tpr@1%')} |")
        md += ["", "### 처음 보는 공격 (G2 fold 4개 평균)", "",
               "| 소스 | 재현율 | TPR@1% | AUROC (시나리오 안) | AUROC (전체 정상) | 오탐률 |", "|---|---|---|---|---|---|"]
        for s in order:
            k = (agg, s)
            if k in Um.index:
                md.append(f"| `{s}` | {pm(Um, Us, k, 'recall')} | {pm(Um, Us, k, 'tpr@1%')} | {pm(Um, Us, k, 'auroc_in')} | {pm(Um, Us, k, 'auroc_all')} | {f3(Um.loc[k, 'fpr'])} |")
        F = df[(df.fold != "ALL_SEEN") & (df["aggr"] == agg)].groupby(["fold", "source"]).mean(numeric_only=True)
        md += ["", "fold별 재현율 / AUROC(시나리오 안):", "", "| fold | " + " | ".join(f"`{s}`" for s in order) + " |", "|---" * (len(order) + 1) + "|"]
        for f in G2F:
            md.append(f"| {f} | " + " | ".join(f"{f3(F.loc[(f, s), 'recall'])} / {f3(F.loc[(f, s), 'auroc_in'])}" if (f, s) in F.index else "–" for s in order) + " |")
        P = pf[pf["aggr"] == agg].groupby(["scenario", "source"]).mean(numeric_only=True)
        md += ["", "본 공격의 시나리오별 TPR@1%:", "", "| 시나리오 | " + " | ".join(f"`{s}`" for s in order) + " |", "|---" * (len(order) + 1) + "|"]
        for sc in sorted(pf.scenario.unique()):
            md.append(f"| {sc} | " + " | ".join(f3(P.loc[(sc, s), 'seen_tpr@1%']) if (sc, s) in P.index else "–" for s in order) + " |")
    k0, k1 = ("top3", "pt_mean"), ("top3", "pt_lin")
    if k0 in Sm.index and k1 in Sm.index:
        da = Sm.loc[k1, "seen_auroc"] - Sm.loc[k0, "seen_auroc"]
        dm = Sm.loc[k1, "seen_macro_f1"] - Sm.loc[k0, "seen_macro_f1"]
        v = "채택" if da >= 0.01 and dm >= 0 else "기각"
        md += ["", "## 판정 (사전 고정)", "",
               f"`pt_lin` − `pt_mean` (`top3`, seed {Sn.loc[k1]} / {Sn.loc[k0]}개): 본 공격 AUROC {da:+.3f}, macro-F1 {dm:+.3f} → **{v}** "
               "(기준: AUROC +0.01 이상, macro-F1 하락 없음)."]
        if k0 in Um.index and k1 in Um.index:
            md.append(f"처음 보는 공격 재현율 차이: {Um.loc[k1, 'recall'] - Um.loc[k0, 'recall']:+.3f} (±0.05 이상만 해석).")
        json.dump({"d_auroc": da, "d_macro_f1": dm, "verdict": v}, open(rep / "verdict.json", "w"))
    (ROOT / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
