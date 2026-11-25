#!/usr/bin/env python3
"""
Дополнительный анализ для статьи 2 (раздел 4.8 и проверка тезисов 4.4, 4.7).
Кладётся рядом с train_models.py и использует его функции.

  python analyze_extra.py --data data/processed/dataset.parquet

Выводит:
  1. Топ-15 признаков основной модели (LightGBM all, без F5, схема A) по mean |вклад|.
  2. Термины TF-IDF с наибольшими нагрузками для SVD-компонент из топа.
  3. Кейсы: CVE 2024 из KEV с CVSS < 9, которые модель поставила в топ-500, и что подняло их оценку.
  4. Проверка 4.4: распределение EPSS (день +1) на тесте — доля одинаковых значений.
  5. Проверка 4.7: доля веб-CWE среди CVE с эксплойтом в Exploit-DB по годам.
Всё сохраняется в results/extra/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from train_models import ALL_NO_F5, GBM, HAS_LGB, Features, assemble, load, split

WEB_CWES = {"CWE-79", "CWE-89", "CWE-22", "CWE-352", "CWE-434", "CWE-98", "CWE-601", "CWE-918", "CWE-639"}


def contributions(gm: GBM, X: pd.DataFrame) -> pd.DataFrame | None:
    """Вклады признаков (log-odds), как SHAP для деревьев; без пакета shap."""
    if not HAS_LGB:
        return None
    c = gm.m.booster_.predict(X, num_iteration=gm.best, pred_contrib=True)
    return pd.DataFrame(c[:, :-1], columns=X.columns, index=X.index)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed/dataset.parquet")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results/extra")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)

    df = load(a.data)
    tr, va, te = split(df, 2022, 2023, 2024, "y_kev")
    y_tr, y_va, y_te = (d["y_kev"].astype(int).values for d in (tr, va, te))

    print("Обучаю основную модель (LightGBM all, без F5, схема A)...", flush=True)
    F = Features(seed=a.seed).fit(tr)
    g_tr, g_va, g_te = F.groups(tr), F.groups(va), F.groups(te)
    X_tr, X_va, X_te = (assemble(g, ALL_NO_F5) for g in (g_tr, g_va, g_te))
    gm = GBM(a.seed).fit(X_tr, y_tr, X_va, y_va)
    s = gm.predict(X_te)
    from sklearn.metrics import average_precision_score
    print(f"  деревьев {gm.best}, test PR-AUC {average_precision_score(y_te, s):.4f} (должно быть около 0,10)\n")

    # ---------- 1. важность
    C = contributions(gm, X_te)
    if C is not None:
        imp = C.abs().mean().sort_values(ascending=False)
        kind = "mean |contribution| (log-odds)"
    else:
        imp = pd.Series(getattr(gm.m, "feature_importances_", np.zeros(X_te.shape[1])), index=X_te.columns)
        imp = imp.sort_values(ascending=False)
        kind = "importance"
    imp.head(30).rename(kind).to_csv(out / "top_features.csv")
    print("=== 1. Топ-15 признаков ===")
    print(imp.head(15).round(4).to_string(), "\n")

    # ---------- 2. смысл SVD-компонент
    terms = np.array(F.tfidf.get_feature_names_out())
    rows = []
    for f in [c for c in imp.head(30).index if c.startswith("svd_")][:6]:
        k = int(f.split("_")[1])
        w = F.svd.components_[k]
        pos, neg = terms[np.argsort(-w)[:8]], terms[np.argsort(w)[:5]]
        rows.append({"component": f, "rank": int(imp.index.get_loc(f)) + 1,
                     "top + terms": ", ".join(pos), "top − terms": ", ".join(neg)})
    svd_tab = pd.DataFrame(rows)
    svd_tab.to_csv(out / "svd_terms.csv", index=False)
    print("=== 2. Термины SVD-компонент из топа ===")
    for r in rows:
        print(f"{r['component']} (место {r['rank']}):\n   +  {r['top + terms']}\n   −  {r['top − terms']}")
    print()

    # ---------- 3. кейсы
    rank = pd.Series(s).rank(ascending=False, method="first").astype(int).values
    te = te.assign(score=s, rank=rank)
    cases = te[(te["y_kev"] == 1) & (te["cvss_base_score"] < 9.0) & (te["rank"] <= 500)].sort_values("rank")
    print(f"=== 3. Кейсы: KEV 2024, CVSS < 9, в топ-500 модели — {len(cases)} шт. "
          f"(из {int((te['y_kev'] == 1).sum())} KEV; с CVSS < 9 всего {int(((te['y_kev'] == 1) & (te['cvss_base_score'] < 9)).sum())}) ===")
    case_rows = []
    for i, r in cases.head(8).iterrows():
        drivers = ""
        if C is not None:
            top = C.loc[i].sort_values(ascending=False).head(5)
            drivers = "; ".join(f"{k} {v:+.2f}" for k, v in top.items())
        case_rows.append({"cve_id": r.cve_id, "rank": r["rank"], "cvss": r.cvss_base_score,
                          "vendor": r.vendor, "product": r["product"], "cwe": r.cwe_primary,
                          "drivers": drivers, "description": r.description[:220]})
        print(f"#{r['rank']:>4}  {r.cve_id}  CVSS {r.cvss_base_score}  {r['product']}  {r.cwe_primary}")
        print(f"       {r.description[:220]}")
        if drivers:
            print(f"       подняли оценку: {drivers}")
    pd.DataFrame(case_rows).to_csv(out / "case_studies.csv", index=False)
    print()

    # ---------- 4. EPSS
    e = te["epss_d1"].dropna()
    if len(e):
        mode_val = e.round(5).mode().iloc[0]
        kev_e = te.loc[te["y_kev"] == 1, "epss_d1"].dropna()
        epss_stats = pd.Series({
            "CVE с оценкой EPSS": len(e),
            "уникальных значений": e.round(5).nunique(),
            "самое частое значение": mode_val,
            "доля самого частого значения, %": 100 * (e.round(5) == mode_val).mean(),
            "медиана": e.median(),
            "90-й перцентиль": e.quantile(0.9),
            "доля < 0.001, %": 100 * (e < 0.001).mean(),
            "доля < 0.01, %": 100 * (e < 0.01).mean(),
            "KEV: доля с EPSS < 0.01, %": 100 * (kev_e < 0.01).mean() if len(kev_e) else np.nan,
            "KEV: медиана EPSS": kev_e.median() if len(kev_e) else np.nan,
        })
        epss_stats.to_csv(out / "epss_distribution.csv", header=["value"])
        print("=== 4. Распределение EPSS (день +1), тест 2024 ===")
        print(epss_stats.round(4).to_string(), "\n")

    # ---------- 5. CWE среди Exploit-DB
    edb = df[df["y_edb"] == 1].copy()
    edb["web_cwe"] = edb["cwe_primary"].isin(WEB_CWES)
    g = edb.groupby("year")
    cwe_tab = pd.DataFrame({
        "EDB CVE": g.size(),
        "web CWE, %": (100 * g["web_cwe"].mean()).round(1),
        "CWE-79 XSS, %": (100 * g["cwe_primary"].apply(lambda x: (x == "CWE-79").mean())).round(1),
        "CWE-89 SQLi, %": (100 * g["cwe_primary"].apply(lambda x: (x == "CWE-89").mean())).round(1),
        "in KEV, %": (100 * g["y_kev"].mean()).round(1),
        "top-3 CWE": g["cwe_primary"].apply(lambda x: ", ".join(x.value_counts().index[:3])),
    })
    all_web = df.groupby("year")["cwe_primary"].apply(lambda x: x.isin(WEB_CWES).mean() * 100).round(1)
    cwe_tab["web CWE among all CVE, %"] = all_web
    cwe_tab.to_csv(out / "edb_cwe_by_year.csv")
    print("=== 5. Exploit-DB: доля веб-CWE по годам ===")
    print(cwe_tab.to_string(), "\n")

    # ---------- 6. Утечка через очередь NVD: CPE и источник CVSS по годам
    cov = (df.assign(no_cpe=df["n_cpe"] == 0).groupby(["year", "y_kev"])["no_cpe"].mean().unstack() * 100).round(1)
    cov.columns = ["не KEV: без CPE, %", "KEV: без CPE, %"]
    for k, nm in ((0, "не KEV"), (1, "KEV")):
        cov[f"{nm}: CVSS от NVD, %"] = (df[df["y_kev"] == k].groupby("year")["cvss_source"]
                                        .apply(lambda x: (x == "nvd@nist.gov").mean()) * 100).round(1)
    cov.to_csv(out / "nvd_coverage_by_year.csv")
    print("=== 6. Покрытие CPE и источник CVSS по годам ===")
    print(cov.to_string(), "\n")

    # ---------- 7. Устойчивость к очереди NVD: CVE с CPE и модель без F3, F6
    from sklearn.metrics import roc_auc_score
    from train_models import boot_indices, paired_test, prec_rec_at_k, rf_model
    no_enrich = ["F1_cvss", "F2_cwe", "F4_text_kw", "F4_text_svd"]
    Xn = [assemble(g, no_enrich) for g in (g_tr, g_va, g_te)]
    print("Обучаю модель без F3, F6 и RF для проверки устойчивости...", flush=True)
    preds = {"CVSS base score": te["cvss_base_score"].fillna(0).values,
             "EPSS (day +1)": te["epss_d1"].values,
             "GBM all (no F5)": s,
             "GBM without F3, F6": GBM(a.seed).fit(Xn[0], y_tr, Xn[1], y_va).predict(Xn[2]),
             "RF all (no F5)": rf_model(X_tr, y_tr, a.seed).predict_proba(X_te)[:, 1]}
    has_cpe = (te["n_cpe"] > 0).values
    has_epss = te["epss_d1"].notna().values
    rows = []
    for sname, m in (("Весь тест", np.ones(len(te), bool)), ("Только с CPE", has_cpe),
                     ("С CPE и EPSS", has_cpe & has_epss)):
        for mname, sc in preds.items():
            sc = np.asarray(sc, float)[m]
            if np.isnan(sc).any():
                continue
            yy = y_te[m]
            rows.append({"subset": sname, "n": int(m.sum()), "KEV": int(yy.sum()), "model": mname,
                         "ROC-AUC": roc_auc_score(yy, sc), "PR-AUC": average_precision_score(yy, sc),
                         "P@100": prec_rec_at_k(yy, sc, 100)[0], "R@1000": prec_rec_at_k(yy, sc, 1000)[1]})
    rob = pd.DataFrame(rows)
    rob.to_csv(out / "cpe_subset_metrics.csv", index=False)
    tests = []
    for ref, m, lab in (("CVSS base score", has_cpe, "с CPE"), ("EPSS (day +1)", has_cpe & has_epss, "с CPE и EPSS")):
        b = boot_indices(int(m.sum()), 1000, a.seed)
        for mname in ("GBM all (no F5)", "GBM without F3, F6", "RF all (no F5)"):
            tests.append({"model": mname, "vs": ref, "subset": lab,
                          **paired_test(y_te[m], np.asarray(preds[mname])[m], np.asarray(preds[ref], float)[m], b)})
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "cpe_subset_tests.csv", index=False)
    flag = te["cvss_base_score"].fillna(0).values[has_cpe] >= 9
    yy, k = y_te[has_cpe], int(flag.sum())
    idx = np.argsort(-np.asarray(s)[has_cpe])[:k]
    print("=== 7. Устойчивость к очереди NVD ===")
    print(rob.round(4).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    print(f"CVE с CPE: CVSS>=9 отмечает {k}, recall {yy[flag].sum() / yy.sum():.3f}; "
          f"GBM top-{k}: recall {yy[idx].sum() / yy.sum():.3f}\n")

    # ---------- 8. Версии библиотек (для раздела 3.6)
    import importlib, platform
    vers = {"python": platform.python_version()}
    for lib in ("pandas", "numpy", "sklearn", "lightgbm", "shap", "scipy"):
        try:
            vers[lib] = importlib.import_module(lib).__version__
        except Exception:  # noqa: BLE001
            vers[lib] = "not installed"
    pd.Series(vers).to_csv(out / "versions.csv", header=["version"])
    print("=== 8. Версии библиотек ===")
    print(pd.Series(vers).to_string(), "\n")
    print(f"Сохранено в {out.resolve()}")


if __name__ == "__main__":
    main()
