#!/usr/bin/env python3
"""
Обучение и оценка моделей прогнозирования эксплуатируемости уязвимостей (статья 2), версия 2.

Вход:  data/processed/dataset.(parquet|csv) из build_dataset.py
Выход: results/scheme_X/  (метрики, тесты значимости, устойчивость по seed, абляция, графики)

Схемы разметки:
  A (основная):       y_kev       — CVE попала в CISA KEV (когда-либо, на дату снимка)
  B (дополнительная): y_any_365d  — KEV ∪ Exploit-DB ∪ Metasploit в течение 365 дней
Разбиение по времени: train <= --train-end, val = --val-year, test = --test-year.

Изменения v2:
  * LightGBM: без ранней остановки по шумной валидации; число деревьев выбирается
    по сглаженной кривой PR-AUC на валидации (не меньше --min-trees); умеренный вес класса.
  * Модели в двух вариантах: без F5 (ссылки NVD, возможна утечка) и с F5.
  * Парный bootstrap-тест: модель против EPSS и против CVSS (ΔPR-AUC, 95% CI, p).
  * Устойчивость: --n-seeds запусков, среднее ± ст. отклонение.
  * Пошаговая абляция на LightGBM и Random Forest.

Запуск:
  python train_models.py --data data/processed/dataset.parquet --scheme A
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
log = logging.getLogger("train")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGB = False

SCHEMES = {"A": "y_kev", "B": "y_any_365d"}
CVSS_CAT = ["AC", "PR", "UI", "S", "C", "I", "A"]
CVSS_NUM = ["cvss_base_score", "cvss_exploitability", "cvss_impact"]
PRODUCT_NUM = ["n_cpe", "n_vendors", "cpe_part_a", "cpe_part_o", "cpe_part_h"]
REF_COLS = ["n_refs", "ref_patch", "ref_vendor_advisory", "ref_third_party_advisory", "ref_github"]
VENDOR_HIST = ["vendor_prior_cves", "vendor_prior_kev", "vendor_prior_kev_rate"]
TOP_K = (100, 500, 1000)

STRUCT_NO_F5 = ["F1_cvss", "F2_cwe", "F3_product", "F4_text_kw", "F6_vendor_hist"]
ALL_NO_F5 = STRUCT_NO_F5 + ["F4_text_svd"]
ALL_F5 = ALL_NO_F5 + ["F5_refs"]

MAIN_GBM = "GBM all (no F5)"
MAIN_RF = "RF all (no F5)"

ABLATIONS = {          # пошаговое добавление групп; последние две строки — вклад F5
    "F1 CVSS": ["F1_cvss"],
    "F1+F2 CWE": ["F1_cvss", "F2_cwe"],
    "F1+F2+F3 product": ["F1_cvss", "F2_cwe", "F3_product"],
    "F1+F2+F3+F6 vendor history": ["F1_cvss", "F2_cwe", "F3_product", "F6_vendor_hist"],
    "+F4 keywords": STRUCT_NO_F5,
    "F4 text only (kw+SVD)": ["F4_text_kw", "F4_text_svd"],
    "All without F5 (main)": ALL_NO_F5,
    "All + F5 refs": ALL_F5,
}


# --------------------------------------------------------------------------- #
# Данные
# --------------------------------------------------------------------------- #
def load(path: str) -> pd.DataFrame:
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, low_memory=False)
    df["published"] = pd.to_datetime(df["published"])
    df["year"] = df["published"].dt.year
    df["description"] = df["description"].fillna("")
    for c in df.columns:
        if c.startswith(("kw_", "ref_", "cpe_part_", "leak_")) or c == "horizon_observable":
            df[c] = (df[c].astype(str).str.lower().isin(["true", "1"]).astype(int)
                     if df[c].dtype == object else df[c].fillna(0).astype(int))
    return df


def split(df, train_end, val_year, test_year, label):
    tr = df[df["year"] <= train_end]
    va = df[df["year"] == val_year]
    te = df[df["year"] == test_year]
    if label.endswith("d"):                      # метки с горизонтом: только наблюдаемые
        va = va[va["horizon_observable"] == 1]
        te = te[te["horizon_observable"] == 1]
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Признаки (все кодировщики обучаются только на train)
# --------------------------------------------------------------------------- #
class Features:
    def __init__(self, top_cwe=50, top_vendor=50, tfidf_max=30000, svd_dim=100, seed=42):
        self.top_cwe, self.top_vendor = top_cwe, top_vendor
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=tfidf_max,
                                     sublinear_tf=True, stop_words="english")
        self.svd = TruncatedSVD(n_components=svd_dim, random_state=seed)

    def fit(self, tr):
        self.cwes = tr["cwe_primary"].value_counts().index[:self.top_cwe].tolist()
        self.vendors = tr["vendor"].value_counts().index[:self.top_vendor].tolist()
        self.cvss_levels = {c: sorted(tr[c].dropna().unique().tolist()) for c in CVSS_CAT}
        self.cvss_median = {c: tr[c].median() for c in CVSS_NUM}
        self.vendor_freq = tr["vendor"].value_counts(normalize=True)
        self.kw_cols = sorted(c for c in tr.columns if c.startswith("kw_")) + ["desc_len"]
        self.svd.fit(self.tfidf.fit_transform(tr["description"]))
        return self

    def groups(self, df):
        g = {}
        f1 = pd.DataFrame(index=df.index)
        for c in CVSS_CAT:
            for lvl in self.cvss_levels[c]:
                f1[f"{c}={lvl}"] = (df[c] == lvl).astype(int)
        for c in CVSS_NUM:
            f1[c] = df[c].fillna(self.cvss_median[c])
        g["F1_cvss"] = f1
        cwe = df["cwe_primary"].where(df["cwe_primary"].isin(self.cwes), "other")
        g["F2_cwe"] = pd.get_dummies(cwe, prefix="cwe").reindex(
            columns=[f"cwe_{c}" for c in self.cwes + ["other"]], fill_value=0).astype(int)
        ven = df["vendor"].where(df["vendor"].isin(self.vendors), "other")
        f3 = pd.get_dummies(ven, prefix="vendor").reindex(
            columns=[f"vendor_{v}" for v in self.vendors + ["other"]], fill_value=0).astype(int)
        f3["vendor_freq"] = df["vendor"].map(self.vendor_freq).fillna(0)
        for c in PRODUCT_NUM:
            f3[c] = df[c]
        g["F3_product"] = f3
        g["F4_text_kw"] = df[self.kw_cols].astype(float)
        svd = self.svd.transform(self.tfidf.transform(df["description"]))
        g["F4_text_svd"] = pd.DataFrame(svd, index=df.index,
                                        columns=[f"svd_{i}" for i in range(svd.shape[1])])
        g["F5_refs"] = df[REF_COLS].astype(float)
        g["F6_vendor_hist"] = df[VENDOR_HIST].astype(float)
        return g


def assemble(groups, names):
    X = pd.concat([groups[n] for n in names], axis=1)
    cols = X.columns.str.replace(r"[^0-9A-Za-z_=.\-]", "_", regex=True)   # требование LightGBM
    X.columns = [f"{c}__{i}" if dup else c
                 for i, (c, dup) in enumerate(zip(cols, pd.Index(cols).duplicated()))]
    return X


# --------------------------------------------------------------------------- #
# Модели
# --------------------------------------------------------------------------- #
class GBM:
    """LightGBM с выбором числа деревьев по сглаженной кривой PR-AUC на валидации."""

    def __init__(self, seed=42, n_trees=1000, min_trees=200, lr=0.03):
        self.seed, self.n_trees, self.min_trees, self.lr = seed, n_trees, min_trees, lr

    def fit(self, X_tr, y_tr, X_va, y_va):
        pos = max(y_tr.mean(), 1e-4)
        if HAS_LGB:
            ev = {}
            self.m = lgb.LGBMClassifier(
                n_estimators=self.n_trees, learning_rate=self.lr, num_leaves=31,
                min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                reg_lambda=5.0, scale_pos_weight=float(np.sqrt((1 - pos) / pos)),
                random_state=self.seed, verbose=-1)
            self.m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="average_precision",
                       callbacks=[lgb.record_evaluation(ev)])
            curve = pd.Series(ev["valid_0"]["average_precision"])
            smooth = curve.rolling(50, min_periods=1, center=True).mean()
            self.best = int(smooth.iloc[self.min_trees - 1:].idxmax()) + 1
            self.val_ap = float(curve.iloc[self.best - 1])
        else:
            self.m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
                                                    class_weight="balanced", early_stopping=False,
                                                    random_state=self.seed)
            self.m.fit(X_tr, y_tr)
            self.best, self.val_ap = 400, float("nan")
        return self

    def predict(self, X):
        if HAS_LGB:
            return self.m.predict_proba(X, num_iteration=self.best)[:, 1]
        return self.m.predict_proba(X)[:, 1]

    def shap_model(self):
        if HAS_LGB:
            return lgb.Booster(model_str=self.m.booster_.model_to_string(num_iteration=self.best))
        return self.m


def rf_model(X_tr, y_tr, seed, n_trees=400):
    m = RandomForestClassifier(n_estimators=n_trees, min_samples_leaf=5, max_features="sqrt",
                               class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
    return m.fit(X_tr, y_tr)


# --------------------------------------------------------------------------- #
# Метрики и тесты
# --------------------------------------------------------------------------- #
def prec_rec_at_k(y, s, k):
    k = min(k, len(y))
    idx = np.argsort(-s, kind="stable")[:k]
    tp = y[idx].sum()
    return tp / k, tp / max(y.sum(), 1)


def boot_indices(n, n_boot, seed):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(n_boot)]


def metrics(y, s, boots):
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    out = {"n": len(y), "positives": int(y.sum())}
    if 0 < y.sum() < len(y):
        out["ROC-AUC"] = roc_auc_score(y, s)
        out["PR-AUC"] = average_precision_score(y, s)
        if boots:
            bs = [average_precision_score(y[i], s[i]) for i in boots if y[i].sum() > 0]
            out["PR-AUC 95% CI"] = f"[{np.percentile(bs, 2.5):.3f}; {np.percentile(bs, 97.5):.3f}]"
        for k in TOP_K:
            out[f"P@{k}"], out[f"R@{k}"] = prec_rec_at_k(y, s, k)
        if 0 <= s.min() and s.max() <= 1:
            out["Brier"] = brier_score_loss(y, s)
    return out


def table(preds, y, boots, mask=None):
    rows = []
    for name, s in preds.items():
        s = np.asarray(s)
        yy, ss = (y, s) if mask is None else (y[mask], s[mask])
        rows.append({"model": name, **metrics(yy, ss, boots)})
    return pd.DataFrame(rows).set_index("model")


def paired_test(y, s_model, s_ref, boots):
    """Парный bootstrap: ΔPR-AUC = модель − эталон, 95% CI и двусторонний p."""
    y = np.asarray(y).astype(int)
    d = [average_precision_score(y[i], s_model[i]) - average_precision_score(y[i], s_ref[i])
         for i in boots if y[i].sum() > 0]
    d = np.array(d)
    delta = average_precision_score(y, s_model) - average_precision_score(y, s_ref)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"ΔPR-AUC": delta, "Δ 95% CI": f"[{np.percentile(d, 2.5):.3f}; {np.percentile(d, 97.5):.3f}]",
            "p-value": max(p, 1 / len(d))}


def threshold_rules(te, y, preds_main):
    rows = []
    n_pos = max(y.sum(), 1)
    for thr in (7.0, 9.0):
        flag = (te["cvss_base_score"].fillna(0) >= thr).values
        tp = (flag & (y == 1)).sum()
        rows.append({"rule": f"CVSS >= {thr}", "flagged": int(flag.sum()), "flagged_%": 100 * flag.mean(),
                     "precision": tp / max(flag.sum(), 1), "recall": tp / n_pos})
        # модель при том же объёме работы (столько же CVE в топе)
        for name, s in preds_main.items():
            idx = np.argsort(-np.asarray(s), kind="stable")[:int(flag.sum())]
            tp_m = y[idx].sum()
            rows.append({"rule": f"{name}, top-{int(flag.sum())} (same workload)",
                         "flagged": int(flag.sum()), "flagged_%": 100 * flag.mean(),
                         "precision": tp_m / max(flag.sum(), 1), "recall": tp_m / n_pos})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Графики и важность
# --------------------------------------------------------------------------- #
def plot_pr(preds, y, out, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, s in preds.items():
        if name == "Random":
            continue
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, lw=1.6, ls="--" if "+ F5" in name else "-",
                label=f"{name} (AP={average_precision_score(y, s):.3f})")
    ax.axhline(y.mean(), color="grey", ls="--", lw=1, label=f"Random (AP={y.mean():.4f})")
    ax.set(xlabel="Recall", ylabel="Precision", title=title, xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def importance(gbm: GBM, X_te, out, top=25):
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Xs = X_te.sample(min(3000, len(X_te)), random_state=0)
        sv = shap.TreeExplainer(gbm.shap_model()).shap_values(Xs)
        sv = sv[1] if isinstance(sv, list) else sv
        imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
        shap.summary_plot(sv, Xs, max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(out / "shap_summary.png", dpi=200)
        plt.close()
        kind = "mean_abs_SHAP"
    except Exception as e:  # noqa: BLE001
        log.info("  SHAP недоступен (%s): встроенная важность", type(e).__name__)
        m = gbm.m
        if hasattr(m, "booster_"):
            imp = pd.Series(m.booster_.feature_importance("gain", iteration=gbm.best), index=X_te.columns)
        elif hasattr(m, "feature_importances_"):
            imp = pd.Series(m.feature_importances_, index=X_te.columns)
        else:
            imp = pd.Series(0.0, index=X_te.columns)
        imp, kind = imp.sort_values(ascending=False), "gain"
    imp.head(top).rename(kind).to_csv(out / "feature_importance_top.csv")
    return imp.head(top)


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/processed/dataset.parquet")
    p.add_argument("--scheme", choices=list(SCHEMES), default="A")
    p.add_argument("--train-end", type=int, default=2022)
    p.add_argument("--val-year", type=int, default=2023)
    p.add_argument("--test-year", type=int, default=2024)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--n-trees", type=int, default=1000)
    p.add_argument("--min-trees", type=int, default=200)
    p.add_argument("--no-ablation", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    t0 = time.time()
    label = SCHEMES[a.scheme]
    out = Path(a.out) / f"scheme_{a.scheme}"
    out.mkdir(parents=True, exist_ok=True)

    # ---------- данные
    df = load(a.data)
    tr, va, te = split(df, a.train_end, a.val_year, a.test_year, label)
    y_tr, y_va, y_te = (d[label].astype(int).values for d in (tr, va, te))
    summary = pd.DataFrame({
        "years": [f"{tr.year.min()}–{a.train_end}", str(a.val_year), str(a.test_year)],
        "n": [len(tr), len(va), len(te)], "positives": [y_tr.sum(), y_va.sum(), y_te.sum()],
        "prevalence_%": [100 * y_tr.mean(), 100 * y_va.mean(), 100 * y_te.mean()]},
        index=["train", "val", "test"])
    summary.to_csv(out / "split_summary.csv")
    log.info("Схема %s, метка %s\n%s", a.scheme, label, summary.round(3).to_string())

    log.info("Признаки (кодировщики и TF-IDF обучаются на train)")
    F = Features(seed=a.seed).fit(tr)
    g_tr, g_va, g_te = F.groups(tr), F.groups(va), F.groups(te)
    X = {name: tuple(assemble(g, gs) for g in (g_tr, g_va, g_te))
         for name, gs in {"struct": STRUCT_NO_F5, "all": ALL_NO_F5, "all_f5": ALL_F5}.items()}

    # ---------- модели (seed = a.seed)
    preds, gbms, info = {}, {}, {}
    preds["CVSS base score"] = te["cvss_base_score"].fillna(0).values
    preds["Random"] = np.random.default_rng(a.seed).random(len(te))

    sc = StandardScaler().fit(X["struct"][0])
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)
    lr.fit(sc.transform(X["struct"][0]), y_tr)
    preds["LogReg struct (no F5)"] = lr.predict_proba(sc.transform(X["struct"][2]))[:, 1]

    T_tr, T_te = F.tfidf.transform(tr["description"]), F.tfidf.transform(te["description"])
    tlr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, solver="liblinear").fit(T_tr, y_tr)
    preds["Text TF-IDF + LogReg"] = tlr.predict_proba(T_te)[:, 1]
    log.info("  LogReg и текстовая модель готовы")

    for key, nm in (("struct", "struct (no F5)"), ("all", "all (no F5)"), ("all_f5", "all + F5")):
        Xtr, Xva, Xte = X[key]
        preds[f"RF {nm}"] = rf_model(Xtr, y_tr, a.seed).predict_proba(Xte)[:, 1]
        gm = GBM(a.seed, a.n_trees, a.min_trees).fit(Xtr, y_tr, Xva, y_va)
        preds[f"GBM {nm}"], gbms[nm] = gm.predict(Xte), gm
        info[f"GBM {nm}"] = {"trees": gm.best, "val_PR-AUC": gm.val_ap}
        log.info("  RF и GBM %-15s готовы (GBM: деревьев %d, val PR-AUC %.4f)", nm, gm.best, gm.val_ap)
    pd.DataFrame(info).T.to_csv(out / "gbm_selected_trees.csv")

    # ---------- метрики
    log.info("Метрики (bootstrap %d)", a.n_boot)
    boots = boot_indices(len(te), a.n_boot, a.seed)
    main_tab = table(preds, y_te, boots)
    main_tab.to_csv(out / "metrics_main.csv")
    # Рисунок для статьи: только модели без утечки F5
    plot_pr({k: v for k, v in preds.items() if k in ("CVSS base score", "Text TF-IDF + LogReg",
                                                    MAIN_RF, MAIN_GBM)},
            y_te, out / "pr_curves.png", f"Scheme {a.scheme} ({label}), test {a.test_year}")
    # Отдельный рисунок для приложения: эффект утечки F5 (пунктир)
    plot_pr({k: v for k, v in preds.items() if k in ("CVSS base score", MAIN_GBM, "GBM all + F5")},
            y_te, out / "pr_curves_f5_leakage.png",
            f"Scheme {a.scheme}: effect of NVD reference features (F5), test {a.test_year}")

    tests = []
    for ref in ("CVSS base score",):
        for m in (MAIN_GBM, MAIN_RF, "GBM all + F5", "RF all + F5"):
            tests.append({"model": m, "vs": ref, **paired_test(y_te, preds[m], preds[ref], boots)})

    epss_tab = epss_cov = None
    if "epss_d1" in te and te["epss_d1"].notna().any():
        mask = te["epss_d1"].notna().values
        epss_cov = mask.mean()
        preds_e = {**preds, "EPSS (day +1)": te["epss_d1"].fillna(0).values}
        if "epss_d30" in te:
            preds_e["EPSS (day +30)"] = te["epss_d30"].fillna(0).values
        y_m = y_te[mask]
        boots_m = boot_indices(int(mask.sum()), a.n_boot, a.seed)
        epss_tab = table({k: np.asarray(v)[mask] for k, v in preds_e.items()}, y_m, boots_m)
        epss_tab.to_csv(out / "metrics_vs_epss.csv")
        for m in (MAIN_GBM, MAIN_RF, "GBM all + F5", "RF all + F5"):
            tests.append({"model": m, "vs": "EPSS (day +1)",
                          **paired_test(y_m, np.asarray(preds[m])[mask], preds_e["EPSS (day +1)"][mask], boots_m)})
        plot_pr({k: np.asarray(preds_e[k])[mask] for k in ("CVSS base score", "EPSS (day +1)", MAIN_RF, MAIN_GBM)},
                y_m, out / "pr_curves_vs_epss.png",
                f"Scheme {a.scheme}, test {a.test_year}: CVEs with EPSS (n={mask.sum()})")
    tests = pd.DataFrame(tests)
    tests.to_csv(out / "significance_tests.csv", index=False)

    rules = threshold_rules(te, y_te, {MAIN_GBM: preds[MAIN_GBM], MAIN_RF: preds[MAIN_RF]})
    rules.to_csv(out / "cvss_rules_vs_model.csv", index=False)

    # ---------- устойчивость по seed
    log.info("Устойчивость: %d seed", a.n_seeds)
    stab = {MAIN_GBM: [], MAIN_RF: []}
    Xtr, Xva, Xte = X["all"]
    for i, sd in enumerate(range(a.seed, a.seed + a.n_seeds)):
        s_g = preds[MAIN_GBM] if i == 0 else GBM(sd, a.n_trees, a.min_trees).fit(Xtr, y_tr, Xva, y_va).predict(Xte)
        s_r = preds[MAIN_RF] if i == 0 else rf_model(Xtr, y_tr, sd).predict_proba(Xte)[:, 1]
        for nm, s in ((MAIN_GBM, s_g), (MAIN_RF, s_r)):
            stab[nm].append({"seed": sd, "PR-AUC": average_precision_score(y_te, s),
                             "ROC-AUC": roc_auc_score(y_te, s), "P@100": prec_rec_at_k(y_te, s, 100)[0],
                             "R@1000": prec_rec_at_k(y_te, s, 1000)[1]})
        log.info("  seed %d готов", sd)
    stab_rows = []
    for nm, rows in stab.items():
        d = pd.DataFrame(rows)
        d.assign(model=nm).to_csv(out / f"seeds_{nm.split()[0]}.csv", index=False)
        stab_rows.append({"model": nm, **{f"{c} mean": d[c].mean() for c in ("PR-AUC", "ROC-AUC", "P@100", "R@1000")},
                          **{f"{c} sd": d[c].std() for c in ("PR-AUC", "ROC-AUC")}})
    stab_tab = pd.DataFrame(stab_rows).set_index("model")
    stab_tab.to_csv(out / "seed_stability.csv")

    # ---------- абляция
    abl = None
    if not a.no_ablation:
        log.info("Абляция (LightGBM и RF)")
        rows = []
        for name, gs in ABLATIONS.items():
            A_tr, A_va, A_te = (assemble(g, gs) for g in (g_tr, g_va, g_te))
            s_g = GBM(a.seed, a.n_trees, a.min_trees).fit(A_tr, y_tr, A_va, y_va).predict(A_te)
            s_r = rf_model(A_tr, y_tr, a.seed).predict_proba(A_te)[:, 1]
            mg, mr = metrics(y_te, s_g, boots[:300]), metrics(y_te, s_r, boots[:300])
            rows.append({"feature set": name, "GBM PR-AUC": mg.get("PR-AUC"), "GBM 95% CI": mg.get("PR-AUC 95% CI"),
                         "RF PR-AUC": mr.get("PR-AUC"), "RF 95% CI": mr.get("PR-AUC 95% CI"),
                         "GBM ROC-AUC": mg.get("ROC-AUC"), "RF ROC-AUC": mr.get("ROC-AUC")})
            log.info("  %-28s GBM %.4f | RF %.4f", name, mg.get("PR-AUC", np.nan), mr.get("PR-AUC", np.nan))
        abl = pd.DataFrame(rows).set_index("feature set")
        abl.to_csv(out / "ablation.csv")

    # ---------- важность признаков основной модели
    log.info("Важность признаков (%s)", MAIN_GBM)
    imp = importance(gbms["all (no F5)"], X["all"][2], out)

    json.dump({"version": 2, "scheme": a.scheme, "label": label, "lightgbm": HAS_LGB,
               "train_end": a.train_end, "val_year": a.val_year, "test_year": a.test_year,
               "n_boot": a.n_boot, "n_seeds": a.n_seeds, "n_trees": a.n_trees, "min_trees": a.min_trees,
               "seed": a.seed, "runtime_min": round((time.time() - t0) / 60, 1)},
              open(out / "run_config.json", "w"), indent=2)

    # ---------- печать
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    cols = ["ROC-AUC", "PR-AUC", "PR-AUC 95% CI", "P@100", "P@500", "R@1000"]
    print(f"\n=== Основные результаты (тест {a.test_year}) ===")
    print(main_tab[cols].round(4).to_string())
    print("\n=== Выбранное число деревьев GBM ===")
    print(pd.DataFrame(info).T.round(4).to_string())
    if epss_tab is not None:
        print(f"\n=== Сравнение с EPSS (CVE с оценкой EPSS: {epss_cov:.1%}) ===")
        keep = ["CVSS base score", "EPSS (day +1)", "EPSS (day +30)", MAIN_RF, MAIN_GBM, "RF all + F5", "GBM all + F5"]
        print(epss_tab.loc[[k for k in keep if k in epss_tab.index], cols].round(4).to_string())
    print("\n=== Парные тесты значимости (bootstrap) ===")
    print(tests.round(4).to_string(index=False))
    print("\n=== CVSS-пороги против модели при том же объёме работы ===")
    print(rules.round(4).to_string(index=False))
    print(f"\n=== Устойчивость по {a.n_seeds} seed ===")
    print(stab_tab.round(4).to_string())
    if abl is not None:
        print("\n=== Абляция ===")
        print(abl.round(4).to_string())
    print(f"\n=== Топ-15 признаков ({MAIN_GBM}) ===")
    print(imp.head(15).round(4).to_string())
    print(f"\nРезультаты: {out.resolve()}  ({(time.time() - t0) / 60:.1f} мин)")


if __name__ == "__main__":
    main()
