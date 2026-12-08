#!/usr/bin/env python3
"""
Additional experiments requested in the first-round review (futureinternet-4766089).

  E1  Hybrid (with SVD) vs structured LightGBM: multi-seed, paired bootstrap on val and test   [R2-1, R2-6]
  E2  XGBoost and CatBoost vs LightGBM under the same protocol                                  [R2-2, R1-3]
  E3  Neural baselines: MLP on the same features; frozen transformer sentence embeddings       [R2-2]
  E4  Deployment cost: model size, training time, per-CVE latency, batch throughput, memory    [R2-4, R2-5]
  E5  Complementarity with EPSS (day +1): top-k overlap and parameter-free rank fusion         [R1-8]
  E6  2024 NVD backlog: performance by CPE availability, CVSS source and quarter               [R1-9]

Uses the same dataset, split, encoders and LightGBM settings as train_models.py.
Nothing is tuned on the test year: tree counts are chosen on the validation year, fusion has no weights.

Run (Colab; a GPU runtime makes E3 much faster):
  pip install -r requirements.txt xgboost catboost sentence-transformers
  python revision_experiments.py --data data/processed/dataset.parquet --out results/revision
Options: --stages 123456 (run a subset, e.g. --stages 1456, then --stages 2, then --stages 3),
         --skip-e3, --st-model <name> (default all-MiniLM-L6-v2), --n-seeds 5
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
import resource
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from train_models import (ALL_NO_F5, GBM, HAS_LGB, SCHEMES, STRUCT_NO_F5, Features, assemble,
                          boot_indices, load, metrics, paired_test, prec_rec_at_k, split)

warnings.filterwarnings("ignore")
log = logging.getLogger("revision")
COLS = ["ROC-AUC", "PR-AUC", "PR-AUC 95% CI", "P@100", "P@500", "R@1000"]


def best_from_curve(curve, min_trees):
    """Same rule as train_models.GBM: centred 50-iteration moving average, floor min_trees."""
    s = pd.Series(curve)
    smooth = s.rolling(50, min_periods=1, center=True).mean()
    return int(smooth.iloc[min_trees - 1:].idxmax()) + 1


def pos_weight(y):
    p = max(float(np.mean(y)), 1e-4)
    return float(np.sqrt((1 - p) / p))


# --------------------------------------------------------------------------- #
# E2 models
# --------------------------------------------------------------------------- #
def fit_xgb(Xtr, ytr, Xva, yva, seed, n_trees, min_trees):
    import xgboost as xgb
    m = xgb.XGBClassifier(n_estimators=n_trees, learning_rate=0.03, max_depth=6, min_child_weight=5,
                          subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0,
                          scale_pos_weight=pos_weight(ytr), tree_method="hist",
                          eval_metric="aucpr", random_state=seed, n_jobs=-1)
    m.fit(Xtr.values, ytr, eval_set=[(Xva.values, yva)], verbose=False)
    best = best_from_curve(m.evals_result()["validation_0"]["aucpr"], min_trees)
    return (lambda X: m.predict_proba(X.values, iteration_range=(0, best))[:, 1]), best, m


def fit_cat(Xtr, ytr, Xva, yva, seed, n_trees, min_trees):
    from catboost import CatBoostClassifier
    m = CatBoostClassifier(iterations=n_trees, learning_rate=0.03, depth=6, l2_leaf_reg=5.0,
                           scale_pos_weight=pos_weight(ytr), eval_metric="PRAUC",
                           random_seed=seed, verbose=0, use_best_model=False, thread_count=-1)
    m.fit(Xtr.values, ytr, eval_set=(Xva.values, yva))
    best = best_from_curve(m.get_evals_result()["validation"]["PRAUC"], min_trees)
    return (lambda X: m.predict_proba(X.values, ntree_end=best)[:, 1]), best, m


def fit_mlp(Xtr, ytr, Xva, yva, seed):
    """Two-layer MLP; positives oversampled to 10% of the training batch stream (no class weights in sklearn)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(ytr == 1)[0], np.where(ytr == 0)[0]
    n_pos = int(0.1 * len(neg) / 0.9)
    idx = np.concatenate([neg, rng.choice(pos, n_pos, replace=True)])
    rng.shuffle(idx)
    sc = StandardScaler().fit(Xtr.values)
    best, best_ap, best_ep = None, -1, 0
    m = MLPClassifier(hidden_layer_sizes=(256, 64), alpha=1e-3, batch_size=512, learning_rate_init=1e-3,
                      max_iter=1, warm_start=True, random_state=seed)
    Xs, Xv = sc.transform(Xtr.values[idx]), sc.transform(Xva.values)
    for ep in range(1, 31):                      # epochs chosen on the validation year
        m.fit(Xs, ytr[idx])
        ap = average_precision_score(yva, m.predict_proba(Xv)[:, 1])
        if ap > best_ap:
            best_ap, best_ep, best = ap, ep, pickle.dumps(m)
    m = pickle.loads(best)
    return (lambda X: m.predict_proba(sc.transform(X.values))[:, 1]), best_ep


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
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-e3", action="store_true")
    p.add_argument("--stages", default="123456",
                   help="which experiments to run, e.g. 1456 or 12; E1 seed 42 always runs (baseline for tests)")
    p.add_argument("--st-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--st-max-len", type=int, default=128, help="max tokens per description for the transformer")
    p.add_argument("--st-train-neg", type=int, default=0,
                   help="if >0, embedding models use all training positives + this many random training negatives (CPU speed-up)")
    p.add_argument("--out", default="results/revision")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "huggingface_hub", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    label = SCHEMES[a.scheme]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    def show(title, obj):
        print(f"\n=== {title} ===\n{obj}", flush=True)

    def save_tests():
        pd.DataFrame(tests).to_csv(out / "paired_tests.csv", index=False)

    df = load(a.data)
    tr, va, te = split(df, a.train_end, a.val_year, a.test_year, label)
    y_tr, y_va, y_te = (d[label].astype(int).values for d in (tr, va, te))
    log.info("train %d (%d pos), val %d (%d pos), test %d (%d pos)",
             len(tr), y_tr.sum(), len(va), y_va.sum(), len(te), y_te.sum())

    tf0 = time.time()
    F = Features(seed=a.seed).fit(tr)
    t_fit_features = time.time() - tf0
    g_tr, g_va, g_te = F.groups(tr), F.groups(va), F.groups(te)
    X = {k: tuple(assemble(g, gs) for g in (g_tr, g_va, g_te))
         for k, gs in {"struct": STRUCT_NO_F5, "all": ALL_NO_F5}.items()}
    b_te = boot_indices(len(te), a.n_boot, a.seed)
    b_va = boot_indices(len(va), a.n_boot, a.seed)
    preds_te, preds_va, trees = {}, {}, {}

    # ======================= E1: hybrid vs structured ======================= #
    log.info("E1: hybrid vs structured LightGBM, %d seeds", a.n_seeds)
    rows, sum_va, sum_te = [], {"struct": 0, "all": 0}, {"struct": 0, "all": 0}
    gbm_main = {}
    n_seeds = a.n_seeds if "1" in a.stages else 1
    for sd in range(a.seed, a.seed + n_seeds):
        for k in ("struct", "all"):
            Xtr, Xva, Xte = X[k]
            ts = time.time()
            gm = GBM(sd, a.n_trees, a.min_trees).fit(Xtr, y_tr, Xva, y_va)
            t_train = time.time() - ts
            sv, st = gm.predict(Xva), gm.predict(Xte)
            sum_va[k] = sum_va[k] + rankdata(sv) / len(sv)
            sum_te[k] = sum_te[k] + rankdata(st) / len(st)
            rows.append({"seed": sd, "model": k, "trees": gm.best, "train_s": t_train,
                         "val PR-AUC": average_precision_score(y_va, sv),
                         "test PR-AUC": average_precision_score(y_te, st),
                         "test ROC-AUC": roc_auc_score(y_te, st), "test R@1000": prec_rec_at_k(y_te, st, 1000)[1]})
            if sd == a.seed:
                gbm_main[k] = (gm, t_train)
                preds_te[f"LightGBM {k}"], preds_va[f"LightGBM {k}"] = st, sv
                trees[f"LightGBM {k}"] = gm.best
        log.info("  seed %d done", sd)
    e1 = pd.DataFrame(rows)
    e1.to_csv(out / "E1_seeds.csv", index=False)
    piv = e1.pivot(index="seed", columns="model", values=["val PR-AUC", "test PR-AUC"])
    d_val = piv["val PR-AUC"]["all"] - piv["val PR-AUC"]["struct"]
    d_test = piv["test PR-AUC"]["all"] - piv["test PR-AUC"]["struct"]
    e1_sum = e1.groupby("model")[["val PR-AUC", "test PR-AUC", "test ROC-AUC", "test R@1000", "trees"]].agg(["mean", "std"])
    e1_sum.to_csv(out / "E1_summary.csv")
    tests = []
    for split_name, y, pr, b in (("val", y_va, preds_va, b_va), ("test", y_te, preds_te, b_te)):
        tests.append({"comparison": "hybrid − structured (seed 42)", "split": split_name,
                      **paired_test(y, pr["LightGBM all"], pr["LightGBM struct"], b)})
    tests.append({"comparison": "hybrid − structured (rank-average of seeds)", "split": "val",
                  **paired_test(y_va, sum_va["all"], sum_va["struct"], b_va)})
    tests.append({"comparison": "hybrid − structured (rank-average of seeds)", "split": "test",
                  **paired_test(y_te, sum_te["all"], sum_te["struct"], b_te)})
    seed_diff = pd.DataFrame({"split": ["val", "test"],
                              "mean Δ over seeds": [d_val.mean(), d_test.mean()],
                              "sd Δ": [d_val.std(), d_test.std()],
                              "seeds with hybrid better": [int((d_val > 0).sum()), int((d_test > 0).sum())],
                              "n seeds": [len(d_val), len(d_test)]})
    seed_diff.to_csv(out / "E1_seed_differences.csv", index=False)
    save_tests()
    show("E1: hybrid vs structured, per-seed summary", e1_sum.round(4).to_string())
    show("E1: per-seed values", e1.round(4).to_string(index=False))
    show("E1: seed differences (hybrid - structured)", seed_diff.round(4).to_string(index=False))
    show("E1: paired bootstrap tests", pd.DataFrame(tests).round(4).to_string(index=False))

    # ======================= E2: XGBoost, CatBoost ======================= #
    e2_models = {}
    if "2" in a.stages:
        log.info("E2: XGBoost and CatBoost")
        for name, fn in (("XGBoost", fit_xgb), ("CatBoost", fit_cat)):
            for k in ("struct", "all"):
                try:
                    ts = time.time()
                    pred_fn, best, model = fn(X[k][0], y_tr, X[k][1], y_va, a.seed, a.n_trees, a.min_trees)
                    t_train = time.time() - ts
                    preds_te[f"{name} {k}"] = pred_fn(X[k][2])
                    preds_va[f"{name} {k}"] = pred_fn(X[k][1])
                    trees[f"{name} {k}"] = best
                    e2_models[f"{name} {k}"] = (pred_fn, model, t_train)
                    log.info("  %s %s: trees %d, test PR-AUC %.4f", name, k, best,
                             average_precision_score(y_te, preds_te[f"{name} {k}"]))
                except ImportError:
                    log.warning("  %s not installed: skipped (pip install %s)", name, name.lower())
                    break
        for nm in [n for n in preds_te if n.startswith(("XGBoost", "CatBoost"))]:
            ref = "LightGBM " + nm.split()[-1]
            tests.append({"comparison": f"{nm} − {ref}", "split": "test", **paired_test(y_te, preds_te[nm], preds_te[ref], b_te)})
        save_tests()
        show("E2: paired tests so far", pd.DataFrame(tests).round(4).to_string(index=False))

    # ======================= E3: neural baselines ======================= #
    if "3" in a.stages and not a.skip_e3:
        log.info("E3: MLP on the same features")
        for k in ("struct", "all"):
            pred_fn, ep = fit_mlp(X[k][0], y_tr, X[k][1], y_va, a.seed)
            preds_te[f"MLP {k}"], preds_va[f"MLP {k}"] = pred_fn(X[k][2]), pred_fn(X[k][1])
            trees[f"MLP {k}"] = f"{ep} epochs"
        try:
            from sentence_transformers import SentenceTransformer
            log.info("E3: transformer embeddings (%s)", a.st_model)
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            log.info("  device: %s, max tokens %d", device, a.st_max_len)
            st = SentenceTransformer(a.st_model, device=device)
            st.max_seq_length = a.st_max_len
            idx_tr = np.arange(len(tr))
            if a.st_train_neg > 0:
                rng_e = np.random.default_rng(a.seed)
                neg = np.where(y_tr == 0)[0]
                idx_tr = np.sort(np.concatenate([np.where(y_tr == 1)[0],
                                                 rng_e.choice(neg, min(a.st_train_neg, len(neg)), replace=False)]))
                log.info("  embedding models: training subsample %d CVEs (all %d positives)", len(idx_tr), int(y_tr.sum()))
            y_tr_e = y_tr[idx_tr]
            ts = time.time()
            emb = {}
            for nm, d in (("te", te), ("va", va), ("tr", tr.iloc[idx_tr])):
                cache = out / f"emb_{nm}_{len(d)}.npy"
                if cache.exists():
                    emb[nm] = np.load(cache)
                    log.info("  %s embeddings loaded from cache", nm)
                    continue
                log.info("  encoding %s: %d descriptions", nm, len(d))
                emb[nm] = st.encode(d["description"].tolist(), batch_size=128, show_progress_bar=True,
                                    normalize_embeddings=True)
                np.save(cache, emb[nm])
            t_emb = time.time() - ts
            n_emb = sum(len(v) for v in emb.values())
            ecols = [f"emb_{i}" for i in range(emb["tr"].shape[1])]
            E = {nm: pd.DataFrame(v, columns=ecols) for nm, v in emb.items()}
            lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000).fit(emb["tr"], y_tr_e)
            preds_te["Transformer embeddings + LogReg (text only)"] = lr.predict_proba(emb["te"])[:, 1]
            preds_va["Transformer embeddings + LogReg (text only)"] = lr.predict_proba(emb["va"])[:, 1]
            Xs = [pd.concat([X["struct"][0].iloc[idx_tr].reset_index(drop=True), E["tr"]], axis=1),
                  pd.concat([X["struct"][1].reset_index(drop=True), E["va"]], axis=1),
                  pd.concat([X["struct"][2].reset_index(drop=True), E["te"]], axis=1)]
            gm = GBM(a.seed, a.n_trees, a.min_trees).fit(Xs[0], y_tr_e, Xs[1], y_va)
            preds_te["LightGBM struct + transformer embeddings"] = gm.predict(Xs[2])
            preds_va["LightGBM struct + transformer embeddings"] = gm.predict(Xs[1])
            trees["LightGBM struct + transformer embeddings"] = gm.best
            json.dump({"st_model": a.st_model, "device": device, "max_len": a.st_max_len,
                       "train_subsample": int(len(idx_tr)), "embedding_s_total": t_emb, "embedding_ms_per_cve": 1000 * t_emb / n_emb,
                       "dim": int(emb["tr"].shape[1])}, open(out / "E3_embedding_cost.json", "w"), indent=2)
            tests.append({"comparison": "LightGBM struct + embeddings − LightGBM struct", "split": "test",
                          **paired_test(y_te, preds_te["LightGBM struct + transformer embeddings"],
                                        preds_te["LightGBM struct"], b_te)})
        except ImportError:
            log.warning("  sentence-transformers not installed: transformer baseline skipped")
        for nm in [n for n in preds_te if n.startswith("MLP")]:
            ref = "LightGBM " + nm.split()[-1]
            tests.append({"comparison": f"{nm} − {ref}", "split": "test", **paired_test(y_te, preds_te[nm], preds_te[ref], b_te)})

    # main comparison table (test and val)
    preds_te["CVSS base score"] = te["cvss_base_score"].fillna(0).values
    tab_te = pd.DataFrame([{"model": n, "trees/epochs": trees.get(n, ""), **metrics(y_te, s, b_te)}
                           for n, s in preds_te.items()]).set_index("model")
    tab_te.to_csv(out / "E123_models_test.csv")
    tab_va = pd.DataFrame([{"model": n, **metrics(y_va, s, None)} for n, s in preds_va.items()]).set_index("model")
    tab_va.to_csv(out / "E123_models_val.csv")
    save_tests()
    show("Models on test year", tab_te[["trees/epochs"] + [c for c in COLS if c in tab_te]].round(4).to_string())
    show("Models on validation year", tab_va[["ROC-AUC", "PR-AUC"]].round(4).to_string())

    # ======================= E4: deployment cost ======================= #
    if "4" in a.stages:
        log.info("E4: deployment cost")
        cost = []
        feat_bytes = len(pickle.dumps(F))
        rng = np.random.default_rng(a.seed)
        sample = rng.choice(len(te), size=min(300, len(te)), replace=False)
        for k in ("all", "struct"):
            gm, t_train = gbm_main[k]
            gs = ALL_NO_F5 if k == "all" else STRUCT_NO_F5
            model_bytes = len(gm.m.booster_.model_to_string(num_iteration=gm.best).encode()) if HAS_LGB else len(pickle.dumps(gm.m))
            # single-CVE latency, end to end: raw NVD-derived record -> features -> score
            lat = []
            for i in sample:
                row = te.iloc[[i]]
                ts = time.perf_counter()
                gm.predict(assemble(F.groups(row), gs))
                lat.append(1000 * (time.perf_counter() - ts))
            # batch throughput on the full test year, with memory peak
            tracemalloc.start()
            ts = time.perf_counter()
            Xb = assemble(F.groups(te), gs)
            t_feat = time.perf_counter() - ts
            ts = time.perf_counter()
            gm.predict(Xb)
            t_pred = time.perf_counter() - ts
            peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            cost.append({"model": f"LightGBM {k}", "trees": gm.best, "n features": Xb.shape[1],
                         "training time, s": round(t_train, 1),
                         "feature encoders fit, s": round(t_fit_features, 1),
                         "model size, KB": round(model_bytes / 1024, 1),
                         "feature encoders size, KB (TF-IDF+SVD+maps)": round(feat_bytes / 1024, 1),
                         "single CVE latency median, ms": round(float(np.median(lat)), 2),
                         "single CVE latency p95, ms": round(float(np.percentile(lat, 95)), 2),
                         "batch n": len(te), "batch features, s": round(t_feat, 2), "batch scoring, s": round(t_pred, 2),
                         "batch throughput, CVE/s": round(len(te) / (t_feat + t_pred)),
                         "batch peak memory (Python heap), MB": round(peak / 2**20, 1)})
        for nm, (pred_fn, model, t_train) in e2_models.items():
            if nm.endswith("all"):
                ts = time.perf_counter()
                pred_fn(X["all"][2])
                cost.append({"model": nm, "trees": trees[nm], "training time, s": round(t_train, 1),
                             "batch scoring, s": round(time.perf_counter() - ts, 2)})
        cost = pd.DataFrame(cost).set_index("model")
        cost["process max RSS, MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0)
        cost.to_csv(out / "E4_deployment_cost.csv")
        show("E4: deployment cost", cost.T.to_string())

    # ======================= E5: complementarity with EPSS ======================= #
    e5 = e5_tests = None
    if "5" in a.stages and "epss_d1" in te and te["epss_d1"].notna().any():
        log.info("E5: complementarity with EPSS (day +1)")
        m = te["epss_d1"].notna().values
        y = y_te[m]
        s_mod = preds_te["LightGBM all"][m]
        s_str = preds_te["LightGBM struct"][m]
        s_ep = te["epss_d1"].values[m]
        r_mod, r_str, r_ep = (rankdata(v) / len(v) for v in (s_mod, s_str, s_ep))
        cand = {"EPSS (day +1)": s_ep, "LightGBM hybrid": s_mod, "LightGBM structured": s_str,
                "Rank mean (hybrid, EPSS)": (r_mod + r_ep) / 2,
                "Rank max (hybrid, EPSS)": np.maximum(r_mod, r_ep),
                "Rank mean (structured, EPSS)": (r_str + r_ep) / 2}
        b = boot_indices(int(m.sum()), a.n_boot, a.seed)
        e5 = pd.DataFrame([{"model": n, **metrics(y, s, b)} for n, s in cand.items()]).set_index("model")
        e5.to_csv(out / "E5_fusion_metrics.csv")
        e5_tests = pd.DataFrame([
            {"comparison": f"{f} − {ref}", **paired_test(y, cand[f], cand[ref], b)}
            for f in ("Rank mean (hybrid, EPSS)", "Rank max (hybrid, EPSS)")
            for ref in ("LightGBM hybrid", "EPSS (day +1)")])
        e5_tests.to_csv(out / "E5_fusion_tests.csv", index=False)
        ov = []
        for k in (50, 100, 500, 1000):
            top_m = set(np.argsort(-s_mod, kind="stable")[:k])
            top_e = set(np.argsort(-s_ep, kind="stable")[:k])
            kev = set(np.where(y == 1)[0])
            ov.append({"k": k, "overlap of top-k": len(top_m & top_e), "Jaccard": len(top_m & top_e) / len(top_m | top_e),
                       "KEV in model top-k": len(top_m & kev), "KEV in EPSS top-k": len(top_e & kev),
                       "KEV in both": len(top_m & top_e & kev), "KEV only model": len((top_m - top_e) & kev),
                       "KEV only EPSS": len((top_e - top_m) & kev), "KEV in union": len((top_m | top_e) & kev),
                       "KEV total": len(kev)})
        pd.DataFrame(ov).to_csv(out / "E5_topk_overlap.csv", index=False)
        show("E5: fusion with EPSS", e5[[c for c in COLS if c in e5]].round(4).to_string())
        show("E5: fusion tests", e5_tests.round(4).to_string(index=False))
        show("E5: top-k overlap", pd.DataFrame(ov).round(3).to_string(index=False))

    # ======================= E6: NVD backlog ======================= #
    if "6" in a.stages:
        log.info("E6: 2024 NVD backlog")
        s = preds_te["LightGBM all"]
        cv = te["cvss_base_score"].fillna(0).values
        groups = {"all test CVEs": np.ones(len(te), bool),
                  "with CPE": (te["n_cpe"] > 0).values, "without CPE": (te["n_cpe"] == 0).values}
        if "cvss_source" in te:
            groups["CVSS from NVD"] = (te["cvss_source"] == "nvd@nist.gov").values
            groups["CVSS from CNA only"] = (te["cvss_source"] != "nvd@nist.gov").values
        for q in range(1, 5):
            groups[f"{a.test_year} Q{q}"] = (te["published"].dt.quarter == q).values
        rows = []
        for gname, msk in groups.items():
            yy = y_te[msk]
            r = {"subset": gname, "n": int(msk.sum()), "KEV": int(yy.sum()),
                 "share without CPE, %": round(100 * float((te["n_cpe"].values[msk] == 0).mean()), 1) if msk.any() else np.nan}
            if "cvss_source" in te:
                r["share CVSS from NVD, %"] = round(100 * float((te["cvss_source"].values[msk] == "nvd@nist.gov").mean()), 1)
            if "epss_d1" in te:
                r["share with EPSS day +1, %"] = round(100 * float(te["epss_d1"].notna().values[msk].mean()), 1)
            if 0 < yy.sum() < len(yy):
                r.update({"model PR-AUC": average_precision_score(yy, s[msk]), "model ROC-AUC": roc_auc_score(yy, s[msk]),
                          "CVSS PR-AUC": average_precision_score(yy, cv[msk]), "prevalence, %": 100 * yy.mean()})
                r["model PR-AUC / prevalence"] = r["model PR-AUC"] / yy.mean()
            rows.append(r)
        e6 = pd.DataFrame(rows)
        e6.to_csv(out / "E6_backlog.csv", index=False)
        show("E6: backlog", e6.round(4).to_string(index=False))

    tests = pd.DataFrame(tests)
    tests.to_csv(out / "paired_tests.csv", index=False)
    json.dump({"scheme": a.scheme, "n_boot": a.n_boot, "n_seeds": a.n_seeds, "seed": a.seed,
               "lightgbm": HAS_LGB, "st_model": None if a.skip_e3 else a.st_model,
               "stages": a.stages, "runtime_min": round((time.time() - t0) / 60, 1)}, open(out / "run_config.json", "w"), indent=2)

    show("All paired bootstrap tests", tests.round(4).to_string(index=False))
    print(f"\nResults: {out.resolve()}  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
