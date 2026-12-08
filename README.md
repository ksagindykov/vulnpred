# vulnpred: predicting exploitation of network vulnerabilities

Code and data for the article:

> Zharkimbekova, A.T.; Shegetaeva, A.; Yurchenko, V.V.; Zhumageldi, S.Zh.; Sagindykov, K. *Predicting Exploitation of Network Vulnerabilities: An Open Multi-Factor Model, Comparison with EPSS, and Leakage in NVD Data.* Future Internet, 2027 (submitted).

The pipeline builds a dataset of network-exploitable CVEs (CVSS v3 attack vector Network, published 2018–2025) from public sources, trains models that predict real-world exploitation at disclosure time, and compares them with CVSS and EPSS under a strict temporal split. It also measures two leakage channels in NVD-based datasets.

**Headline result (test year 2024, CISA KEV label).** The proposed LightGBM model reaches PR-AUC 0.102, against 0.012 for the CVSS base score (p ≤ 0.001). At the workload of the "CVSS ≥ 9.0" rule it recovers 88% of exploited CVEs instead of 57%. Its PR-AUC is not significantly different from EPSS on the day after disclosure (p = 0.68).

## Repository contents

| File | Purpose |
|---|---|
| `build_dataset.py` | Downloads raw sources (`download`) and builds the dataset offline (`build`) |
| `train_models.py` | Trains all models and writes metrics, significance tests, ablation, seed stability and figures |
| `analyze_extra.py` | Additional analyses: top features, SVD terms, case studies, EPSS distribution, NVD coverage, CPE-subset robustness |
| `revision_experiments.py` | Experiments added in the revision: hybrid vs. structured over seeds, XGBoost, CatBoost, MLP, transformer embeddings, rank fusion with EPSS, NVD-backlog breakdown, deployment cost |
| `scripts/make_manifest.py` | Writes SHA-256 checksums of the raw snapshot files |
| `tests/make_fixtures.py` | Synthetic fixtures for an offline smoke test |
| `requirements.txt` | Python dependencies (versions used in the article) |

## Data sources

| Source | Used for | Licence / terms |
|---|---|---|
| [NVD CVE API 2.0](https://nvd.nist.gov/developers/vulnerabilities) | Features | Public domain (U.S. Government work) |
| [CISA KEV catalogue](https://www.cisa.gov/known-exploited-vulnerabilities-catalog) | Primary label | Public domain (U.S. Government work) |
| [Exploit-DB](https://gitlab.com/exploit-database/exploitdb) (`files_exploits.csv`) | Extended label | GPL-2.0 |
| [Metasploit Framework](https://github.com/rapid7/metasploit-framework) (`modules_metadata_base.json`) | Extended label | BSD-3-Clause |
| [EPSS daily scores](https://www.first.org/epss/data_stats) | Baseline only | See FIRST EPSS usage terms |

The article uses the snapshot of **25 November 2026** (KEV catalogue of 24 November 2026, 1,795 entries).

## Installation

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

A free NVD API key speeds up the download about tenfold: <https://nvd.nist.gov/developers/request-an-api-key>. Pass it through an environment variable; **never commit it to the repository**.

## Reproducing the article

```bash
# 1. Download raw sources into data/raw/ (resumable: rerun after an interruption)
export NVD_API_KEY=<your key>
python build_dataset.py download --start-year 2018 --end-year 2025

# 2. Build the dataset offline
python build_dataset.py build --start-year 2018 --end-year 2025 \
    --train-end 2022 --val-year 2023 --horizon-days 365 --snapshot-date 2026-11-25

# 3. Train and evaluate (Scheme A: KEV label; Scheme B: extended label)
python train_models.py --data data/processed/dataset.parquet --scheme A --out results
python train_models.py --data data/processed/dataset.parquet --scheme B --n-seeds 3 --no-ablation --out results

# 4. Additional analyses (Sections 4.4, 4.6 and 4.8 of the article)
python analyze_extra.py --data data/processed/dataset.parquet --out results/extra
```

A full Scheme A run takes about 61 minutes on a standard Google Colab CPU instance.

To rebuild the dataset exactly as in the article without re-downloading, unpack the archived raw snapshot from the Zenodo dataset record (https://doi.org/10.5281/zenodo.24536801) into `data/raw/` and run steps 2–4. Live sources change daily, so a fresh download gives a slightly different dataset.

```bash
# 5. Experiments added in the revised manuscript (run in parts; outputs are printed after each part)
python revision_experiments.py --data data/processed/dataset.parquet --out results/revision --stages 1456
python revision_experiments.py --data data/processed/dataset.parquet --out results/revision_e2 --stages 2
python revision_experiments.py --data data/processed/dataset.parquet --out results/revision_e3 --stages 3 --st-train-neg 15000
```

The article's revision ran these on a Google Colab CPU instance (parts 1–3: 11, 9 and 52 minutes). Without a GPU, `--st-train-neg 15000` trains the embedding models on all positives and 15,000 random negatives; with a GPU it can be omitted.

### Outputs

`results/scheme_A/` and `results/scheme_B/` contain:

- `metrics_main.csv`, `metrics_vs_epss.csv`: performance tables;
- `significance_tests.csv`: paired bootstrap tests (ΔPR-AUC, 95% CI, p-value);
- `cvss_rules_vs_model.csv`: equal-workload comparison with CVSS ≥ 7 and ≥ 9;
- `seed_stability.csv`, `ablation.csv`, `feature_importance_top.csv`;
- `pr_curves.png`, `pr_curves_vs_epss.png`, `pr_curves_f5_leakage.png`, `shap_summary.png`;
- `run_config.json`: all parameters and library versions.

## Labels and features

- **Scheme A (primary):** `y_kev`, the CVE is in the CISA KEV catalogue at the snapshot date.
- **Scheme B (secondary):** `y_any_365d`, the CVE entered KEV, Exploit-DB or Metasploit within 365 days of publication.
- **Split:** train 2018–2022, validation 2023, test 2024.
- **Feature groups:** F1 CVSS, F2 CWE, F3 product (CPE), F4 description (keywords and TF-IDF/SVD), F5 NVD references, F6 vendor exploitation history. The proposed model uses F1–F4 and F6.

**Leakage warning.** NVD reference lists (F5) and CPE data are revised after publication. F5 doubles apparent test PR-AUC and is therefore excluded from the proposed model. Columns prefixed `leak_` must never be used as features.

## Offline smoke test

```bash
python tests/make_fixtures.py /tmp/vp 3000
python build_dataset.py --data-dir /tmp/vp build --snapshot-date 2026-11-25
```

## Citation

If you use this code or dataset, please cite the article (see `CITATION.cff`). Code archive (all versions): https://doi.org/10.5281/zenodo.24535776. Dataset and raw snapshot: https://doi.org/10.5281/zenodo.24536801.

## Licence

Code: MIT (see `LICENSE`). Third-party data keep their original licences listed above.

## Contact

Kakim Sagindykov, L.N. Gumilyov Eurasian National University, sagindykov_km@enu.kz
Aizhan Shegetaeva, Abylkas Saginov Karaganda Technical University, a.shegetaeva@ktu.edu.kz
