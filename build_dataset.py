#!/usr/bin/env python3
"""
Сбор и разметка датасета для прогнозирования эксплуатируемости уязвимостей.

Источники:
  - NVD API 2.0         -> признаки (CVSS, CWE, CPE, описание, ссылки)
  - CISA KEV            -> основная метка (подтверждённая эксплуатация)
  - Exploit-DB          -> доп. метка (публичный эксплойт)
  - Metasploit          -> доп. метка (модуль эксплуатации)
  - EPSS (FIRST)        -> базовая модель для сравнения

Два шага:
  python build_dataset.py download --start-year 2018 --end-year 2025 [--nvd-api-key KEY]
  python build_dataset.py build    --start-year 2018 --end-year 2025 --horizon-days 365

Шаг download кэширует всё в data/raw/ и возобновляется после обрыва.
Шаг build работает офлайн и пишет data/processed/dataset.(parquet|csv).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("vulnpred")

# --------------------------------------------------------------------------- #
# Константы источников
# --------------------------------------------------------------------------- #
NVD_API = "https://services.nvd.nist.gov/rest/json/cves/2.0"
KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
EDB_URL = "https://gitlab.com/exploit-database/exploitdb/-/raw/main/files_exploits.csv"
MSF_URL = ("https://raw.githubusercontent.com/rapid7/metasploit-framework/"
           "master/db/modules_metadata_base.json")
EPSS_DAILY_URL = "https://epss.empiricalsecurity.com/epss_scores-{date}.csv.gz"
EPSS_FIRST_DATE = dt.date(2021, 4, 14)  # раньше этой даты архива EPSS нет

NVD_WINDOW_DAYS = 119      # API допускает диапазон дат публикации не более 120 дней
NVD_PAGE_SIZE = 2000       # максимум resultsPerPage
CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.I)

CVSS_FIELDS = {            # поле cvssData -> короткое имя признака
    "attackVector": "AV", "attackComplexity": "AC", "privilegesRequired": "PR",
    "userInteraction": "UI", "scope": "S", "confidentialityImpact": "C",
    "integrityImpact": "I", "availabilityImpact": "A",
}


# --------------------------------------------------------------------------- #
# Вспомогательные функции
# --------------------------------------------------------------------------- #
def http_session():
    import requests
    s = requests.Session()
    # Сервер EPSS отвечает 403 на нестандартный User-Agent, поэтому начинаем с Mozilla/5.0
    s.headers["User-Agent"] = "Mozilla/5.0 (compatible; vulnpred-research/1.0)"
    return s


def http_get(session, url, *, params=None, headers=None, retries=6, timeout=120):
    """GET с повторами и экспоненциальной задержкой (NVD часто отвечает 403/503)."""
    delay = 6.0
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 404:
                return r
            if r.status_code in (403, 429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                raise
            log.warning("  %s — попытка %d/%d, жду %.0f c", e, attempt, retries, delay)
            time.sleep(delay)
            delay = min(delay * 2, 120)


def save_table(df: pd.DataFrame, path_no_ext: Path) -> Path:
    """Parquet, если установлен pyarrow, иначе CSV."""
    path_no_ext.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow  # noqa: F401
        out = path_no_ext.with_suffix(".parquet")
        df.to_parquet(out, index=False)
    except ImportError:
        out = path_no_ext.with_suffix(".csv")
        df.to_csv(out, index=False)
    return out


def to_date(s) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()


# --------------------------------------------------------------------------- #
# Шаг 1. Загрузка
# --------------------------------------------------------------------------- #
def download_nvd(raw: Path, start_year: int, end_year: int, api_key: str | None):
    out_dir = raw / "nvd"
    out_dir.mkdir(parents=True, exist_ok=True)
    s = http_session()
    headers = {"apiKey": api_key} if api_key else None
    pause = 0.7 if api_key else 6.5   # лимиты NVD: 50 / 5 запросов за 30 с

    start = dt.date(start_year, 1, 1)
    stop = dt.date(end_year, 12, 31)
    while start <= stop:
        end = min(start + dt.timedelta(days=NVD_WINDOW_DAYS), stop)
        idx = 0
        while True:
            fname = out_dir / f"nvd_{start:%Y%m%d}_{end:%Y%m%d}_{idx:06d}.json.gz"
            if fname.exists():
                with gzip.open(fname, "rt", encoding="utf-8") as f:
                    total = json.load(f)["totalResults"]
            else:
                params = {
                    "pubStartDate": f"{start:%Y-%m-%d}T00:00:00.000",
                    "pubEndDate": f"{end:%Y-%m-%d}T23:59:59.999",
                    "resultsPerPage": NVD_PAGE_SIZE,
                    "startIndex": idx,
                }
                r = http_get(s, NVD_API, params=params, headers=headers)
                data = r.json()
                total = data["totalResults"]
                with gzip.open(fname, "wt", encoding="utf-8") as f:
                    json.dump(data, f)
                log.info("NVD %s..%s: %d/%d", start, end, min(idx + NVD_PAGE_SIZE, total), total)
                time.sleep(pause)
            idx += NVD_PAGE_SIZE
            if idx >= total:
                break
        start = end + dt.timedelta(days=1)


def download_simple(raw: Path, url: str, name: str, force: bool):
    path = raw / name
    if path.exists() and not force:
        log.info("%s уже скачан", name)
        return
    log.info("Скачиваю %s", url)
    r = http_get(http_session(), url)
    path.write_bytes(r.content)


def download_epss(raw: Path, dates: list[dt.date]):
    out_dir = raw / "epss"
    out_dir.mkdir(parents=True, exist_ok=True)
    s = http_session()
    todo = [d for d in sorted(set(dates))
            if d >= EPSS_FIRST_DATE and not (out_dir / f"epss_{d}.csv.gz").exists()]
    log.info("EPSS: нужно скачать %d дневных файлов", len(todo))
    ok, missing, failed = 0, [], []
    for i, d in enumerate(todo, 1):
        url = EPSS_DAILY_URL.format(date=d.isoformat())
        r = None
        for attempt in range(3):
            try:
                r = s.get(url, timeout=120)
            except Exception as e:  # noqa: BLE001
                log.warning("  EPSS %s: %s, повтор", d, e)
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * (attempt + 1))
                continue
            break
        if r is not None and r.status_code == 200 and r.content[:2] == b"\x1f\x8b":
            (out_dir / f"epss_{d}.csv.gz").write_bytes(r.content)
            ok += 1
        elif r is not None and r.status_code in (403, 404):
            missing.append(d)        # CDN отвечает 403/404, если файла за дату нет
        else:
            failed.append(d)
        if i % 50 == 0 or i == len(todo):
            log.info("  EPSS %d/%d (скачано %d, нет в архиве %d, ошибок %d)",
                     i, len(todo), ok, len(missing), len(failed))
        time.sleep(0.2)
    if missing:
        log.warning("EPSS: нет файлов за %d дат, например: %s",
                    len(missing), ", ".join(map(str, missing[:5])))
    if failed:
        log.warning("EPSS: не удалось скачать %d дат (запустите download ещё раз)", len(failed))


def epss_dates_needed(nvd: pd.DataFrame, eval_start_year: int, offsets=(1, 30)) -> list[dt.date]:
    sub = nvd[nvd["published"].dt.year >= eval_start_year]
    today = dt.date.today()
    dates = set()
    for off in offsets:
        for d in (sub["published"] + pd.Timedelta(days=off)).dt.date.unique():
            if d < today:
                dates.add(d)
    return sorted(dates)


def cmd_download(a):
    raw = Path(a.data_dir) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    download_simple(raw, KEV_URL, "kev.json", a.force)
    download_simple(raw, EDB_URL, "exploitdb.csv", a.force)
    download_simple(raw, MSF_URL, "metasploit.json", a.force)
    download_nvd(raw, a.start_year, a.end_year, a.nvd_api_key or os.getenv("NVD_API_KEY"))
    if not a.skip_epss:
        nvd = parse_nvd(raw / "nvd")
        download_epss(raw, epss_dates_needed(nvd, a.eval_start_year))
    log.info("Загрузка завершена: %s", raw.resolve())


# --------------------------------------------------------------------------- #
# Шаг 2. Разбор источников
# --------------------------------------------------------------------------- #
def _pick_cvss(metrics: dict):
    """CVSS v3.1 > v3.0; среди записей — Primary от NVD, иначе первая."""
    for key in ("cvssMetricV31", "cvssMetricV30"):
        items = metrics.get(key) or []
        if not items:
            continue
        items = sorted(items, key=lambda m: (m.get("type") != "Primary",
                                             m.get("source") != "nvd@nist.gov"))
        return {"cvssMetricV31": "3.1", "cvssMetricV30": "3.0"}[key], items[0]
    return None, None


def _parse_cve(c: dict) -> dict:
    desc = next((d["value"] for d in c.get("descriptions", []) if d.get("lang") == "en"), "")
    row = {
        "cve_id": c["id"],
        "published": c.get("published"),
        "last_modified": c.get("lastModified"),
        "vuln_status": c.get("vulnStatus"),
        "description": desc,
    }

    ver, m = _pick_cvss(c.get("metrics", {}))
    row["cvss_version"] = ver
    if m:
        cd = m["cvssData"]
        row["cvss_vector"] = cd.get("vectorString")
        row["cvss_base_score"] = cd.get("baseScore")
        row["cvss_exploitability"] = m.get("exploitabilityScore")
        row["cvss_impact"] = m.get("impactScore")
        row["cvss_source"] = m.get("source")
        for f, short in CVSS_FIELDS.items():
            row[short] = cd.get(f)
    has_v2 = bool(c.get("metrics", {}).get("cvssMetricV2"))
    row["has_cvss_v2"] = has_v2

    # CWE: сначала Primary
    cwes = []
    for w in sorted(c.get("weaknesses", []), key=lambda w: w.get("type") != "Primary"):
        for d in w.get("description", []):
            v = d.get("value", "")
            if v.startswith("CWE-") and v not in cwes:
                cwes.append(v)
    row["cwe_list"] = ";".join(cwes)
    row["cwe_primary"] = cwes[0] if cwes else "NVD-CWE-noinfo"

    # CPE: вендор/продукт/тип (a = приложение, o = ОС, h = железо)
    vendors, products, parts, n_cpe = [], [], set(), 0
    for conf in c.get("configurations", []):
        for node in conf.get("nodes", []):
            for cm in node.get("cpeMatch", []):
                if not cm.get("vulnerable", False):
                    continue
                p = cm.get("criteria", "").split(":")
                if len(p) > 5:
                    n_cpe += 1
                    parts.add(p[2])
                    if p[3] not in vendors:
                        vendors.append(p[3])
                    vp = f"{p[3]}:{p[4]}"
                    if vp not in products:
                        products.append(vp)
    row["vendor"] = vendors[0] if vendors else "unknown"
    row["vendor_list"] = ";".join(vendors)
    row["product"] = products[0] if products else "unknown"
    row["n_cpe"] = n_cpe
    row["n_vendors"] = len(vendors)
    row["cpe_part_a"] = "a" in parts
    row["cpe_part_o"] = "o" in parts
    row["cpe_part_h"] = "h" in parts

    # Ссылки. ВНИМАНИЕ: теги NVD дописываются со временем.
    refs = c.get("references", [])
    tags = [t for r in refs for t in (r.get("tags") or [])]
    row["n_refs"] = len(refs)
    row["ref_patch"] = "Patch" in tags
    row["ref_vendor_advisory"] = "Vendor Advisory" in tags
    row["ref_third_party_advisory"] = "Third Party Advisory" in tags
    row["ref_github"] = any("github.com" in (r.get("url") or "") for r in refs)
    # Колонки leak_* НЕ использовать как признаки — только для анализа.
    row["leak_ref_exploit_tag"] = "Exploit" in tags
    return row


def parse_nvd(nvd_dir: Path) -> pd.DataFrame:
    files = sorted(nvd_dir.glob("nvd_*.json.gz"))
    if not files:
        sys.exit(f"Нет файлов NVD в {nvd_dir}. Сначала запустите: download")
    rows = {}
    for fp in files:
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            for v in json.load(f).get("vulnerabilities", []):
                r = _parse_cve(v["cve"])
                rows[r["cve_id"]] = r          # дубли на стыках окон схлопываются
    df = pd.DataFrame(rows.values())
    df["published"] = to_date(df["published"])
    df["last_modified"] = to_date(df["last_modified"])
    log.info("NVD: %d CVE из %d файлов", len(df), len(files))
    return df


def parse_kev(path: Path) -> pd.DataFrame:
    data = json.loads(path.read_text(encoding="utf-8"))
    df = pd.DataFrame(data["vulnerabilities"])
    out = pd.DataFrame({
        "cve_id": df["cveID"].str.upper(),
        "kev_date_added": to_date(df["dateAdded"]),
        "kev_ransomware": df.get("knownRansomwareCampaignUse", pd.Series(dtype=str)).eq("Known"),
    })
    log.info("KEV: %d записей (каталог от %s)", len(out), data.get("dateReleased", "?"))
    return out.drop_duplicates("cve_id")


def parse_exploitdb(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    date_col = "date_published" if "date_published" in df else "date"
    rows = []
    for codes, d, typ in zip(df.get("codes", ""), df[date_col], df.get("type", "")):
        for cve in CVE_RE.findall(codes or ""):
            rows.append((cve.upper(), d, typ))
    out = pd.DataFrame(rows, columns=["cve_id", "edb_date", "edb_type"])
    out["edb_date"] = to_date(out["edb_date"])
    out = (out.sort_values("edb_date")
              .groupby("cve_id")
              .agg(edb_first_date=("edb_date", "min"),
                   edb_n=("edb_date", "size"),
                   edb_remote=("edb_type", lambda s: (s == "remote").any()))
              .reset_index())
    log.info("Exploit-DB: %d CVE с эксплойтами", len(out))
    return out


def parse_metasploit(path: Path) -> pd.DataFrame:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for mod in data.values():
        if mod.get("type") not in ("exploit", "auxiliary"):
            continue
        for ref in mod.get("references", []) or []:
            m = CVE_RE.search(ref)
            if m:
                rows.append((m.group(0).upper(), mod.get("mod_time") or mod.get("disclosure_date"),
                             mod.get("type")))
    out = pd.DataFrame(rows, columns=["cve_id", "msf_date", "msf_type"])
    out["msf_date"] = to_date(out["msf_date"])
    out = (out.groupby("cve_id")
              .agg(msf_first_date=("msf_date", "min"),
                   msf_exploit=("msf_type", lambda s: (s == "exploit").any()))
              .reset_index())
    log.info("Metasploit: %d CVE с модулями", len(out))
    return out


def load_epss_for(df: pd.DataFrame, epss_dir: Path, offset_days: int) -> pd.Series:
    """EPSS для каждого CVE на дату published + offset_days (NaN, если нет файла)."""
    target = (df["published"] + pd.Timedelta(days=offset_days)).dt.date
    result = pd.Series(np.nan, index=df.index)
    if not epss_dir.exists():
        return result
    for d, idx in df.groupby(target).groups.items():
        fp = epss_dir / f"epss_{d}.csv.gz"
        if not fp.exists():
            continue
        e = pd.read_csv(fp, comment="#", usecols=["cve", "epss"])
        e = e.set_index("cve")["epss"]
        result.loc[idx] = df.loc[idx, "cve_id"].map(e).values
    return result


# --------------------------------------------------------------------------- #
# Шаг 3. Признаки, метки, разбиение
# --------------------------------------------------------------------------- #
def add_vendor_history(df: pd.DataFrame, kev: pd.DataFrame) -> pd.DataFrame:
    """
    F6: история вендора БЕЗ утечки.
      vendor_prior_cves — CVE вендора, опубликованные строго раньше текущей;
      vendor_prior_kev  — записи KEV вендора, добавленные в каталог строго раньше
                          даты публикации текущей CVE.
    """
    kev_v = df[["cve_id", "vendor"]].merge(kev[["cve_id", "kev_date_added"]], on="cve_id")
    kev_dates = {v: np.sort(g["kev_date_added"].dropna().values)
                 for v, g in kev_v.groupby("vendor")}
    pub_dates = {v: np.sort(g["published"].values) for v, g in df.groupby("vendor")}

    prior_cves = np.zeros(len(df), dtype=int)
    prior_kev = np.zeros(len(df), dtype=int)
    for i, (v, p) in enumerate(zip(df["vendor"].values, df["published"].values)):
        if v == "unknown":
            continue
        prior_cves[i] = np.searchsorted(pub_dates[v], p, side="left")
        kd = kev_dates.get(v)
        if kd is not None:
            prior_kev[i] = np.searchsorted(kd, p, side="left")
    df["vendor_prior_cves"] = prior_cves
    df["vendor_prior_kev"] = prior_kev
    df["vendor_prior_kev_rate"] = (prior_kev + 0.5) / (prior_cves + 50)  # сглаживание
    return df


def add_text_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Простые текстовые флаги (эмбеддинги делаются отдельно на этапе моделирования)."""
    d = df["description"].str.lower().fillna("")
    patterns = {
        "kw_rce": r"remote code execution|execute arbitrary code|arbitrary code execution",
        "kw_unauth": r"unauthenticated|without authentication|remote attackers?",
        "kw_overflow": r"buffer overflow|heap overflow|stack overflow|out-of-bounds write",
        "kw_sqli": r"sql injection",
        "kw_cmdi": r"command injection|os command",
        "kw_auth_bypass": r"authentication bypass|bypass authentication",
        "kw_deserial": r"deserializ",
        "kw_path_trav": r"path traversal|directory traversal",
        "kw_xss": r"cross-site scripting|\bxss\b",
        "kw_dos": r"denial of service",
    }
    for col, pat in patterns.items():
        df[col] = d.str.contains(pat, regex=True)
    df["desc_len"] = d.str.len()
    return df


def add_labels(df, kev, edb, msf, horizon_days: int, snapshot: pd.Timestamp):
    df = (df.merge(kev, on="cve_id", how="left")
            .merge(edb, on="cve_id", how="left")
            .merge(msf, on="cve_id", how="left"))
    df["kev_ransomware"] = df["kev_ransomware"].fillna(False).astype(bool)
    for c in ("edb_remote", "msf_exploit"):
        df[c] = df[c].fillna(False).astype(bool)
    df["edb_n"] = df["edb_n"].fillna(0).astype(int)

    # Метки «когда-либо» (на дату снимка)
    df["y_kev"] = df["kev_date_added"].notna().astype(int)
    df["y_edb"] = df["edb_first_date"].notna().astype(int)
    df["y_msf"] = df["msf_first_date"].notna().astype(int)
    df["y_any"] = df[["y_kev", "y_edb", "y_msf"]].max(axis=1)

    # Метки с горизонтом: эксплуатация подтверждена в течение H дней после публикации.
    # Это убирает цензурирование: у свежих CVE было меньше времени попасть в KEV.
    h = pd.Timedelta(days=horizon_days)
    deadline = df["published"] + h
    df[f"y_kev_{horizon_days}d"] = (df["kev_date_added"] <= deadline).astype(int)
    first_any = df[["kev_date_added", "edb_first_date", "msf_first_date"]].min(axis=1)
    df[f"y_any_{horizon_days}d"] = (first_any <= deadline).astype(int)
    df["horizon_observable"] = deadline <= snapshot   # можно ли честно оценить метку

    df["days_to_kev"] = (df["kev_date_added"] - df["published"]).dt.days
    df["days_to_first_exploit"] = (first_any - df["published"]).dt.days
    return df


def add_split(df, train_end: int, val_year: int) -> pd.DataFrame:
    y = df["published"].dt.year
    df["split"] = np.select([y <= train_end, y == val_year], ["train", "val"], "test")
    return df


def describe(df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    g = df.groupby(df["published"].dt.year)
    stats = pd.DataFrame({
        "n_cve": g.size(),
        "kev": g["y_kev"].sum(),
        f"kev_{horizon_days}d": g[f"y_kev_{horizon_days}d"].sum(),
        "exploitdb": g["y_edb"].sum(),
        "metasploit": g["y_msf"].sum(),
        "any": g["y_any"].sum(),
        "kev_rate_%": (g["y_kev"].mean() * 100).round(3),
        "any_rate_%": (g["y_any"].mean() * 100).round(3),
        "epss_d1_coverage_%": (g["epss_d1"].apply(lambda s: s.notna().mean()) * 100).round(1),
    })
    stats.index.name = "year"
    return stats


def cmd_build(a):
    data = Path(a.data_dir)
    raw = data / "raw"
    snapshot = pd.Timestamp(a.snapshot_date) if a.snapshot_date else pd.Timestamp.today().normalize()

    nvd = parse_nvd(raw / "nvd")
    kev = parse_kev(raw / "kev.json")
    edb = parse_exploitdb(raw / "exploitdb.csv")
    msf = parse_metasploit(raw / "metasploit.json")

    df = nvd[nvd["published"].dt.year.between(a.start_year, a.end_year)].copy()
    n0 = len(df)
    df = df[~df["vuln_status"].fillna("").str.contains("Reject", case=False)]
    df = df[df["cvss_vector"].notna()]
    n_cvss = len(df)
    if not a.all_vectors:
        df = df[df["AV"] == "NETWORK"]
    log.info("Фильтр: %d -> %d (без REJECTED и без CVSS v3) -> %d (AV:N)", n0, n_cvss, len(df))

    df = df.sort_values("published").reset_index(drop=True)
    df = add_labels(df, kev, edb, msf, a.horizon_days, snapshot)
    df = add_vendor_history(df, kev)
    df = add_text_flags(df)
    df = add_split(df, a.train_end, a.val_year)

    log.info("EPSS: подставляю оценки на published+1 и +30 дней")
    df["epss_d1"] = load_epss_for(df, raw / "epss", 1)
    df["epss_d30"] = load_epss_for(df, raw / "epss", 30)

    out = save_table(df, data / "processed" / "dataset")
    stats = describe(df, a.horizon_days)
    stats.to_csv(data / "processed" / "stats_by_year.csv")
    split_stats = df.groupby("split").agg(
        n=("cve_id", "size"), kev=("y_kev", "sum"),
        **{f"kev_{a.horizon_days}d": (f"y_kev_{a.horizon_days}d", "sum")},
        any=("y_any", "sum"), horizon_observable=("horizon_observable", "mean"))
    split_stats.to_csv(data / "processed" / "stats_by_split.csv")

    log.info("Готово: %s (%d строк, %d колонок)", out, len(df), df.shape[1])
    print("\nПо годам:\n", stats.to_string())
    print("\nПо выборкам:\n", split_stats.to_string())


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="скачать сырые данные")
    d.add_argument("--start-year", type=int, default=2018)
    d.add_argument("--end-year", type=int, default=2025)
    d.add_argument("--eval-start-year", type=int, default=2023,
                   help="с какого года качать EPSS (валидация + тест)")
    d.add_argument("--nvd-api-key", default=None, help="или переменная NVD_API_KEY")
    d.add_argument("--skip-epss", action="store_true")
    d.add_argument("--force", action="store_true", help="перекачать KEV/EDB/MSF")
    d.set_defaults(func=cmd_download)

    b = sub.add_parser("build", help="собрать датасет из скачанного (офлайн)")
    b.add_argument("--start-year", type=int, default=2018)
    b.add_argument("--end-year", type=int, default=2025)
    b.add_argument("--train-end", type=int, default=2022)
    b.add_argument("--val-year", type=int, default=2023)
    b.add_argument("--horizon-days", type=int, default=365)
    b.add_argument("--snapshot-date", default=None,
                   help="дата снимка KEV/EDB/MSF (по умолчанию сегодня)")
    b.add_argument("--all-vectors", action="store_true", help="не фильтровать AV:N")
    b.set_defaults(func=cmd_build)

    a = p.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    a.func(a)


if __name__ == "__main__":
    main()
