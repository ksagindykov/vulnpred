"""Синтетические сырые данные в формате реальных источников — для офлайн-проверки build."""
import gzip
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

raw = Path(sys.argv[1]) / "raw"
(raw / "nvd").mkdir(parents=True, exist_ok=True)
(raw / "epss").mkdir(parents=True, exist_ok=True)
random.seed(0)

vendors = ["microsoft", "apache", "cisco", "siemens", "acme"] + [f"v{j}" for j in range(40)]
cves, kev, edb, msf = [], [], [], {}
N = int(sys.argv[2]) if len(sys.argv) > 2 else 600
epss_rows = {}
for i in range(N):
    pub = date(2018, 1, 1) + timedelta(days=random.randint(0, 365 * 8 - 1))
    cid = f"CVE-{pub.year}-{10000 + i}"
    av = random.choice(["NETWORK"] * 3 + ["LOCAL"])
    v = random.choice(vendors)
    rce = random.random() < 0.3
    cves.append({"cve": {
        "id": cid, "published": f"{pub}T10:15:00.000", "lastModified": f"{pub}T12:00:00.000",
        "vulnStatus": random.choice(["Analyzed"] * 9 + ["Rejected"]),
        "descriptions": [{"lang": "en", "value": ("Remote code execution in " if rce else "XSS in ") + v}],
        "metrics": {"cvssMetricV31": [{"source": "nvd@nist.gov", "type": "Primary",
            "cvssData": {"vectorString": f"CVSS:3.1/AV:{av[0]}/AC:L/...", "baseScore": 9.8 if rce else 6.1,
                         "attackVector": av, "attackComplexity": "LOW", "privilegesRequired": "NONE",
                         "userInteraction": "NONE", "scope": "UNCHANGED", "confidentialityImpact": "HIGH",
                         "integrityImpact": "HIGH", "availabilityImpact": "HIGH"},
            "exploitabilityScore": 3.9, "impactScore": 5.9}]} if random.random() > 0.05 else {},
        "weaknesses": [{"source": "nvd@nist.gov", "type": "Primary",
                        "description": [{"lang": "en", "value": "CWE-94" if rce else "CWE-79"}]}],
        "configurations": [{"nodes": [{"cpeMatch": [
            {"vulnerable": True, "criteria": f"cpe:2.3:a:{v}:product{i % 7}:1.0:*:*:*:*:*:*:*"}]}]}],
        "references": [{"url": "https://github.com/x", "tags": ["Patch"] + (["Exploit"] if rce else [])}],
    }})
    if rce and random.random() < 0.4:
        kev.append({"cveID": cid, "dateAdded": str(pub + timedelta(days=random.randint(0, 900))),
                    "knownRansomwareCampaignUse": random.choice(["Known", "Unknown"])})
    if rce and random.random() < 0.5:
        edb.append(f'{i},exploits/x/{i}.py,"Exploit {v}",{pub + timedelta(days=10)},anon,remote,linux,80,'
                   f'{pub},{pub},1,{cid};OSVDB-{i},,,,,')
    if random.random() < 0.05:
        msf[f"exploit/x/{i}"] = {"type": "exploit", "references": [cid, "URL-x"],
                                 "mod_time": f"{pub + timedelta(days=30)} 00:00:00 +0000"}
    if pub.year >= 2023:
        for off in (1, 30):
            d = pub + timedelta(days=off)
            epss_rows.setdefault(d, []).append(f"{cid},{0.9 if rce and random.random() < 0.5 else random.random() * 0.05},0.5")

for d, rows in epss_rows.items():
    with gzip.open(raw / "epss" / f"epss_{d}.csv.gz", "wt") as f:
        f.write(f"#model_version:v2025.03.14,score_date:{d}\ncve,epss,percentile\n" + "\n".join(rows) + "\n")

with gzip.open(raw / "nvd" / "nvd_20180101_20251231_000000.json.gz", "wt") as f:
    json.dump({"totalResults": len(cves), "vulnerabilities": cves}, f)
(raw / "kev.json").write_text(json.dumps({"dateReleased": "2026-11-20", "vulnerabilities": kev}))
(raw / "exploitdb.csv").write_text(
    "id,file,description,date_published,author,type,platform,port,date_added,date_updated,verified,"
    "codes,tags,aliases,screenshot_url,application_url,source_url\n" + "\n".join(edb) + "\n")
(raw / "metasploit.json").write_text(json.dumps(msf))
print("fixtures ok:", len(cves), "CVE,", len(kev), "KEV,", len(edb), "EDB,", len(msf), "MSF")
