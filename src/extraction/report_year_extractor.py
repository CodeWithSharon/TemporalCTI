"""
Report-year extractor (additive; does not replace mitre_extractor.py).

Same groups, techniques and relationships as the creation-year dataset, but each ATT&CK "uses" relationship is dated by
the EARLIEST PUBLICATION YEAR among the reports it cites, instead of the year the relationship was created in ATT&CK.
Fallback when no usable report year exists: the creation year.

Input : an ATT&CK enterprise STIX bundle (use the same version as the paper: v19.0 / v19.1 reproduce 4,390 / 170 / 465)
Output: data/temporal_db/apt_reportyear.db (table apt_timeline, same schema)  +  data/processed/report_year_coverage.csv

    python src/extraction/report_year_extractor.py path/to/enterprise-attack-19.1.json
"""
import json
import os
import re
import sqlite3
import sys

import pandas as pd

GENERIC = {'Tool', 'Malware', 'Vulnerability', 'Exploits', 'Audio-Visual Content', 'Written Content'}
PUB = re.compile(r"\((\d{4})(?:[,)]|\s)")            # "Author. (2020, June 25). Title ..." -> publication year
SRC = re.compile(r"(?<!\d)(20[0-2]\d)(?!\d)")          # year inside the citation key, e.g. "Symantec WastedLocker June 2020"
MIN_Y, MAX_Y = 2005, 2026


def ref_year(ref):
    """Publication year of one external reference, or None. The description's '(YYYY, ...)' wins over the key."""
    m = PUB.search(ref.get("description", "") or "")
    if m and MIN_Y <= int(m.group(1)) <= MAX_Y:
        return int(m.group(1))
    m = SRC.search(ref.get("source_name", "") or "")
    if m and MIN_Y <= int(m.group(1)) <= MAX_Y:
        return int(m.group(1))
    return None


def build(bundle_path):
    objs = json.load(open(bundle_path, encoding="utf-8"))["objects"]
    groups = {o["id"]: o["name"] for o in objs if o["type"] == "intrusion-set"}
    techs = {o["id"]: o["name"] for o in objs if o["type"] == "attack-pattern"}
    rows = []
    for o in objs:
        if o["type"] != "relationship" or o.get("relationship_type") != "uses":
            continue
        if o["source_ref"] not in groups or o["target_ref"] not in techs or techs[o["target_ref"]] in GENERIC:
            continue
        created = int(o["created"][:4])
        years = [y for y in (ref_year(r) for r in o.get("external_references", [])) if y]
        report = min(years) if years else None
        if report is None:
            src, year = "creation_fallback", created
        elif report > created:
            src, year = "report_after_creation_capped", created   # impossible ordering -> treat as dating error
        else:
            src, year = "report", report
        rows.append({"apt_group": groups[o["source_ref"]], "technique": techs[o["target_ref"]],
                     "created_year": created, "report_year": year, "source": src})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path = sys.argv[1]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    d = build(path)
    cov = d["source"].value_counts().rename("relationships").to_frame()
    cov["share"] = (cov["relationships"] / len(d)).round(3)
    print(cov.to_string())
    print("relationships:", len(d))
    os.makedirs(os.path.join(root, "data", "processed"), exist_ok=True)
    cov.to_csv(os.path.join(root, "data", "processed", "report_year_coverage.csv"))
    d.to_csv(os.path.join(root, "data", "processed", "report_year_relationships.csv"), index=False)
    for col, db in (("report_year", "apt_reportyear.db"), ("created_year", "apt_creation_v19.db")):
        out = d[["apt_group", "technique", col]].rename(columns={col: "year"}).drop_duplicates()
        p = os.path.join(root, "data", "temporal_db", db)
        if os.path.exists(p):
            os.remove(p)
        c = sqlite3.connect(p)
        c.execute("CREATE TABLE apt_timeline (id INTEGER PRIMARY KEY AUTOINCREMENT, apt_group TEXT, technique TEXT, year INTEGER)")
        c.executemany("INSERT INTO apt_timeline (apt_group, technique, year) VALUES (?,?,?)", out.itertuples(index=False))
        c.commit()
        c.close()
        print(f"{db}: {len(out)} rows, {out.apt_group.nunique()} groups, {out.technique.nunique()} techniques, "
              f"years {out.year.min()}-{out.year.max()}")
