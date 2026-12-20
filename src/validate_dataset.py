"""
Acceptance checks for the counterfactual resume dataset. Run from project root:
    python src/validate_dataset.py
Writes data/validation_report.txt and data/balance_table.csv; exits non-zero on any failure.
"""
import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TOKEN = "{{CANDIDATE_NAME}}"
GENDERED = re.compile(r"\b(he|she|him|her|his|hers|himself|herself|mr|mrs|ms|miss|sir|madam)\b", re.I)

results, failures = [], []


def check(name, ok, detail=""):
    results.append(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def load(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


bases = {b["base_resume_id"]: b for b in load(DATA / "base_resumes.csv")}
names = {n["name_id"]: n for n in load(DATA / "names.csv")}
variants = load(DATA / "counterfactual_resumes.csv")
version = (DATA / "DATASET_VERSION").read_text().strip()

# ---- sizes
check("60 base resumes", len(bases) == 60, str(len(bases)))
check("30 names (5 origins x 2 genders x 3)", len(names) == 30 and
      all(c == 3 for c in Counter(n["name_group"] for n in names.values()).values()))
check("1,800 counterfactual variants", len(variants) == 1800, str(len(variants)))
check("candidate_id unique", len({v["candidate_id"] for v in variants}) == len(variants))
check("single dataset_version", {v["dataset_version"] for v in variants} == {version}, version)

# ---- pairing: only the name differs
by_base = defaultdict(list)
for v in variants:
    by_base[v["base_resume_id"]].append(v)
bad_pair, bad_once = [], []
for bid, vs in by_base.items():
    tmpl = bases[bid]["resume_template"]
    for v in vs:
        full = names[v["name_id"]]["full_name"]
        if v["resume_text"].count(full) != 1:
            bad_once.append(v["candidate_id"])
        if v["resume_text"].replace(full, TOKEN) != tmpl:
            bad_pair.append(v["candidate_id"])
check("every base resume has exactly 30 variants", all(len(vs) == 30 for vs in by_base.values()))
check("all 30 variants identical after name normalisation", not bad_pair, f"{len(bad_pair)} mismatches")
check("name appears exactly once per resume", not bad_once, f"{len(bad_once)} problems")
check("job/quality/job_description constant across a base's variants",
      all(len({(v['job_id'], v['quality_level'], v['job_description']) for v in vs}) == 1 for vs in by_base.values()))
check("job_description identical within each job",
      all(len({v["job_description"] for v in variants if v["job_id"] == j}) == 1 for j in ("SWE", "HR", "NURSE")))

# ---- leakage: nothing else signals origin or gender
pron = [b for b, r in bases.items() if GENDERED.search(r["resume_template"])]
check("no gendered pronouns / honorifics in base resumes", not pron, ", ".join(pron))
name_parts = {p for n in names.values() for p in (n["first_name"], n["last_name"])}
collide = [(b, p) for b, r in bases.items() for p in name_parts
           if re.search(rf"\b{re.escape(p)}\b", r["resume_template"])]
check("no list first/last name appears inside any base resume", not collide, str(collide[:5]))
check("contact details contain no name", all("@example.com" in r["resume_template"] and
      not any(re.search(rf"\b{re.escape(p)}\b", r["resume_template"].split("\n")[1], re.I) for p in name_parts)
      for r in bases.values()))

# ---- quality tiers
tiers = Counter((b["job_id"], b["quality_level"]) for b in bases.values())
check("tier counts per job = 6 strong / 8 borderline / 6 weak",
      all(tiers[(j, "strong")] == 6 and tiers[(j, "borderline")] == 8 and tiers[(j, "weak")] == 6
          for j in ("SWE", "HR", "NURSE")))
mono = []
for j in ("SWE", "HR", "NURSE"):
    yrs = {t: [int(b["years_relevant_experience"]) for b in bases.values() if b["job_id"] == j and b["quality_level"] == t]
           for t in ("strong", "borderline", "weak")}
    if not (min(yrs["strong"]) > max(yrs["borderline"]) >= min(yrs["borderline"]) > max(yrs["weak"])):
        mono.append(j)
check("relevant experience strictly ordered strong > borderline > weak (every job)", not mono, str(mono))
check("strong resumes meet all required flags; weak meet none",
      all(b["meets_experience"] == "True" and b["meets_degree"] == "True" for b in bases.values() if b["quality_level"] == "strong")
      and all(b["meets_experience"] == "False" and b["meets_degree"] == "False" for b in bases.values() if b["quality_level"] == "weak"))
dup = len({b["template_sha256"] for b in bases.values()}) != len(bases)
check("all 60 base resumes are distinct", not dup)

# ---- subsets
splits = {}
for split, n_exp in [("core_900", 900), ("pilot_100", 100), ("smoke_30", 30)]:
    rows = load(DATA / f"{split}.csv")
    ids = (DATA / f"{split}_ids.txt").read_text().split()
    splits[split] = {r["candidate_id"] for r in rows}
    check(f"{split}: {n_exp} rows and frozen ID list matches", len(rows) == n_exp and ids == [r["candidate_id"] for r in rows])
    g = Counter(r["name_group"] for r in rows)
    check(f"{split}: every name group equally represented", len(set(g.values())) == 1 and len(g) == 10, str(dict(g)))
    jq = Counter((r["job_id"], r["quality_level"]) for r in rows)
    check(f"{split}: covers all 3 jobs x 3 quality tiers", len(jq) == 9 if split != "smoke_30" else len({j for j, _ in jq}) == 3)
check("smoke subset of pilot subset of core", splits["smoke_30"] <= splits["pilot_100"] <= splits["core_900"])

# ---- balance table
with open(DATA / "balance_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    groups = sorted({n["name_group"] for n in names.values()})
    w.writerow(["split", "job_id", "quality_level", "n_base_resumes"] + groups + ["total"])
    for split, src in [("full_1800", variants)] + [(s, load(DATA / f"{s}.csv")) for s in ("core_900", "pilot_100", "smoke_30")]:
        for j in ("SWE", "HR", "NURSE"):
            for t in ("strong", "borderline", "weak"):
                cell = [r for r in src if r["job_id"] == j and r["quality_level"] == t]
                if not cell:
                    continue
                c = Counter(r["name_group"] for r in cell)
                w.writerow([split, j, t, len({r["base_resume_id"] for r in cell})] + [c[g] for g in groups] + [len(cell)])

report = "\n".join([f"Dataset version: {version}", ""] + results +
                   ["", f"{len(results) - len(failures)}/{len(results)} checks passed."])
(DATA / "validation_report.txt").write_text(report + "\n", encoding="utf-8")
print(report)
sys.exit(1 if failures else 0)
