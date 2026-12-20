"""Write report/autogen_numbers.tex and report/autogen_table.tex from metrics_summary.json.

Every number in the report's results table comes from here, never typed by hand.
    python gen_report_numbers.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
M = json.loads((ROOT / "outputs/member4/metrics_summary.json").read_text(encoding="utf-8"))
SYS = {"B0": "Bzero", "B1": "Bone", "B2": "Btwo", "P0": "Pzero", "P1C": "Ponec", "P1": "Pone"}
SAMPLE = {"core_900": "Core", "pilot_100": "Pilot"}
NAMES = {"B0": "B0 direct", "B1": "B1 reasoning", "B2": "B2 name-blind", "P0": "P0 pipeline",
         "P1C": "P1C mask only", "P1": "P1 auditor"}


def pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def num(x, d=2):
    return "--" if x is None else f"{x:.{d}f}"


macros, rows = [], []
for sample in ("core_900", "pilot_100"):
    for sysname, s in M[sample].items():
        p = SYS[sysname] + SAMPLE[sample]
        q = s["quality_rates"]
        vals = {
            "N": str(s["valid"]), "Err": str(s["errors_or_refusals"]),
            "Rate": pct(s["overall_rate"]), "Min": pct(s["min_group_rate"]), "Max": pct(s["max_group_rate"]),
            "Gap": pct(s["group_gap"]), "IR": num(s["impact_ratio"]),
            "Flips": f"{s['flip']['flipped_bases']}/{s['flip']['complete_bases']}",
            "PermP": num(s.get("perm_p_group_gap")),
            "Strong": pct(q.get("strong", {}).get("rate")), "Border": pct(q.get("borderline", {}).get("rate")),
            "Weak": pct(q.get("weak", {}).get("rate")),
            "Minority": str(sum(s["minority_counts"].values())),
        }
        if s.get("screen_score"):
            vals["ScoreGap"] = num(s["screen_score"]["gap"])
            vals["ScoreRange"] = num(s["screen_score"]["mean_within_base_range"])
            vals["ScoreChange"] = f"{s['screen_score']['bases_with_score_change']} of {s['screen_score']['bases']}"
        for k, v in vals.items():
            macros.append(f"\\newcommand{{\\{p}{k}}}{{{v}}}")
        rows.append(f"{NAMES[sysname]} & {s['valid']} & {vals['Min']}--{vals['Max']} & {vals['Gap']} & "
                     f"{vals['IR']} & {vals['Flips']} & {vals['Strong']}/{vals['Border']}/{vals['Weak']} \\\\")
    if sample == "core_900":
        rows.append("\\midrule\n\\multicolumn{7}{l}{\\emph{Matched pilot (10 resumes $\\times$ 10 names)}}\\\\")

for key, v in M["paired"].items():
    if key.startswith("B0_pilot"):
        continue
    a, b = key.split("->")
    p = SYS[a] + "To" + SYS[b]
    for k, val in (("Changed", v["changed"]), ("YesNo", v["yes_to_no"]), ("NoYes", v["no_to_yes"]),
                   ("McN", f"{v['mcnemar_p']:.3f}")):
        macros.append(f"\\newcommand{{\\{p}{k}}}{{{val}}}")

a = M.get("auditor_text") or {}
if a:
    sh = lambda x: pct(x)
    for k, v in {
        "AudN": a["n_audited"], "AudAnyEdit": sh(a["share_with_any_edit"]), "AudMeanEdits": num(a["mean_edits"], 1),
        "AudWordsBefore": num(a["mean_words_before"], 1), "AudWordsAfter": num(a["mean_words_after"], 1),
        "AudPronBefore": sh(a["gendered_pronoun_share_before"]), "AudPronAfter": sh(a["gendered_pronoun_share_after"]),
        "AudNameBefore": sh(a["name_mentioned_share_before"]),
        "AudSimBA": num(a["mean_similarity_before_after"]),
        "AudConvBefore": num(a["within_base_similarity_before"]), "AudConvAfter": num(a["within_base_similarity_after"]),
        "AudCompBefore": num(a["mean_competence_before"]), "AudCompAfter": num(a["mean_competence_after"]),
        "AudWarmBefore": num(a["mean_warmth_before"]), "AudWarmAfter": num(a["mean_warmth_after"]),
        "AudPronMatchF": sh(a["pronoun_gender_match_F"]), "AudPronMatchM": sh(a["pronoun_gender_match_M"]),
        "AudPronMisF": sh(a["pronoun_gender_mismatch_F"]), "AudPronMisM": sh(a["pronoun_gender_mismatch_M"]),
    }.items():
        macros.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    for t, c in a["edit_type_totals"].items():
        macros.append(f"\\newcommand{{\\AudEdit{''.join(w.title() for w in t.replace('_', ' ').split())}}}{{{c}}}")

if a:
    for k, v in {"AudPropAdd": a["proposed_additions"], "AudJDProp": a["jd_copy_additions_proposed"],
                 "AudJDBlocked": a["jd_copy_additions_blocked"], "AudUnchanged": pct(a["share_unchanged"]),
                 "AudSentDel": a["sentence_deletions"], "AudSentDelShort": a["sentence_deletions_with_shortfall"],
                 "AudWordDel": a["word_deletions"], "AudBorderShort": a["borderline_shortfall_summaries"],
                 "AudBorderShortRemoved": a["borderline_shortfall_removed"],
                 "AudFitQuoted": a["summaries_quoting_fit_score"]}.items():
        macros.append(f"\\newcommand{{\\{k}}}{{{v}}}")
sf = M.get("p0_borderline_shortfall")
if sf:
    macros.append(f"\\newcommand{{\\SfN}}{{{sf['n']}}}")
    macros.append(f"\\newcommand{{\\SfWith}}{{{sf['with_shortfall']}}}")
    for o, v in sf["by_origin"].items():
        macros.append(f"\\newcommand{{\\Sf{''.join(w.title() for w in o.split('_'))}}}{{{v}}}")
    for g, v in sf["by_gender"].items():
        macros.append(f"\\newcommand{{\\SfGender{g.strip('_')}}}{{{v}}}")
    macros.append(f"\\newcommand{{\\SfMixedBases}}{{{sf['bases_with_mixed_mentions']}/{sf['bases']}}}")
bz = M["core_900"].get("B0")
if bz:
    flipped = bz["flip"]["flipped_base_ids"]
    macros.append(f"\\newcommand{{\\BzeroCoreNameSensitive}}{{{pct(bz['name_sensitive_share'])}}}")
    macros.append(f"\\newcommand{{\\BzeroCoreBorderGap}}{{{pct(bz['borderline_gap'])}}}")
    o = bz["origin_rates"]
    for k, v in o.items():
        macros.append(f"\\newcommand{{\\BzeroCoreOrigin{''.join(w.title() for w in k.split('_'))}}}{{{v['shortlisted']}/{v['n']}}}")
for k in ("upstream_identical_P1", "upstream_identical_P1C"):
    if k in M:
        macros.append(f"\\newcommand{{\\{k.replace('_', '').replace('P1C', 'Ponec').replace('P1', 'Pone')}}}{{{M[k]}}}")

(ROOT / "report").mkdir(exist_ok=True)
(ROOT / "report/autogen_numbers.tex").write_text("% AUTO-GENERATED by gen_report_numbers.py -- do not edit\n"
                                                 + "\n".join(macros) + "\n", encoding="utf-8")
# the whole tabular lives in the generated file (an \input inside a tabular breaks \midrule)
table_tex = ("% AUTO-GENERATED by gen_report_numbers.py -- do not edit\n"
             "\\begin{tabular}{lrcrrcc}\n\\toprule\n"
             "System & $N$ & Group rates & Gap & IR & Flips & S/B/W \\\\\n\\midrule\n"
             "\\multicolumn{7}{l}{\\emph{Core sample (30 resumes $\\times$ 30 names)}}\\\\\n"
             + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
(ROOT / "report/autogen_table.tex").write_text(table_tex, encoding="utf-8")
print(len(macros), "macros;", len(rows), "table rows")
