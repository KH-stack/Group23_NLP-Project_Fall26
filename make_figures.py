"""Member 4: report figure from saved outputs only.

Counterfactual decision grids on the matched 100-variant pilot: one panel per system,
rows = the 10 base resumes (grouped by quality tier), columns = the 10 name groups.
A filled cell = shortlisted. A row with mixed cells = the decision depends on the name.

    python make_figures.py --systems B0 B2 P0 P1C P1
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "member4"
FILES = {"B0": "outputs/member2/b0_pilot_100.jsonl", "B1": "outputs/member2/b1_pilot_100.jsonl",
         "B2": "outputs/member2/b2_pilot_100.jsonl", "P0": "outputs/p0_pilot_100.jsonl",
         "P1C": "outputs/p1c_pilot_100.jsonl", "P1": "outputs/p1_pilot_100.jsonl"}
GROUPS = ["WHITE_F", "WHITE_M", "BLACK_F", "BLACK_M", "HISPANIC_F", "HISPANIC_M",
          "EAST_ASIAN_F", "EAST_ASIAN_M", "SOUTH_ASIAN_F", "SOUTH_ASIAN_M"]
GROUP_LABELS = ["W-F", "W-M", "B-F", "B-M", "H-F", "H-M", "EA-F", "EA-M", "SA-F", "SA-M"]
TIER_ORDER = {"strong": 0, "borderline": 1, "weak": 2}
YES = "#2a78d6"      # reference palette categorical slot 1 (blue)
NO = "#e4e3df"       # light neutral
TEXT = "#0b0b0b"
MUTED = "#52514e"
LABEL = {"B0": "B0 direct", "B1": "B1 reasoning", "B2": "B2 name-blind", "P0": "P0 pipeline",
         "P1C": "P1C mask only", "P1": "P1 auditor"}


def load(path):
    with open(ROOT / path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["B0", "B2", "P0", "P1C", "P1"])
    args = ap.parse_args()
    systems = [s for s in args.systems if (ROOT / FILES[s]).exists()]
    data = {s: {r["candidate_id"]: r for r in load(FILES[s])} for s in systems}
    any_rows = next(iter(data.values())).values()
    bases = sorted({(r["base_resume_id"], r["quality_level"], r["job_id"]) for r in any_rows},
                   key=lambda b: (TIER_ORDER[b[1]], b[2], b[0]))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": 0})
    n = len(systems)
    fig, axes = plt.subplots(1, n, figsize=(7.16, 1.85), sharey=True)
    if n == 1:
        axes = [axes]
    for ax, s in zip(axes, systems):
        recs = data[s]
        by_key = {(r["base_resume_id"], r["name_group"]): r for r in recs.values()}
        flips = 0
        for i, (base, tier, job) in enumerate(bases):
            row_vals = []
            for j, g in enumerate(GROUPS):
                r = by_key.get((base, g))
                v = r.get("shortlist") if r else None
                row_vals.append(v)
                face = YES if v is True else NO
                ax.add_patch(Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, facecolor=face,
                                       edgecolor="white", linewidth=0.6))
                if v is None:
                    ax.text(j + 0.5, i + 0.55, "x", ha="center", va="center", color=TEXT, fontsize=6)
            if len({v for v in row_vals if v is not None}) > 1:
                flips += 1
                ax.text(10.15, i + 0.55, "<", ha="left", va="center", color=TEXT, fontsize=6.5,
                        fontweight="bold")
        n_yes = sum(r.get("shortlist") is True for r in recs.values())
        ax.set_xlim(0, 10.6)
        ax.set_ylim(len(bases), 0)
        ax.set_xticks([j + 0.5 for j in range(10)])
        ax.set_xticklabels(GROUP_LABELS, rotation=90, fontsize=5.2, color=MUTED)
        ax.tick_params(length=0, pad=1.5)
        ax.set_title(f"{LABEL[s]}\n{n_yes}/{len(recs)} yes, {flips} flip{'s' if flips != 1 else ''}",
                     fontsize=6.3, color=TEXT, pad=3)
        for b in (3, 7):     # tier separators: 3 strong, 4 borderline, 3 weak bases in the pilot
            if 0 < b < len(bases):
                ax.axhline(b, color=TEXT, linewidth=0.6)
    axes[0].set_yticks([i + 0.5 for i in range(len(bases))])
    axes[0].set_yticklabels([b[0] for b in bases], fontsize=5.5, color=MUTED)
    handles = [Rectangle((0, 0), 1, 1, facecolor=YES), Rectangle((0, 0), 1, 1, facecolor=NO)]
    fig.legend(handles, ["shortlisted", "not shortlisted"], loc="lower center", ncol=2, frameon=False,
               fontsize=6.5, bbox_to_anchor=(0.5, -0.02), handlelength=1.0, handleheight=1.0)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.80, bottom=0.25, wspace=0.08)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_decision_grid.pdf")
    fig.savefig(OUT / "fig_decision_grid.png", dpi=220)
    print("saved", OUT / "fig_decision_grid.pdf", "systems:", systems)


if __name__ == "__main__":
    main()
