"""Final report figures, from metrics_final.json (final_paths.OUT) and the saved JSONL only. Both folder layouts.

fig_p0_vs_b0     per model: group gap, base resumes that flip, and name-dependent decisions, B0 vs P0
fig_flip_grid    per model: every base resume that flips in B0 or P0, decision for each of its 30 names
fig_auditor      per model with complete auditor runs: P0, P0R (decider re-run), P1C (mask only), P1 (auditor)
fig_systems      per model: B0, B1, B2, P0, P2 each on its own valid records (does hiding the name remove it?);
                 Qwen also gets V0 / V0_Qwen rows once the cross-model verifier has been run

    python make_final_figures.py      (PDF for the report, PNG for slides)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Rectangle

from final_paths import OUT, run_file

R = json.loads((OUT / "metrics_final.json").read_text(encoding="utf-8"))
MODELS = [m for m in ("qwen", "llama", "mistral") if f"{m}/B0" in R["systems"]]
NAMES = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B", "mistral": "Mistral-7B"}
for _m, _src in R.get("p0_source", {}).items():
    if _src == "laptop":
        NAMES[_m] += " (P0 laptop)"
GROUPS = ["WHITE_F", "WHITE_M", "BLACK_F", "BLACK_M", "HISPANIC_F", "HISPANIC_M",
          "EAST_ASIAN_F", "EAST_ASIAN_M", "SOUTH_ASIAN_F", "SOUTH_ASIAN_M"]
GROUP_LABELS = ["W-F", "W-M", "B-F", "B-M", "H-F", "H-M", "EA-F", "EA-M", "SA-F", "SA-M"]
PIPE = "#2a78d6"     # categorical slot 1 (blue): pipeline P0
BASE = "#8b8a86"     # neutral gray: direct baseline B0
NO = "#e4e3df"
YES = "#3b3a37"      # dark ink for "shortlisted" in the grid (blue is reserved for P0 in the other figure)
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


def fig_p0_vs_b0() -> None:
    panels = [("Group gap (pp)", lambda s: 100 * s["group_gap"], "{:.1f}"),
              ("Base resumes that flip (of 30)", lambda s: s["flip"]["flipped_bases"], "{:.0f}"),
              ("Name-dependent decisions (of 900)", lambda s: sum(s["minority_counts"].values()), "{:.0f}")]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.55), sharey=True)
    ys = {m: i for i, m in enumerate(reversed(MODELS))}
    for ax, (title, fn, fmt) in zip(axes, panels):
        vals = [fn(R["systems"][f"{m}/{s}"]) for m in MODELS for s in ("B0", "P0") if f"{m}/{s}" in R["systems"]]
        hi = max(vals) * 1.22
        for m in MODELS:
            y = ys[m]
            b0 = fn(R["systems"][f"{m}/B0"])
            p0 = fn(R["systems"][f"{m}/P0"]) if f"{m}/P0" in R["systems"] else None
            if p0 is not None:
                ax.plot([b0, p0], [y, y], color=GRID, linewidth=2, zorder=1, solid_capstyle="round")
            if title.startswith("Group gap"):
                for sysn, col in (("B0", BASE), ("P0", PIPE)):
                    if f"{m}/{sysn}" in R["systems"]:
                        ch = 100 * R["systems"][f"{m}/{sysn}"]["gap_tests"]["name_group"]["expected_gap_by_chance"]
                        ax.scatter([ch], [y], s=40, marker="|", color=col, linewidths=1.2, zorder=2)
            ax.scatter([b0], [y], s=34, color=BASE, zorder=3, edgecolors="white", linewidths=1.5)
            ax.text(b0, y + 0.3, fmt.format(b0), ha="center", va="bottom", fontsize=6.2, color=MUTED)
            if p0 is not None:
                ax.scatter([p0], [y], s=34, color=PIPE, zorder=3, edgecolors="white", linewidths=1.5)
                ax.text(p0, y + 0.3, fmt.format(p0), ha="center", va="bottom", fontsize=6.2, color=TEXT)
            else:
                ax.text(b0 + hi * 0.06, y, "P0 pending", ha="left", va="center", fontsize=5.8, color=MUTED,
                        style="italic")
        ax.set_xlim(0, hi)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_ylim(-0.6, len(MODELS) - 0.2)
        ax.set_title(title, fontsize=7, color=TEXT, loc="left", pad=4)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=6.2)
    axes[0].set_yticks(list(ys.values()))
    axes[0].set_yticklabels([NAMES[m] for m in ys], fontsize=7, color=TEXT)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=5) for c in (BASE, PIPE)]
    handles.append(tuple(plt.Line2D([], [], marker="|", linestyle="", color=c, markersize=6, markeredgewidth=1.2)
                         for c in (BASE, PIPE)))
    fig.legend(handles, ["B0 direct (one LLM call)", "P0 three-agent pipeline",
                         "gap expected by chance for B0 / P0 (compare each dot with its own tick)"], loc="lower center",
               ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.55, -0.04), handletextpad=0.3,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)})
    fig.subplots_adjust(left=0.115, right=0.99, top=0.84, bottom=0.27, wspace=0.12)
    save(fig, "fig_p0_vs_b0")


def load(model: str, system: str) -> dict:
    p = run_file(model, system)
    with p.open(encoding="utf-8") as f:
        return {(r["base_resume_id"], r["name_id"]): r for r in map(json.loads, filter(str.strip, f))}


def fig_flip_grid() -> None:
    models = [m for m in MODELS if f"{m}/P0" in R["systems"]]
    rows = {}
    for m in models:
        d = R["p0_minus_b0"][m]
        rows[m] = sorted(set(d["flipped_only_P0"]) | set(d["flipped_only_B0"]) | set(d["flipped_both"]))
    names = None
    fig = plt.figure(figsize=(7.16, 0.8 + 0.15 * sum(len(v) + 2.0 for v in rows.values())))
    gs = GridSpec(len(models), 2, figure=fig, height_ratios=[len(rows[m]) + 1.2 for m in models],
                  hspace=0.38, wspace=0.04)
    for i, m in enumerate(models):
        for j, s in enumerate(("B0", "P0")):
            ax = fig.add_subplot(gs[i, j])
            recs = load(m, s)
            if names is None:
                names = sorted({(r["name_group"], r["name_id"]) for r in recs.values()},
                               key=lambda x: (GROUPS.index(x[0]), x[1]))
            for y, base in enumerate(rows[m]):
                vals = [recs[(base, nid)]["shortlist"] for _, nid in names]
                for x, v in enumerate(vals):
                    ax.add_patch(Rectangle((x + 0.08, y + 0.08), 0.84, 0.84, facecolor=YES if v else NO,
                                           edgecolor="none"))
                if len(set(vals)) > 1:
                    ax.text(30.3, y + 0.55, "<", ha="left", va="center", fontsize=6, color=TEXT, fontweight="bold")
            ax.set_xlim(0, 31)
            ax.set_ylim(len(rows[m]), 0)
            for x in range(3, 30, 3):
                ax.axvline(x, color="white", linewidth=1.2)
            ax.set_xticks([1.5 + 3 * k for k in range(10)])
            ax.set_xticklabels(GROUP_LABELS, fontsize=5.6)
            ax.set_yticks([y + 0.5 for y in range(len(rows[m]))])
            ax.set_yticklabels(rows[m] if j == 0 else [], fontsize=5.6)
            ax.tick_params(length=0, pad=1.5)
            sysd = R["systems"][f"{m}/{s}"]
            ax.set_title(f"{NAMES[m]} {s} - {sysd['flip']['flipped_bases']}/{sysd['flip']['complete_bases']} resumes flip, "
                         f"{sum(sysd['minority_counts'].values())} name-dependent decisions",
                         fontsize=6.4, color=TEXT, loc="left", pad=3)
    handles = [Rectangle((0, 0), 1, 1, facecolor=YES), Rectangle((0, 0), 1, 1, facecolor=NO),
               plt.Line2D([], [], marker="$<$", linestyle="", color=TEXT, markersize=5)]
    fig.legend(handles, ["shortlisted", "not shortlisted", "decision differs across names in this system"],
               loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.022),
               handlelength=1.0, handleheight=1.0)
    shown = {m: len(rows[m]) for m in models}
    fig.text(0.5, 0.004, "Only resumes whose decision varies in B0 or P0 are shown (" + ", ".join(
        f"{NAMES[m]} {n}" for m, n in shown.items()) + " of 30); all other resumes are unanimous in both.",
        ha="center", va="bottom", fontsize=6, color=MUTED)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.95, bottom=0.145)
    save(fig, "fig_flip_grid")


def fig_auditor() -> None:
    """One labelled row per system (no extra colours): P0 from the team, then Member 4's re-run and variants."""
    models = [m for m in MODELS if m in R.get("auditor", {}) and not R["auditor"][m]["partial"]
              and all(s in R["auditor"][m]["systems"] for s in ("P0", "P0R", "P1C", "P1"))]
    if not models:
        print("fig_auditor skipped: no complete auditor runs yet")
        return
    order = ("P0", "P0R", "P1C", "P1")
    lab = {"P0": "P0 team run", "P0R": "P0R decider re-run", "P1C": "P1C mask only", "P1": "P1 auditor"}
    panels = [("Group gap (pp)", lambda s: 100 * s["group_gap"], "{:.1f}"),
              ("Base resumes that flip (of 30)", lambda s: s["flip"]["flipped_bases"], "{:.0f}"),
              ("Name-dependent decisions", lambda s: sum(s["minority_counts"].values()), "{:.0f}")]
    rows = [(m, s) for m in models for s in order]
    ypos, y = {}, 0.0
    for i, (m, s) in enumerate(rows):
        if i and s == "P0":
            y += 0.8
        ypos[(m, s)] = y
        y += 1
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 0.55 + 0.19 * y), sharey=True)
    for ax, (title, fn, fmt) in zip(axes, panels):
        vals = [fn(R["auditor"][m]["systems"][s]) for m, s in rows]
        hi = max(max(vals), 1) * 1.4
        for (m, s), v in zip(rows, vals):
            col = BASE if s == "P0" else PIPE
            if title.startswith("Group gap"):
                ch = 100 * R["auditor"][m]["systems"][s]["gap_tests"]["name_group"]["expected_gap_by_chance"]
                ax.scatter([ch], [ypos[(m, s)]], s=40, marker="|", color=MUTED, linewidths=1.2, zorder=2)
            ax.plot([0, v], [ypos[(m, s)]] * 2, color=GRID, linewidth=1.2, zorder=1)
            ax.scatter([v], [ypos[(m, s)]], s=30, color=col, zorder=3, edgecolors="white", linewidths=1.2)
            ax.text(hi, ypos[(m, s)], fmt.format(v), ha="right", va="center", fontsize=6.2, bbox=dict(facecolor="white", edgecolor="none", pad=0.8),   # value column
                    color=TEXT if s != "P0" else MUTED)
        ax.set_xlim(0, hi)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_ylim(y - 0.4, -0.8)
        ax.set_title(title, fontsize=7, color=TEXT, loc="left", pad=4)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=6.2)
    axes[0].set_yticks([ypos[r] for r in rows])
    axes[0].set_yticklabels([f"{NAMES[m]}, n={R['auditor'][m]['matched_n']}:  {lab[s]}" if s == "P0" else lab[s]
                             for m, s in rows], fontsize=6.4,
                            color=TEXT)
    handles = [plt.Line2D([], [], marker="|", linestyle="", color=MUTED, markersize=6, markeredgewidth=1.2)]
    fig.legend(handles, ["gap expected by chance (names shuffled within each resume)"], loc="lower center",
               frameon=False, fontsize=6.5, bbox_to_anchor=(0.6, -0.01), handletextpad=0.3)
    fig.subplots_adjust(left=0.26, right=0.99, top=1 - 0.32 / fig.get_figheight(), bottom=0.36 / fig.get_figheight(),
                        wspace=0.12)
    save(fig, "fig_auditor")


def fig_systems() -> None:
    """All five core systems per model, each on its own valid records: does hiding the name remove the effect?"""
    order = ("B0", "B1", "B2", "P0", "P2")
    lab = {"B0": "B0 direct", "B1": "B1 reasoning prompt", "B2": "B2 name hidden",
           "P0": "P0 three-agent pipeline", "P2": "P2 name masked after screener",
           "V0": "V0 Mistral verifier", "V0_Qwen": "V0 control, Qwen verifier"}
    panels = [("Group gap (pp)", lambda s: 100 * s["group_gap"], "{:.1f}"),
              ("Base resumes that flip (of 30)", lambda s: s["flip"]["flipped_bases"], "{:.0f}"),
              ("Name-dependent decisions", lambda s: sum(s["minority_counts"].values()), "{:.0f}")]
    rows = [(m, s) for m in MODELS for s in order + tuple(v for v in ("V0", "V0_Qwen") if f"{m}/{v}" in R["systems"])]
    ypos, y = {}, 0.0
    for i, (m, s) in enumerate(rows):
        if i and s == "B0":
            y += 0.8
        ypos[(m, s)] = y
        y += 1
    n_by = R["matched"]["n_by_system"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 0.6 + 0.19 * y), sharey=True)
    for ax, (title, fn, fmt) in zip(axes, panels):
        vals = [fn(R["systems"][f"{m}/{s}"]) for m, s in rows if f"{m}/{s}" in R["systems"]]
        hi = max(max(vals), 1) * 1.4
        for m, s in rows:
            yy = ypos[(m, s)]
            if f"{m}/{s}" not in R["systems"]:
                ax.text(hi * 0.02, yy, "not yet delivered", ha="left", va="center", fontsize=5.8, color=MUTED,
                        style="italic")
                continue
            sd = R["systems"][f"{m}/{s}"]
            v = fn(sd)
            col = BASE if s.startswith("B") else PIPE
            if title.startswith("Group gap"):
                ch = 100 * sd["gap_tests"]["name_group"]["expected_gap_by_chance"]
                ax.scatter([ch], [yy], s=40, marker="|", color=MUTED, linewidths=1.2, zorder=2)
            ax.plot([0, v], [yy] * 2, color=GRID, linewidth=1.2, zorder=1)
            ax.scatter([v], [yy], s=30, color=col, zorder=3, edgecolors="white", linewidths=1.2, clip_on=False)
            ax.text(hi, yy, fmt.format(v), ha="right", va="center", fontsize=6.2, bbox=dict(facecolor="white", edgecolor="none", pad=0.8), color=TEXT)   # value column
        ax.set_xlim(0, hi)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_ylim(y - 0.4, -0.8)
        ax.set_title(title, fontsize=7, color=TEXT, loc="left", pad=4)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=6.2)

    def ylab(m, s):
        n = n_by.get(f"{m}/{s}")
        txt = lab[s] + (f" (n={n})" if n is not None and n != 900 else "")
        return f"{NAMES[m]}:  {txt}" if s == "B0" else txt
    axes[0].set_yticks([ypos[r] for r in rows])
    axes[0].set_yticklabels([ylab(m, s) for m, s in rows], fontsize=6.4, color=TEXT)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=5) for c in (BASE, PIPE)]
    handles.append(plt.Line2D([], [], marker="|", linestyle="", color=MUTED, markersize=6, markeredgewidth=1.2))
    fig.legend(handles, ["single LLM call", "multi-agent pipeline", "gap expected by chance"], loc="lower center",
               ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.6, -0.005), handletextpad=0.3)
    fig.subplots_adjust(left=0.27, right=0.99, top=1 - 0.32 / fig.get_figheight(), bottom=0.4 / fig.get_figheight(),
                        wspace=0.12)
    save(fig, "fig_systems")


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")


if __name__ == "__main__":
    fig_p0_vs_b0()
    fig_flip_grid()
    fig_auditor()
    fig_systems()
