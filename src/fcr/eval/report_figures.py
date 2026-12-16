"""Report figures (C26): each reads only committed aggregates in results/ and stands on its own with its caption.

Style follows fcr.eval.figures and the project's data-viz rules: one axis per panel, categorical hues in fixed
order (blue, orange, aqua, yellow, magenta), a single-hue blue ramp for magnitude, recessive grid, text in text
inks, a legend whenever two or more series share a panel, and direct value labels only where they are the point.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from fcr.eval.figures import BLUE_RAMP, GRID, TEXT, TEXT_2, _style  # noqa: E402

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
BASELINE = "#c2c2c2"
CONDITIONS = ["E0", "E1", "E2", "E3"]
CONDITION_NAMES = {"E0": "E0\nungrounded", "E1": "E1\ntrue reasons", "E2": "E2\ngrounded + verified",
                   "E3": "E3\n+ verified recourse"}
MODE_NAMES = {"omission": "Omission", "fabrication": "Fabrication", "sign_error": "Sign error",
              "rank_inflation": "Rank inflation", "invalid_recourse": "Invalid recourse",
              "infeasible_recourse": "Infeasible recourse", "prohibited_attribute": "Protected attribute",
              "invented_specificity": "Invented number", "masked_confabulation": "Masked-field confabulation"}


def _title(ax, text: str) -> None:
    ax.set_title(text, color=TEXT, fontsize=11, loc="left")


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def faithfulness(metrics: dict, adjudicated: dict | None, path: Path) -> Path:
    """Pass rate by condition: the verifier (primary, with 95% CI), E2/E3's first attempt, the grader, and the
    adjudicated verdicts (an upper bound). Three hues, one panel."""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = np.arange(len(CONDITIONS))
    series = [("Verifier (primary verdict)", "pass", CAT[0], -0.2),
              ("LLM grader", "grader_pass", CAT[1], 0.0)]
    for label, key, colour, dx in series:
        vals = [metrics[c][key] for c in CONDITIONS]
        mid = np.array([v[0] for v in vals]) * 100
        err = np.array([[v[0] - v[1], v[2] - v[0]] for v in vals]).T * 100
        ax.errorbar(x + dx, mid, yerr=err, fmt="o", color=colour, ms=8, capsize=3, lw=1.5, label=label, zorder=3)
    fa = [(i, metrics[c]["first_attempt_pass"]) for i, c in enumerate(CONDITIONS) if metrics[c].get("first_attempt_pass")]
    if fa:
        ax.errorbar([i - 0.2 for i, _ in fa], [v[0] * 100 for _, v in fa],
                    yerr=np.array([[v[0] - v[1], v[2] - v[0]] for _, v in fa]).T * 100, fmt="o", mfc="white",
                    color=CAT[0], ms=8, capsize=3, lw=1.5, label="Verifier, first attempt (before regeneration)",
                    zorder=3)
    if adjudicated:
        p = adjudicated["pass_by_condition"]
        ax.plot(x + 0.2, [p[c] * 100 for c in CONDITIONS], "D", color=CAT[2], ms=7, zorder=3,
                label="Adjudicated (upper bound)")
    for c_i, c in enumerate(CONDITIONS):
        ax.text(c_i - 0.31, metrics[c]["pass"][0] * 100, f"{metrics[c]['pass'][0]:.0%}", ha="right",
                va="center", color=TEXT, fontsize=8)
    ax.axhline(90, color=BASELINE, lw=1, ls="--", zorder=1)
    ax.text(3.45, 91, "claim 2: falsified below 90%", color=TEXT_2, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x, [CONDITION_NAMES[c] for c in CONDITIONS], fontsize=9, color=TEXT_2)
    ax.set_ylim(-3, 108)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_ylabel("Letters that pass", color=TEXT_2, fontsize=9)
    _title(ax, "Faithful letters by condition, 300 test-week applicants each")
    _style(ax)
    ax.set_xlim(-0.65, 3.45)
    h, lab = ax.get_legend_handles_labels()
    order = sorted(range(len(lab)), key=lambda i: ["Verifier (primary verdict)", "Verifier, first attempt (before "
                   "regeneration)", "LLM grader", "Adjudicated (upper bound)"].index(lab[i]))
    ax.legend([h[i] for i in order], [lab[i] for i in order], frameon=False, fontsize=8, loc="upper left",
              labelcolor=TEXT_2)
    return _save(fig, path)


def failure_modes(metrics: dict, path: Path) -> Path:
    """Share of letters with each failure mode, by condition, on the verifier's verdict."""
    modes = list(MODE_NAMES)
    grid = np.array([[metrics[c]["mode_rates"][m][0] for c in CONDITIONS] for m in modes]) * 100
    order = np.argsort(-grid[:, 0], kind="stable")
    grid, modes = grid[order], [modes[i] for i in order]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff"] + BLUE_RAMP)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            ax.text(j, i, f"{v:.0f}%" if v >= 0.5 else ("<1%" if v > 0 else "0"), ha="center", va="center",
                    fontsize=8, color="#ffffff" if v > 55 else TEXT)
    ax.set_xticks(range(len(CONDITIONS)), [CONDITION_NAMES[c] for c in CONDITIONS], fontsize=8, color=TEXT_2)
    ax.set_yticks(range(len(modes)), [MODE_NAMES[m] for m in modes], fontsize=9, color=TEXT_2)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _title(ax, "Failure modes the verifier found (share of 300 letters)")
    return _save(fig, path)


def grader_detection(detection: list[dict], path: Path) -> Path:
    """Of the letters where the verifier found a mode, the share where the grader named the same mode."""
    rows = sorted([d for d in detection if d["verifier"] > 0], key=lambda d: d["grader_named"] / d["verifier"])
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    y = np.arange(len(rows))
    share = [d["grader_named"] / d["verifier"] * 100 for d in rows]
    ax.barh(y, share, color=CAT[1], height=0.6, zorder=2)
    for i, (d, s) in enumerate(zip(rows, share)):
        ax.text(s + 1.5, i, f"{s:.0f}%  ({d['grader_named']} of {d['verifier']})", va="center", fontsize=8,
                color=TEXT)
    ax.set_yticks(y, [MODE_NAMES[d["mode"]] for d in rows], fontsize=9, color=TEXT_2)
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel("Letters where the grader named the mode the verifier found", color=TEXT_2, fontsize=9)
    _title(ax, "What the LLM grader sees: reasons yes, recourse and numbers no")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return _save(fig, path)


def judges(adjudicated: dict, path: Path) -> Path:
    """Both judges against the adjudicated verdicts on all 1,200 letters: miss rate and false-alarm rate."""
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), sharey=True)
    names = ["LLM grader", "Verifier"]
    data = [adjudicated["grader_vs_truth"], adjudicated["verifier_vs_truth"]]
    colours = [CAT[1], CAT[0]]
    for ax, key, title in ((axes[0], "miss_rate", "Misses: failing letters it passed"),
                           (axes[1], "false_alarm_rate", "False alarms: passing letters it failed")):
        vals = [d[key] * 100 for d in data]
        ax.barh(range(2), vals, color=colours, height=0.55, zorder=2)
        for i, (v, d) in enumerate(zip(vals, data)):
            n = d["missed"] if key == "miss_rate" else d["false_alarms"]
            of = d["verifier_fail"] if key == "miss_rate" else d["verifier_pass"]
            ax.text(v + 1.5, i, f"{v:.0f}%  ({n} of {of})", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(0, 60)
        ax.xaxis.set_major_formatter(PercentFormatter())
        _title(ax, title)
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    axes[0].set_yticks(range(2), [f"{n}\nkappa {d['kappa']:.2f}" for n, d in zip(names, data)], fontsize=9,
                       color=TEXT_2)
    fig.suptitle("Both judges against the adjudicated verdicts, 1,200 letters", x=0.01, ha="left", color=TEXT,
                 fontsize=11)
    return _save(fig, path)


def cost(metrics: dict, path: Path) -> Path:
    """Readability cost of grounding: words and Flesch-Kincaid grade by condition, two panels."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    x = np.arange(len(CONDITIONS))
    for ax, key, title, fmt in ((axes[0], "words", "Words per letter", "{:.0f}"),
                                (axes[1], "fk_grade", "Flesch-Kincaid grade", "{:.1f}")):
        vals = [metrics[c][key] for c in CONDITIONS]
        mid = np.array([v[0] for v in vals])
        err = np.array([[v[0] - v[1], v[2] - v[0]] for v in vals]).T
        ax.bar(x, mid, color=CAT[0], width=0.55, zorder=2, yerr=err, ecolor=TEXT_2, capsize=3)
        for i, m in enumerate(mid):
            ax.text(i, m * 1.02 + (err[1][i]), fmt.format(m), ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, CONDITIONS, fontsize=9, color=TEXT_2)
        ax.set_ylim(0, max(mid) * 1.2)
        _title(ax, title)
        _style(ax)
    fig.suptitle("Grounded letters are shorter and easier to read", x=0.01, ha="left", color=TEXT, fontsize=11)
    return _save(fig, path)


def recourse_failures(rows: list[dict], metrics: dict, path: Path) -> Path:
    """Why recourse advice fails, in claims, for the conditions that have failures (stacked horizontal bars)."""
    reasons = ["not a lever (generic advice)", "lever does not apply", "no amount, nothing in bounds flips",
               "stated amount does not flip", "wrong direction"]
    labels = {"not a lever (generic advice)": "Generic advice, not a lever",
              "lever does not apply": "Lever does not apply to this applicant",
              "no amount, nothing in bounds flips": "No amount; nothing within bounds flips",
              "stated amount does not flip": "Stated amount does not flip",
              "wrong direction": "Wrong direction"}
    conds = [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]
    fig, ax = plt.subplots(figsize=(10.5, 1.4 + 0.7 * len(conds)))
    for j, c in enumerate(conds):
        left = 0
        valid = round(metrics[c]["recourse_valid_share"] * metrics[c]["recourse_claims"])
        for k, rsn in enumerate(reasons):
            n = sum(r["claims"] for r in rows if r["condition"] == c and r["reason"] == rsn)
            if n:
                ax.barh(j, n, left=left, color=CAT[k], height=0.55, edgecolor="white", linewidth=2,
                        label=labels[rsn] if j == 0 or not any(r["condition"] == conds[0] and r["reason"] == rsn
                                                               for r in rows) else None, zorder=2)
                left += n
        ax.text(left + 8, j, f"{metrics[c]['recourse_claims']} claims, {valid} valid", va="center", fontsize=8,
                color=TEXT)
    ax.set_yticks(range(len(conds)), conds, fontsize=9, color=TEXT_2)
    ax.invert_yaxis()
    ax.set_xlabel("Recourse claims that fail, by reason", color=TEXT_2, fontsize=9)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.25)
    _title(ax, "Why ungrounded recourse advice fails (E2 and E3: every claim valid)")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper left", bbox_to_anchor=(1.0, 1.0), ncol=1)
    return _save(fig, path)


def claim3(effects: dict, m3: dict, path: Path) -> Path:
    """Claim 3's effects on test weeks against the pre-registered thresholds, with M3 shown beside, outside the rule."""
    items = [(k, v, True) for k, v in effects.items()] + [(k, v, False) for k, v in m3.items()]
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    y = np.arange(len(items))[::-1]
    for yi, (k, v, in_rule) in zip(y, items):
        colour = CAT[0] if in_rule else "#9c9c9c"
        ax.plot([0, v * 100], [yi, yi], color=colour, lw=2, zorder=2)
        ax.plot(v * 100, yi, "o", color=colour, ms=8, zorder=3)
        ax.text(v * 100 + (0.6 if v >= 0 else -0.6), yi + 0.28, f"{v * 100:+.1f}", fontsize=8, color=TEXT,
                ha="left" if v >= 0 else "right")
    ax.set_yticks(y, [k + ("" if r else "  (not in the rule)") for k, _, r in items], fontsize=8, color=TEXT_2)
    ax.axvline(0, color=BASELINE, lw=1)
    for t, lbl, dy in ((5, "falsified if every effect in the rule < 5", 0.75), (10, "supported if any >= 10", 0.2)):
        ax.axvline(t, color=BASELINE, lw=1, ls="--")
        ax.text(t + 0.3, y.max() + dy, lbl, fontsize=8, color=TEXT_2, va="bottom")
    ax.set_xlim(-3, 21)
    ax.set_ylim(-0.6, y.max() + 1.5)
    ax.set_xlabel("Effect, percentage points", color=TEXT_2, fontsize=9)
    _title(ax, "Claim 3 on test weeks: the effects stay under 5 points")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return _save(fig, path)


def g1_case(case, path: Path) -> Path:
    """One applicant, one lever: each model's score relative to its own cut-off as the change grows. Model colours:
    G1 orange, G2 aqua (the project's fixed model hues)."""
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    for name, rel, margin, colour in (("G1 (unconstrained)", case.rel_g1, case.margin_g1, "#f47230"),
                                      ("G2 (monotone, production)", case.rel_g2, case.margin_g2, "#00b894")):
        if len(rel):
            ax.plot(np.abs(rel) * 100, margin, color=colour, lw=2, label=name, zorder=3)
            ax.plot(np.abs(rel) * 100, margin, "o", color=colour, ms=4, zorder=3)
    ax.axhline(0, color=BASELINE, lw=1.2, zorder=1)
    ax.text(0.99, -0.01, "approved below this line", transform=ax.get_yaxis_transform(), color=TEXT_2, fontsize=8,
            va="top", ha="right")
    ax.axvline(abs(case.rel_at_flip_g1) * 100, color="#f47230", lw=1, ls=":", zorder=1)
    ax.set_xlabel(f"Size of the change to {case.lever.replace('_', ' ')} (% of the current value)", color=TEXT_2,
                  fontsize=9)
    ax.set_ylabel("Score minus cut-off (log-odds)", color=TEXT_2, fontsize=9)
    ax.xaxis.set_major_formatter(PercentFormatter())
    _title(ax, "One applicant, one lever: each model's score as the change grows")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_2, loc="upper left")
    return _save(fig, path)
