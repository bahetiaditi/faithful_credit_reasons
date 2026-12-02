"""Static figures for results/ (PNG, matplotlib).

Style follows the project's data-viz rules: one axis per panel (no dual axes),
one hue for a single series, a light-to-dark single-hue ramp for magnitude,
recessive grid and axes, text in text inks rather than series colour, and
titles that say what the panel shows.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES_1 = "#257de0"
MARKER = "#9c9c9c"
# Reference sequential blue ramp, steps 100 -> 700.
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _markers(ax, markers: dict[str, float], y_text: float, label: bool) -> None:
    # Labels are staggered downwards in x order, so markers a week apart
    # (validation start and the pandemic declaration) do not overprint.
    for i, (name, x) in enumerate(sorted(markers.items(), key=lambda kv: kv[1])):
        ax.axvline(x, color=MARKER, linewidth=1, linestyle="--", zorder=1)
        if label:
            ax.text(x + 0.6, y_text * (1 - 0.08 * i), name, color=TEXT_2, fontsize=8, va="top",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1, "alpha": 0.85})


def plot_weekly_default_rate(weekly: pl.DataFrame, markers: dict[str, float], path: Path) -> Path:
    """Two stacked panels on one shared x: default rate (top), applications (bottom)."""
    weeks = weekly["WEEK_NUM"].to_numpy()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=[3, 1.4])
    top.plot(weeks, weekly["default_rate"].to_numpy() * 100, color=SERIES_1, linewidth=2)
    top.set_ylabel("Default rate (%)", color=TEXT_2, fontsize=9)
    top.set_ylim(bottom=0)
    top.set_title("Weekly default rate and application volume", color=TEXT, fontsize=12, loc="left")
    _markers(top, markers, top.get_ylim()[1] * 0.98, label=True)
    bottom.bar(weeks, weekly["applications"].to_numpy(), color=BLUE_RAMP[1], width=0.8)
    bottom.set_ylabel("Applications", color=TEXT_2, fontsize=9)
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    bottom.set_xlabel("WEEK_NUM", color=TEXT_2, fontsize=9)
    _markers(bottom, markers, 0, label=False)
    for ax in (top, bottom):
        _style(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_coverage_heatmap(coverage: pl.DataFrame, path: Path) -> Path:
    """Families x months, cell = share of that month's applications with any row in the family."""
    wide = coverage.pivot(on="MONTH", index="family", values="coverage", sort_columns=True).sort("family")
    families = wide["family"].to_list()
    months = [c for c in wide.columns if c != "family"]
    grid = wide.select(months).to_numpy().astype(float)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(11, 0.38 * len(families) + 1.6))
    im = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_yticks(range(len(families)), families, fontsize=9, color=TEXT)
    step = max(1, len(months) // 11)
    ax.set_xticks(range(0, len(months), step), [str(m) for m in months[::step]], fontsize=8, color=TEXT_2, rotation=45)
    ax.set_title("Share of applications with any record in each table, by decision month",
                 color=TEXT, fontsize=12, loc="left")
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    bar.ax.tick_params(labelsize=8, colors=TEXT_2)
    bar.ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    bar.outline.set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_missingness_histogram(missingness: pl.DataFrame, threshold: float, path: Path) -> Path:
    """How many feature columns fall in each band of missing share, with the screening threshold."""
    shares = missingness["missing_share"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(shares * 100, bins=np.linspace(0, 100, 21), color=SERIES_1, rwidth=0.92)
    ax.axvline(threshold * 100, color=MARKER, linestyle="--", linewidth=1)
    dropped = int((shares > threshold).sum())
    noun = "column" if dropped == 1 else "columns"
    ax.text(threshold * 100 - 1, ax.get_ylim()[1] * 0.95, f"screen at {threshold:.0%}: {dropped} {noun} above",
            color=TEXT_2, fontsize=8, ha="right", va="top")
    ax.set_xlabel("Missing share of rows (%), nulls plus empty strings", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Feature columns", color=TEXT_2, fontsize=9)
    ax.set_title(f"Missing values across {len(shares)} feature columns", color=TEXT, fontsize=12, loc="left")
    _style(ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_reliability(panels: dict[str, dict[str, dict[str, np.ndarray]]], path: Path) -> Path:
    """One panel per model: observed default rate against predicted PD, before and after calibration.

    `panels[model][stage]` is a reliability table (mean_pd, observed) from
    fcr.models.calibration.reliability; stages are drawn light (before) to dark (after).
    Both axes are logarithmic and share limits, so the diagonal is the target in every panel.
    """
    stages = list(next(iter(panels.values())).keys())
    shades = dict(zip(stages, [BLUE_RAMP[2], BLUE_RAMP[6], BLUE_RAMP[4]]))
    values = [v for p in panels.values() for t in p.values() for v in (*t["mean_pd"], *t["observed"]) if v > 0]
    lo, hi = min(values) * 0.8, max(values) * 1.25
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.2), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (model, tables) in zip(axes, panels.items()):
        ax.plot([lo, hi], [lo, hi], color=MARKER, linewidth=1, linestyle="--", zorder=1)
        for stage, t in tables.items():
            keep = (t["mean_pd"] > 0) & (t["observed"] > 0)
            ax.plot(t["mean_pd"][keep], t["observed"][keep], color=shades[stage], linewidth=2,
                    marker="o", markersize=4, label=stage, zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
        ax.set_title(model, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("Predicted PD (20 equal-count bins)", color=TEXT_2, fontsize=9)
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    axes[0].set_ylabel("Observed default rate", color=TEXT_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.suptitle("Reliability on validation weeks: dashed line is perfect calibration",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# Categorical slots from the reference palette, fixed per model so colour follows the model.
MODEL_COLORS = {"S0": "#257de0", "G1": "#f47230", "G2": "#00b894"}


def plot_weekly_gini(series: dict[str, pl.DataFrame], path: Path, title: str) -> Path:
    """One line per model: Gini by week, labelled at the line ends."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name, w in series.items():
        x, g = w["week"].to_numpy(), w["gini"].to_numpy()
        ax.plot(x, g, color=MODEL_COLORS.get(name, SERIES_1), linewidth=2, marker="o", markersize=4, label=name)
        ax.text(x[-1] + 0.25, g[-1], name, color=TEXT, fontsize=9, va="center")
    ax.set_ylabel("Gini (2 x AUC - 1)", color=TEXT_2, fontsize=9)
    ax.set_xlabel("Week", color=TEXT_2, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_psi(psi: pl.DataFrame, path: Path, title: str) -> Path:
    """Horizontal bars: largest PSI per feature (score first), with the 0.1 and 0.25 conventions marked."""
    d = psi.sort("psi")
    fig, ax = plt.subplots(figsize=(9, 0.26 * d.height + 1.4))
    colors = [BLUE_RAMP[6] if n == "score" else BLUE_RAMP[3] for n in d["name"]]
    ax.barh(d["name"].to_list(), d["psi"].to_numpy(), color=colors, height=0.7)
    for x, label in ((0.1, "0.1 moderate"), (0.25, "0.25 major")):
        ax.axvline(x, color=MARKER, linewidth=1, linestyle="--")
        ax.text(x, d.height - 0.4, f" {label}", color=TEXT_2, fontsize=8, va="bottom")
    ax.set_xlabel("PSI against training weeks (largest month)", color=TEXT_2, fontsize=9)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    ax.tick_params(axis="y", labelsize=8)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# Two reference populations for one model (C14): the reference letters use (R-approved) in the
# production model's colour, the comparison reference (R-all) recessive grey. Identity is also in the
# legend, so colour is never the only cue.
REFERENCE_COLORS = {"R-approved": MODEL_COLORS["G2"], "R-all": "#9c9c9c"}


def plot_reference_attribution(table: pl.DataFrame, path: Path, title: str, top: int = 15,
                               xlabel: str | None = None, percent: bool = False) -> Path:
    """Paired horizontal bars: mean push toward default per feature under each reference.

    `table` has columns feature, reference (label) and mean_positive_phi; features are ordered by the
    first reference in REFERENCE_COLORS.
    """
    lead = next(iter(REFERENCE_COLORS))
    order = (table.filter(pl.col("reference") == lead).sort("mean_positive_phi", descending=True)
             .head(top)["feature"].to_list())
    refs = [r for r in REFERENCE_COLORS if r in set(table["reference"].to_list())]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.6))
    y = np.arange(len(order))[::-1]
    h = 0.8 / len(refs)
    for i, ref in enumerate(refs):
        vals = dict(table.filter(pl.col("reference") == ref).select("feature", "mean_positive_phi").iter_rows())
        ax.barh(y + (len(refs) / 2 - i - 0.5) * h, [vals.get(f, 0.0) for f in order], height=h * 0.9,
                color=REFERENCE_COLORS[ref], label=ref)
    ax.set_yticks(y, order, fontsize=8, color=TEXT)
    ax.set_xlabel(xlabel or "Mean attribution toward default over rejected applicants (log-odds, negatives as 0)",
                  color=TEXT_2, fontsize=9)
    if percent:
        from matplotlib.ticker import PercentFormatter
        ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right")
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")   # figure-anchored: long tick labels never clip it
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_shares(table: pl.DataFrame, path: Path, title: str, xlabel: str) -> Path:
    """One series of shares as horizontal bars (C16): columns label and value (0-1), largest on top,
    each bar labelled with its value. One series, so no legend: the title names it."""
    t = table.sort("value", descending=True)
    labels, vals = t["label"].to_list(), [float(v or 0.0) for v in t["value"].to_list()]
    fig, ax = plt.subplots(figsize=(9, 0.5 * len(labels) + 1.4))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, height=0.6, color=MODEL_COLORS["G2"])
    for yi, v in zip(y, vals):
        ax.text(v + 0.005, yi, f"{v:.0%}", va="center", fontsize=9, color=TEXT)
    from matplotlib.ticker import PercentFormatter
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_yticks(y, labels, fontsize=9, color=TEXT)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.set_xlim(0, max(vals + [0.05]) * 1.15)
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_paired(table: pl.DataFrame, path: Path, title: str, xlabel: str) -> Path:
    """Paired horizontal bars, one bar per model (series) per label; model colours from MODEL_COLORS.
    `table` has columns label, series and value (0-1). The legend names the models."""
    labels = list(dict.fromkeys(table["label"].to_list()))
    present = set(table["series"].to_list())
    series = [s for s in ("G2", "G1", "S0") if s in present]       # production model on top
    fig, ax = plt.subplots(figsize=(9, 0.7 * len(labels) + 1.8))
    y = np.arange(len(labels))[::-1]
    h = 0.8 / max(len(series), 1)
    for i, name in enumerate(series):
        vals = dict(table.filter(pl.col("series") == name).select("label", "value").iter_rows())
        v = [float(vals.get(lbl) or 0.0) for lbl in labels]
        pos = y + (len(series) / 2 - i - 0.5) * h
        ax.barh(pos, v, height=h * 0.9, color=MODEL_COLORS[name], label=name)
        for p, x in zip(pos, v):
            ax.text(x + 0.005, p, f"{x:.2f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, labels, fontsize=9, color=TEXT)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower right", bbox_to_anchor=(1.0, 1.0),
              ncol=len(series))
    _style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.suptitle(title, color=TEXT, fontsize=12, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
