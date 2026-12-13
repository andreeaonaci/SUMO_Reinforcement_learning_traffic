"""Results figure: average delay against completion, one panel per network
(RESCO networks on the top row, the OpenStreetMap city networks of sec 116 at the
normal and the heavy demand on the bottom row).

Every point is one evaluated controller (learned methods: one point per seed,
mean of 5 episodes; the large outlined marker is the six-seed mean). Delay is
averaged over ARRIVED vehicles, so it is only meaningful next to completion --
which is why the two are plotted against each other rather than separately.

    RESULTS=turnfix python fig_results.py     # re-run after the turn-flag fix
    RESULTS=old     python fig_results.py     # sec-100 checkpoints (pre-fix)
"""
import glob
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "paper", "figures")
OLD = os.path.join(ROOT, ".claude/worktrees/rescofull-writeup/results")
NEW = os.path.join(ROOT, "results/turnfix/eval")
RESULTS = os.environ.get("RESULTS", "turnfix")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42, "svg.fonttype": "none"})

OURS, IDX, BRAUN, INK = "#CC3311", "#8A8A8A", "#0077BB", "#1A1A1A"
CITY_BRAUN = os.path.join(ROOT, "results/braun/eval_cities")
# (panel title, file stem, turnfix eval dir, old dir, role, Braun stem)
NETS = [("grid4x4", "grid4x4", "holdout", "braun/eval", "unseen test", "grid4x4"),
        ("cologne1", "cologne1", "cologne1", "unseen/cologne1", "unseen", None),
        ("cologne8", "cologne8", "cologne8", "unseen/cologne8", "unseen", None),
        ("ingolstadt21", "ingolstadt21", "ingolstadt21", "unseen/ingolstadt21", "unseen", None),
        ("cologne3", "cologne3", "city_4", "braun/eval", "training", "cologne3"),
        ("ingolstadt7", "ingolstadt7", "city_6", "braun/eval", "training", "ingolstadt7"),
        ("Cluj-Napoca", "cluj", "cluj", None, "unseen city", "cluj"),
        ("Timi\u0219oara", "timisoara", "timisoara", None, "unseen city", "timisoara"),
        ("Cluj-Napoca, heavy", "cluj", "cluj_heavy", None, "unseen city", "cluj_heavy"),
        ("Timi\u0219oara, heavy", "timisoara", "timisoara_heavy", None, "unseen city", "timisoara_heavy")]


def episodes_mean(f):
    e = json.load(open(f))["episodes"]
    return (100 * st.mean(x["completion"] for x in e), st.mean(x["delay"] for x in e))


def points(d, stem, head):
    return [episodes_mean(f) for f in sorted(glob.glob(os.path.join(d, f"ours_{stem}_{head}_*.json")))]


def braun(stem):
    if stem is None:
        return []
    fs = sorted(glob.glob(os.path.join(OLD, "braun/eval", f"braun_{stem}_native_s*_it0085_sample.json"))
                + glob.glob(os.path.join(CITY_BRAUN, f"braun_{stem}_native_s*_it0085_sample.json")))
    return [episodes_mean(f) for f in fs]


def main():
    fig, axes = plt.subplots(2, 5, figsize=(7.0, 3.35))
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.1, top=0.86, wspace=0.42, hspace=0.62)
    axes = axes.ravel()
    for ax, (title, stem, new_dir, old_dir, role, bstem) in zip(axes, NETS):
        if RESULTS != "turnfix" and old_dir is None:
            ax.set_visible(False)
            continue
        d = os.path.join(NEW, new_dir) if RESULTS == "turnfix" else os.path.join(OLD, old_dir)
        groups = [("indexed", points(d, stem, "indexed"), IDX, "x", 14),
                  ("braun", braun(bstem), BRAUN, "^", 9),
                  ("phase", points(d, stem, "phase"), OURS, "o", 9)]
        for name, pts, col, mk, sz in groups:
            if not pts:
                continue
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, s=sz, marker=mk, color=col, lw=0.8 if mk == "x" else 0.3,
                       alpha=0.75, zorder=3, edgecolors="white" if mk != "x" else None)
            if mk == "x":
                ax.scatter([st.mean(xs)], [st.mean(ys)], s=46, marker=mk, color=col, lw=1.1, zorder=4)
            else:
                ax.scatter([st.mean(xs)], [st.mean(ys)], s=46, marker=mk, facecolors="none",
                           edgecolors=col, lw=1.1, zorder=4)
        for rule, mk in (("max_pressure", "D"), ("fixed_time", "s")):
            p = points(d, stem, rule)
            if p:
                ax.scatter(*zip(*p), s=22, marker=mk, facecolors="white", edgecolors=INK, lw=0.9, zorder=5)
        ax.set_yscale("log")
        ax.margins(x=0.14, y=0.16)
        ax.set_title(title, fontstyle="normal", pad=9)
        ax.text(0.5, 1.02, role, transform=ax.transAxes, ha="center", va="bottom", fontsize=5.8,
                color=OURS if role.startswith("unseen") else "#555555", fontstyle="italic")
        ax.grid(True, which="major", lw=0.3, color="#E3E3E3")
        ax.grid(True, which="minor", axis="y", lw=0.2, color="#F0F0F0")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=2, pad=1.5)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{v:g}" if str(int(v))[0] in "25" else ""))
        if ax in axes[5:]:
            ax.set_xlabel("completion (%)", labelpad=1)
    axes[0].set_ylabel("avg. delay (s)", labelpad=1)
    axes[5].set_ylabel("avg. delay (s)", labelpad=1)
    handles = [Line2D([], [], ls="", marker="o", color=OURS, ms=4, label="phase-relational (proposed)"),
               Line2D([], [], ls="", marker="x", color=IDX, ms=4, mew=1, label="indexed head"),
               Line2D([], [], ls="", marker="^", color=BRAUN, ms=4, label="Braun, released code"),
               Line2D([], [], ls="", marker="D", mfc="white", mec=INK, ms=3.6, label="max pressure"),
               Line2D([], [], ls="", marker="s", mfc="white", mec=INK, ms=3.6, label="fixed time"),
               Line2D([], [], ls="", marker="o", mfc="none", mec=INK, ms=6, label="six-seed mean")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=6.4,
               bbox_to_anchor=(0.52, 1.0), handletextpad=0.2, columnspacing=1.1)
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_results.{ext}"), dpi=400)
    print("saved", RESULTS)


if __name__ == "__main__":
    main()
