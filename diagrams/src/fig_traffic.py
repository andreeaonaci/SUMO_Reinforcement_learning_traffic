"""Qualitative figure: the unseen grid4x4 network under three controllers.

Top: every vehicle in the network at the same moment of the same evaluation
episode (rollout_trace.py, eval seed 12345), drawn at true scale on the real
road geometry; halted vehicles in red. Bottom: halted vehicles over the hour.

    SUMO_HOME=/usr/share/sumo PYTHONPATH=$SUMO_HOME/tools python fig_traffic.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import netgeo as G  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "..", "figures")
SNAP = os.environ.get("SNAP_AT", "1800.0")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "axes.linewidth": 0.6,
    "xtick.labelsize": 6.2, "ytick.labelsize": 6.2, "pdf.fonttype": 42, "svg.fonttype": "none"})

RUNS = [("indexed", "indexed head", "#8A8A8A"),
        ("maxpressure", "max pressure", "#1A1A1A"),
        ("phase", "phase-relational (proposed)", "#CC3311")]
EXTRA = [("fixedtime", "fixed time", "#1A1A1A", (0, (3, 1.5)))]
HALT, MOVE = "#D62728", "#6E7781"


def main():
    net = G.load(os.path.join(ROOT, "sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml"))
    (x0, y0), (x1, y1) = net.getBBoxXY()
    pad = 12
    bbox = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    data = {k: json.load(open(os.path.join(DATA, f"rollout_{k}.json")))
            for k, *_ in RUNS + EXTRA if os.path.exists(os.path.join(DATA, f"rollout_{k}.json"))}

    fig = plt.figure(figsize=(3.5, 2.95))
    w = 0.315
    for i, (key, label, col) in enumerate(RUNS):
        ax = fig.add_axes([0.02 + i * (w + 0.012), 0.47, w, w * 3.5 / 2.95])
        G.draw_roads(ax, net, bbox, color="#D5D9DE", internal=True)
        snap = data[key]["snaps"][SNAP]
        mv = [(x, y) for x, y, _, v in snap if v >= 0.1]
        hl = [(x, y) for x, y, _, v in snap if v < 0.1]
        n_halt = len(hl)
        # vehicles drawn as fixed-size dots: at true scale (5 m in a ~900 m map)
        # they would be sub-pixel at print size
        if mv:
            ax.scatter(*zip(*mv), s=0.9, c=MOVE, lw=0, zorder=4)
        if hl:
            ax.scatter(*zip(*hl), s=1.6, c=HALT, lw=0, zorder=5)
        ax.set_xlim(bbox[0], bbox[2]), ax.set_ylim(bbox[1], bbox[3]), ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(label, fontsize=6.8, color=col if key == "phase" else "#1A1A1A", pad=2)
        ax.text(0.5, -0.04, f"{len(snap)} vehicles, {n_halt} halted", transform=ax.transAxes,
                ha="center", va="top", fontsize=6, color="#444444")
    fig.text(0.0, 0.83, "(a)", fontsize=7, fontweight="bold", va="bottom")

    ax = fig.add_axes([0.12, 0.1, 0.85, 0.2])
    for key, label, col in RUNS:
        s = data[key]["series"]
        ax.plot([r[0] / 60 for r in s], [r[2] for r in s], color=col, lw=1.0, label=label)
    for key, label, col, ls in EXTRA:
        if key in data:
            s = data[key]["series"]
            ax.plot([r[0] / 60 for r in s], [r[2] for r in s], color=col, lw=0.8, ls=ls, label=label)
    ax.axvline(float(SNAP) / 60, color="#999999", lw=0.5, ls=":")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_ylim(0, 2000)
    ax.set_xlabel("simulated time (min)", labelpad=1)
    ax.set_ylabel("halted vehicles", labelpad=1)
    ax.set_xlim(0, max(r[0] for r in data["phase"]["series"]) / 60)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=2, pad=1.5)
    ax.grid(True, lw=0.3, color="#E6E6E6")
    ax.legend(frameon=False, fontsize=5.8, ncol=4, loc="lower left", handlelength=1.5,
              bbox_to_anchor=(-0.02, 1.0), columnspacing=0.9, handletextpad=0.4)
    fig.text(0.0, 0.33, "(b)", fontsize=7, fontweight="bold", va="bottom")
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig_traffic.{ext}"), dpi=400, bbox_inches="tight", pad_inches=0.02)
    print("saved")


if __name__ == "__main__":
    main()
