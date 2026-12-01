"""System figure: federated training across the real RESCO road networks.

Road geometry, signal positions and green-phase counts are read from the
.net.xml files; parameter counts from the instantiated network (see README).

    SUMO_HOME=/usr/share/sumo PYTHONPATH=$SUMO_HOME/tools python fig_system.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sumolib  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

import netgeo as G  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "..", "figures")
VERM, ORANGE, BLUE, PURPLE, INK, GREY = "#D55E00", "#E69F00", "#0072B2", "#8E4A86", "#1A1A1A", "#7A7A7A"

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7,
                     "mathtext.fontset": "stixsans", "pdf.fonttype": 42, "svg.fonttype": "none"})

CITIES = [("arterial4x4", "train"), ("cologne3", "train"), ("ingolstadt7", "train"),
          ("grid4x4", "test")]
PH_COL = {2: "#FFE8A3", 3: "#FDBE6E", 4: "#F2894B", 5: "#D55E00", 8: "#7A1F00"}


def signals(net):
    """(x, y, n_green) per traffic light, located at the mean stop line."""
    out = []
    for t in net.getTrafficLights():
        p = list(t.getPrograms().values())[0]
        g = [ph.state for ph in p.getPhases()
             if "y" not in ph.state and (ph.state.count("r") + ph.state.count("s") != len(ph.state))]
        pts = np.array([c[0].getShape()[-1] for c in t.getConnections()])
        out.append((*pts.mean(axis=0), len(g)))
    return out


def main():
    W, H = 7.0, 3.35
    fig = plt.figure(figsize=(W, H))
    ov = fig.add_axes([0, 0, 1, 1])
    ov.set_xlim(0, W), ov.set_ylim(0, H), ov.axis("off"), ov.set_zorder(10)
    ov.patch.set_alpha(0)
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, W), bg.set_ylim(0, H), bg.axis("off"), bg.set_zorder(-5)

    def arrow(p0, p1, c=INK, lw=0.9, ms=6, ls="-"):
        ov.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw,
                                     ls=ls, shrinkA=0, shrinkB=0))

    # ---------------------------------------------------------------- server
    sx, sy, sw, sh = 0.1, 2.38, 5.06, 0.88
    bg.add_patch(FancyBboxPatch((sx, sy), sw, sh, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="#F3EAF2", ec=PURPLE, lw=0.9))
    ov.text(sx + 0.12, sy + sh - 0.1, "Federated server", fontsize=8, fontweight="bold", va="top")
    ov.text(sx + 0.12, sy + sh - 0.3,
            r"$\theta \leftarrow \sum_c n_c\,\theta_c \,/\, \sum_c n_c$", fontsize=8.5, va="top")
    ov.text(sx + 0.12, sy + 0.1, r"FedAvg, $n_c$ = samples collected by city $c$", fontsize=5.6,
            color="#555555", va="bottom")
    # parameter glyph: widths proportional to parameter counts
    gx, gy, gw = sx + 2.55, sy + 0.44, 2.3
    tot = 165120 + 34433
    w1 = gw * 165120 / tot
    ov.add_patch(Rectangle((gx, gy), w1, 0.2, fc="#FDF3DC", ec=ORANGE, lw=0.7))
    ov.add_patch(Rectangle((gx + w1, gy), gw - w1, 0.2, fc="#FBE3D6", ec=VERM, lw=1.0))
    ov.text(gx + w1 / 2, gy + 0.1, r"trunk $h_\theta$  165,120", fontsize=5.8, ha="center", va="center")
    ov.text(gx + w1 + (gw - w1) / 2, gy + 0.1, r"$f_\psi$ 34,433", fontsize=5.6, ha="center",
            va="center", color=VERM)
    ov.text(gx, gy + 0.27, r"global model $\theta$ = 199,553 parameters", fontsize=6, va="bottom",
            fontweight="bold")
    ov.text(gx, gy - 0.05, "no parameter is tied to a phase index, so one θ fits every signal",
            fontsize=5.4, va="top", color="#555555")

    # ------------------------------------------------------------- cities
    pw, gap, py, ph = 1.66, 0.08, 0.3, 1.62
    for i, (city, role) in enumerate(CITIES):
        x = 0.1 + i * (pw + gap)
        net = sumolib.net.readNet(os.path.join(ROOT, f"sumo_rl/nets/RESCO/{city}/{city}.net.xml"),
                                  withPrograms=True)
        sig = signals(net)
        test = role == "test"
        bg.add_patch(FancyBboxPatch((x, py), pw, ph, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc="#EEF5FB" if test else "#F7F7F7",
                                    ec=BLUE if test else "#B5B5B5", lw=0.9 if test else 0.6,
                                    ls=(0, (4, 2)) if test else "-"))
        ov.text(x + 0.08, py + ph - 0.07, city, fontsize=7.5, fontweight="bold", va="top",
                color=BLUE if test else INK)
        ov.text(x + pw - 0.08, py + ph - 0.075, "unseen test" if test else "training",
                fontsize=5.6, va="top", ha="right", color=BLUE if test else GREY,
                fontweight="bold" if test else None)
        counts = sorted({s[2] for s in sig})
        ctxt = "–".join(str(c) for c in ([counts[0], counts[-1]] if len(counts) > 1 else counts))
        ov.text(x + 0.08, py + 0.06,
                f"{len(sig)} signals · {ctxt} green phases",
                fontsize=5.8, va="bottom", color=BLUE if test else INK)
        # map
        xs = [s_[0] for s_ in sig]
        ys = [s_[1] for s_ in sig]
        mx, my, mw, mh = x + 0.06, py + 0.25, pw - 0.12, ph - 0.5
        padm = 0.18 * max(max(xs) - min(xs), max(ys) - min(ys), 200)
        bx0, bx1 = min(xs) - padm, max(xs) + padm
        by0, by1 = min(ys) - padm, max(ys) + padm
        # match aspect of the map axis
        sx_, sy_ = (bx1 - bx0) / mw, (by1 - by0) / mh
        sc = max(sx_, sy_)
        cx_, cy_ = (bx0 + bx1) / 2, (by0 + by1) / 2
        bb = (cx_ - sc * mw / 2, cy_ - sc * mh / 2, cx_ + sc * mw / 2, cy_ + sc * mh / 2)
        am = fig.add_axes([mx / W, my / H, mw / W, mh / H])
        G.draw_roads(am, net, bb, internal=False, color="#BFC4CA")
        for (sx0, sy0, n) in sig:
            am.add_patch(Circle((sx0, sy0), sc * 0.045, fc=PH_COL.get(n, "#999"), ec="white",
                                lw=0.5, zorder=8))
        am.set_xlim(bb[0], bb[2]), am.set_ylim(bb[1], bb[3]), am.set_aspect("equal")
        am.axis("off")
        # links to the server
        cxp = x + pw / 2
        if not test:
            arrow((cxp - 0.16, sy), (cxp - 0.16, py + ph), c=PURPLE)
            arrow((cxp + 0.16, py + ph), (cxp + 0.16, sy), c=PURPLE)
            ov.text(cxp - 0.2, (sy + py + ph) / 2, r"$\theta$", fontsize=7, ha="right", va="center",
                    color=PURPLE)
            ov.text(cxp + 0.2, (sy + py + ph) / 2, r"$\theta_c,\ n_c$", fontsize=7, ha="left",
                    va="center", color=PURPLE)
        else:
            ov.annotate("", xy=(cxp, py + ph), xytext=(sx + sw, sy + 0.25),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.9, ls=(0, (3, 2)),
                                        mutation_scale=6,
                                        connectionstyle="angle,angleA=0,angleB=90,rad=6"))
            ov.text(x + 0.05, py + ph + 0.1, "θ after every round:\ngreedy, no updates",
                    fontsize=5.6, color=BLUE, va="bottom")

    # per-city work, written once
    ov.text(0.1, 0.12,
            "Each training city runs in its own process; its SUMO simulation, replay buffer and optimizer "
            "never leave it. Per round: 2 Double-DQN episodes from the broadcast θ, then upload. 5 rounds.", fontsize=5.8, va="center", color="#444444")
    # legend: phases per signal
    lx = 5.36
    ov.text(lx, sy + sh - 0.02, "green phases at a signal", fontsize=5.8, fontweight="bold", va="top")
    for j, n in enumerate(sorted(PH_COL)):
        ov.add_patch(Circle((lx + 0.06 + j * 0.27, sy + sh - 0.3), 0.045, fc=PH_COL[n], ec="white",
                            lw=0.5))
        ov.text(lx + 0.06 + j * 0.27, sy + sh - 0.4, str(n), fontsize=5.6, ha="center", va="top")


    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUT, f"fig_system_federated.{ext}"), dpi=400)
    print("saved")


if __name__ == "__main__":
    main()
