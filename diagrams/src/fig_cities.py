"""The two OpenStreetMap city test networks (fidings sec 116), drawn from the SUMO nets.

Road width ~ lane count; red dots = signalized junctions controlled by the policy.

    SUMO_HOME=/usr/share/sumo PYTHONPATH=$SUMO_HOME/tools python fig_cities.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sumolib  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "paper", "figures", "fig_cities.pdf")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42})

CITIES = [("cluj", "(a) Cluj-Napoca: parallel boulevards and cross streets"),
          ("timisoara", "(b) Timișoara: ring boulevards and radial roads")]


def draw(ax, name, title):
    net = sumolib.net.readNet(os.path.join(ROOT, f"sumo_rl/nets/romania/{name}/{name}.net.xml"),
                              withPrograms=True)
    for e in net.getEdges():
        xs, ys = zip(*e.getShape())
        ax.plot(xs, ys, color="#8C939B", lw=0.35 + 0.45 * e.getLaneNumber(),
                solid_capstyle="round", zorder=1)
    tls_nodes = {c[0].getEdge().getToNode() for t in net.getTrafficLights() for c in t.getConnections()}
    ax.scatter([n.getCoord()[0] for n in tls_nodes], [n.getCoord()[1] for n in tls_nodes],
               s=9, color="#CC3311", edgecolor="white", linewidth=0.4, zorder=3)
    (x0, y0), (x1, y1) = net.getBBoxXY()
    ax.set_aspect("equal")
    ax.set_xlim(x0 - 40, x1 + 40)
    ax.set_ylim(y0 - 40, y1 + 40)
    ax.axis("off")
    n_sig = len(net.getTrafficLights())
    ax.set_title(f"{title}\n{n_sig} signals, {len(tls_nodes)} signalized junctions",
                 fontsize=7, pad=3)
    # 500 m scale bar and north arrow, bottom left / top left
    bx, by = x0 + 30, y0 + 30
    ax.plot([bx, bx + 500], [by, by], color="black", lw=1.2)
    ax.text(bx + 250, by + 45, "500 m", ha="center", fontsize=6)
    ax.annotate("N", xy=(bx + 15, y1 - 60), xytext=(bx + 15, y1 - 260), ha="center", fontsize=6,
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black"))


def main():
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3))
    for ax, (name, title) in zip(axs, CITIES):
        draw(ax, name, title)
    fig.tight_layout(w_pad=0.5)
    fig.savefig(OUT, bbox_inches="tight")
    fig.savefig(OUT.replace(".pdf", "_preview.png"), dpi=130, bbox_inches="tight")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
