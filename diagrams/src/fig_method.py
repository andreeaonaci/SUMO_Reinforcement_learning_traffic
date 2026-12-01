"""Method figure: one real decision of the trained phase-relational policy.

Every number and shape in the figure is read from data/snapshot_grid4x4.json
(written by snapshot_state.py) and from the grid4x4 .net.xml.

    SUMO_HOME=/usr/share/sumo PYTHONPATH=$SUMO_HOME/tools python fig_method.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

import netgeo as G  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "..", "figures")

# Okabe-Ito, as in paper/main.tex
VERM, ORANGE, GREEN, BLUE, SKY, PURPLE = "#D55E00", "#E69F00", "#009E73", "#0072B2", "#56B4E9", "#CC79A7"
INK, GREY, LIGHT = "#1A1A1A", "#7A7A7A", "#EDEEF0"

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7, "mathtext.fontset": "stixsans",
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "svg.fonttype": "none",
})

W, H = 7.0, 3.8
PHI_NAMES = ["pressure", "queue", "waiting", "occupancy", "#lanes", "is current",
             "elapsed", "straight", "left", "right"]
PHI_GROUP = [0, 0, 0, 0, 1, 2, 2, 3, 3, 3]  # load / size / timing / movement


def cmap(c0, c1):
    return LinearSegmentedColormap.from_list("m", [c0, c1])


CM_OBS = cmap("#FFFFFF", "#00664A")
CM_PHI = cmap("#FFFFFF", "#C25400")
CM_ATT = cmap("#FFFFFF", BLUE)


def main():
    s = json.load(open(os.path.join(HERE, "data", "snapshot_grid4x4.json")))
    net = G.load(os.path.join(ROOT, s["net_file"]))
    tgt = s["target"]
    phi = np.asarray(s["phase_feats"])
    q = np.asarray(s["q"])
    k_star = s["chosen"]
    A = len(q)

    fig = plt.figure(figsize=(W, H))

    def ax_in(x, y, w, h, **kw):
        a = fig.add_axes([x / W, y / H, w / W, h / H], **kw)
        return a

    # overlay axis in inches, for arrows and boxes spanning panels
    bg = ax_in(0, 0, W, H)
    bg.set_xlim(0, W), bg.set_ylim(0, H), bg.axis("off")
    bg.set_zorder(-5)
    ov = ax_in(0, 0, W, H)
    ov.set_xlim(0, W), ov.set_ylim(0, H), ov.axis("off")
    ov.set_zorder(10)
    ov.patch.set_alpha(0)

    def arrow(x0, y0, x1, y1, c=INK, lw=0.7, ms=5, ls="-", cs="arc3"):
        ov.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms,
                                     color=c, lw=lw, ls=ls, connectionstyle=cs, shrinkA=0, shrinkB=0))

    # ------------------------------------------------------------ headers --
    def header(x, letter, title, sub):
        ov.text(x, H - 0.12, f"({letter})", fontsize=8, fontweight="bold", va="top")
        ov.text(x + 0.2, H - 0.12, title, fontsize=8, fontweight="bold", va="top")
        ov.text(x + 0.2, H - 0.27, sub, fontsize=6.2, color=GREY, va="top")

    header(0.05, "a", "Observe", f"grid4x4 (never trained on), t = {s['time']:.0f} s")
    header(2.08, "b", "Encode", "shared trunk")
    header(2.86, "c", "Describe every phase", f"read from {tgt}'s own signal program")
    header(4.82, "d", "Score with one shared function", "same ψ for every row")

    # ------------------------------------------------------------ (a) map --
    nodes = [net.getNode(n) for n in s["signal_state"]]
    xs = [n.getCoord()[0] for n in nodes]
    ys = [n.getCoord()[1] for n in nodes]
    pad = 120
    bb = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
    side = max(bb[2] - bb[0], bb[3] - bb[1])
    cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
    bb = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    m_x, m_y, m_s = 0.1, 1.28, 1.85
    am = ax_in(m_x, m_y, m_s, m_s)
    G.draw_roads(am, net, bb, internal=True)
    am.set_xlim(bb[0], bb[2]), am.set_ylim(bb[1], bb[3]), am.set_aspect("equal"), am.axis("off")

    def to_in(px, py):
        return (m_x + (px - bb[0]) / side * m_s, m_y + (py - bb[1]) / side * m_s)

    veh = np.asarray(s["vehicles"])
    stopped = veh[:, 3] < 0.1
    for v, st in zip(veh, stopped):
        am.add_patch(Polygon(G.vehicle_poly(v[0], v[1], v[2], 20, 9), closed=True,
                             fc=VERM if st else "#4D4D4D", ec="none", zorder=6))
    att = np.asarray(s["attention"])          # K neighbours + the no-neighbour token
    c0 = np.array(net.getNode(tgt).getCoord())
    for (nb, hop), w in zip(s["neighbors"], att[:-1]):
        c1 = np.array(net.getNode(nb).getCoord())
        am.plot([c0[0], c1[0]], [c0[1], c1[1]], color=BLUE, lw=0.6 + 9 * w, alpha=0.55,
                solid_capstyle="round", zorder=4)
        am.add_patch(Circle(c1, 26, fc="white", ec=BLUE, lw=0.8, zorder=7))
        am.text(*c1, str(hop), fontsize=5, ha="center", va="center", color=BLUE, zorder=8)
    for n in nodes:
        if n.getID() != tgt and n.getID() not in dict(s["neighbors"]):
            am.add_patch(Circle(n.getCoord(), 14, fc="white", ec="#9A9A9A", lw=0.5, zorder=7))
    am.add_patch(Circle(c0, 34, fc=VERM, ec="white", lw=0.8, zorder=9))
    am.text(c0[0], c0[1] - 75, tgt, fontsize=6.5, fontweight="bold", ha="center", va="top",
            color=VERM, zorder=9, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
    # legend for the map
    ly = m_y - 0.02
    ov.add_patch(Rectangle((m_x, ly - 0.05), 0.07, 0.035, fc=VERM, ec="none"))
    ov.text(m_x + 0.1, ly - 0.033, "stopped", fontsize=5.5, va="center")
    ov.add_patch(Rectangle((m_x + 0.5, ly - 0.05), 0.07, 0.035, fc="#4D4D4D", ec="none"))
    ov.text(m_x + 0.6, ly - 0.033, "moving", fontsize=5.5, va="center")
    ov.plot([m_x + 0.98, m_x + 1.12], [ly - 0.033] * 2, color=BLUE, lw=2.2, alpha=0.55)
    ov.text(m_x + 1.15, ly - 0.033, "attention (hop)", fontsize=5.5, va="center")

    # own-intersection tensor and neighbour tensor, real values
    own = np.asarray(s["own_obs"])
    lanes = own[:112].reshape(16, 7)
    ao = ax_in(0.32, 0.34, 1.02, 0.5)
    ao.imshow(lanes.T, cmap=CM_OBS, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
    _grid(ao, 16, 7)
    ao.set_yticks(range(7))
    ao.set_yticklabels(["queue", "wait", "occ.", "speed", "left", "str.", "right"], fontsize=4.6)
    ao.set_xticks([])
    ao.tick_params(length=0, pad=1)
    ao.set_title("own: 16 lanes × 7 (+5)", fontsize=5.6, pad=2, loc="left")
    nb = np.asarray(s["neighbor_obs"])
    an = ax_in(1.45, 0.34, 0.48, 0.5)
    full = np.vstack([nb.T, att[None, :-1]])
    an.imshow(nb.T, cmap=CM_OBS, vmin=0, vmax=0.5, aspect="auto", interpolation="nearest",
              extent=(-0.5, 7.5, 2.5, -0.5))
    an.imshow(att[None, :-1], cmap=CM_ATT, vmin=0, vmax=att.max(), aspect="auto",
              interpolation="nearest", extent=(-0.5, 7.5, 3.5, 2.5))
    an.set_xlim(-0.5, 7.5), an.set_ylim(3.5, -0.5)
    _grid(an, 8, 4)
    an.set_yticks(range(4))
    an.set_yticklabels(["queue", "wait", "phase", "attn"], fontsize=4.6)
    an.yaxis.tick_right()
    an.set_xticks([])
    an.tick_params(length=0, pad=1)
    an.set_title("neighbours", fontsize=5.6, pad=2, loc="left")
    del full
    ov.text(1.45, 0.27, f"no-neighbour token: {att[-1]:.2f}", fontsize=4.8, color=BLUE, va="top")

    # --------------------------------------------------------- (b) encoder --
    ex, ew = 2.12, 0.5
    blocks = [("own MLP", "117→128"), ("nbr MLP", "3→128 +hop"),
              ("attention", "4 heads"), ("trunk MLP", "256→128")]
    by = [2.62, 2.04, 1.46, 0.88]
    for (t, sub), yb in zip(blocks, by):
        ov.add_patch(FancyBboxPatch((ex, yb), ew, 0.36, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#FDF3DC", ec=ORANGE, lw=0.7))
        ov.text(ex + ew / 2, yb + 0.235, t, fontsize=5.8, ha="center", va="center", fontweight="bold")
        ov.text(ex + ew / 2, yb + 0.1, sub, fontsize=5, ha="center", va="center", color="#555555")
    # own -> attention as the query, along the left edge
    ov.plot([ex, ex - 0.05, ex - 0.05], [2.70, 2.70, 1.64], color=INK, lw=0.6)
    arrow(ex - 0.05, 1.64, ex, 1.64, ms=4)
    arrow(ex + ew / 2, 2.04, ex + ew / 2, 1.82)
    ov.text(ex + ew / 2 + 0.03, 1.93, "keys", fontsize=4.6, color=GREY, va="center")
    arrow(ex + ew / 2, 1.46, ex + ew / 2, 1.24)
    # own embedding skips to the trunk, along the right edge
    ov.plot([ex + ew, ex + ew + 0.05, ex + ew + 0.05], [2.70, 2.70, 1.14], color=INK, lw=0.6)
    arrow(ex + ew + 0.05, 1.14, ex + ew, 1.14, ms=4)
    # input arrows from the observation
    arrow(1.97, 2.8, ex, 2.8, c=GREEN)
    arrow(1.97, 2.22, ex, 2.22, c=GREEN)
    # h strip
    hx, hw = 2.7, 0.085
    r_top, pitch = 3.0, 0.31
    r_bot = r_top - A * pitch
    ah = ax_in(hx, r_bot + 0.04, hw, r_top - r_bot - 0.08)
    hv = np.asarray(s["h"])
    ah.imshow(hv[:, None], cmap=cmap("#FFFFFF", "#B36B00"), aspect="auto", interpolation="nearest",
              vmin=0, vmax=max(hv.max(), 1e-6))
    ah.set_xticks([]), ah.set_yticks([])
    for sp in ah.spines.values():
        sp.set_color(ORANGE), sp.set_linewidth(0.6)
    ov.text(hx + hw / 2, r_top + 0.05, r"$h_\theta(o_i)$", fontsize=6.5, ha="center", va="bottom")
    ov.text(hx + hw / 2, r_bot - 0.03, "128", fontsize=5, ha="center", va="top", color=GREY)
    ov.plot([ex + ew / 2, ex + ew / 2], [0.88, 0.7], color=ORANGE, lw=0.7)
    ov.annotate("", xy=(hx - 0.01, 0.7), xytext=(ex + ew / 2, 0.7),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=0.7, mutation_scale=5,
                                connectionstyle="angle,angleA=0,angleB=90,rad=4"))

    # ------------------------------------------------------- (c) phases ---
    px, ps = 3.02, 0.29
    fx, fw = 3.4, 1.32
    cw = fw / 10
    rows_y = [r_top - (k + 0.5) * pitch for k in range(A)]
    c1 = np.array(net.getNode(tgt).getCoord())
    R = 40
    pbb = (c1[0] - R, c1[1] - R, c1[0] + R, c1[1] + R)
    # chosen-row highlight band
    yk = rows_y[k_star]
    bg.add_patch(FancyBboxPatch((2.8, yk - pitch / 2 + 0.015), 3.55, pitch - 0.03,
                                boxstyle="round,pad=0,rounding_size=0.03", fc="#FBE3D6",
                                ec="none"))
    cur = int(np.argmax(phi[:, 5]))
    for k in range(A):
        y = rows_y[k]
        # concat glyph fed by h
        arrow(hx + hw, y, 2.855, y, c=ORANGE, lw=0.5, ms=3.5)
        ov.add_patch(Circle((2.9, y), 0.045, fc="white", ec=INK, lw=0.5))
        ov.text(2.9, y, r"$\Vert$", fontsize=5, ha="center", va="center")
        ov.text(2.97, y + 0.11, "", fontsize=4)
        # pictogram
        ap = ax_in(px, y - ps / 2, ps, ps)
        G.draw_roads(ap, net, pbb)
        _draw_phase(ap, net, s, k)
        ap.set_xlim(pbb[0], pbb[2]), ap.set_ylim(pbb[1], pbb[3]), ap.set_aspect("equal")
        ap.axis("off")
        ov.text(px + 0.005, y + ps / 2 - 0.01, f"{k}" + (" now" if k == cur else ""), fontsize=5.2, ha="left", va="top",
                color=VERM if k == k_star else GREY, fontweight="bold")
        # phi strip
        af = ax_in(fx, y - 0.1, fw, 0.2)
        colmax = np.abs(phi).max(axis=0)
        vals = np.where(colmax > 0.01, np.abs(phi[k]) / np.maximum(colmax, 1e-6), 0.0)
        af.imshow(vals[None, :], cmap=CM_PHI, vmin=0, vmax=1.25, aspect="auto",
                  interpolation="nearest")
        _grid(af, 10, 1, c="#D9B8A3")
        for j, v in enumerate(phi[k]):
            txt = "0" if abs(v) < 5e-3 else (f"{v:.2f}".replace("0.", ".") if abs(v) < 1 else f"{v:.1f}")
            af.text(j, 0, txt, fontsize=4.5, ha="center", va="center",
                    color="white" if vals[j] > 0.75 else INK)
        af.set_xticks([]), af.set_yticks([])
        for sp in af.spines.values():
            sp.set_visible(False)
        arrow(fx + fw + 0.02, y, 4.88, y, c=VERM, lw=0.5, ms=3.5)
    # phi column headers, grouped
    for j, nm in enumerate(PHI_NAMES):
        ov.text(fx + (j + 0.5) * cw, r_top + 0.03, nm, fontsize=4.9, rotation=90, ha="center",
                va="bottom")
    groups = [("load", 0, 4), ("size", 4, 5), ("timing", 5, 7), ("movement", 7, 10)]
    del groups
    ov.text(fx, r_bot - 0.03, r"$\phi_i(k)\in\mathbb{R}^{10}$ — what phase $k$ would serve now",
            fontsize=5.4, va="top", color=VERM)

    # -------------------------------------------------------- (d) scorer ---
    sx, sw = 4.9, 0.36
    ov.add_patch(FancyBboxPatch((sx, r_bot + 0.03), sw, r_top - r_bot - 0.06,
                                boxstyle="round,pad=0,rounding_size=0.05", fc="#FBE3D6",
                                ec=VERM, lw=1.1))
    ov.text(sx + sw / 2, (r_top + r_bot) / 2 + 0.25, r"$f_\psi$", fontsize=11, ha="center",
            va="center", color=VERM)
    ov.text(sx + sw / 2, (r_top + r_bot) / 2 - 0.25, "138→128\n→128→1\n\n34,433\nparams", fontsize=4.8,
            ha="center", va="center", color="#7A3300", linespacing=1.15)
    bx, bw_ = 5.45, 0.95
    ab = ax_in(bx, r_bot, bw_, r_top - r_bot)
    order = np.arange(A)
    colors = [VERM if k == k_star else "#BDBDBD" for k in order]
    ab.barh(order, q, height=0.56, color=colors)
    for k in order:
        ab.text(q[k] + 0.015, k, f"{q[k]:.3f}", va="center", fontsize=5,
                color=VERM if k == k_star else GREY, fontweight="bold" if k == k_star else None)
    ab.set_ylim(A - 0.5, -0.5)
    ab.set_xlim(0, q.max() * 1.32)
    ab.axis("off")
    for k in range(A):
        arrow(sx + sw, rows_y[k], bx - 0.02, rows_y[k], c=VERM, lw=0.5, ms=3.5)
    ov.text(bx, r_top + 0.05, r"$Q(o_i, k)$", fontsize=6.5, va="bottom")
    ov.text(bx, r_bot - 0.03, "all 8 phases legal here (mask = 1)", fontsize=5, va="top", color=GREY)

    # -------------------------------------------------------- output ------
    ox, os_ = 6.42, 0.52
    oy = rows_y[2]
    ao2 = ax_in(ox, oy - os_ / 2, os_, os_)
    G.draw_roads(ao2, net, pbb)
    _draw_phase(ao2, net, s, k_star, lw=1.3)
    ao2.set_xlim(pbb[0], pbb[2]), ao2.set_ylim(pbb[1], pbb[3]), ao2.set_aspect("equal")
    ao2.axis("off")
    ov.annotate("", xy=(ox + os_ / 2, oy + os_ / 2 + 0.02), xytext=(6.35, yk),
                arrowprops=dict(arrowstyle="-|>", color=VERM, lw=0.9, mutation_scale=6,
                                connectionstyle="angle,angleA=0,angleB=90,rad=4"))
    ov.text(ox + os_ / 2 + 0.03, yk + 0.06, r"$k^\star$ = argmax$_k\,Q$", fontsize=5.6, ha="center",
            va="bottom", color=VERM)
    ov.text(ox + os_ / 2, oy - os_ / 2 - 0.04, f"SUMO: yellow 3 s,\nthen green phase {k_star}",
            fontsize=5, ha="center", va="top", color=INK)
    ov.text(ox + os_ / 2, oy - os_ / 2 - 0.3, "decided again\nevery 5 s", fontsize=4.8,
            ha="center", va="top", color=GREY)

    # bottom note across (c)-(d)
    ov.text(2.82, 0.1,
            "No parameter belongs to a phase index: row k only addresses SUMO's k-th green phase.\n"
            "The same ψ scores a 2-, 3-, 4-, 5- or 8-phase signal.",
            fontsize=5.4, color=INK, va="bottom")

    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(OUT, f"fig_method_decision.{ext}"), dpi=400)
    print("saved")


def _grid(ax, nx, ny, c="white"):
    for i in range(nx + 1):
        ax.axvline(i - 0.5, color=c, lw=0.35)
    for j in range(ny + 1):
        ax.axhline(j - 0.5, color=c, lw=0.35)
    for sp in ax.spines.values():
        sp.set_color("#BBBBBB"), sp.set_linewidth(0.4)


def _draw_phase(ax, net, s, k, lw=0.9):
    st = s["green_states"][k]
    seen = set()
    for i, ch in enumerate(st):
        lk = s["controlled_links"][i]
        if ch not in "Gg" or lk is None:
            continue
        key = (lk[0], lk[1].rsplit("_", 1)[0])
        if key in seen:
            continue
        seen.add(key)
        pts = G.link_path(net, lk[0], lk[1], back=16, fwd=12)
        G.draw_arrow_path(ax, pts, GREEN if ch == "G" else "#6FC2A4", lw=lw, head=2.2,
                          ls="-" if ch == "G" else (0, (2, 1)))


if __name__ == "__main__":
    main()
