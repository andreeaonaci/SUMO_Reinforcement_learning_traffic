"""Full-system overview figure (one figure, paper style).

Everything drawn is real: road geometry from the RESCO .net.xml files; the
observation, phase descriptors, attention weights, Q-values and chosen phase
from one recorded decision of the trained phase-relational checkpoint on the
unseen grid4x4 network (data/snapshot_grid4x4.json, see snapshot_state.py).

    SUMO_HOME=/usr/share/sumo PYTHONPATH=$SUMO_HOME/tools python fig_overview.py
"""
import json
import os
import subprocess

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sumolib  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, Polygon,  # noqa: E402
                                Rectangle)

import netgeo as G  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "..", "figures")

INK = "#1F1F1F"
MID = "#6B6B6B"
FRAME = "#7A7A7A"
ROAD = "#D3D6DA"
BLUE = "#2F6DB5"
# Paul Tol "muted": one colour per phase index, used consistently across the figure
PH = ["#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255"]
H_COL = "#E9C46A"      # state embedding h
NOVEL = "#C0392B"      # outline for the two new components

plt.rcParams.update({
    "font.family": "Liberation Serif", "font.size": 6.5, "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "axes.linewidth": 0.4,
})
CM_OBS = LinearSegmentedColormap.from_list("o", ["#FFFFFF", "#3A6B35"])
CM_PHI = LinearSegmentedColormap.from_list("p", ["#FFFFFF", "#7F7F7F"])
CM_ATT = LinearSegmentedColormap.from_list("a", ["#FFFFFF", BLUE])

W, H = 7.0, 3.78


def main():
    s = json.load(open(os.path.join(HERE, "data", "snapshot_grid4x4.json")))
    net = G.load(os.path.join(ROOT, s["net_file"]))
    tgt, k_star = s["target"], s["chosen"]
    phi, q = np.asarray(s["phase_feats"]), np.asarray(s["q"])
    att = np.asarray(s["attention"])
    A = len(q)

    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
    bg.set_zorder(-10)
    ov = fig.add_axes([0, 0, 1, 1]); ov.set_xlim(0, W); ov.set_ylim(0, H); ov.axis("off")
    ov.set_zorder(20); ov.patch.set_alpha(0)

    def sub(x, y, w, h, z=0):
        a = fig.add_axes([x / W, y / H, w / W, h / H])
        a.set_zorder(z)
        a.patch.set_alpha(0)
        return a

    def T(x, y, t, **kw):
        kw.setdefault("ha", "center"); kw.setdefault("va", "center"); kw.setdefault("color", INK)
        return ov.text(x, y, t, **kw)

    def arr(p0, p1, c=INK, lw=0.55, ms=4.5, ls="-", cs="arc3", both=False):
        ov.add_patch(FancyArrowPatch(p0, p1, arrowstyle="<|-|>" if both else "-|>",
                                     mutation_scale=ms, color=c, lw=lw, ls=ls,
                                     connectionstyle=cs, shrinkA=0, shrinkB=0))

    def line(xs, ys, c=INK, lw=0.55, ls="-"):
        ov.plot(xs, ys, color=c, lw=lw, ls=ls, solid_capstyle="butt", solid_joinstyle="miter")

    def frame(x0, y0, x1, y1, title):
        bg.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="none", ec=FRAME, lw=0.6,
                               ls=(0, (3, 2))))
        T(x0 + 0.06, y1 - 0.09, title, ha="left", fontsize=7.6)

    def trap(x, y, w, h, label, fc="#F4F4F4", ec=INK, lw=0.55, pinch=0.3, fs=6):
        """MLP drawn as a trapezoid narrowing to the right (DETR / ViT convention)."""
        d = h * pinch / 2
        ov.add_patch(Polygon([(x, y), (x + w, y + d), (x + w, y + h - d), (x, y + h)], closed=True,
                             fc=fc, ec=ec, lw=lw, zorder=3))
        T(x + w / 2, y + h / 2, label, fontsize=fs, zorder=4, linespacing=1.0)

    def box(x, y, w, h, label="", fc="white", ec=INK, lw=0.55, fs=6, **kw):
        ov.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=3))
        if label:
            T(x + w / 2, y + h / 2, label, fontsize=fs, zorder=4, **kw)

    def op(x, y, sym, r=0.045):
        ov.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=0.55, zorder=4))
        T(x, y - 0.002, sym, fontsize=6.5, zorder=5)

    def tokens(x, y, n, cw, ch, colors, vertical=True, ec=INK):
        for j in range(n):
            xx = x if vertical else x + j * cw
            yy = y - j * ch if vertical else y
            ov.add_patch(Rectangle((xx, yy), cw, ch, fc=colors[j % len(colors)], ec=ec, lw=0.4,
                                   zorder=4))

    # =============================================================== frames
    F1 = (0.04, 0.04, 1.40, 3.74)
    F2 = (1.46, 0.56, 3.62, 3.74)
    F3 = (3.68, 0.56, 5.22, 3.74)
    F4 = (5.28, 0.56, 6.96, 3.74)
    F5 = (1.46, 0.04, 6.96, 0.50)
    frame(*F1, "federated training")
    frame(*F2, r"1. observation $\to$ state $h$")
    frame(*F3, r"2. phase features $\phi_i(k)$")
    frame(*F4, "3. one shared scorer")
    frame(*F5, "learning on each network")

    # ============================================================ (F1) FL
    sv = (0.30, 3.06, 0.80, 0.42)
    box(*sv, fc="#F4F4F4")
    T(sv[0] + sv[2] / 2, sv[1] + 0.29, "server", fontsize=6.5)
    T(sv[0] + sv[2] / 2, sv[1] + 0.12, r"$\theta \leftarrow \sum_c \frac{n_c}{n}\,\theta_c$",
      fontsize=7)
    busx = 1.27
    line([sv[0] + sv[2], busx, busx], [sv[1] + 0.21, sv[1] + 0.21, 1.17])
    line([busx, busx], [1.17, 0.55], c=BLUE, ls=(0, (2.5, 1.5)))
        
    cities = [("arterial4x4", 2.36, 0.5, "train"), ("cologne3", 1.64, 0.5, "train"),
              ("ingolstadt7", 0.92, 0.5, "train"), ("grid4x4", 0.1, 0.6, "test")]
    zoom_src = None
    for name, y0, hh, role in cities:
        netc = sumolib.net.readNet(os.path.join(ROOT, f"sumo_rl/nets/RESCO/{name}/{name}.net.xml"),
                                   withPrograms=True)
        sig = _signals(netc)
        mx, mw = 0.12, 0.98
        bb = _fit_bbox([p[:2] for p in sig], mw, hh, pad=0.12)
        am = sub(mx, y0, mw, hh)
        G.draw_roads(am, netc, bb, internal=False, color="#BFC3C8")
        for (sx, sy, n) in sig:
            am.add_patch(Circle((sx, sy), (bb[3] - bb[1]) * 0.045, fc=INK, ec="white", lw=0.3,
                                zorder=5))
        am.set_xlim(bb[0], bb[2]); am.set_ylim(bb[1], bb[3]); am.set_aspect("equal"); am.axis("off")
        counts = sorted({p[2] for p in sig})
        ph_txt = "–".join(map(str, [counts[0], counts[-1]])) if len(counts) > 1 else str(counts[0])
        T(mx, y0 + hh + 0.07, name, ha="left", va="center", fontsize=6.4,
          color=BLUE if role == "test" else INK, style="italic" if role == "test" else "normal")
        T(mx + 0.55 if role == "train" else mx + 0.43, y0 + hh + 0.07,
          f"{len(sig)} signals, {ph_txt} phases",
          ha="left", va="center", fontsize=4.8, color=BLUE if role == "test" else MID)
        if role == "test":
            arr((busx, y0 + hh * 0.75), (mx + mw + 0.01, y0 + hh * 0.75), c=BLUE, ls=(0, (2.5, 1.5)))
            c1 = np.array(netc.getNode(tgt).getCoord())
            r = 70
            am.add_patch(Rectangle(c1 - r, 2 * r, 2 * r, fc="none", ec=NOVEL, lw=0.8, zorder=6))
        else:
            arr((busx, y0 + hh / 2), (mx + mw + 0.01, y0 + hh / 2), both=True)
            T(busx - 0.04, y0 + hh / 2 + 0.07, r"$\theta\ /\ \theta_c,n_c$",
              fontsize=4.8, ha="right")

    # ==================================================== (F2) observation
    zx, zy, zs = 1.53, 2.66, 0.8
    R = 70
    c1 = np.array(net.getNode(tgt).getCoord())
    zb = (c1[0] - R, c1[1] - R, c1[0] + R, c1[1] + R)
    az = sub(zx, zy, zs, zs)
    G.draw_roads(az, net, zb, color=ROAD)
    G.lane_markings(az, net, zb)
    st_now = s["signal_state"][tgt]
    for i, lk in enumerate(s["controlled_links"]):
        if lk is None:
            continue
        ln = net.getLane(lk[0])
        p = np.asarray(ln.getShape())[-2:]
        d = (p[1] - p[0]) / (np.linalg.norm(p[1] - p[0]) + 1e-9)
        nrm = np.array([-d[1], d[0]]) * ln.getWidth() / 2
        col = {"G": "#2CA02C", "g": "#2CA02C", "y": "#F2B701"}.get(st_now[i], "#D62728")
        az.plot([p[1][0] - nrm[0], p[1][0] + nrm[0]], [p[1][1] - nrm[1], p[1][1] + nrm[1]],
                color=col, lw=1.1, solid_capstyle="butt", zorder=4)
    for v in s["vehicles"]:
        if zb[0] - 10 < v[0] < zb[2] + 10 and zb[1] - 10 < v[1] < zb[3] + 10:
            az.add_patch(Polygon(G.vehicle_poly(v[0], v[1], v[2]), closed=True,
                                 fc="#4A4A4A" if v[3] > 0.1 else "#B22222", ec="none", zorder=6))
    az.set_xlim(zb[0], zb[2]); az.set_ylim(zb[1], zb[3]); az.set_aspect("equal")
    for sp in az.spines.values():
        sp.set_visible(True); sp.set_color(NOVEL); sp.set_linewidth(0.7)
    az.set_xticks([]); az.set_yticks([])
    T(zx + zs / 2, zy - 0.06, f"intersection $i$ = {tgt},  $t$ = {s['time']:.0f} s", fontsize=5.4,
      va="top", color=MID)

    # own-lane tensor 16 x 7 and neighbour tensor 8 x 3 (+ attention weight)
    own = np.asarray(s["own_obs"])[:112].reshape(16, 7)
    ox, oy, ocw, och = 2.48, 2.7, 0.05, 0.048
    for r_ in range(16):
        for c_ in range(7):
            v = own[r_, c_]
            ov.add_patch(Rectangle((ox + c_ * ocw, oy + (15 - r_) * och * 0.5 + 0.0), ocw,
                                   och * 0.5, fc=CM_OBS(min(v, 1.0)), ec="#C8C8C8", lw=0.2,
                                   zorder=4))
    T(ox + 3.5 * ocw, oy + 8 * och + 0.06, "own lanes", fontsize=6)
    T(ox + 3.5 * ocw, oy + 8 * och + 0.17, r"$o_i^{\rm own}$", fontsize=6)
    T(ox + 3.5 * ocw, oy - 0.05, r"$16\times7\,{+}\,5$", fontsize=5.4, color=MID, va="top")
    nbv = np.asarray(s["neighbor_obs"])
    nx, ny, ncw, nch = 3.0, 2.7, 0.055, 0.048
    for r_ in range(8):
        for c_ in range(3):
            ov.add_patch(Rectangle((nx + c_ * ncw, ny + (7 - r_) * nch), ncw, nch,
                                   fc=CM_OBS(min(nbv[r_, c_] * 2, 1.0)), ec="#C8C8C8", lw=0.2,
                                   zorder=4))
        ov.add_patch(Rectangle((nx + 3 * ncw + 0.02, ny + (7 - r_) * nch), ncw, nch,
                               fc=CM_ATT(att[r_] / att.max()), ec="#C8C8C8", lw=0.2, zorder=4))
        T(nx + 4 * ncw + 0.05, ny + (7.5 - r_) * nch, str(s["hop_dist"][r_]), fontsize=4.6,
          color=MID)
    T(nx + 1.5 * ncw, ny + 8 * nch + 0.06, "neighbours", fontsize=6)
    T(nx + 1.5 * ncw, ny + 8 * nch + 0.17, r"$o_i^{\rm neighbour}$", fontsize=6)
    T(nx + 3.5 * ncw + 0.02, ny - 0.05, r"$\alpha$", fontsize=6.0, color=BLUE, va="top")
    T(nx + 4 * ncw + 0.07, ny - 0.15, "hops", fontsize=4.6, color=MID, va="top")
    T(nx + 1.5 * ncw, ny - 0.05, r"$8\times3$", fontsize=5.4, color=MID, va="top")
    arr((zx + zs, zy + zs * 0.62), (ox - 0.02, zy + zs * 0.62), lw=0.5)

    # encoder graph
    ex = 1.56
    # place encoder flow left->right under the observation
    trap(1.56, 2.05, 0.36, 0.3, "lane\nencoder", fs=5.2)
    trap(1.56, 1.40, 0.36, 0.3, "neighbour\nencoder", fs=5.2)
    # wire: own tensor -> MLP_o (enters from left via a drop line)
    line([ox + 3.5 * ocw, ox + 3.5 * ocw, 1.50, 1.50], [oy - 0.16, oy - 0.21, oy - 0.21, 2.2])
    arr((1.50, 2.2), (1.56, 2.2))
    line([nx + 1.5 * ncw, nx + 1.5 * ncw, 1.49, 1.49], [ny - 0.16, ny - 0.26, ny - 0.26, 1.55])
    arr((1.49, 1.55), (1.56, 1.55))
    # embeddings
    e_x = 2.0
    tokens(e_x, 2.29, 6, 0.05, 0.038, [H_COL])
    T(e_x + 0.025, 2.38, r"$e_i$", fontsize=6.3)
    arr((1.92, 2.2), (e_x - 0.005, 2.2))
    op(2.02, 1.55, "+")
    T(2.02, 1.47, "+ hop\ndistance", fontsize=4.6, color=MID, va="top", linespacing=1.0)
    arr((1.92, 1.55), (1.975, 1.55))
    # neighbour tokens (8 slots + no-neighbour token)
    kx = 2.14
    for j in range(9):
        fc = "#BFD3EA" if j < 8 else "#FFFFFF"
        ov.add_patch(Rectangle((kx + j * 0.045, 1.5), 0.045, 0.1, fc=fc, ec=INK, lw=0.35, zorder=4))
    T(kx + 8.5 * 0.045, 1.55, r"$\varnothing$", fontsize=5.4, zorder=6)
    arr((2.065, 1.55), (kx - 0.005, 1.55))
    T(kx + 4.5 * 0.045, 1.43, "keys / values", fontsize=4.8, color=MID, va="top")
    # attention block: stacked cards
    mx_, my_, mw_, mh_ = 2.2, 1.75, 0.5, 0.3
    for dk in (0.04, 0.02, 0.0):
        ov.add_patch(Rectangle((mx_ + dk, my_ + dk), mw_, mh_, fc="#EEF3FA", ec=INK, lw=0.5,
                               zorder=3))
    T(mx_ + mw_ / 2, my_ + mh_ / 2, "multi-head\nattention ($\\times$4)", fontsize=5.6, linespacing=1.15, zorder=4)
    arr((kx + 4.5 * 0.045, 1.605), (kx + 4.5 * 0.045, my_), lw=0.5)
    line([e_x + 0.05, 2.33], [2.2, 2.2])
    arr((2.33, 2.2), (2.33, my_ + mh_ + 0.04), lw=0.5)
    T(2.36, 2.13, "query", fontsize=4.8, color=MID, ha="left")
    # residual + norm, concat, trunk
    op(2.88, 1.9, "+")
    arr((mx_ + mw_ + 0.04, 1.9), (2.835, 1.9))
    T(2.88, 1.8, "norm", fontsize=4.8, color=MID, va="top")
    op(2.88, 2.2, r"$\Vert$")
    line([e_x + 0.05, 2.25, 2.25, 2.88], [2.24, 2.24, 2.42, 2.42])
    arr((2.88, 2.42), (2.88, 2.245))
    arr((2.88, 1.945), (2.88, 2.155))
    trap(2.98, 2.05, 0.34, 0.3, "state\nencoder", fs=5.2)
    arr((2.925, 2.2), (2.98, 2.2))
    T(3.15, 1.98, r"$256\!\to\!128$", fontsize=4.8, color=MID, va="top")
    # h
    hx = 3.38
    tokens(hx, 2.33, 7, 0.06, 0.038, [H_COL])
    T(hx + 0.03, 2.43, r"state $h$", fontsize=6.5)
    arr((3.32, 2.2), (hx - 0.005, 2.2))
    T(hx + 0.09, 2.33 - 6.0 * 0.038, "128", fontsize=4.8, color=MID, ha="left")
    # h bus to the read-out
    busy = 0.7
    line([hx + 0.03, hx + 0.03], [2.33 - 6 * 0.038, busy], c="#B8860B", lw=0.7)
    line([hx + 0.03, 5.37], [busy, busy], c="#B8860B", lw=0.7)
    T(4.45, busy - 0.04, r"the same $h$ is paired with every candidate phase", fontsize=5,
      color="#8A6508", va="top")
    # action mask from the inspector
    T(1.56, 1.13, "action mask", fontsize=5.4, ha="left", color=MID)
    am_ = np.asarray(s["action_mask"])
    for j in range(A):
        ov.add_patch(Rectangle((1.56 + j * 0.06, 0.95), 0.06, 0.1,
                               fc="#555555" if am_[j] > 0.5 else "white", ec="white", lw=0.6,
                               zorder=4))
    T(1.56 + A * 0.06 + 0.04, 1.0, r"$m_i\in\{0,1\}^{8}$", fontsize=5.6, ha="left")
    T(1.56, 0.86, "read from SUMO; pads every\nnetwork to the widest one",
      fontsize=4.8, ha="left", va="top", color=MID, linespacing=1.0)

    # ====================================================== (F3) descriptors
    r_top, pitch = 3.0, 0.287
    rows_y = [r_top - k * pitch for k in range(A)]
    pxs, ps = 3.83, 0.25
    fx, cw = 4.12, 0.104
    R2 = 42
    pbb = (c1[0] - R2, c1[1] - R2, c1[0] + R2, c1[1] + R2)
    colmax = np.abs(phi).max(axis=0)
    names = ["pressure", "queue", "waiting", "occupancy", "lane count", "is current", "green time",
             "straight", "left", "right"]
    for j, nm in enumerate(names):
        T(fx + (j + 0.5) * cw, r_top + 0.17, nm, fontsize=5.8, rotation=90, va="bottom")
    T(pxs + ps / 2, r_top + 0.17, "phase $k$", fontsize=5.8, rotation=90, va="bottom")
    # group brackets
    for a0, a1, lab in [(0, 4, "load"), (4, 5, ""), (5, 7, "timing"), (7, 10, "movement mix")]:
        if lab:
            line([fx + a0 * cw + 0.01, fx + a1 * cw - 0.01], [r_top + 0.15] * 2, c=MID, lw=0.4)
    for k in range(A):
        y = rows_y[k]
        T(pxs - 0.05, y, str(k), fontsize=5.6, color=INK)
        ap = sub(pxs, y - ps / 2, ps, ps, z=5)
        G.draw_roads(ap, net, pbb, color=ROAD)
        _phase_arrows(ap, net, s, k, PH[k])
        ap.set_xlim(pbb[0], pbb[2]); ap.set_ylim(pbb[1], pbb[3]); ap.set_aspect("equal")
        ap.axis("off")
        for j in range(10):
            v = phi[k, j]
            vn = abs(v) / colmax[j] if colmax[j] > 0.01 else 0.0
            ov.add_patch(Rectangle((fx + j * cw, y - 0.085), cw, 0.17, fc=CM_PHI(0.75 * vn),
                                   ec="white", lw=0.5, zorder=4))
            txt = "0" if abs(v) < 5e-3 else (f"{v:.2f}".replace("0.", ".") if abs(v) < 1 else f"{v:.1f}")
            T(fx + (j + 0.5) * cw, y, txt, fontsize=5.2, zorder=5,
              color="white" if vn > 0.7 else INK)
        ov.add_patch(Rectangle((fx - 0.025, y - 0.085), 0.018, 0.17, fc=PH[k], ec="none", zorder=4))
        if k == int(np.argmax(phi[:, 5])):
            T(pxs - 0.05, y - 0.11, "now", fontsize=5.0, color=MID)

    # ======================================================== (F4) read-out
    cx = 5.37
    for k in range(A):
        y = rows_y[k]
        # [h || phi_k] token
        ov.add_patch(Rectangle((cx, y - 0.06), 0.06, 0.12, fc=H_COL, ec=INK, lw=0.35, zorder=4))
        ov.add_patch(Rectangle((cx + 0.06, y - 0.06), 0.06, 0.12, fc=PH[k], ec=INK, lw=0.35,
                               zorder=4))
        arr((fx + 10 * cw + 0.01, y), (cx + 0.06, y - 0.065 + 0.0), lw=0.35, ms=3,
            cs="arc3,rad=0.0") if False else None
        line([fx + 10 * cw + 0.005, cx + 0.06], [y, y], c=PH[k], lw=0.5)
        # f_psi box
        box(5.6, y - 0.08, 0.3, 0.16, r"$f_\psi$", fc="white", ec=NOVEL, lw=0.7, fs=6.5)
        arr((cx + 0.125, y), (5.597, y), lw=0.45, ms=3.5)
    line([cx + 0.03, cx + 0.03], [busy, rows_y[0]], c="#B8860B", lw=0.7)
    for k in range(A):
        ov.add_patch(Circle((cx + 0.03, rows_y[k] - 0.06), 0.012, fc="#B8860B", ec="none",
                            zorder=5))
    # weight sharing: a dashed rail through every f_psi box
    line([5.75, 5.75], [rows_y[-1] - 0.08, rows_y[0] + 0.08], c=NOVEL, lw=0.5, ls=(0, (1.5, 1.2)))
    T(5.75, r_top + 0.2, r"shared $f_\psi$", fontsize=5.6, color=NOVEL)
    T(5.75, r_top + 0.33, r"$138\!\to\!128\!\to\!128\!\to\!1$", fontsize=4.8, color=MID)
    T(cx + 0.08, r_top + 0.2, r"$[h\Vert\phi_i(k)]$", fontsize=5.4)
    # Q bars
    bx, bw = 5.98, 0.5
    qmax = q.max()
    for k in range(A):
        y = rows_y[k]
        L = bw * q[k] / qmax * 0.82
        arr((5.9, y), (bx - 0.005, y), lw=0.45, ms=3.5)
        ov.add_patch(Rectangle((bx, y - 0.055), L, 0.11, fc=PH[k], ec=INK if k == k_star else "none",
                               lw=0.8 if k == k_star else 0, zorder=4))
        T(bx + L + 0.025, y, f"{q[k]:.3f}", fontsize=4.9, ha="left",
          fontweight="bold" if k == k_star else "normal")
    T(bx + 0.25, r_top + 0.2, r"score $Q(o_i,k)$", fontsize=5.6)
    # argmax and the action back to SUMO
    ax_ = 6.66
    line([6.6, 6.62, 6.62, 6.6], [rows_y[0] + 0.07, rows_y[0] + 0.07, rows_y[-1] - 0.07,
                                   rows_y[-1] - 0.07], lw=0.5)
    T(6.8, rows_y[2] + 0.02, r"$\arg\max_k$", fontsize=5.8)
    T(6.8, rows_y[2] - 0.11, "masked", fontsize=4.8, color=MID)
    arr((6.62, rows_y[3]), (ax_ + 0.02, rows_y[4] + 0.05), lw=0.5)
    po = sub(ax_ + 0.0, rows_y[5] - 0.14, 0.28, 0.28, z=5)
    G.draw_roads(po, net, pbb, color=ROAD)
    _phase_arrows(po, net, s, k_star, PH[k_star], lw=0.9)
    po.set_xlim(pbb[0], pbb[2]); po.set_ylim(pbb[1], pbb[3]); po.set_aspect("equal"); po.axis("off")
    T(ax_ + 0.14, rows_y[6] - 0.02, rf"phase {k_star}", fontsize=6.3)
    T(ax_ + 0.14, rows_y[6] - 0.15, "yellow 3 s,\nthen green", fontsize=4.8, color=MID, va="top",
      linespacing=1.0)

    # ======================================================= (F5) learning
    ly = 0.19
    # replay buffer cylinder
    cyl_x = 1.62
    ov.add_patch(Rectangle((cyl_x, ly - 0.1), 0.26, 0.2, fc="#F4F4F4", ec="none", zorder=3))
    ov.add_patch(Ellipse((cyl_x + 0.13, ly - 0.1), 0.26, 0.07, fc="#F4F4F4", ec=INK, lw=0.5, zorder=3))
    line([cyl_x, cyl_x], [ly - 0.1, ly + 0.1]); line([cyl_x + 0.26, cyl_x + 0.26], [ly - 0.1, ly + 0.1])
    ov.add_patch(Ellipse((cyl_x + 0.13, ly + 0.1), 0.26, 0.07, fc="#F4F4F4", ec=INK, lw=0.5, zorder=4))
    T(cyl_x + 0.13, ly - 0.01, "replay", fontsize=5.4, zorder=5)
    T(cyl_x + 0.33, ly + 0.07, "steps $(o,a,r,o')$ of all signals", fontsize=5.2, ha="left")
    T(cyl_x + 0.33, ly - 0.07, "of the network, 50 000 kept", fontsize=5.2, ha="left")
    T(4.0, ly + 0.0,
      r"$\mathcal{L}(\theta)=\mathrm{Huber}\,(\,Q_\theta(o,a)-r-\gamma\,"
      r"Q_{\theta^-}(o',\,\mathrm{argmax}_{a'}\,Q_\theta(o',a'))\,)$",
      fontsize=6.4)
    T(5.95, ly + 0.07, r"$\theta^-\leftarrow\tau\theta+(1-\tau)\theta^-$", fontsize=5.6, ha="left")
    T(5.95, ly - 0.08, r"$\gamma=0.99,\ \tau=0.005$", fontsize=5.2, ha="left", color=MID)
    arr((cyl_x + 0.13 + 1.03, ly), (2.6, ly), lw=0.0) if False else None
    # upload to server

    os.makedirs(OUT, exist_ok=True)
    pdf = os.path.join(OUT, "fig_overview.pdf")
    fig.savefig(pdf)
    subprocess.run(["pdftoppm", "-png", "-r", "400", "-singlefile", pdf,
                    os.path.join(OUT, "fig_overview")], check=True)
    subprocess.run(["pdftocairo", "-svg", pdf, os.path.join(OUT, "fig_overview.svg")], check=True)
    print("saved", pdf)


def _signals(net):
    out = []
    for t in net.getTrafficLights():
        p = list(t.getPrograms().values())[0]
        g = [ph.state for ph in p.getPhases()
             if "y" not in ph.state and (ph.state.count("r") + ph.state.count("s") != len(ph.state))]
        pts = np.array([c[0].getShape()[-1] for c in t.getConnections()])
        out.append((*pts.mean(axis=0), len(g)))
    return out


def _fit_bbox(pts, w, h, pad=0.15):
    pts = np.asarray(pts)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    span = max(x1 - x0, y1 - y0, 150)
    x0, x1, y0, y1 = x0 - pad * span, x1 + pad * span, y0 - pad * span, y1 + pad * span
    sc = max((x1 - x0) / w, (y1 - y0) / h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - sc * w / 2, cy - sc * h / 2, cx + sc * w / 2, cy + sc * h / 2)


def _phase_arrows(ax, net, s, k, col, lw=0.7):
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
        G.draw_arrow_path(ax, G.link_path(net, lk[0], lk[1], back=18, fwd=14), col, lw=lw,
                          head=1.8, ls="-" if ch == "G" else (0, (2, 1)))


if __name__ == "__main__":
    main()
