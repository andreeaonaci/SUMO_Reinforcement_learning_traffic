"""Generate every .drawio file of the diagram set.

    python diagrams/src/build_diagrams.py            # all diagrams
    python diagrams/src/build_diagrams.py 01 04      # a subset

Then run diagrams/src/export.sh to produce PNG and SVG.
All numbers come from the code (agents/networks.py, environments/federated_env.py,
agents/dqn.py, federated/aggregation.py, agents/frap_head.py) or from paper/main.tex
and fidings/divergence_investigation.md; see diagrams/diagram_index.md.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from dio import Diagram, C, RED, GREEN_OK, NOVEL, INK  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "drawio")

ROW_COLS = ["#F4CCCC", "#FCE5CD", "#FFF2CC", "#D9EAD3", "#D0E0E3", "#CFE2F3",
            "#D9D2E9", "#EAD1DC"]
H_ORANGE = "#FAD7A0"
PHI_GREEN = "#CDEBDF"
ZERO_GREY = "#E6E6E6"

# --------------------------------------------------------------------------
# D01  Indexed head vs phase-relational head
# --------------------------------------------------------------------------

def d01():
    d = Diagram("01 Indexed vs phase-relational head", 1720, 1210)
    d.title("Indexed head vs. phase-relational head",
            "Both arms share the identical encoder h<sub>θ</sub> (same code, same weights shape); only the "
            "read-out differs. Shapes are the main run's: d = 128, A<sub>max</sub> = 8 "
            "(padded to the grid4x4 test network), 10 phase features.")

    # ---------------- left: indexed -------------------------------------
    d.panel(30, 100, 810, 800, "Indexed head (baseline, default branch)", kind="fail")
    d.box(60, 140, 750, 46,
          "$$Q_\\theta(o_i)[k] \\;=\\; W_k \\cdot h_\\theta(o_i) + b_k ,\\qquad W\\in\\mathbb{R}^{A_{\\max}\\times d}$$",
          kind="white", fs=14, sw=1)
    t1 = d.box(60, 205, 260, 70,
               "<b>Shared trunk h<sub>θ</sub></b><br>encoders + neighbour attention<br>+ fusion MLP",
               kind="net", fs=12)
    d.text(60, 334, 260, 20, "h<sub>θ</sub>(o<sub>i</sub>) ∈ ℝ<sup>128</sup>", fs=12, bold=True)
    hv = d.vector(60, 312, 16, 16, 20, fills=[H_ORANGE] * 16, kind="net")
    d.edge(t1, hv[7], exit=(0.5, 1), entry=(0.5, 0))

    d.text(400, 200, 240, 20, "<b>head.4 = Linear(128, 8)</b>", fs=12)
    d.text(400, 218, 300, 20, "one parameter row per action index", fs=11, color="#555555")
    rows = []
    labels_left = [
        "W<sub>0</sub>, b<sub>0</sub>", "W<sub>1</sub>, b<sub>1</sub>", "W<sub>2</sub>, b<sub>2</sub>",
        "W<sub>3</sub>, b<sub>3</sub>", "W<sub>4</sub>, b<sub>4</sub>", "W<sub>5</sub>, b<sub>5</sub>",
        "W<sub>6</sub>, b<sub>6</sub>", "W<sub>7</sub>, b<sub>7</sub>"]
    for k in range(8):
        y = 245 + k * 40
        r = d.box(400, y, 190, 32, labels_left[k] + "  <font color='#666'>(1×128)</font>",
                  kind="white", fill=ROW_COLS[k], fs=12, rounded=False, sw=1)
        q = d.box(650, y, 70, 32, f"Q[{k}]", kind="white", fs=12, rounded=False, sw=1)
        d.edge(r, q, sw=1.2)
        rows.append(r)
    d.edge(hv[15], rows[3], exit=(1, 0.5), entry=(0, 0.5), label="W<sub>k</sub>·h", fs=11)
    # rows 5-7 brace
    d.box(735, 445, 90, 112,
          "<font color='#B00020'><b>rows 5–7</b></font><br>never selected by any training network "
          "(≤ 5 phases)", kind="white", fs=10, sw=1, dashed=True, stroke=RED, align="left")

    cb = d.box(60, 365, 300, 225,
          "<b>Row W<sub>1</sub> is one vector, but it is trained on<br>three different movements</b>"
          "<br>(link directions of green phase&nbsp;1, from the .net.xml):"
          "<br>• arterial4x4: <b>left turns only</b>"
          "<br>• cologne3: <b>left + U-turn</b> links"
          "<br>• ingolstadt7: <b>through</b> links at 5 of 7 signals"
          "<br>• grid4x4 (unseen test): <b>left turns only</b>"
          "<br><br>So Q[1] at a new intersection means whatever<br>"
          "the training networks averaged row 1 into.",
          kind="fail", fs=11, align="left", valign="top", dashed=True)

    # FedAvg mini-diagram
    d.edge(cb, rows[1], exit=(1, 0.2), entry=(0, 0.5), color=RED, dashed=True)
    d.text(60, 610, 760, 20, "<b>Federated averaging of an index-specific row</b>", fs=13)
    srcs = []
    for i, (nm, col) in enumerate([("arterial4x4", ROW_COLS[1]), ("cologne3", ROW_COLS[1]),
                                    ("ingolstadt7", ROW_COLS[1])]):
        srcs.append(d.box(60 + i * 160, 640, 140, 54,
                          f"W<sub>1</sub><sup>({nm})</sup><br><font color='#555'>local copy</font>",
                          kind="white", fill=col, fs=11, rounded=False, sw=1))
    agg = d.box(560, 640, 240, 54,
                "W<sub>1</sub> ← Σ<sub>c</sub> ω<sub>c,1</sub> W<sub>1</sub><sup>(c)</sup> / Σ<sub>c</sub> ω<sub>c,1</sub>"
                "<br><font color='#555'>ω<sub>c,1</sub> = n<sub>c</sub> · count<sub>c</sub>(a=1)</font>",
                kind="support", fs=11)
    d.line(130, 694, 130, 714, arrow=False); d.line(290, 694, 290, 714, arrow=False)
    d.line(450, 694, 450, 714, arrow=False); d.line(130, 714, 680, 714, arrow=False)
    d.line(680, 714, 680, 696)
    d.text(60, 722, 760, 60,
           "Masked-head aggregation (◆, diagram 07) removes the dilution of rows a city never took, "
           "but the result is still <b>one row</b> carrying a blend of left, U-turn and through "
           "semantics. Averaging cannot fix a meaning conflict.", fs=11, color="#333333")
    d.box(60, 790, 760, 96,
          "<b>Parameters tied to an action index:</b> W ∈ ℝ<sup>8×128</sup>, b ∈ ℝ<sup>8</sup> → "
          "<b>1,032</b> parameters, one row per index.<br>Output width = A<sub>max</sub>: a checkpoint "
          "is shaped by the widest network it must serve.<br>DQN gradient reaches <b>only row a</b> "
          "of the action taken (q.gather(1, a)).", kind="fail", fs=12, align="left")

    # ---------------- right: phase-relational ---------------------------
    d.panel(880, 100, 810, 800, "★ Phase-relational head (ours, --phase_relational)", kind="novel")
    d.box(910, 140, 750, 46,
          "$$Q_\\theta(o_i)[a] \\;=\\; f_\\psi\\big(\\,[\\,h_\\theta(o_i)\\,\\|\\,\\phi_i(a)\\,]\\,\\big),"
          "\\qquad f_\\psi:\\mathbb{R}^{d+10}\\rightarrow\\mathbb{R}$$",
          kind="white", fs=14, sw=1)
    t2 = d.box(910, 205, 250, 70,
               "<b>Shared trunk h<sub>θ</sub></b><br>identical to the indexed arm",
               kind="net", fs=12)
    d.text(910, 334, 250, 20, "h<sub>θ</sub>(o<sub>i</sub>) ∈ ℝ<sup>128</sup>, computed once", fs=11, bold=True)
    hv2 = d.vector(910, 312, 16, 15, 20, fills=[H_ORANGE] * 16, kind="net")
    d.edge(t2, hv2[7], exit=(0.5, 1), entry=(0.5, 0))
    pfe = d.box(1200, 205, 230, 70,
                "<b>★ PhaseFeatureExtractor</b><br>reads this intersection's own<br>SUMO signal program",
                kind="novel", fs=12)
    d.text(1200, 282, 300, 40, "Φ<sub>i</sub> ∈ ℝ<sup>8×10</sup>, row k = φ<sub>i</sub>(phase k)<br>(rows 0–4: a 5-phase arterial4x4 signal)", fs=11,
           bold=True)

    # rows
    d.edge(pfe, "PHIROW0", exit=(0, 0.5), entry=(0.5, 0), color="#009E73", points=[(1180, 240), (1180, 358), (985, 358)])
    d.text(910, 694, 160, 18, "φ<sub>i</sub>(k): 10 features", fs=11, color="#555")
    d.text(1080, 694, 80, 18, "copy of h", fs=11, color="#555")
    d.text(1080, 712, 160, 18, "[h ‖ φ] ∈ ℝ<sup>138</sup>", fs=11, color="#555")
    scorers = []
    for k in range(8):
        y = 372 + k * 40
        real = k < 5
        fills = [PHI_GREEN if real else ZERO_GREY] * 10
        cells = d.vector(910, y + 6, 10, 15, 20, fills=fills, kind="obs")
        if k == 0:
            d.cells_anchor = d.box(910, y + 6, 150, 20, "", kind="white", fill="none", stroke="none", sw=0, cid="PHIROW0")
        d.text(1062, y + 6, 26, 20, "‖", fs=14, align="center")
        d.box(1090, y + 6, 54, 20, "h", kind="net", fill=H_ORANGE, fs=11, rounded=False, sw=1)
        sc = d.box(1215, y + 1, 120, 30, "f<sub>ψ</sub>", kind="novel", fs=13, sw=1.8)
        d.line(1144, y + 16, 1215, y + 16, sw=1.2)
        q = d.box(1390, y + 1, 70, 30, f"Q[{k}]", kind="white", fs=12, rounded=False, sw=1,
                  fill=None if real else ZERO_GREY)
        d.edge(sc, q, sw=1.2)
        scorers.append(sc)
        if not real:
            d.text(1468, y + 6, 60, 20, "masked", fs=10, color=RED)
    d.box(1530, 372, 150, 314,
          "<b>One MLP, one weight set ψ</b><br>(34,433 params)<br>applied to every candidate "
          "phase.<br><br>Every φ row passes through the <b>same</b> function, so "
          "<b>no parameter belongs to an index</b>.<br><br>Rows 5–7 here are padding of a "
          "5-phase signal: φ = 0, masked later.",
          kind="novel", fs=11, align="left", valign="top", sw=1.5, dashed=True)
    d.line(1215, 372, 1215, 690, color=NOVEL, sw=1, dashed=True, arrow=False)
    d.line(1335, 372, 1335, 690, color=NOVEL, sw=1, dashed=True, arrow=False)
    d.text(1200, 692, 160, 18, "same ψ in all 8 copies", fs=11, color=NOVEL, align="center", bold=True)

    d.box(910, 720, 750, 130,
          "<b>Parameters tied to an action index: none.</b> f<sub>ψ</sub> = Linear(138,128)–ReLU–"
          "Linear(128,128)–ReLU–Linear(128,1).<br>The same checkpoint scores 2-, 3-, 4-, 5-, 6- or 8-phase "
          "signals; its size does not depend on A.<br>Every DQN update of any action changes ψ, the "
          "parameters that score <b>all</b> phases.<br>Meaning of Q[k] comes from φ<sub>i</sub>(k), measured "
          "at this intersection (pressure, queue, wait, occupancy, size, timing, turn mix), "
          "not from the position k.", kind="novel", fs=12, align="left", sw=1.5)

    # ---------------- bottom band: the index as an address -------------
    d.panel(30, 920, 1660, 270, "Why the action index still exists: it is an address for SUMO, "
            "not a parameter selector", kind="sim")
    xs = [60, 330, 600, 870, 1140, 1410]
    labels = [
        "<b>ts.green_phases[k]</b><br>k-th green phase of the<br>signal program (sumo-rl)",
        "<b>φ<sub>i</sub> row k</b><br>features of that phase<br>(PhaseFeatureExtractor)",
        "<b>Q[k]</b><br>f<sub>ψ</sub>([h ‖ φ<sub>i</sub>(k)])",
        "<b>mask + argmax</b><br>k* over m<sub>i</sub>[k] = 1<br>(_mask_q, dqn.py)",
        "<b>action k*</b><br>clip_action, then<br>env.step({ts: k*})",
        "<b>set_next_phase(k*)</b><br>yellow, then<br>green_phases[k*].state",
    ]
    kinds = ["sim", "novel", "novel", "net", "std", "sim"]
    prev = None
    for x, lab, kd in zip(xs, labels, kinds):
        b = d.box(x, 965, 240, 80, lab, kind=kd, fs=12, sw=1.5 if kd == "novel" else None)
        if prev:
            d.edge(prev, b)
        prev = b
    d.box(60, 1065, 790, 100,
          "<b>Indexed arm:</b> the same index k does two jobs. It addresses SUMO's k-th green phase "
          "<b>and</b> selects parameter row W<sub>k</sub>. Because SUMO's phase numbering is chosen by "
          "whoever built each network, row W<sub>k</sub> inherits a different movement in each city.",
          kind="fail", fs=12, align="left")
    d.box(870, 1065, 790, 100,
          "<b>Phase-relational arm:</b> k only does the first job. It keeps the bookkeeping "
          "<i>green_phases[k] ↔ φ row k ↔ Q[k] ↔ action k</i> aligned so the chosen score can be "
          "applied to the right SUMO phase. No parameter is indexed by k (the phase number still "
          "enters the state only as the scalar current_phase/16 in own_obs and in neighbour summaries).",
          kind="novel", fs=12, align="left", sw=1.5)
    d.save(os.path.join(OUT, "01_indexed_vs_phase_relational_head.drawio"))


DIAGRAMS = {"01": d01}




# --------------------------------------------------------------------------
# D02  PhaseFeatureExtractor pipeline (worked example: arterial4x4 / nt6)
# --------------------------------------------------------------------------
NT6_GREEN = ["GGgsrrGGgsrr", "srrsrGsrrsrG", "srrGGrsrrGGr", "srrGGGsrrsrr", "srrsrrsrrGGG"]
NT6_LINKS = [  # (fromLane, toLane, dir) per link index, from arterial4x4.net.xml
    ("nt10_nt6_0", "nt6_nt5_0", "r"), ("nt10_nt6_0", "nt6_nt2_0", "s"),
    ("nt10_nt6_0", "nt6_nt7_1", "l"), ("nt7_nt6_0", "nt6_nt10_0", "r"),
    ("nt7_nt6_0", "nt6_nt5_0", "s"), ("nt7_nt6_1", "nt6_nt2_0", "l"),
    ("nt2_nt6_0", "nt6_nt7_0", "r"), ("nt2_nt6_0", "nt6_nt10_0", "s"),
    ("nt2_nt6_0", "nt6_nt5_1", "l"), ("nt5_nt6_0", "nt6_nt2_0", "r"),
    ("nt5_nt6_0", "nt6_nt7_0", "s"), ("nt5_nt6_1", "nt6_nt10_0", "l"),
]
STATE_FILL = {"G": "#7BC67B", "g": "#C8E6C9", "r": "#F4B6B6", "s": "#DDDDDD", "y": "#FFE082"}


def _compress(lst):
    out, prev, n = [], None, 0
    for x in lst + [None]:
        if x == prev:
            n += 1
        else:
            if prev is not None:
                out.append(prev + (f" ×{n}" if n > 1 else ""))
            prev, n = x, 1
    return ", ".join(out)


def d02():
    d = Diagram("02 PhaseFeatureExtractor pipeline", 1800, 1330)
    d.title("★ PhaseFeatureExtractor: from SUMO's signal program to per-phase descriptions",
            "environments/federated_env.py:477 (<i>_resolve</i> line 526, <i>extract</i> line 558). "
            "Worked example: signal <b>nt6</b> of arterial4x4, read from arterial4x4.net.xml "
            "(12 signal links, 6 distinct incoming lanes, 5 green phases).")

    # ================= Section A: once per signal ======================
    d.panel(30, 100, 1740, 610, "A.  Once per signal: _resolve(ts_id) — static, resolved on first use "
            "and cached in _phase_lanes[ts_id]", kind="sim")
    s1 = d.box(50, 145, 390, 120,
               "<b>1. Signal program → green phases</b><br>sumo-rl <i>TrafficSignal._build_phases()</i> "
               "keeps every tlLogic phase whose state has no 'y' and is not all r/s → "
               "<b>ts.green_phases</b> (action k ↔ green_phases[k]). Yellow transitions are "
               "generated separately.", kind="sim", fs=11, align="left")
    s2 = d.box(50, 285, 390, 120,
               "<b>2. One entry per signal link</b><br><i>traci.trafficlight.getControlledLanes(ts)</i> → "
               "raw_lanes[i] (incoming lane of link i)<br><i>getControlledLinks(ts)</i> → links[i] = "
               "[(fromLane, <b>toLane</b>, viaLane)]", kind="sim", fs=11, align="left")
    s3 = d.box(50, 425, 390, 150,
               "<b>3. Map state characters to lanes</b><br><font face='Courier New'>for k, phase in "
               "enumerate(green_phases):<br>&nbsp;for i, ch in enumerate(phase.state):<br>"
               "&nbsp;&nbsp;if ch in 'Gg':<br>&nbsp;&nbsp;&nbsp;in_l.append(raw_lanes[i])<br>"
               "&nbsp;&nbsp;&nbsp;out_l.append(links[i][0][1])</font>", kind="novel", fs=11,
               align="left", sw=1.8)
    s4 = d.box(50, 595, 390, 90,
               "<b>4. Cache</b>  _phase_lanes[ts_id] = [(in_l, out_l, dirs)] per k<br>"
               "The program never changes during a run → resolved once. "
               "(<i>dirs</i> stays empty and is unused.)", kind="sim", fs=11, align="left")
    for a, b in ((s1, s2), (s2, s3), (s3, s4)):
        d.edge(a, b)

    # phase state grid
    gx, gy, cw = 500, 150, 30
    d.text(gx, gy - 4, 420, 18, "<b>ts.green_phases[k].state</b> — character i controls link i", fs=11)
    for i in range(12):
        d.text(gx + 46 + i * cw, gy + 16, cw, 18, f"{i}", fs=10, align="center", color="#555")
    for k, st in enumerate(NT6_GREEN):
        y = gy + 36 + k * 24
        d.text(gx, y + 2, 44, 20, f"k={k}", fs=11, bold=True)
        for i, ch in enumerate(st):
            d.box(gx + 46 + i * cw, y, cw, 22, ch, kind="white", fill=STATE_FILL[ch], fs=11,
                  rounded=False, sw=0.8, spacing=0)
    d.text(gx, gy + 160, 420, 18, "G/g = green (priority / permissive), r = red, s = stop",
           fs=10, color="#555")
    d.line(440, 200, 495, 200, color="#0072B2")

    # dedup callout
    d.box(500, 335, 420, 175,
          "<b>Why getControlledLanes(), not ts.lanes</b><br>ts.lanes is de-duplicated (6 lanes): "
          "[nt10_nt6_0, nt7_nt6_0, nt7_nt6_1, nt2_nt6_0, nt5_nt6_0, nt5_nt6_1]. It no longer lines up "
          "with the 12 state characters.<br>Phase k=1 is green at i = 5 and 11:<br>"
          "<font color='#1B7F3B'>✓ getControlledLanes()[5] = <b>nt7_nt6_1</b></font><br>"
          "<font color='#B00020'>✗ ts.lanes[5] = nt5_nt6_1 (wrong lane); ts.lanes[11] does not exist</font>",
          kind="white", fs=11, align="left", stroke=NOVEL, sw=1.5, dashed=True)

    # links table
    tx, ty = 960, 150
    d.text(tx, ty - 4, 800, 18, "<b>Per-link tables returned by TraCI</b> (dir from the .net.xml, "
           "shown for reading only; the extractor does not use it)", fs=11)
    hdr = [("i", 34), ("raw_lanes[i]", 170), ("links[i][0][1] (toLane)", 210), ("dir", 50)]
    xx = tx
    for h, w in hdr:
        d.box(xx, ty + 18, w, 22, f"<b>{h}</b>", kind="white", fill="#EAEAEA", fs=10, rounded=False,
              sw=0.8, spacing=0)
        xx += w
    for i, (fl, tl, dr) in enumerate(NT6_LINKS):
        y = ty + 40 + i * 21
        xx = tx
        for val, (h, w) in zip([str(i), fl, tl, dr], hdr):
            fill = "#FBE3D6" if (i in (5, 11)) else None
            d.box(xx, y, w, 21, val, kind="white", fill=fill, fs=10, rounded=False, sw=0.6,
                  spacing=0)
            xx += w
    d.text(tx + 470, ty + 40, 300, 60, "highlighted: the two links that\nphase k=1 turns green "
           "(both left turns)".replace("\n", "<br>"), fs=10, color=NOVEL)

    # resolved table
    ry = 470
    d.text(960, ry - 6, 800, 18, "<b>Result cached in _phase_lanes['nt6']</b> (lane multiplicity "
           "kept: one entry per green link)", fs=11)
    cols = [("k", 34), ("in_l (incoming lanes of green links)", 380), ("out_l (downstream lanes)", 390)]
    xx = 960
    for h, w in cols:
        d.box(xx, ry + 14, w, 22, f"<b>{h}</b>", kind="white", fill="#EAEAEA", fs=10, rounded=False,
              sw=0.8, spacing=0)
        xx += w
    for k, st in enumerate(NT6_GREEN):
        gi = [i for i, ch in enumerate(st) if ch in "Gg"]
        inl = _compress([NT6_LINKS[i][0] for i in gi])
        outl = ", ".join(NT6_LINKS[i][1] for i in gi)
        y = ry + 36 + k * 32
        xx = 960
        for val, (h, w) in zip([str(k), inl, outl], cols):
            d.box(xx, y, w, 32, val, kind="white", fs=10, rounded=False, sw=0.6, spacing=2,
                  fill="#FBE3D6" if k == 1 else None)
            xx += w
    d.line(440, 510, 955, 540, color=NOVEL)

    # ================= Section B: every tick ===========================
    d.panel(30, 730, 1740, 580, "B.  Every decision tick (Δt = 5 s): extract(ts_id, lanes, current_phase, "
            "elapsed_green, n_actions) → (n_actions, 10)", kind="obs")
    b5 = d.box(50, 780, 390, 190,
               "<b>5. Lane readings of this tick</b><br><i>SumoLaneExtractor.extract</i> already read "
               "every distinct incoming lane for own_obs: halting count q, accumulated waiting w, "
               "occupancy % occ, turn flags (is_left / is_straight / is_right). Reused via "
               "<b>by_id</b>; lanes missing from it fall back to direct TraCI reads of q, w, occ.",
               kind="obs", fs=11, align="left")
    b6 = d.box(480, 780, 390, 190,
               "<b>6. Aggregate over the phase's green links</b><br>for lid in in_l (with multiplicity):"
               "<br>&nbsp; q += q<sub>lid</sub>,  w += w<sub>lid</sub>,  occ += occ<sub>lid</sub><br>"
               "&nbsp; n_str/n_left/n_right += flags<sub>lid</sub><br>n = len(in_l) (green links)<br>"
               "out_q = Σ halting over <b>set</b>(out_l)", kind="novel", fs=11, align="left", sw=1.8)
    b7 = d.box(910, 780, 390, 190,
               "<b>7. Row k of the feature matrix</b><br>pressure, queue, waiting, occupancy, "
               "n_lanes, is_current, elapsed, frac_straight, frac_left, frac_right<br>"
               "(formulas and constants: diagram 03)<br>is_current = [int(current_phase) == k]",
               kind="novel", fs=11, align="left", sw=1.8)
    b8 = d.box(1340, 780, 410, 190,
               "<b>8. Into the observation</b><br>(n_actions, 10), rows past the signal's real phase "
               "count stay 0 → obs['phase_feats'] (built for <b>every</b> arm, _build_obs:934)<br>"
               "→ <i>ActionMaskPadder._pad</i>: zero rows up to A<sub>max</sub> = 8, together with "
               "action_mask<br>→ <i>_collate_phase_feats</i> → tensor (B, 8, 10)",
               kind="obs", fs=11, align="left")
    for a, b in ((b5, b6), (b6, b7), (b7, b8)):
        d.edge(a, b)

    d.box(50, 995, 1700, 95,
          "<b>Example, nt6, phase k = 1</b> (protected left): in_l = [nt7_nt6_1, nt5_nt6_1], "
          "out_l = [nt6_nt2_0, nt6_nt10_0], n = 2<br>"
          "pressure = clip((q<sub>nt7_nt6_1</sub> + q<sub>nt5_nt6_1</sub> − q<sub>nt6_nt2_0</sub> − "
          "q<sub>nt6_nt10_0</sub>) / 10, −5, 5),  queue = min((q<sub>nt7_nt6_1</sub> + q<sub>nt5_nt6_1</sub>)/50, 5),  "
          "n_lanes = 2/16 = 0.125,  both lanes carry only left-turn links → frac_left = 1 when the "
          "phase is green (see the flag caveat in diagram 03).",
          kind="white", fs=12, align="left", stroke="#009E73")

    # alignment invariant
    d.text(50, 1105, 1700, 22, "<b>The alignment the whole method relies on</b>", fs=13)
    chain = ["ts.green_phases[k]", "_phase_lanes[ts][k]", "phase_feats[k]  (φ row k)",
             "action_mask[k] = 1", "Q[k] = f<sub>ψ</sub>([h ‖ φ(k)])", "action k → set_next_phase(k)"]
    kinds = ["sim", "sim", "obs", "obs", "novel", "sim"]
    prev = None
    for j, (c, kd) in enumerate(zip(chain, kinds)):
        b = d.box(50 + j * 287, 1135, 250, 50, c, kind=kd, fs=12, bold=True,
                  sw=1.5 if kd == "novel" else None)
        if prev:
            d.edge(prev, b)
        prev = b
    d.box(50, 1205, 1700, 85,
          "<b>No hand-authored configuration.</b> The only inputs are the network's own signal program "
          "(.net.xml, as parsed by sumo-rl) and TraCI queries. There is no phase table, no movement "
          "table and no lane-set file; the phase count comes from <i>ActionSpaceInspector</i> "
          "(ts.action_space.n). The program is <b>read, not replaced</b> (Braun 2026 instead "
          "synthesises its own phases; FRAP needs RESCO's hand-written tables, diagram 09).",
          kind="novel", fs=12, align="left", sw=1.5)
    d.save(os.path.join(OUT, "02_phase_feature_extractor_pipeline.drawio"))


DIAGRAMS["02"] = d02


# --------------------------------------------------------------------------
# D03  The 10-dimensional phase feature vector
# --------------------------------------------------------------------------
FEATS = [
    # idx, name, formula, inputs, meaning, group
    ("0", "pressure", "clip( (Σ<sub>l∈in_l</sub> q<sub>l</sub> − Σ<sub>l∈set(out_l)</sub> q<sub>l</sub>) / 10 , −5, 5 )",
     "q = halting vehicles (getLastStepHaltingNumber) on incoming / downstream lanes",
     "max-pressure's own signal, <b>per phase</b> (queue-based)", "traffic"),
    ("1", "queue", "min( Σ<sub>l∈in_l</sub> q<sub>l</sub> / 50 , 5 )", "max_queue = 50",
     "demand this phase would serve", "traffic"),
    ("2", "waiting", "min( Σ<sub>l∈in_l</sub> w<sub>l</sub> / 300 , 5 )",
     "w = accumulated waiting time (getWaitingTime, s); max_wait = 300",
     "urgency; matches the reward (Δ waiting time)", "traffic"),
    ("3", "occupancy", "( Σ<sub>l∈in_l</sub> occ<sub>l</sub> / n ) / 100", "occ in % (getLastStepOccupancy)",
     "density of the served lanes", "traffic"),
    ("4", "n_lanes", "n / 16", "n = len(in_l) = number of green <b>links</b>; max_lanes = 16",
     "size of the phase", "struct"),
    ("5", "is_current", "1[ int(current_phase) = k ]", "current_phase = ts.green_phase",
     "keeping it avoids a yellow (switching cost)", "timing"),
    ("6", "elapsed", "(elapsed / 120) · is_current", "elapsed = time_since_last_phase_change (s)",
     "how long the current phase has been green", "timing"),
    ("7", "frac_straight", "n_str / n", "n_str = Σ<sub>l∈in_l</sub> is_straight(l)",
     "share of the phase that is through movement", "move"),
    ("8", "frac_left", "n_left / n", "n_left = Σ<sub>l∈in_l</sub> is_left(l)   (U-turn counts as left)",
     "share that is left turn", "move"),
    ("9", "frac_right", "n_right / n", "n_right = Σ<sub>l∈in_l</sub> is_right(l)",
     "share that is right turn", "move"),
]
GROUP = {"traffic": ("#E6F5F0", "Traffic state of the served lanes"),
         "struct": ("#EFEFEF", "Phase structure"),
         "timing": ("#FFF4D6", "Signal timing state"),
         "move": ("#FBE3D6", "★ Movement semantics: what the phase does")}


def d03():
    d = Diagram("03 Phase feature vector", 1800, 1110)
    d.title("The 10-dimensional phase descriptor φ<sub>i</sub>(k)",
            "PhaseFeatureExtractor.extract (environments/federated_env.py:558). Sums run over in_l = the "
            "incoming lane of every green link of phase k (with multiplicity); n = len(in_l). Constants are "
            "the constructor defaults, which every city uses (PhaseFeatureExtractor(env), line 898).")
    cols = [("#", 40), ("feature", 130), ("formula (as coded)", 400), ("inputs / constants", 470),
            ("physical meaning", 360), ("group", 280)]
    x0, y0 = 30, 100
    xx = x0
    for h, w in cols:
        d.box(xx, y0, w, 30, f"<b>{h}</b>", kind="white", fill="#DDDDDD", fs=12, rounded=False, sw=1)
        xx += w
    rh = 50
    for r, (i, nm, f, inp, mean, g) in enumerate(FEATS):
        y = y0 + 30 + r * rh
        fill = GROUP[g][0]
        xx = x0
        vals = [i, f"<b>{nm}</b>", f, inp, mean, GROUP[g][1] if r in (0, 4, 5, 7) else ""]
        for (h, w), v in zip(cols, vals):
            if h == "group":
                xx += w
                continue
            d.box(xx, y, w, rh, v, kind="white", fill=fill, fs=12 if h != "inputs / constants" else 11,
                  rounded=False, sw=0.8, align="center" if h in ("#",) else "left",
                  stroke="#D55E00" if g == "move" else "#999999")
            xx += w
    # group spans
    gx = x0 + sum(w for _, w in cols[:-1])
    spans = [("traffic", 0, 4), ("struct", 4, 1), ("timing", 5, 2), ("move", 7, 3)]
    for g, start, n in spans:
        d.box(gx, y0 + 30 + start * rh, 280, n * rh, f"<b>{GROUP[g][1]}</b>", kind="white",
              fill=GROUP[g][0], fs=12, rounded=False, sw=2.5 if g == "move" else 1,
              stroke=NOVEL if g == "move" else "#999999")
    yb = y0 + 30 + 10 * rh + 20   # 650

    d.box(30, yb, 860, 125,
          "<b>Why features 7–9 carry the method</b><br>Features 0–6 describe <i>how much</i> traffic a "
          "phase would serve and the timing state. Features 7–9 describe <i>what kind</i> of movement it "
          "serves. Under the indexed head this information exists only implicitly, as the position k of "
          "an output row, and that position means different movements in different networks "
          "(diagram 06). Here it is measured at the intersection, so a protected left looks like a "
          "protected left whether SUMO calls it phase 1 or phase 5.",
          kind="novel", fs=12, align="left", valign="top", sw=1.8)
    d.box(30, yb + 140, 860, 110,
          "<b>Feature 0 puts max-pressure inside the hypothesis space.</b> The own observation holds only "
          "one intersection-level pressure scalar, so the indexed head cannot rank phases by pressure at "
          "any capacity. With a per-phase pressure, f<sub>ψ</sub> can represent Q ≈ φ<sub>0</sub>. "
          "<br><i>Note:</i> φ<sub>0</sub> uses halting vehicles (/10, clipped); the max-pressure baseline "
          "(evaluator.py:127) uses all vehicles, unnormalised. Same rule, not the identical quantity.",
          kind="white", fs=12, align="left", valign="top", stroke="#009E73")

    # Phi matrix example
    mx, my = 930, yb
    d.text(mx, my, 840, 22, "<b>Φ<sub>i</sub> as the network receives it: (A<sub>max</sub> = 8) × 10</b>, "
           "example: a 5-phase signal", fs=13)
    names = ["press", "queue", "wait", "occ", "n_ln", "cur", "elap", "str", "left", "right"]
    cw = 52
    for j, nmj in enumerate(names):
        g = FEATS[j][5]
        d.box(mx + 60 + j * cw, my + 28, cw, 24, nmj, kind="white", fill=GROUP[g][0], fs=10,
              rounded=False, sw=0.8, spacing=0)
    d.text(mx + 60 + 10 * cw + 8, my + 30, 90, 20, "action_mask", fs=10, bold=True)
    for k in range(8):
        y = my + 52 + k * 26
        real = k < 5
        d.text(mx, y + 3, 56, 20, f"φ(k={k})", fs=10, bold=True, color=INK if real else "#888888")
        for j in range(10):
            g = FEATS[j][5]
            d.box(mx + 60 + j * cw, y, cw, 26, "" if real else "0", kind="white",
                  fill=GROUP[g][0] if real else ZERO_GREY, fs=10, rounded=False, sw=0.6, spacing=0)
        d.box(mx + 60 + 10 * cw + 25, y, 40, 26, "1" if real else "0", kind="white",
              fill="#CDEBDF" if real else "#F4B6B6", fs=11, rounded=False, sw=0.6, spacing=0)
    d.box(mx + 60 + 10 * cw + 80, my + 52 + 5 * 26, 170, 78,
          "rows 5–7: zero-filled by extract() / ActionMaskPadder; mask 0 → Q set to finfo.min before "
          "argmax", kind="white", fs=10, align="left", dashed=True, stroke=RED)
    d.text(mx, my + 52 + 8 * 26 + 8, 840, 40,
           "Only rows 0–4 hold measurements. f<sub>ψ</sub> still scores the zero rows (it is applied to all 8), "
           "but those Q-values never reach argmax or the Double-DQN target.", fs=11, color="#444444")

    yc = yb + 330
    d.box(30, yc, 1740, 100,
          "<b>Implementation detail found while verifying (affects 7–9 and the own-obs turn flags).</b> "
          "Turn flags come from <i>_infer_turn_direction</i> (federated_env.py:619), which scans <b>every</b> "
          "string field of each traci <i>lane.getLinks()</i> tuple for {l, s, r, t, L, R, S, T}. That tuple also "
          "contains the link's <b>current signal state</b> character, so a red link ('r') marks the lane as "
          "right-turn and a stop link ('s') as straight. Measured with libsumo on grid4x4/B1: left-turn lane "
          "B2B1_2 reads (left, right) while red and (left) while green. The flags are therefore exact for the "
          "phase that is green and blurred for the others, identically in every network (so the comparison "
          "between arms is unaffected). Flags are not mutually exclusive, so 7–9 need not sum to 1.",
          kind="white", fs=12, align="left", valign="top", stroke=RED, dashed=True)
    d.save(os.path.join(OUT, "03_phase_feature_vector.drawio"))


DIAGRAMS["03"] = d03


# --------------------------------------------------------------------------
# D04  forward_phase internals
# --------------------------------------------------------------------------

def d04():
    d = Diagram("04 forward_phase network", 1800, 1080)
    d.title("Inside forward_phase(): the phase-relational scoring network",
            "agents/networks.py: forward_phase (line 502), _combined_features (line 582), phase_scorer "
            "(__init__ line 341). B = intersections in the batch, A = A<sub>max</sub> = 8, d = 128. Shapes "
            "and parameter counts printed from the instantiated module (own_dim 117, neighbor_dim 3, K = 8).")

    # ---- inputs column
    d.text(30, 100, 330, 22, "<b>Inputs (one row per intersection)</b>", fs=14)
    own = d.box(30, 130, 330, 140,
                "<b>own_obs</b>  (B, 117)<br>16 congestion-sorted lanes × 7:<br>q/50, w/300, occ/100, "
                "speed/50, is_left, is_straight, is_right<br>+ 5 globals: phase/16, elapsed/120, "
                "yellow/10, pressure, out_density", kind="obs", fs=11, align="left")
    nbr = d.box(30, 290, 330, 90,
                "<b>neighbor_obs</b>  (B, 8, 3)<br>per neighbour: mean q/50, mean w/300, phase/16<br>"
                "zero-padded slots", kind="obs", fs=11, align="left")
    msk = d.box(30, 395, 330, 70,
                "<b>neighbor_mask</b> (B, 8), <b>hop_dist</b> (B, 8)<br>mask corrupted by "
                "CommDropoutWrapper", kind="obs", fs=11, align="left")
    pf = d.box(30, 760, 330, 120,
               "<b>phase_feats</b>  (B, 8, 10)<br>φ<sub>i</sub>(0) … φ<sub>i</sub>(7) from "
               "PhaseFeatureExtractor, stacked by <i>_collate_phase_feats</i> (dqn.py:92)",
               kind="novel", fs=11, align="left", sw=2)

    # ---- trunk panel
    d.panel(390, 100, 760, 640, "Shared trunk h<sub>θ</sub> — unchanged from the indexed arm "
            "(165,120 params)", kind="net")
    oe = d.box(410, 140, 300, 70, "<b>own_encoder</b><br>Linear(117,128) → ReLU → Linear(128,128)",
               kind="net", fs=11)
    ne = d.box(410, 290, 300, 70, "<b>neighbor_encoder</b><br>Linear(3,128) → ReLU → Linear(128,128)",
               kind="net", fs=11)
    hop = d.box(410, 385, 300, 55, "<b>+ hop_embedding</b> Embedding(5,128)[clamp(hop,0,4)]",
                kind="net", fs=11)
    tok = d.box(410, 460, 300, 70, "<b>append no_neighbor_token</b> (1×128, learned)<br>"
                "kv (B, 9, 128); key mask = [nbr_mask, 1] &lt; 0.5", kind="net", fs=11)
    att = d.box(760, 260, 370, 110,
                "<b>MultiheadAttention(128, 4 heads)</b><br>query = own_emb (B,1,128)<br>keys/values = kv "
                "(B,9,128), padded slots ignored<br>own_repr = LayerNorm(attn_out + own_emb)",
                kind="net", fs=11)
    cat = d.box(760, 400, 370, 60, "<b>combined</b> = [own_emb ‖ own_repr]  (B, 256)<br>"
                "= _combined_features(...)", kind="net", fs=11)
    hd = d.box(760, 490, 370, 70, "<b>self.head</b> (4-layer trunk, no per-action Linear)<br>"
               "Linear(256,128) → ReLU → Linear(128,128) → ReLU", kind="net", fs=11)
    hv = d.box(760, 600, 370, 110,
               "<b>state_feat = h<sub>θ</sub>(o<sub>i</sub>)</b>  (B, 128)<br>"
               "<font color='#D55E00'><b>computed ONCE per decision</b></font>, whatever the number "
               "of phases", kind="net", fs=12, fill=H_ORANGE, sw=2)
    d.text(410, 215, 300, 20, "own_emb (B, 128)", fs=11, align="center", bold=True)
    d.edge(own, oe, exit=(1, 0.5), entry=(0, 0.5))
    d.edge(nbr, ne, exit=(1, 0.5), entry=(0, 0.5))
    d.edge(ne, hop)
    d.edge(msk, hop, exit=(1, 0.5), entry=(0, 0.5), label="hop", fs=10)
    d.edge(hop, tok)
    d.edge(msk, tok, exit=(1, 0.8), entry=(0, 0.5), label="mask", fs=10)
    d.edge(oe, att, exit=(1, 0.5), entry=(0, 0.25), label="query", points=[(735, 175), (735, 287)])
    d.edge(tok, att, exit=(1, 0.5), entry=(0, 0.8), label="keys / values", points=[(745, 495), (745, 348)])
    d.edge(att, cat)
    d.edge(oe, cat, exit=(0.5, 0), entry=(1, 0.5), points=[(560, 134), (1142, 134), (1142, 430)],
           dashed=True, label="own_emb (skip)", fs=10)
    d.edge(cat, hd)
    d.edge(hd, hv)

    # ---- phase-relational readout panel
    d.panel(1180, 100, 590, 950, "★ Phase-relational read-out (34,433 params)", kind="novel")
    ex = d.box(1200, 140, 550, 60,
               "<b>1. expand</b>  state_rep = state_feat.unsqueeze(1).expand(B, A, 128)<br>"
               "a view: the same h is reused for every candidate phase (no copy of weights)",
               kind="novel", fs=11, sw=1.5)
    d.edge(hv, ex, exit=(1, 0.5), entry=(0, 0.5))
    ct = d.box(1200, 220, 550, 50,
               "<b>2. concatenate</b>  pair = cat([state_rep, phase_feats], -1)  → (B, A, 138)",
               kind="novel", fs=11, sw=1.5)
    d.edge(ex, ct)
    d.edge(pf, ct, exit=(1, 0.5), entry=(0, 0.75), color="#009E73",
           points=[(1165, 820), (1165, 257)], label="φ rows", fs=10)
    # per-phase rows
    ry = 300
    for k in range(8):
        y = ry + k * 44
        real = k < 5
        d.box(1200, y, 120, 30, "h (128)", kind="net", fill=H_ORANGE, fs=10, rounded=False, sw=1)
        d.box(1320, y, 70, 30, f"φ(k={k})", kind="obs", fill=PHI_GREEN if real else ZERO_GREY, fs=10,
              rounded=False, sw=1)
        d.line(1390, y + 15, 1440, y + 15, sw=1.2)
        d.box(1630, y, 110, 30, f"Q[{k}]", kind="white", fs=11, rounded=False, sw=1,
              fill=None if real else ZERO_GREY)
        d.line(1590, y + 15, 1630, y + 15, sw=1.2)
    d.box(1440, ry - 6, 150, 8 * 44 - 2,
          "<b>3. phase_scorer f<sub>ψ</sub></b><br>(same ψ for every row)<br><br>Linear(138,128)<br>↓ ReLU<br>"
          "Linear(128,128)<br>↓ ReLU<br>Linear(128,1)<br><br>applied row-wise to all B × A pairs",
          kind="novel", fs=11, sw=2.5)
    d.text(1200, ry + 8 * 44 + 2, 470, 40,
           "each row: [h ‖ φ(k)] ∈ ℝ<sup>138</sup> → scalar. Rows 5–7 here are padding of a 5-phase "
           "signal (φ = 0): scored, then masked.", fs=10, color="#444444")
    out = d.box(1200, 700, 550, 70,
                "<b>4. squeeze(-1)</b> → Q  (B, A) = (B, 8)<br><b>unmasked</b>, by project convention: "
                "masking happens once, in _mask_q (dqn.py:160)", kind="novel", fs=11, sw=1.5)
    d.line(1685, 652, 1685, 698)
    d.box(1200, 790, 550, 85,
          "<b>5. consumers</b> (all through DQNAgent._q_of, dqn.py:463)<br>action selection "
          "(_greedy_action_batch) · online Q(s,a) for the loss · Double-DQN argmax on s′ · target-network "
          "Q(s′,a*) — diagram 05", kind="white", fs=11, align="left", stroke="#E69F00")
    d.box(1200, 895, 550, 140,
          "<b>Cost and size</b><br>• trunk: 1 pass per intersection; scorer: A cheap passes<br>"
          "• ψ = 138·128+128 + 128·128+128 + 128+1 = <b>34,433</b><br>"
          "• full network 199,553 params vs. indexed 166,152 (head.4: 8×128+8 = 1,032)<br>"
          "• no parameter shape depends on A: the same checkpoint runs on any phase count<br>"
          "• gradient: the TD error of whichever phase was taken updates ψ, i.e. the scorer of every "
          "phase (indexed: only row a moves)", kind="white", fs=11, align="left", valign="top",
          stroke=NOVEL)

    # notes bottom-left
    d.box(30, 900, 1120, 150,
          "<b>Reading the figure</b><br>• Everything left of the orange panel is the CoLight-style "
          "neighbour-attention trunk; it is standard and identical in the indexed, phase-relational and "
          "(unused there) FRAP arms. Only the read-out changes, which is what makes the comparison controlled."
          "<br>• The state embedding (one orange vector) and the A phase-specific inputs [h ‖ φ(k)] are "
          "different objects: h is a property of the intersection and its neighbourhood; φ(k) is a property "
          "of one candidate phase.<br>• Configuration of the main run: d_model 128, n_heads 4, "
          "n_attn_layers 1, encoder_depth 2, ReLU, no batch-norm, head_fix = True (attention path, not "
          "mean-pooling), K = 8 neighbour slots, n_hops = 4.<br>• Guards: phase_relational is mutually "
          "exclusive with dueling / actor-critic / distributional / FRAP (networks.py) and requires "
          "--parallel (federated_training.py).",
          kind="white", fs=12, align="left", valign="top", stroke="#999999")
    d.save(os.path.join(OUT, "04_forward_phase_network.drawio"))


DIAGRAMS["04"] = d04


# --------------------------------------------------------------------------
# D05  From Q-values to signal control, and the training paths
# --------------------------------------------------------------------------

def d05():
    d = Diagram("05 Q-values to signal control", 1800, 1090)
    d.title("From phase-relational Q-values to a SUMO signal state, and back into training",
            "agents/dqn.py (_q_of 463, _mask_q 160, _greedy_action_batch 485, act_batch 549, optimize 683), "
            "environments/federated_env.py (step 1006, ActionSpaceInspector 650), "
            "sumo_rl/environment/traffic_signal.py (set_next_phase 179). Example: a 5-phase signal, A<sub>max</sub> = 8.")

    # ---------------- acting ------------------------------------------
    d.panel(30, 100, 1740, 470, "A.  Acting: every Δt = 5 s, all intersections of a city in one batched forward "
            "pass", kind="net")
    # Q bars
    d.text(50, 140, 300, 20, "<b>1. Q = forward_phase(...)</b>  (B, 8), unmasked", fs=12)
    heights = [70, 120, 45, 95, 60, 85, 30, 55]
    for k, h in enumerate(heights):
        real = k < 5
        x = 60 + k * 34
        d.box(x, 300 - h, 26, h, "", kind="white", fill="#F6C6A8" if real else ZERO_GREY,
              rounded=False, sw=0.8, stroke=NOVEL if real else "#999999")
        d.text(x - 2, 304, 30, 16, f"{k}", fs=10, align="center")
    d.text(50, 322, 300, 36, "bar height = Q (schematic). Padded slots 5–7 still get a score from f<sub>ψ</sub>(0).",
           fs=10, color="#555555")
    m = d.box(380, 150, 300, 150,
              "<b>2. _mask_q</b><br>q.masked_fill(action_mask &lt; 0.5,<br>&nbsp;&nbsp;finfo(float32).min)<br>"
              "slots 5–7 → −3.4·10<sup>38</sup><br>The network never masks itself; this is the single place.",
              kind="net", fs=11, align="left")
    e = d.box(710, 150, 330, 150,
              "<b>3. ε-greedy (act_batch)</b><br>with prob. ε: uniform over <b>valid</b> actions<br>else: argmax, "
              "ties (|ΔQ| ≤ 10<sup>−4</sup>) broken at random<br>ε = 0.05 + 0.95·exp(−steps / eps_decay)<br>"
              "Evaluation (HoldoutEvaluator): greedy, ε = 0", kind="net", fs=11, align="left")
    c = d.box(1070, 150, 320, 150,
              "<b>4. env.step({ts: k*})</b><br>ActionSpaceInspector.clip_action: k* if 0 ≤ k* &lt; n<sub>ts</sub> "
              "else 0 (defensive; never triggers when the mask is respected)<br>→ sumo-rl "
              "TrafficSignal.set_next_phase(k*)", kind="std", fs=11, align="left")
    t = d.box(1420, 150, 330, 150,
              "<b>5. sumo-rl timing rule</b><br>if k* = current, or time since last change &lt; yellow (3 s) + "
              "min_green (5 s): keep the current green<br>else: yellow state yellow_dict[(cur, k*)] for 3 s, then "
              "<b>green_phases[k*].state</b>", kind="sim", fs=11, align="left")
    d.line(340, 225, 378, 225)
    d.edge(m, e); d.edge(e, c); d.edge(c, t)

    # timeline
    d.text(380, 330, 900, 20, "<b>6. What the signal does</b> (current phase 0 → chosen k* = 1, nt6 of arterial4x4)",
           fs=12)
    segs = [("green_phases[0]  GGgsrrGGgsrr", 380, 300, "#7BC67B"),
            ("yellow (3 s): yyysrryyysrr", 680, 170, "#FFE082"),
            ("green_phases[1]  srrsrGsrrsrG", 850, 300, "#7BC67B")]
    for lab, x, w, col in segs:
        d.box(x, 356, w, 34, lab, kind="white", fill=col, fs=10, rounded=False, sw=0.8,
              extra="fontFamily=Courier New;")
    d.text(380, 392, 900, 20, "time →   decision at t, next decision at t + Δt = 5 s; "
           "yellow built from the links that go G/g → r/s", fs=10, color="#555555")
    d.box(1180, 330, 570, 115,
          "<b>Effect in SUMO</b><br>Links whose state character is G/g get right of way; vehicles on in_l "
          "discharge into out_l. At the next tick queue, waiting, pressure, is_current and elapsed of "
          "every φ row change, and the reward is −Δ(total waiting time) on the incoming lanes.",
          kind="sim", fs=11, align="left")
    d.box(50, 465, 1700, 85,
          "<b>Why the index still matters here, and only here:</b> k* is the row of Q that won the argmax. "
          "It is also, by construction, the row of Φ that described green_phases[k*] (diagram 02), so the score "
          "that won belongs to the phase SUMO is asked to show. Nothing in the network depends on k: "
          "f<sub>ψ</sub> scored that row with the same weights as every other row.<br>"
          "Yellow interval: 3 s on the RESCO-exact rosters (rescofull, y3); 2 s in the internal-only "
          "results (paper Table tab:config).", kind="white", fs=12, align="left", stroke="#E69F00")

    # ---------------- learning -----------------------------------------
    d.panel(30, 600, 1740, 470, "B.  Learning: DQNAgent.optimize — Double DQN; online and target networks "
            "both use forward_phase through _q_of", kind="novel")
    rb = d.box(50, 650, 260, 150,
               "<b>ReplayBuffer</b> (50,000)<br>transitions of <b>all</b> intersections of this city; "
               "obs dicts keep phase_feats<br>reward clipped to ±10<br>sample batch of 64:<br>(o, a, r, o′, done)",
               kind="obs", fs=11, align="left")
    q1 = d.box(370, 640, 330, 70, "<b>online θ</b>: _q_of(q, o) → forward_phase<br>Q(o, ·) (64, 8) → "
               "gather(a) → <b>Q(o, a)</b>", kind="novel", fs=11, sw=1.8)
    q2 = d.box(370, 735, 330, 80, "<b>online θ</b>, no_grad: _q_of(q, o′)<br>→ _mask_q(·, mask(o′)) → "
               "argmax → <b>a*</b>", kind="novel", fs=11, sw=1.8)
    q3 = d.box(370, 840, 330, 80, "<b>target θ′</b>, no_grad: _q_of(q_target, o′)<br>→ gather(a*) → "
               "<b>Q<sub>θ′</sub>(o′, a*)</b>", kind="novel", fs=11, sw=1.8)
    d.edge(rb, q1, exit=(1, 0.3), entry=(0, 0.5))
    d.edge(rb, q2, exit=(1, 0.6), entry=(0, 0.5))
    d.edge(rb, q3, exit=(1, 0.9), entry=(0, 0.5))
    d.edge(q2, q3, label="a*", fs=11)
    y = d.box(760, 840, 330, 80,
              "$$y = r + \\gamma^{n}(1-\\text{done})\\,Q_{\\theta'}(o',a^*)$$γ = 0.99, n = 1",
              kind="white", fs=12, stroke="#333333")
    d.edge(q3, y)
    L = d.box(760, 640, 330, 150,
              "<b>Loss</b> = Huber smooth_l1(Q(o,a), y), β = 1<br>− 0.05 · H(softmax(masked Q(o,·)))<br>(Q-entropy bonus, q_entropy_weight = 0.05 in the logged headline runs)<br>backward → gradients reach "
              "<b>ψ and the trunk</b>; clip_grad_norm 10; Adam, lr 3·10<sup>−4</sup>", kind="net", fs=11,
              align="left")
    d.edge(q1, L)
    d.edge(y, L, label="target (no grad)", fs=10)
    pol = d.box(1150, 650, 300, 120,
                "<b>Polyak target update</b><br>θ′ ← τ θ + (1 − τ) θ′,  τ = 0.005, every optimize step<br>"
                "(start_round loads the broadcast global weights into both θ and θ′)", kind="net", fs=11,
                align="left")
    d.edge(L, pol)
    d.box(1150, 790, 600, 265,
          "<b>Points that matter for the phase-relational arm</b><br>• <b>One branch point.</b> _q_of chooses "
          "forward_frap / forward_phase / forward once; action selection, the online Q, the Double-DQN argmax "
          "and the target Q all call it, so no path can silently use the wrong head.<br>"
          "• <b>Same learner in every arm.</b> Loss, target, clipping and Polyak are identical for indexed, "
          "phase-relational and FRAP; only the read-out differs.<br>"
          "• <b>Masking stays outside the network</b> on both sides: before argmax at acting time and before "
          "the Double-DQN argmax on o′. Padded rows never become targets.<br>"
          "• <b>Gradient sharing.</b> gather(a) selects one Q, but that Q came from f<sub>ψ</sub>, so every "
          "transition of every city updates the parameters that score every phase.",
          kind="novel", fs=11, align="left", valign="top", sw=1.5)
    d.box(50, 945, 1040, 105,
          "<b>Online vs. target networks</b>: both are full NeighborAttentionQNetwork instances with "
          "phase_relational = True, i.e. the same trunk + phase_scorer structure. θ′ is a slowly moving copy "
          "of θ. Each worker keeps its own θ, θ′, replay buffer, optimizer state and ε counter across rounds "
          "(persistent worker processes); only θ is sent to the server for federated averaging "
          "(diagram 10). Not drawn: n-step returns (n = 1), FedProx μ (0), CQL (0): off in the main runs.", kind="white", fs=11, align="left", stroke="#999999")
    d.save(os.path.join(OUT, "05_qvalues_to_signal_control.drawio"))


DIAGRAMS["05"] = d05


# --------------------------------------------------------------------------
# D06  Cross-city phase semantics
# --------------------------------------------------------------------------

def d06():
    d = Diagram("06 Cross-city phase semantics", 1800, 1000)
    d.title("Why the phase-relational head transfers: the same index means different movements in different cities",
            "Phase k = 1 in the four RESCO networks of the main roster (environments_rescofull). Link directions read "
            "from each .net.xml (connection dir attribute) for the green links of green phase 1.")
    nets = [
        ("arterial4x4", "train · 16 signals · 5 phases", "e.g. nt1, nt6 (all 16 signals alike)",
         "2 left links", "↰ ↰", "protected <b>left</b>"),
        ("cologne3", "train · 3 signals · 3–4 phases", "e.g. 360086",
         "2 left + 2 U-turn links", "↰ ↰ ↶ ↶", "<b>left + U-turn</b>"),
        ("ingolstadt7", "train · 7 signals · 2–3 phases", "e.g. gneJ207; 5 of 7 signals have through links",
         "2 through + 1 left links", "↑ ↑ ↰", "<b>through</b>-dominated"),
        ("grid4x4", "UNSEEN TEST · 16 signals · 8 phases", "e.g. A0",
         "6 left links", "↰ ↰ ↰ ↰ ↰ ↰", "protected <b>left</b>"),
    ]
    xs = [40, 470, 900, 1330]
    tops = []
    for (nm, role, ex, links, glyph, desc), x in zip(nets, xs):
        test = "TEST" in role
        d.box(x, 100, 400, 56, f"<b>{nm}</b><br><font style='font-size:11px'>{role}</font>",
              kind="sim", fs=14, sw=2.5 if test else 1.3, stroke="#000000" if test else None)
        tops.append(d.box(x, 166, 400, 100,
                          f"green phase <b>k = 1</b>: {links}<br><font style='font-size:22px'>{glyph}</font><br>"
                          f"{desc}<br><font color='#666' style='font-size:10px'>{ex}</font>",
                          kind="white", fs=12, stroke="#0072B2"))

    # indexed half
    d.panel(30, 290, 860, 520, "Indexed head: one parameter row per index", kind="fail")
    w1 = d.box(250, 420, 420, 70, "<b>row W<sub>1</sub></b> (1×128) + b<sub>1</sub><br>one vector for "
               "\"phase number 1\" in every city", kind="white", fill=ROW_COLS[1], fs=13, rounded=False)
    for x, lab in ((60, "left"), (290, "left + U-turn"), (520, "through")):
        b = d.box(x, 340, 200, 40, f"TD updates from a {lab} phase", kind="white", fs=11, stroke="#999999")
        d.edge(b, w1, exit=(0.5, 1), entry=(0.5, 0), color="#555555")
    d.box(60, 510, 800, 70,
          "Three training networks pull W<sub>1</sub> toward three different movements, through "
          "FedAvg (and the row-wise masked average). The row converges to a blend that is right for none of "
          "them; per-seed results are also far less stable (cologne3 delay 25.7–99.1 s vs. 19.7–23.0 s).",
          kind="fail", fs=12, align="left", dashed=True)
    tst = d.box(60, 595, 800, 80,
                "<b>At the unseen grid4x4:</b> Q[1] = W<sub>1</sub>·h scores a protected left with the "
                "blended row; rows 5–7 (37.5% of grid4x4's legal actions) were never selected in training at "
                "all. Nothing in W<sub>k</sub>·h links phase k's movements σ<sub>j</sub>(k) to anything seen in "
                "training.", kind="fail", fs=12, align="left")
    d.box(60, 690, 800, 95,
          "<b>Zero-shot on grid4x4</b> (rescofull, 3 s yellow, 6 seeds): <b>19.5%</b> of trips completed, "
          "final reward −8965.09. The diagnosis is fixed by the control experiment (diagram 08): the "
          "failure persists when no row is untrained, so the <b>meaning conflict</b> is the binding "
          "cause.", kind="fail", fs=12, align="left", stroke=RED)

    # phase-relational half
    d.panel(910, 290, 860, 520, "★ Phase-relational head: one shared scorer, phases described by φ",
            kind="novel")
    phis = []
    for j, (x, lab) in enumerate(((930, "φ: left-turn lanes<br>(arterial4x4, k=1)"),
                                  (1140, "φ: left/U-turn lanes<br>(cologne3, k=1)"),
                                  (1350, "φ: through lanes<br>(ingolstadt7, k=1)"),
                                  (1560, "φ: left-turn lanes<br>(grid4x4, k=1 … or any k)"))):
        phis.append(d.box(x, 340, 195, 56, lab, kind="obs", fs=11,
                          sw=2.5 if j == 3 else 1.3, stroke="#000000" if j == 3 else None))
    fpsi = d.box(1110, 440, 480, 70, "<b>f<sub>ψ</sub>([h ‖ φ])</b><br>one function, the same ψ for "
                 "every phase of every city", kind="novel", fs=14)
    for p_ in phis:
        d.edge(p_, fpsi, exit=(0.5, 1), entry=(0.5, 0), color="#009E73")
    d.box(930, 525, 820, 160,
          "• The descriptor comes from the <b>local</b> signal program (diagram 02), so a phase does not need "
          "a particular output position to be scored correctly; renumbering moves the row, not the meaning."
          "<br>• Every city trains the <b>same</b> parameters ψ, whatever its phase count (2 to 8): a 3-phase "
          "ingolstadt7 signal updates exactly the parameters an 8-phase grid4x4 signal uses.<br>"
          "• The test network's protected left is scored by the function that learned left-turn phases on "
          "arterial4x4 and cologne3, because its φ<sub>7–9</sub> (turn mix) and φ<sub>0–3</sub> (traffic) look like theirs."
          "<br>• Caveat: φ<sub>7–9</sub> are lane-level flags; a shared lane contributes all its directions "
          "(diagram 03).", kind="novel", fs=12, align="left", valign="top", sw=1.5)
    d.box(930, 700, 820, 85,
          "<b>Zero-shot on grid4x4</b> (same roster and seeds): <b>98.9%</b> completed (max pressure 99.2%), "
          "final reward −0.16 vs. max pressure −0.380; |Δ|/SE vs. indexed 23.63 (best) / 30.93 (final), 6/6 "
          "seeds. Waiting time 18.8 s vs. max pressure 22.8 s (6/6); delay tied, 41.4 vs. 40.2 s.",
          kind="novel", fs=12, align="left", sw=1.5)

    # scope
    d.box(30, 830, 1740, 150,
          "<b>What this does and does not address</b><br>"
          "<b>Addressed:</b> the phase-semantic mismatch, i.e. that output position k is tied to an arbitrary, "
          "network-specific phase numbering. The descriptor replaces position with measured content, and the "
          "parameter count stops depending on A, which also removes untrained rows.<br>"
          "<b>Not addressed by the head:</b> other differences between cities still reach the shared trunk "
          "unchanged: demand level, network size and neighbourhood structure, lane counts beyond the top 16, "
          "downstream-lane coverage of the modelled area. Evidence that these still matter: on ingolstadt21 "
          "(21 signals, larger than any training network) the head completes 77.6% vs. max pressure 89.0%; on "
          "cologne1 max pressure has lower delay (20.9 vs. 26.2 s). Training-topology diversity did not help "
          "(§108b). The phase number also still enters the state as the scalar current_phase/16.<br>"
          "<b>Training / test configuration of the headline result:</b> train arterial4x4 + cologne3 + ingolstadt7 "
          "(environments_rescofull, RESCO route files and windows), 5 rounds × 2 local episodes, FedAvg weighted "
          "by sample count, seeds 3, 7, 11, 17, 21, 25; test grid4x4, never trained on, 8 phases (more than any "
          "training network), true holdout via --pad_to_true_holdout (A<sub>max</sub> = 8).",
          kind="white", fs=12, align="left", valign="top", stroke="#333333")
    d.save(os.path.join(OUT, "06_cross_city_phase_semantics.drawio"))


DIAGRAMS["06"] = d06


# --------------------------------------------------------------------------
# D07  Masked-head aggregation (supporting engineering)
# --------------------------------------------------------------------------
TRAINED = "#F6B26B"
STALE = "#E0E0E0"


def _head_matrix(d, x, y, n_trained, title, cw=150, rh=26, labels=None):
    d.text(x, y - 24, cw + 60, 22, title, fs=12, bold=True, align="center")
    for r in range(8):
        tr = r < n_trained
        lab = labels[r] if labels else (f"W<sub>{r}</sub>  trained" if tr else f"W<sub>{r}</sub>  stale copy")
        fill = labels and None
        d.box(x, y + r * rh, cw, rh, lab, kind="white", fill=(TRAINED if tr else STALE) if not labels else fill,
              fs=10, rounded=False, sw=0.7, spacing=1)


def d07():
    d = Diagram("07 Masked-head aggregation", 1800, 960)
    d.title("◆ Supporting engineering: masked-head aggregation for the indexed head",
            "federated/aggregation.py: aggregate_round (49) → masked_head_weighted_average (77) → "
            "_masked_average_one_head. Used <b>only</b> by the indexed arm; the phase-relational and FRAP arms "
            "set supports_masked_head = False (parallel_server.py:505) and use plain weighted_average.")

    # ---------------- problem
    d.panel(30, 100, 870, 470, "The problem it addresses: dilution of rows a city did not train", kind="fail")
    d.text(50, 140, 830, 40, "In DQN only the taken action's row gets a gradient (loss on q.gather(1, a)). After a round of local "
           "training on the main roster (A<sub>max</sub> = 8):", fs=12)
    for x, n, nm in ((60, 5, "arterial4x4 (5 phases)"), (330, 4, "cologne3 (≤ 4)"), (600, 3, "ingolstadt7 (≤ 3)")):
        _head_matrix(d, x, 220, n, nm, cw=210)
    d.box(60, 440, 820, 115,
          "<b>Plain FedAvg</b> averages every row with ω<sub>c</sub> = n<sub>c</sub>/Σn: row 4 becomes "
          "ω<sub>art</sub>·W<sub>4</sub><sup>new</sup> + (1 − ω<sub>art</sub>)·W<sub>4</sub><sup>stale copies</sup>, "
          "i.e. arterial4x4's update is cut by the factor ω<sub>art</sub> (up to N-fold for N cities). "
          "Rows 5–7 are trained by nobody, yet still drift with each client's local copy. These are exactly "
          "the rows an 8-phase test network relies on.", kind="fail", fs=12, align="left")

    # ---------------- algorithm
    d.panel(930, 100, 840, 470, "◆ The fix: aggregate the Q-head row by row", kind="support")
    d.box(950, 140, 800, 70,
          "<b>Step 1.</b> agg = weighted_average(all parameters, ω<sub>c</sub>) — encoders, attention, trunk: "
          "ordinary sample-weighted FedAvg (FedAvgStrategy: ω<sub>c</sub> ∝ n<sub>c</sub>)",
          kind="support", fs=12, align="left")
    d.box(950, 225, 800, 130,
          "$$\\text{for each row } r:\\quad \\omega_{c,r} = \\text{count}_c(r)\\cdot\\omega_c ,\\qquad "
          "W_r \\leftarrow \\begin{cases} \\dfrac{\\sum_c \\omega_{c,r}\\, W_r^{(c)}}{\\sum_c \\omega_{c,r}} & "
          "\\sum_c \\omega_{c,r} > 0 \\\\[4pt] W_r^{\\text{prev global}} & \\text{otherwise}\\end{cases}$$"
          "(same for the bias b<sub>r</sub>; keys from head_key_names → head.4.weight / head.4.bias)",
          kind="white", fs=12, stroke="#5C8A2E")
    d.box(950, 370, 800, 70,
          "<b>count<sub>c</sub>(r)</b>: how often city c took action r this round, returned by "
          "DQNAgent.train and sent back by the worker with the state dict (action_counts).",
          kind="support", fs=12, align="left")
    d.text(950, 452, 800, 20, "<b>Result on the example</b>", fs=12)
    res = ["W<sub>0</sub>: art + col + ing", "W<sub>1</sub>: art + col + ing", "W<sub>2</sub>: art + col + ing",
           "W<sub>3</sub>: art + col", "W<sub>4</sub>: arterial4x4 only, undiluted",
           "W<sub>5</sub>: previous global, unchanged", "W<sub>6</sub>: previous global, unchanged",
           "W<sub>7</sub>: previous global, unchanged"]
    for r, lab in enumerate(res):
        col = r % 4
        row = r // 4
        d.box(950 + col * 200, 476 + row * 40, 196, 36, lab, kind="white",
              fill="#D9EAD3" if r < 5 else STALE, fs=10, rounded=False, sw=0.7)

    # ---------------- two mechanisms
    d.panel(30, 600, 1740, 340, "Two failure mechanisms, and which one this fixes", kind="std")
    d.box(60, 645, 830, 135,
          "<b>Mechanism 1 — untrained / diluted rows</b> (§95b)<br>A row's update is averaged with stale copies, "
          "or the row is never trained at all.<br><br><font color='#1B7F3B'><b>✓ fixed by masked-head "
          "aggregation</b></font> (dilution) and by padding the head to the test width "
          "(maybe_pad_action_dim_to_true_holdout).<br><font color='#1B7F3B'><b>✓ removed by construction</b></font> "
          "in the phase-relational head: no rows exist.", kind="support", fs=12, align="left", valign="top")
    d.box(910, 645, 840, 135,
          "<b>Mechanism 2 — conflicting index semantics</b> (§95c)<br>Row W<sub>1</sub> is a left turn in "
          "arterial4x4, a left + U-turn phase in cologne3 and mostly through traffic in ingolstadt7.<br><br>"
          "<font color='#B00020'><b>✗ not fixed by masked-head aggregation</b></font>: it still averages "
          "three meanings into W<sub>1</sub>, only with better weights.<br><font color='#1B7F3B'><b>✓ removed "
          "by the phase-relational head</b></font>: Q[k] is computed from φ(k), not from a row k.",
          kind="novel", fs=12, align="left", valign="top", sw=1.5)
    d.box(60, 800, 1690, 120,
          "<b>Why it matters to the paper's argument.</b> With masked-head aggregation on and the head padded "
          "to 8, the indexed head still gridlocks on the unseen grid4x4. The control experiment (diagram 08) "
          "then removes untrained rows entirely, using a 4-phase test network, and the indexed head still "
          "fails (−9028.88 vs. −9296.84). So Mechanism 1 is real hygiene but not the cause; Mechanism 2 is. "
          "Masked-head aggregation is engineering that keeps the indexed baseline fair, not a contribution. "
          "It can be disabled for ablation with --disable_head_fix.", kind="white", fs=12, align="left",
          stroke="#333333")
    d.save(os.path.join(OUT, "07_masked_head_aggregation.drawio"))


DIAGRAMS["07"] = d07


# --------------------------------------------------------------------------
# D08  The control experiment
# --------------------------------------------------------------------------

def d08():
    d = Diagram("08 Control experiment", 1800, 1010)
    d.title("Control experiment: untrained rows or index semantics?",
            "Paper §VI-A (tab:control), fidings §98. No new code: a different evaluation roster "
            "(environments_ctrl_norows, selected with --base_dir). Indexed head, 6 seeds (3, 7, 11, 17, 21, 25), "
            "5 rounds, 2 s yellow: an internal comparison, not set against published numbers.")

    # coverage grid
    d.panel(30, 100, 1000, 340, "Which head rows each network can select (rows = action indices)", kind="sim")
    cw, rh, gx, gy = 70, 34, 270, 175
    for r in range(8):
        d.text(gx + r * cw, gy - 26, cw, 20, f"row {r}", fs=11, align="center", bold=True)
    nets = [("arterial4x4 (train)", 5, "train"), ("cologne3 (train)", 4, "train"),
            ("ingolstadt7 (train)", 3, "train"), ("grid4x4 (test A)", 8, "testA"),
            ("4-phase 3x3 grid (test B)", 4, "testB")]
    for i, (nm, n, kd) in enumerate(nets):
        y = gy + i * rh + (14 if i >= 3 else 0)
        d.text(50, y + 6, 215, 22, nm, fs=12, bold=kd != "train")
        for r in range(8):
            if r < n:
                fill = "#9FC5E8" if kd == "train" else ("#F4B6B6" if r >= 5 else "#B6D7A8")
                lab = "trained" if kd == "train" else ("UNTRAINED" if r >= 5 else "used")
            else:
                fill, lab = "#FFFFFF", ""
            d.box(gx + r * cw, y, cw, rh, lab, kind="white", fill=fill, fs=9, rounded=False, sw=0.7, spacing=0)
    d.text(50, gy + 5 * rh + 24, 960, 60,
           "Phase counts are each city's maximum (cologne3 3–4, ingolstadt7 2–3 across its signals). "
           "Test A: rows 5–7 (37.5% of grid4x4's legal actions) are never selected in training. "
           "Test B: every row it can select is trained (rows 0–2 by all three networks, row 3 by arterial4x4 "
           "and cologne3); on this roster the head is 5 wide, so rows 5–7 do not exist.", fs=11, color="#333333")

    # hypotheses
    d.panel(1060, 100, 710, 340, "Predictions for the indexed head", kind="std")
    hdr = [("", 230), ("Test A: grid4x4<br>8 phases", 230), ("Test B: 4-phase grid<br>no untrained rows", 230)]
    xx = 1070
    for h, w in hdr:
        d.box(xx, 145, w, 50, f"<b>{h}</b>", kind="white", fill="#EAEAEA", fs=11, rounded=False, sw=0.8)
        xx += w
    rows = [("<b>H1: untrained rows</b> cause the failure", "fails", "<b>works</b>"),
            ("<b>H2: index semantics</b> cause the failure", "fails", "<b>fails</b>"),
            ("<b>Observed</b> (6 seeds)", "fails: −9296.84", "<b>fails: −9028.88</b>")]
    for i, (a, b, c) in enumerate(rows):
        y = 195 + i * 68
        xx = 1070
        for j, (v, (h, w)) in enumerate(zip((a, b, c), hdr)):
            fill = None
            if i == 2:
                fill = "#F4CCCC" if j > 0 else "#EAEAEA"
            elif j == 2:
                fill = "#FDECEA" if i == 0 else "#E8F3E8"
            d.box(xx, y, w, 68, v, kind="white", fill=fill, fs=12, rounded=False, sw=0.8,
                  align="left" if j == 0 else "center")
            xx += w
    d.text(1070, 405, 690, 30,
           "Only test B separates H1 from H2, and the indexed head does not recover.", fs=12, bold=True, color=RED)

    # outcome
    d.panel(30, 455, 1740, 360, "Outcome (best-round reward on the test network; closer to zero is better)",
            kind="fail")
    res = [("Indexed, test A: grid4x4 (rows 5–7 untrained)", -9296.84, "fail"),
           ("Indexed, test B: 4-phase grid (no untrained rows)", -9028.88, "fail"),
           ("Fixed time, test B", -8157.96, "std"),
           ("Max pressure, test B", -2.225, "sim"),
           ("Phase-relational, test B", -1.41, "novel")]
    import math
    bx, by, bw = 470, 505, 1060
    for i, (nm, v, kd) in enumerate(res):
        y = by + i * 52
        d.text(50, y + 8, 415, 24, nm, fs=12, bold=kd == "novel", align="right")
        L = (math.log10(abs(v)) + 1) / 5.0 * bw   # log10 scale from 0.1 to 10^4
        d.box(bx, y, max(L, 4), 36, "", kind=kd, rounded=False, sw=1.5 if kd == "novel" else 1)
        d.text(bx + L + 8, y + 7, 160, 24, (f"{v:.3f}" if abs(v) < 3 and v != -1.41 else f"{v:.2f}").replace("-", "−"), fs=12, bold=True)
    for e, lab in enumerate(["0.1", "1", "10", "100", "1,000", "10,000"]):
        x = bx + e * bw / 5
        d.line(x, by + 262, x, by + 270, arrow=False, color="#666666")
        d.text(x - 30, by + 270, 60, 18, lab, fs=10, align="center", color="#555555")
    d.text(bx, by + 286, 800, 20, "|reward|, log scale (cost on the test network)", fs=10, color="#555555")
    d.text(1330, by + 225, 420, 60, "Indexed: A vs. B within seed noise.<br>Phase-relational: all 6 seeds better than "
           "max pressure (−1.26 … −1.61).", fs=11, color="#333333")

    d.box(30, 835, 1740, 155,
          "<b>Reading.</b> On test B the indexed head has a fully trained read-out for every action it can take, and "
          "it still gridlocks, losing even to fixed time. Removing the untrained-row defect changed essentially "
          "nothing (−9028.88 vs. −9296.84). The remaining explanation is the one the phase-relational head was "
          "built for: row k is trained on contradictory movements across cities, so even a well-trained row "
          "carries no transferable meaning (diagram 06). The phase-relational head, on the same test B, "
          "beats max pressure on 6/6 seeds; |Δ|/SE vs. indexed = 25.79 (best round), 24.29 (final), 6/6 seeds.<br>"
          "<b>Consequence.</b> Fixes aimed at untrained rows (wider heads, training networks with more phases, "
          "masked-head aggregation) cannot repair the indexed head; earlier null interventions measured on it "
          "were floor effects (paper §VII-A).<br><b>Scope.</b> Training roster: environments/city_1, city_4, city_6 "
          "(arterial4x4, cologne3, ingolstadt7, 2 s yellow); test B = sumo_rl/nets/3x3grid/3x3Grid2lanes.net.xml, "
          "9 signals, 3500 vehicles, demand calibrated off ceiling and floor. Paper wording \"trained by every "
          "training network\" is slightly strong for row 3, which ingolstadt7 (≤ 3 phases) never selects; no row "
          "is untrained, which is what the test needs.",
          kind="white", fs=12, align="left", valign="top", stroke="#333333")
    d.save(os.path.join(OUT, "08_control_experiment.drawio"))


DIAGRAMS["08"] = d08


# --------------------------------------------------------------------------
# D09  FRAP vs phase-relational
# --------------------------------------------------------------------------

def d09():
    d = Diagram("09 FRAP vs phase-relational", 1800, 1210)
    d.title("Phase-relational read-out vs. FRAP: parity without hand-written configuration",
            "FRAP port: agents/frap_head.py (FRAPHead, build_competition_mask asserted equal to RESCO's "
            "build_comp_mask), environments/movement_pressure.py, configs/resco_frap/phase_pairs.json; "
            "flag --frap_head. Phase-relational: diagrams 02–04.")

    # ---------- PR column
    d.panel(30, 100, 820, 700, "★ Phase-relational (ours)", kind="novel")
    a1 = d.box(60, 145, 760, 70, "<b>Input: the network's own signal program</b> (.net.xml via sumo-rl) "
               "+ TraCI link tables. Nothing written per intersection.", kind="sim", fs=12)
    a2 = d.box(60, 245, 760, 90, "<b>PhaseFeatureExtractor</b> (automatic)<br>green_phases[k] → green links → "
               "lanes → φ(k) ∈ ℝ<sup>10</sup>: pressure, queue, wait, occupancy, size, timing, turn mix",
               kind="novel", fs=12)
    a3 = d.box(60, 365, 360, 110, "<b>State</b>: shared trunk h<sub>θ</sub>: own lanes (117) + "
               "neighbour attention (K = 8) → h ∈ ℝ<sup>128</sup>", kind="net", fs=12)
    a4 = d.box(460, 365, 360, 110, "<b>Phase representation</b>: φ(k) — measured traffic "
               "and movement content of the phase, any number of phases", kind="obs", fs=12)
    a5 = d.box(60, 505, 760, 110, "<b>f<sub>ψ</sub></b>: MLP 138 → 128 → 128 → 1, the same ψ for every phase<br>"
               "Q[k] = f<sub>ψ</sub>([h ‖ φ(k)]), each phase scored independently given h (34,433 params)",
               kind="novel", fs=12)
    a6 = d.box(60, 645, 760, 60, "Q (B, A) → _mask_q → argmax → green_phases[k*]", kind="net", fs=12)
    d.edge(a1, a2); d.edge(a2, a4, exit=(0.75, 1), entry=(0.5, 0)); d.edge(a3, a5, exit=(0.5, 1), entry=(0.25, 0))
    d.edge(a4, a5, exit=(0.5, 1), entry=(0.75, 0)); d.edge(a5, a6)
    d.box(60, 725, 760, 60, "<font color='#1B7F3B'><b>Unseen, unconfigured signal:</b></font> works "
          "(cologne1, cologne8, ingolstadt21, synthetic grids evaluated zero-shot)", kind="white", fs=12,
          stroke="#1B7F3B")

    # ---------- FRAP column
    d.panel(880, 100, 890, 700, "FRAP / MPLight read-out (baseline, ported from RESCO)", kind="frap")
    b1 = d.box(910, 145, 830, 90,
               "<b>Input: hand-authored RESCO tables per scenario and signal</b> (phase_pairs.json)<br>"
               "lane_sets: 12 canonical movements (S-W … E-N) → lanes · act_to_union: local action → phase pair · "
               "union_pairs: 11 movement pairs over the training cities",
               kind="frap", fs=12, sw=2.5, stroke="#3B5BA9", dashed=True)
    b2 = d.box(910, 255, 830, 80,
               "<b>MovementPressureExtractor</b>: per-movement pressure (inbound − downstream queue, from "
               "lane_sets) (12) + current_union_phase. Own/neighbour observations are not used (MPLight state).",
               kind="frap", fs=12)
    b3 = d.box(910, 355, 400, 130,
               "<b>Movement embedding</b><br>phase flag Emb(2,4)+σ, demand Linear(1,4)+σ<br>→ Linear(8,16)+ReLU "
               "→ (B, 12, 16)<br>phase p = sum of its 2 movements → (B, 11, 16)", kind="frap", fs=11)
    b4 = d.box(1340, 355, 400, 130,
               "<b>Pairwise phase competition</b><br>all ordered pairs (i, j≠i): 1×1 conv 32→20<br>× competition "
               "mask (share exactly one movement) Emb(2,4) → 1×1 conv 4→20<br>→ 1×1 conv 20→20 → 20→1, Σ<sub>j</sub>",
               kind="frap", fs=11)
    b5 = d.box(910, 510, 830, 80, "<b>q_union</b> (B, 11) → gather(act_to_union) → Q (B, A); padding slots "
               "finfo.min. 1,369 params, independent of A.", kind="frap", fs=12)
    b6 = d.box(910, 615, 830, 90,
               "<b>Cross-city mechanism</b>: the head is sized to the <b>union</b> of training phase pairs (11); "
               "act_to_union travels in the observation so the network still never sees a city id. All 8 grid4x4 "
               "pairs are in the union (§101), so FRAP is not handicapped on the test network.",
               kind="frap", fs=11, align="left")
    d.edge(b1, b2); d.edge(b2, b3, exit=(0.25, 1), entry=(0.5, 0)); d.edge(b3, b4); d.edge(b4, b5, exit=(0.5, 1),
                                                                                       entry=(0.75, 0))
    d.edge(b5, b6)
    d.box(910, 725, 830, 60, "<font color='#B00020'><b>Unseen, unconfigured signal:</b></font> cannot be "
          "controlled; MovementPressureExtractor.missing() lists signals without an authored table",
          kind="white", fs=12, stroke=RED)

    # ---------- comparison table
    d.panel(30, 820, 1740, 375, "Side by side, and the evidence", kind="std")
    cols = [("", 300), ("Phase-relational", 560), ("FRAP (as run here)", 560)]
    rows = [
        ("How a phase is represented", "10 measured features φ(k)", "pair of canonical movements (from the table)"),
        ("Where phase information comes from", "simulator's signal program, read automatically",
         "RESCO's hand-written lane_sets / phase pairs / act_to_union"),
        ("Relations between phases", "implicit: all phases scored by one f<sub>ψ</sub> given h",
         "explicit pairwise competition, gated by a conflict mask"),
        ("Per-intersection configuration", "<b>none</b>", "<b>required</b> (given as oracle, incl. the test network)"),
        ("Test reward, 20 rounds, best / final", "<b>−0.082</b> / <b>−0.175</b>", "−0.253 / −1.115"),
    ]
    xx = 50
    for h, w in cols:
        d.box(xx, 860, w, 30, f"<b>{h}</b>", kind="white", fill="#EAEAEA", fs=12, rounded=False, sw=0.8)
        xx += w
    for i, r in enumerate(rows):
        xx = 50
        for j, (v, (h, w)) in enumerate(zip(r, cols)):
            fill = "#FBE3D6" if j == 1 else ("#E8EEF9" if j == 2 else "#F5F5F5")
            d.box(xx, 890 + i * 36, w, 36, v, kind="white", fill=fill, fs=11, rounded=False, sw=0.6,
                  align="left")
            xx += w
    d.box(50, 1080, 1700, 100,
          "<b>Result (paper tab:budget; c1_4_6 roster, 2 s yellow, 20 rounds, 6 seeds, internal comparison).</b> "
          "FRAP also transfers, which independently confirms the central point: what matters is that an output is "
          "addressed by <i>what a phase does</i>, not our particular features. The phase-relational head is better "
          "at the best round on all six seeds (|Δ|/SE = 4.06); at the final round the difference is "
          "<b>not significant</b> (1.71). FRAP loses more from best to final (×3.49 vs. ×2.19) and its final-round "
          "seed spread is 13× larger. Indexed on the same runs: −4992.77 / −6387.32.<br>"
          "<b>Honest claim: parity with FRAP without any hand-written configuration</b>, and better stability — "
          "not \"beats FRAP\". FRAP was given every table, including the unseen test network's. Why phase-relational "
          "is more stable (stability vs. FRAP's downstream-coverage sensitivity, §103b) is open.",
          kind="white", fs=12, align="left", valign="top", stroke="#333333")
    d.save(os.path.join(OUT, "09_frap_vs_phase_relational.drawio"))


DIAGRAMS["09"] = d09


# --------------------------------------------------------------------------
# D10  Complete system architecture
# --------------------------------------------------------------------------

def _worker(d, x, y, w, city, sig, ph, idx):
    d.panel(x, y, w, 560, f"Worker process {idx}: {city}", kind="std", fs=14)
    d.text(x + 15, y + 34, w - 30, 20, f"{sig} signals · up to {ph} phases · persistent across rounds", fs=11,
           color="#555555")
    s1 = d.box(x + 15, y + 60, w - 30, 55, "<b>SUMO (libsumo)</b>: own .net.xml + RESCO route file / "
               "window · Δt 5 s · yellow 3 s", kind="sim", fs=11)
    s2 = d.box(x + 15, y + 130, w - 30, 120,
               "<b>MultiAgentFederatedWrapper</b> (build_federated_env)<br>own_obs (117): top-16 lanes<br>"
               "nbr (8×3), mask, hop: K-hop road graph<br>action_mask: ActionSpaceInspector<br>"
               "<font color='#D55E00'><b>★ phase_feats (A×10): PhaseFeatureExtractor</b></font>",
               kind="obs", fs=11, align="left")
    s3 = d.box(x + 15, y + 265, w - 30, 50, "ActionMaskPadder → A<sub>max</sub> = 8 · CommDropoutWrapper "
               "(p_link .1, p_isolate .05, p_hop .1)", kind="std", fs=10)
    s4 = d.box(x + 15, y + 330, w - 30, 120,
               "<b>DQNAgent</b> (local copy θ<sub>c</sub>)<br><font color='#D55E00'><b>★ forward_phase</b></font>: "
               "trunk h + shared f<sub>ψ</sub><br>θ′<sub>c</sub>, replay 50k, Adam, ε counter<br>"
               "all signals of the city act with the same network each tick", kind="net", fs=11, align="left")
    s5 = d.box(x + 15, y + 465, w - 30, 80,
               "train E = 2 episodes (3600 s each): act_batch → env.step → replay → optimize (Double DQN, "
               "Huber, Polyak)", kind="net", fs=10)
    d.edge(s1, s2); d.edge(s2, s3); d.edge(s3, s4); d.edge(s4, s5)
    d.edge(s5, s1, exit=(1, 0.5), entry=(1, 0.5), points=[(x + w - 4, y + 505), (x + w - 4, y + 88)],
           dashed=True, color="#0072B2", label="", fs=10)
    return s4


def d10():
    d = Diagram("10 System architecture", 1900, 1210)
    d.title("Complete system: federated phase-relational traffic signal control",
            "Main configuration (paper §VI-B, tab:zeroshot rescofull row): --parallel --phase_relational --base_dir "
            "environments_rescofull --pad_to_true_holdout, FedAvg, 5 rounds × 2 local episodes, lr 3·10<sup>−4</sup>, "
            "6 seeds. ★ = novel; everything else is standard or supporting engineering.")

    # server
    d.panel(30, 100, 1380, 290, "Server: ParallelFederatedServer.run (federated/parallel_server.py:662), one "
            "round = steps ①–⑥", kind="fed")
    g = d.box(50, 145, 400, 120,
              "<b>Global model θ</b> (NeighborAttentionQNetwork)<br>trunk 165,120 + <font color='#D55E00'><b>★ "
              "f<sub>ψ</sub> 34,433</b></font> = 199,553 params<br><b>the only thing shared between cities</b>",
              kind="fed", fs=12, sw=2)
    steps = [
        ("① broadcast θ", "same θ to every worker (also loaded into θ′)"),
        ("② local training", "each city, in parallel, E = 2 episodes"),
        ("③ collect", "(θ<sub>c</sub>, n<sub>c</sub>, action_counts)"),
        ("④ FedAvg", "θ ← Σ n<sub>c</sub> θ<sub>c</sub> / Σ n<sub>c</sub>  (plain weighted_average; "
                     "row-masked only for the indexed arm)"),
        ("⑤ evaluate", "global θ on the unseen test network"),
        ("⑥ checkpoint", "global_fed.pth, federated_history.json"),
    ]
    for i, (a, b) in enumerate(steps):
        cx = 480 + (i % 3) * 305
        cy = 145 + (i // 3) * 115
        d.box(cx, cy, 290, 100, f"<b>{a}</b><br>{b}", kind="fed", fs=11)
    d.text(50, 285, 400, 90, "Rounds R = 5 (headline). Strategy: FedAvgStrategy, weights ∝ sample "
           "count n<sub>c</sub>. Other strategies exist (ema_*, clustered_fedavg, …); all were null and are not "
           "used.", fs=11, color="#444444")

    # workers
    cities = [("arterial4x4 (city_1)", 16, 5), ("cologne3 (city_4)", 3, 4), ("ingolstadt7 (city_6)", 7, 3)]
    ag = []
    for i, (c, sg, ph) in enumerate(cities):
        ag.append(_worker(d, 30 + i * 465, 440, 445, c, sg, ph, i + 1))
    for i, a in enumerate(ag):
        xw = 30 + i * 465
        d.line(xw + 150, 390, xw + 150, 438, color="#8E4A86", sw=2, label="θ ↓", fs=11)
        d.line(xw + 300, 438, xw + 300, 390, color="#8E4A86", sw=2, label="θ<sub>c</sub>, n<sub>c</sub> ↑", fs=11)

    # evaluator
    d.panel(1430, 100, 440, 900, "Holdout evaluation (never trained on)", kind="sim")
    e1 = d.box(1450, 145, 400, 90, "<b>grid4x4</b> (city_5_holdout)<br>16 signals · 8 phases (more than any "
               "training city) · RESCO window, 3 s yellow", kind="sim", fs=12, sw=2, stroke="#000000")
    e2 = d.box(1450, 250, 400, 120, "<b>HoldoutEvaluator.evaluate</b> (evaluator.py:401)<br>same wrappers "
               "(padder, comm dropout); greedy, ε = 0, 5 episodes; reward, waiting, stopped, arrived, action "
               "histogram, Q-gap", kind="std", fs=11)
    e3 = d.box(1450, 385, 400, 75, "Rule-based references on the same evaluator: <b>max_pressure</b>, "
               "<b>fixed_time</b>", kind="std", fs=11)
    e4 = d.box(1450, 475, 400, 100, "After training: <b>eval_paper_metrics.py</b> → delay, trip time, waiting, "
               "queue and <b>completion</b> (always reported beside delay)", kind="std", fs=11)
    e5 = d.box(1450, 590, 400, 120, "<b>True holdout guaranteed</b> by --pad_to_true_holdout (head width 5 → 8); "
               "otherwise make_holdout_evaluator silently falls back to a training city (§25).", kind="support",
               fs=11)
    e6 = d.box(1450, 725, 400, 150, "<b>Also evaluated zero-shot</b> with the same checkpoints: cologne1, "
               "cologne8, ingolstadt21 (RESCO, unseen), four synthetic irregular grids, grid4x4 at 3× demand, a "
               "4-phase 3×3 grid (control). Fine-tuning and Braun 2026 comparison are separate scripts "
               "(diagnostics/, baselines/braun/).", kind="white", fs=11, align="left", stroke="#999999")
    d.edge(e1, e2); d.edge(e2, e3); d.edge(e3, e4)
    d.line(1410, 245, 1448, 290, color="#8E4A86", sw=2, label="⑤ θ", fs=11)

    # bottom: shared vs city-specific + per-intersection loop
    d.box(30, 1020, 900, 170,
          "<b>Shared across cities</b> (sent every round): θ = own/neighbour encoders, hop embedding, "
          "attention, fusion trunk, <font color='#D55E00'><b>★ phase scorer ψ</b></font>.<br><br>"
          "<b>City-specific, never leaves the worker</b>: the SUMO network and routes, the signal programs, the "
          "neighbour graph, action masks, <font color='#D55E00'><b>★ the phase descriptors φ</b></font> (computed "
          "locally from the local program), replay buffer, Adam state, target network θ′, ε counter, RNG seeds "
          "(seed + city index).<br><br>The network never receives a city or intersection identifier: every "
          "topology difference enters through masks and through φ.",
          kind="white", fs=12, align="left", valign="top", stroke="#8E4A86")
    d.text(950, 1020, 920, 22, "<b>Per intersection, every 5 s (inside step ② and ⑤)</b>", fs=13)
    chain = [("o<sub>i</sub>: own, nbr,<br>mask, hop", "obs"), ("h<sub>θ</sub>(o<sub>i</sub>)<br>(128)", "net"),
             ("φ<sub>i</sub>(k), k&lt;A<br>(8×10)", "novel"), ("f<sub>ψ</sub>([h‖φ<sub>i</sub>(k)])<br>Q (8)", "novel"),
             ("mask, ε-greedy<br>→ k*", "net"), ("SUMO<br>green_phases[k*]", "sim")]
    prev = None
    for j, (lab, kd) in enumerate(chain):
        b = d.box(950 + j * 153, 1055, 138, 70, lab, kind=kd, fs=11, sw=1.8 if kd == "novel" else None)
        if prev:
            d.edge(prev, b)
        prev = b
    d.box(950, 1140, 920, 50,
          "<b>Novel:</b> PhaseFeatureExtractor + phase scorer f<sub>ψ</sub>. Trunk, federated loop, Double DQN, "
          "evaluator: standard, identical in all arms.", kind="novel", fs=12, align="left",
          valign="top", sw=1.5)
    d.save(os.path.join(OUT, "10_system_architecture.drawio"))


DIAGRAMS["10"] = d10


# --------------------------------------------------------------------------
# D11  Experimental evidence
# --------------------------------------------------------------------------

def _table(d, x, y, cols, rows, rh=28, fs=11, hl_col=None, hl_rows=()):
    xx = x
    for h, w in cols:
        d.box(xx, y, w, rh, f"<b>{h}</b>", kind="white", fill="#E4E4E4", fs=fs, rounded=False, sw=0.7, spacing=1)
        xx += w
    for i, r in enumerate(rows):
        xx = x
        for j, (v, (h, w)) in enumerate(zip(r, cols)):
            fill = "#FBE3D6" if i in hl_rows else None
            d.box(xx, y + rh * (i + 1), w, rh, v, kind="white", fill=fill, fs=fs, rounded=False, sw=0.5,
                  spacing=1, align="left" if j == 0 else "center")
            xx += w
    return y + rh * (len(rows) + 1)


def d11():
    import math
    d = Diagram("11 Experimental evidence", 1800, 1250)
    d.title("Experimental evidence for the contribution",
            "All numbers from paper/main.tex (tables summary, zeroshot, unseen, indist, budget, braun) and fidings §98. "
            "Learned methods: mean of 6 seeds (3, 7, 11, 17, 21, 25); rule-based controllers are deterministic. "
            "Delay and trip time are averages over <b>arrived</b> vehicles, so completion is always shown beside them.")

    # A: zero-shot bars
    d.panel(30, 100, 860, 450, "A. Zero-shot on the unseen grid4x4 — rescofull, 3 s yellow (publishable "
            "setting)", kind="novel")
    d.text(50, 140, 400, 20, "<b>Trips completed (%)</b>", fs=12)
    bars = [("Indexed", 19.5, "fail"), ("Phase-relational", 98.9, "novel"), ("Max pressure", 99.2, "sim")]
    for i, (nm, v, kd) in enumerate(bars):
        y = 168 + i * 44
        d.text(50, y + 6, 140, 22, nm, fs=12, align="right", bold=kd == "novel")
        d.box(200, y, v * 5.2, 32, "", kind=kd, rounded=False)
        d.text(205 + v * 5.2, y + 6, 70, 22, f"{v}%", fs=12, bold=True)
    d.text(50, 305, 400, 20, "<b>Cost on the test network</b> (−reward, final round, log scale)", fs=12)
    bars2 = [("Indexed", 8965.09, "fail"), ("Fixed time", 2.730, "std"), ("Max pressure", 0.380, "sim"),
             ("Phase-relational", 0.16, "novel")]
    for i, (nm, v, kd) in enumerate(bars2):
        y = 333 + i * 40
        d.text(50, y + 5, 140, 22, nm, fs=12, align="right", bold=kd == "novel")
        L = (math.log10(v) + 1.0) / 5.0 * 520
        d.box(200, y, L, 30, "", kind=kd, rounded=False)
        d.text(205 + L, y + 5, 90, 22, (f"{v:.3f}" if v < 10 and v != 0.16 else f"{v:g}"), fs=12, bold=True)
    d.text(50, 495, 820, 50, "Phase-relational vs. indexed |Δ|/SE = 23.63 / 30.93 (best / final), 6/6 seeds; better "
           "than max pressure on every seed. Waiting 18.8 vs. 22.8 s (6/6); delay tied 41.4 vs. 40.2 s.",
           fs=11, color="#333333")

    # B: control
    d.panel(910, 100, 860, 200, "B. Cause of failure — control (2 s yellow, internal)", kind="fail")
    _table(d, 930, 140, [("Test network (indexed head)", 360, ), ("Untrained rows", 200), ("Reward", 260)][:3],
           [("grid4x4, 8 phases", "37.5% of actions", "−9296.84"),
            ("4-phase grid", "none", "−9028.88 (still gridlock)"),
            ("4-phase grid, phase-relational", "none", "−1.41 (max pressure −2.225)")], hl_rows=(2,))

    # C: budget / FRAP
    d.panel(910, 320, 860, 230, "C. Longer training and FRAP — 20 rounds, c1_4_6, 2 s (internal)", kind="frap")
    _table(d, 930, 360, [("Method (test reward)", 300), ("Best", 160), ("Final", 160), ("|Δ|/SE vs. ours", 200)],
           [("Indexed", "−4992.77", "−6387.32", "5.57 / 13.32"),
            ("FRAP (oracle tables)", "−0.253", "−1.115", "4.06 / 1.71 (n.s.)"),
            ("Phase-relational", "−0.082", "−0.175", "—")], hl_rows=(2,))
    d.text(930, 478, 820, 60, "Budget objection rejected: the indexed gap stays four orders of magnitude at 20 rounds. "
           "FRAP parity at the final round; better best round 6/6.", fs=11, color="#333333")

    # D: unseen networks
    d.panel(30, 570, 1740, 240, "D. Other unseen RESCO networks, zero-shot — delay (s) / completion (%), 3 s yellow "
            "(internal: no published counterpart)", kind="std")
    _table(d, 50, 610, [("Method", 340), ("cologne1", 300), ("cologne8", 300), ("ingolstadt21 (21 signals)", 340),
                        ("ours fine-tuned 1 ep.: c1 · c8 · i21", 360)],
           [("Phase-relational, zero-shot", "26.2 / 97.8", "27.5 / 98.2", "130.7 / 77.6", "43.3/93.2 · 28.2/98.2 · 119.2/82.2"),
            ("Indexed, zero-shot", "59.9 / 62.1", "89.6 / 62.4", "200.7 / 38.8", "—"),
            ("Max pressure", "20.9 / 99.1", "27.8 / 98.0", "86.0 / 89.0", "—"),
            ("Fixed time", "38.3 / 99.2", "49.2 / 97.5", "137.1 / 93.8", "—")], hl_rows=(0,))
    d.text(50, 755, 1700, 40, "Transfers on the Cologne networks (ties max pressure on cologne8, waiting 9.5 vs. 14.4 s "
           "6/6). <b>Weakness:</b> ingolstadt21 is below both rule-based controllers; one-episode fine-tuning changes "
           "nothing significantly (all |Δ|/SE ≤ 1.40).", fs=11, color="#333333")

    # E: in-distribution
    d.panel(30, 830, 860, 300, "E. Training networks — rescofull, 3 s (publishable setting)", kind="std")
    _table(d, 50, 870, [("Method", 250), ("cologne3 delay / compl.", 270), ("ingolstadt7 delay / compl.", 270)],
           [("Phase-relational", "21.4 / 91.6%", "35.2 / 95.4%"),
            ("Indexed", "54.0 / 77.6%", "84.7 / 80.3%"),
            ("Max pressure", "22.4 / 98.6%", "26.6 / 88.5%"),
            ("Fixed time", "34.6 / 98.4%", "92.2 / 93.5%"),
            ("IPPO / IDQN, published", "22.13 / 23.99 (no compl.)", "— / 31.19 (no compl.)")], hl_rows=(0,))
    d.text(50, 1045, 820, 80, "Not better than max pressure in-distribution (cologne3: similar delay, fewer trips). "
           "Our ingolstadt7 lacks one green phase that RESCO's copy has (1 of 7 signals), so absolute ingolstadt7 "
           "values are not strictly comparable with published ones.", fs=11, color="#333333")

    # F: Braun
    d.panel(910, 830, 860, 300, "F. Braun 2026 released code — rescofull, 3 s (internal)", kind="std")
    _table(d, 930, 870, [("Network", 200), ("Phase-relational", 300), ("Braun", 300)],
           [("grid4x4 (unseen)", "41.4 s / 98.8%", "294.1 s / 94.5%"),
            ("cologne3", "21.4 s / 91.2%", "86.6 s / 96.9%"),
            ("ingolstadt7", "35.3 s / 95.4%", "84.9 s / 95.5%")], hl_rows=())
    d.text(930, 990, 820, 120, "Lower delay on all three; on cologne3 Braun completes more trips. Braun synthesises "
           "its own phase sets (a different, usually larger action space) and used 85× the simulated time; "
           "his synthesised-phase arm is not RESCO-comparable.", fs=11, color="#333333")

    # G: claims
    d.box(30, 1150, 1740, 85,
          "<b>What the evidence supports.</b> ✓ The action representation is the binding constraint on cross-topology "
          "transfer (B, plus A at 6 seeds × 5 configurations). ✓ Phase-relational beats the indexed head everywhere, "
          "by about four orders of magnitude in reward zero-shot. ✓ Zero-shot it beats max pressure on waiting time and "
          "ties it on delay on grid4x4 — always name the metric. ✓ Parity with FRAP without per-intersection "
          "configuration (C).<br><b>Not supported:</b> ✗ better than max pressure in-distribution (E); ✗ state of the "
          "art; ✗ a novel architecture family (FRAP 2019, AttendLight 2020) or novel zero-shot / federated TSC; "
          "✗ strong transfer to much larger networks (ingolstadt21, D).",
          kind="white", fs=12, align="left", valign="top", stroke="#333333")
    d.save(os.path.join(OUT, "11_experimental_evidence.drawio"))


DIAGRAMS["11"] = d11


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    want = sys.argv[1:] or sorted(DIAGRAMS)
    for k in want:
        DIAGRAMS[k]()
        print("built", k)
