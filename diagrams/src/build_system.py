"""Clean system diagrams (boxes and arrows, minimal text).

    python diagrams/src/build_system.py      -> diagrams/system/drawio/*.drawio
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from dio import Diagram, NOVEL  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "system", "drawio")
FS = 15
PURPLE = "#8E4A86"


def s1():
    d = Diagram("S1 Federated system", 1400, 710, math=False)
    d.text(60, 20, 1280, 36, "Federated training system", fs=26, bold=True)

    d.panel(60, 80, 1280, 160, "Federated server", kind="fed", fs=17)
    fa = d.box(250, 130, 260, 80, "<b>FedAvg</b><br>weighted by samples", kind="fed", fs=FS)
    g = d.box(580, 125, 240, 90, "<b>Global model θ</b><br>one shared network", kind="net", fs=FS)
    ev = d.box(890, 130, 260, 80, "<b>Evaluate</b> + save<br>checkpoint", kind="fed", fs=FS)
    d.edge(fa, g, sw=2)
    d.edge(g, ev, sw=2)

    cities = [("arterial4x4", "16 signals · 5 phases", "std", False),
              ("cologne3", "3 signals · 3–4 phases", "std", False),
              ("ingolstadt7", "7 signals · 2–3 phases", "std", False),
              ("grid4x4 (unseen test)", "16 signals · 8 phases", "sim", True)]
    w, y0 = 290, 340
    for i, (name, sub, kind, test) in enumerate(cities):
        x = 60 + i * (w + 40)
        cx = x + w / 2
        d.panel(x, y0, w, 300, name, kind=kind, fs=16, dashed=test, sw=2 if test else None)
        d.text(x + 10, y0 + 34, w - 20, 20, sub, fs=13, color="#555555", align="center")
        sumo = d.box(x + 20, y0 + 62, w - 40, 62, "<b>SUMO</b> simulator<br>city road network",
                     kind="sim", fs=FS)
        if not test:
            ag = d.box(x + 20, y0 + 190, 150, 80, "<b>DQN agent</b><br>local copy θ<sub>c</sub>",
                       kind="net", fs=FS)
            rb = d.box(x + 185, y0 + 190, w - 205, 80, "Replay<br>buffer", kind="std", fs=14)
            d.edge(sumo, ag, label="state, reward", exit=(0.25, 1), entry=(0.3, 0), fs=12)
            d.edge(ag, sumo, label="phase", exit=(0.75, 0), entry=(0.55, 1), fs=12)
            d.edge(ag, rb, start_arrow=True)
            d.line(cx - 40, 240, cx - 40, y0, color=PURPLE, sw=2.2, label="θ", fs=14)
            d.line(cx + 40, y0, cx + 40, 240, color=PURPLE, sw=2.2, label="θ<sub>c</sub>", fs=14)
        else:
            ag = d.box(x + 20, y0 + 190, w - 40, 80,
                       "<b>Global model θ</b><br>greedy, no training", kind="net", fs=FS)
            d.edge(sumo, ag, label="state", exit=(0.3, 1), entry=(0.3, 0), fs=12)
            d.edge(ag, sumo, label="phase", exit=(0.7, 0), entry=(0.7, 1), fs=12)
            d.line(cx, 240, cx, y0, color="#0072B2", sw=2.2, dashed=True,
                   label="θ (test only)", fs=13)
    d.text(60, 660, 1280, 30,
           "Only weights travel. Simulators, traffic and replay data never leave a city.",
           fs=14, color="#444444", align="center")
    return d


def s2():
    d = Diagram("S2 Control loop", 1250, 640, math=False)
    d.text(40, 20, 1170, 36, "Control loop of one intersection (every 5 s)", fs=26, bold=True)
    sumo = d.box(40, 250, 200, 170, "<b>SUMO</b><br>intersection", kind="sim", fs=16)
    ob = d.box(330, 200, 250, 80, "<b>Observation builder</b><br>own lanes · neighbours · masks",
               kind="obs", fs=FS)
    px = d.box(330, 400, 250, 80, "<b>★ Phase feature extractor</b><br>one vector per phase",
               kind="novel", fs=FS)
    q = d.box(670, 270, 230, 130, "<b>Q-network</b><br>shared trunk<br>+ <font color='%s'>★ phase scorer</font>" % NOVEL,
              kind="net", fs=FS)
    sel = d.box(990, 290, 210, 90, "<b>Choose phase</b><br>mask + ε-greedy", kind="net", fs=FS)
    rp = d.box(670, 80, 230, 64, "<b>Replay buffer</b><br>(o, a, r, o′)", kind="std", fs=FS)
    up = d.box(990, 80, 210, 64, "<b>Double DQN</b><br>update", kind="net", fs=FS)

    d.edge(sumo, ob, label="lane data", exit=(1, 0.2), entry=(0, 0.5), fs=13, sw=2)
    d.edge(sumo, px, label="signal program", exit=(1, 0.8), entry=(0, 0.5), fs=13, sw=2)
    d.edge(ob, q, label="state o", entry=(0, 0.3), fs=13, sw=2)
    d.edge(px, q, label="φ(k)", entry=(0, 0.7), fs=13, sw=2, color=NOVEL)
    d.edge(q, sel, label="Q(k)", fs=13, sw=2)
    d.edge(sel, sumo, label="phase k*  (yellow, then green)", exit=(0.5, 1), entry=(0.5, 1),
           points=[(1095, 570), (140, 570)], fs=13, sw=2)
    d.edge(sumo, rp, label="reward", exit=(0.5, 0), entry=(0, 0.5), fs=13, dashed=True)
    d.edge(rp, up, dashed=True)
    d.edge(up, q, label="new weights", exit=(0.5, 1), entry=(0.8, 0),
           points=[(1095, 210), (854, 210)], fs=13, dashed=True)
    d.text(40, 590, 1170, 30, "Solid: acting.   Dashed: learning.", fs=13, color="#555555",
           align="center")
    return d


def s3():
    d = Diagram("S3 Q-network", 1460, 640, math=False)
    d.text(40, 20, 1380, 36, "Q-network (same weights at every intersection)", fs=26, bold=True)
    own = d.box(40, 100, 190, 64, "Own intersection<br>117 values", kind="obs", fs=FS)
    nb = d.box(40, 260, 190, 64, "Neighbours<br>8 × 3", kind="obs", fs=FS)
    hop = d.box(40, 360, 190, 50, "Hop distance", kind="obs", fs=FS)
    msk = d.box(40, 440, 190, 50, "Neighbour mask", kind="obs", fs=FS)

    oe = d.box(300, 100, 190, 64, "Own encoder<br>MLP → 128", kind="net", fs=FS)
    ne = d.box(300, 260, 190, 64, "Neighbour encoder<br>MLP → 128", kind="net", fs=FS)
    he = d.box(300, 360, 190, 50, "Hop embedding", kind="net", fs=FS)
    at = d.box(560, 230, 200, 130, "<b>Attention</b><br>4 heads<br>query: own<br>keys: neighbours",
               kind="net", fs=FS)
    tr = d.box(830, 95, 200, 74, "Concat (256)<br>→ trunk MLP", kind="net", fs=FS)
    h = d.box(1090, 95, 150, 74, "<b>h</b> (128)<br>state", kind="net", fs=FS)

    d.edge(own, oe, sw=2)
    d.edge(nb, ne, sw=2)
    d.edge(hop, he, sw=2)
    d.edge(oe, at, label="query", exit=(0.5, 1), entry=(0.2, 0), fs=13)
    d.edge(ne, at, entry=(0, 0.4), sw=2)
    d.edge(he, at, entry=(0, 0.75))
    d.edge(msk, at, label="mask", exit=(1, 0.5), entry=(0.5, 1), fs=13, dashed=True)
    d.edge(oe, tr, sw=2)
    d.edge(at, tr, label="context", exit=(1, 0.5), entry=(0.5, 1), fs=13, sw=2)
    d.edge(tr, h, sw=2)

    phi = d.box(1050, 470, 190, 74, "<b>★ Phase features φ</b><br>8 phases × 10", kind="novel", fs=FS)
    cc = d.box(1090, 250, 150, 74, "[h ‖ φ(k)]<br>8 × 138", kind="std", fs=FS)
    sc = d.box(1290, 240, 150, 94, "<b>★ Phase scorer</b><br>one shared MLP", kind="novel", fs=FS)
    qq = d.box(1290, 470, 150, 74, "<b>Q(k)</b><br>one per phase", kind="net", fs=FS)
    d.edge(h, cc, label="copy per phase", fs=13, sw=2)
    d.edge(phi, cc, sw=2, color=NOVEL)
    d.edge(cc, sc, sw=2)
    d.edge(sc, qq, sw=2)
    return d


def s4():
    d = Diagram("S4 Federated round", 980, 760, math=False)
    d.text(40, 20, 900, 36, "One federated round (repeated 5 times)", fs=26, bold=True)
    steps = [("1  Broadcast", "global θ to every city", "fed"),
             ("2  Local training", "2 episodes per city, in parallel", "net"),
             ("3  Upload", "θ<sub>c</sub> + sample count", "fed"),
             ("4  FedAvg", "weighted average → new θ", "fed"),
             ("5  Evaluate", "on unseen grid4x4", "sim"),
             ("6  Save", "checkpoint", "std")]
    cx, cy, r, bw, bh = 490, 410, 270, 240, 80
    ids = []
    for i, (t, s, k) in enumerate(steps):
        a = math.radians(-90 + 60 * i)
        x = cx + r * math.cos(a) * 1.15 - bw / 2
        y = cy + r * math.sin(a) - bh / 2
        ids.append(d.box(round(x), round(y), bw, bh, f"<b>{t}</b><br>{s}", kind=k, fs=FS))
    for i in range(6):
        d.edge(ids[i], ids[(i + 1) % 6], ortho=False, sw=2.2, color=PURPLE)
    d.text(cx - 110, cy - 30, 220, 60, "<b>× 5 rounds</b>", fs=20, align="center",
           valign="middle", color=PURPLE)
    return d


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    names = {"s1": "S1_federated_system", "s2": "S2_control_loop", "s3": "S3_q_network",
             "s4": "S4_federated_round"}
    for fn, nm in names.items():
        globals()[fn]().save(os.path.join(OUT, nm + ".drawio"))
        print("wrote", nm)
