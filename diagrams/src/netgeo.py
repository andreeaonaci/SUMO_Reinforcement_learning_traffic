"""Road-network geometry from SUMO .net.xml files, for drawing real intersections."""
import functools
import math

import numpy as np
import sumolib
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.path import Path

ROAD = "#C9CDD2"
ROAD_EDGE = "#AEB3B9"
JUNC = "#BFC4CA"


@functools.lru_cache(maxsize=None)
def load(net_file):
    return sumolib.net.readNet(net_file, withInternal=True)


def offset_poly(shape, width):
    """Polygon of a polyline buffered by width/2 (miter joins)."""
    p = np.asarray(shape, float)
    if len(p) < 2:
        return None
    left, right = [], []
    for i in range(len(p)):
        if i == 0:
            d = p[1] - p[0]
        elif i == len(p) - 1:
            d = p[-1] - p[-2]
        else:
            d = (p[i + 1] - p[i - 1])
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        left.append(p[i] + n * width / 2)
        right.append(p[i] - n * width / 2)
    return np.vstack([left, right[::-1]])


def draw_roads(ax, net, bbox=None, color=ROAD, lw_edge=0.0, internal=True, z=1, alpha=1.0):
    x0, y0, x1, y1 = bbox if bbox else (-1e9, -1e9, 1e9, 1e9)
    for e in net.getEdges(withInternal=internal):
        for ln in e.getLanes():
            sh = ln.getShape()
            xs, ys = zip(*sh)
            if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
                continue
            poly = offset_poly(sh, ln.getWidth())
            if poly is not None:
                ax.add_patch(Polygon(poly, closed=True, fc=color, ec=color, lw=0.2, zorder=z,
                                     alpha=alpha))
    for n in net.getNodes():
        sh = n.getShape()
        if len(sh) >= 3:
            xs, ys = zip(*sh)
            if max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1:
                continue
            ax.add_patch(Polygon(sh, closed=True, fc=color, ec=color, lw=0.2, zorder=z,
                                 alpha=alpha))


def lane_markings(ax, net, bbox, z=2, color="white"):
    """Dashed white separators between parallel lanes of the same edge."""
    x0, y0, x1, y1 = bbox
    for e in net.getEdges(withInternal=False):
        lanes = e.getLanes()
        for a, b in zip(lanes[:-1], lanes[1:]):
            pa, pb = np.asarray(a.getShape()), np.asarray(b.getShape())
            if len(pa) != len(pb):
                continue
            mid = (pa + pb) / 2
            if mid[:, 0].max() < x0 or mid[:, 0].min() > x1 or mid[:, 1].max() < y0 or mid[:, 1].min() > y1:
                continue
            ax.plot(mid[:, 0], mid[:, 1], color=color, lw=0.35, ls=(0, (3, 3)), zorder=z,
                    solid_capstyle="butt")


def link_path(net, in_lane_id, out_lane_id, back=14.0, fwd=10.0):
    """Points of a movement: the last `back` m of the incoming lane, the internal
    lane through the junction, and the first `fwd` m of the outgoing lane."""
    inl = net.getLane(in_lane_id)
    outl = net.getLane(out_lane_id)
    via = None
    for c in inl.getOutgoing():
        if c.getToLane().getID() == out_lane_id:
            vid = c.getViaLaneID()
            if vid:
                try:
                    via = net.getLane(vid).getShape()
                except Exception:
                    via = None
            break
    a = np.asarray(inl.getShape(), float)
    b = np.asarray(outl.getShape(), float)
    pts = [_tail(a, back)]
    if via:
        pts.append(np.asarray(via, float))
    pts.append(_head(b, fwd))
    return np.vstack(pts)


def _tail(p, L):
    out, acc = [p[-1]], 0.0
    for i in range(len(p) - 1, 0, -1):
        seg = np.linalg.norm(p[i] - p[i - 1])
        if acc + seg >= L:
            t = (L - acc) / seg
            out.append(p[i] + (p[i - 1] - p[i]) * t)
            break
        acc += seg
        out.append(p[i - 1])
    return np.asarray(out[::-1])


def _head(p, L):
    return _tail(p[::-1], L)[::-1]


def movement(in_id, out_id, net):
    """'l', 's', 'r' or 't' from the connection's direction field."""
    inl = net.getLane(in_id)
    for c in inl.getOutgoing():
        if c.getToLane().getID() == out_id:
            return c.getDirection().lower()
    return "?"


def draw_arrow_path(ax, pts, color, lw=1.2, z=5, head=3.0, ls="-", alpha=1.0):
    pts = _smooth(pts)
    codes = [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1)
    ax.add_patch(FancyArrowPatch(path=Path(pts, codes), arrowstyle=f"-|>,head_length={head},head_width={head*0.6}",
                                 color=color, lw=lw, zorder=z, linestyle=ls, alpha=alpha,
                                 shrinkA=0, shrinkB=0, joinstyle="round", capstyle="round"))


def _smooth(pts, n=3):
    """Chaikin smoothing so internal-lane polylines read as curves."""
    p = np.asarray(pts, float)
    # drop duplicate points
    keep = [0] + [i for i in range(1, len(p)) if np.linalg.norm(p[i] - p[i - 1]) > 1e-6]
    p = p[keep]
    for _ in range(n):
        if len(p) < 3:
            break
        q = [p[0]]
        for i in range(len(p) - 1):
            q.append(0.75 * p[i] + 0.25 * p[i + 1])
            q.append(0.25 * p[i] + 0.75 * p[i + 1])
        q.append(p[-1])
        p = np.asarray(q)
    return p


def vehicle_poly(x, y, angle_deg, length=4.6, width=1.9):
    """SUMO position = front bumper centre, angle = degrees clockwise from north."""
    a = math.radians(90 - angle_deg)
    d = np.array([math.cos(a), math.sin(a)])
    n = np.array([-d[1], d[0]])
    f = np.array([x, y])
    r = f - d * length
    return np.array([f + n * width / 2, f - n * width / 2, r - n * width / 2, r + n * width / 2])
