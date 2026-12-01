"""Tiny draw.io (mxGraph XML) writer used to generate the diagram set.

Every diagram is produced by `build_diagrams.py` through this module, so the
.drawio files stay hand-editable in diagrams.net while the content is
reproducible from source. Colours follow the Okabe-Ito palette already used by
`paper/main.tex` (fig:arch), so the diagrams match the paper.
"""
from __future__ import annotations

import html
import itertools

# ---------------------------------------------------------------- palette ---
C = {
    "sim": ("#E6F0F8", "#0072B2"),     # SUMO / simulator
    "obs": ("#E6F5F0", "#009E73"),     # observation / feature data
    "net": ("#FDF3DC", "#E69F00"),     # standard learning component
    "novel": ("#FBE3D6", "#D55E00"),   # the paper's contribution
    "fed": ("#F3EAF2", "#8E4A86"),     # federated / server side
    "std": ("#F2F2F2", "#7F7F7F"),     # neutral / standard plumbing
    "fail": ("#F7F7F7", "#555555"),    # failing arm / problem
    "white": ("#FFFFFF", "#333333"),
    "frap": ("#E8EEF9", "#3B5BA9"),    # FRAP baseline (neutral blue-ish, not "bad")
    "support": ("#EEF6E6", "#5C8A2E"), # supporting engineering (masked-head agg.)
}
INK = "#222222"
RED = "#B00020"
GREEN_OK = "#1B7F3B"
NOVEL = "#D55E00"
FONT = "Helvetica"


def esc(s: str) -> str:
    return html.escape(s, quote=True)


class Diagram:
    def __init__(self, name: str, width: int, height: int, math: bool = True):
        self.name = name
        self.width = width
        self.height = height
        self.math = math
        self.cells: list[str] = []
        self._ids = itertools.count(2)

    # ------------------------------------------------------------ helpers --
    def _id(self, given=None):
        return given if given else f"c{next(self._ids)}"

    def _vertex(self, cid, value, style, x, y, w, h, parent="1"):
        self.cells.append(
            f'<mxCell id="{cid}" value="{esc(value)}" style="{style}" vertex="1" '
            f'parent="{parent}"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" '
            f'as="geometry"/></mxCell>'
        )
        return cid

    # ------------------------------------------------------------- shapes --
    def box(self, x, y, w, h, text, kind="std", fs=13, bold=False, align="center",
            valign="middle", rounded=True, sw=None, dashed=False, cid=None,
            fill=None, stroke=None, font_color=INK, extra="", shadow=False,
            spacing=6):
        f, s = C[kind]
        f = fill or f
        s = stroke or s
        if sw is None:
            sw = 2.5 if kind == "novel" else 1.3
        style = (
            f"rounded={1 if rounded else 0};arcSize=8;whiteSpace=wrap;html=1;"
            f"fillColor={f};strokeColor={s};strokeWidth={sw};fontFamily={FONT};"
            f"fontSize={fs};fontColor={font_color};align={align};verticalAlign={valign};"
            f"spacing={spacing};"
            + ("fontStyle=1;" if bold else "")
            + ("dashed=1;dashPattern=6 4;" if dashed else "")
            + ("shadow=1;" if shadow else "")
            + extra
        )
        return self._vertex(self._id(cid), text, style, x, y, w, h)

    def text(self, x, y, w, h, text, fs=13, bold=False, align="left", valign="top",
             color=INK, cid=None, italic=False, extra=""):
        fstyle = (1 if bold else 0) + (2 if italic else 0)
        style = (
            f"text;html=1;whiteSpace=wrap;fontFamily={FONT};fontSize={fs};"
            f"fontColor={color};align={align};verticalAlign={valign};fontStyle={fstyle};"
            f"spacing=2;" + extra
        )
        return self._vertex(self._id(cid), text, style, x, y, w, h)

    def panel(self, x, y, w, h, title, kind="std", fs=16, dashed=False, sw=None,
              fill=None, title_h=30, cid=None):
        """A titled frame (swimlane-like rectangle with a heading strip)."""
        f, s = C[kind]
        f = fill or "#FFFFFF"
        if sw is None:
            sw = 2.5 if kind == "novel" else 1.5
        style = (
            f"swimlane;startSize={title_h};html=1;whiteSpace=wrap;rounded=1;arcSize=2;"
            f"fillColor={C[kind][0]};swimlaneFillColor={f};strokeColor={s};"
            f"strokeWidth={sw};fontFamily={FONT};fontSize={fs};fontStyle=1;"
            f"fontColor={INK};align=left;spacingLeft=10;collapsible=0;"
            + ("dashed=1;dashPattern=8 4;" if dashed else "")
        )
        # panels are drawn first-in-list order; put them in the background
        return self._vertex(self._id(cid), title, style, x, y, w, h)

    def line(self, x1, y1, x2, y2, color="#333333", sw=1.5, dashed=False, arrow=True,
             start_arrow=False, label="", fs=11, cid=None):
        style = (
            f"html=1;endArrow={'block' if arrow else 'none'};endFill=1;"
            f"startArrow={'block' if start_arrow else 'none'};startFill=1;"
            f"strokeColor={color};strokeWidth={sw};fontFamily={FONT};fontSize={fs};"
            f"fontColor={INK};labelBackgroundColor=#FFFFFF;"
            + ("dashed=1;dashPattern=6 4;" if dashed else "")
        )
        cid = self._id(cid)
        self.cells.append(
            f'<mxCell id="{cid}" value="{esc(label)}" style="{style}" edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{x1}" y="{y1}" as="sourcePoint"/>'
            f'<mxPoint x="{x2}" y="{y2}" as="targetPoint"/>'
            f'</mxGeometry></mxCell>'
        )
        return cid

    def edge(self, src, dst, label="", color="#333333", sw=1.6, dashed=False,
             ortho=True, exit=None, entry=None, points=None, fs=11, arrow=True,
             start_arrow=False, curved=False, label_bg="#FFFFFF", cid=None):
        style = (
            "html=1;rounded=1;"
            + ("edgeStyle=orthogonalEdgeStyle;" if ortho and not curved else "")
            + ("curved=1;" if curved else "")
            + f"endArrow={'block' if arrow else 'none'};endFill=1;endSize=7;"
            + f"startArrow={'block' if start_arrow else 'none'};startFill=1;"
            + f"strokeColor={color};strokeWidth={sw};fontFamily={FONT};fontSize={fs};"
            + f"fontColor={INK};labelBackgroundColor={label_bg};"
            + ("dashed=1;dashPattern=6 4;" if dashed else "")
        )
        if exit:
            style += f"exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;"
        if entry:
            style += f"entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;"
        cid = self._id(cid)
        pts = ""
        if points:
            pts = '<Array as="points">' + "".join(
                f'<mxPoint x="{px}" y="{py}"/>' for px, py in points) + "</Array>"
        self.cells.append(
            f'<mxCell id="{cid}" value="{esc(label)}" style="{style}" edge="1" '
            f'parent="1" source="{src}" target="{dst}"><mxGeometry relative="1" '
            f'as="geometry">{pts}</mxGeometry></mxCell>'
        )
        return cid

    # ------------------------------------------------------- compound bits --
    def title(self, text, sub=None, y=14):
        self.text(30, y, self.width - 60, 34, text, fs=24, bold=True)
        if sub:
            self.text(30, y + 36, self.width - 60, 40, sub, fs=14, color="#444444")

    def legend(self, x, y, items=("novel", "net", "obs", "sim", "fed"), w=190):
        labels = {
            "novel": "<b>★ Novel</b> (paper contribution)",
            "net": "Standard learning component",
            "obs": "Observation / feature data",
            "sim": "SUMO / simulator",
            "fed": "Federated server side",
            "std": "Standard plumbing",
            "fail": "Failing arm / problem",
            "frap": "FRAP baseline",
            "support": "◆ Supporting engineering",
        }
        self.text(x, y, w, 20, "<b>Legend</b>", fs=12)
        yy = y + 22
        for k in items:
            self.box(x, yy, 26, 16, "", kind=k, sw=2 if k == "novel" else 1.2)
            self.text(x + 32, yy - 2, w, 20, labels[k], fs=11)
            yy += 22
        return yy

    def vector(self, x, y, n, cell_w, cell_h, kind="obs", labels=None, fs=10,
               vertical=False, fills=None):
        """Draw a tensor as a strip of cells. Returns list of cell ids."""
        ids = []
        for i in range(n):
            xx = x + (0 if vertical else i * cell_w)
            yy = y + (i * cell_h if vertical else 0)
            lab = labels[i] if labels else ""
            fill = fills[i] if fills else None
            ids.append(self.box(xx, yy, cell_w, cell_h, lab, kind=kind, fs=fs,
                                rounded=False, sw=1, fill=fill, spacing=1))
        return ids

    # ---------------------------------------------------------------- save --
    def xml(self) -> str:
        body = "".join(self.cells)
        return (
            '<mxfile host="drawio" type="device">'
            f'<diagram id="{self.name}" name="{esc(self.name)}">'
            f'<mxGraphModel dx="{self.width}" dy="{self.height}" grid="1" gridSize="10" '
            f'guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" '
            f'pageScale="1" pageWidth="{self.width}" pageHeight="{self.height}" '
            f'background="#FFFFFF" math="{1 if self.math else 0}" shadow="0">'
            '<root><mxCell id="0"/><mxCell id="1" parent="0"/>'
            f"{body}</root></mxGraphModel></diagram></mxfile>"
        )

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.xml())
