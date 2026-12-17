"""M4: the three figures, the previews and the measurement (format ``m4-figures/1.0``).

Imported by ``make_objects.py`` only when it runs without ``--data-only``; it needs matplotlib (the session's
``/home/filip/venv-m4``), and the previews and the measurement need ``pdflatex`` and ``pdftoppm``. Nothing here is a
source of numbers: every string a figure prints is read from ``data/<figure>.json`` and every position from
``sources.json`` (the element values) or from a committed scenario file. The look follows the approved mockups (Fig.
overview v10, Fig. networks v3) and the sketch of Fig. context (v1); the differences are listed in the Return Packet.

Alignment convention: a figure draws exactly the elements its data file names, at the values ``sources.json`` holds,
so the figure, the caption and the number check read one store. Output is deterministic: the PDF and PNG metadata carry
no date and no tool version.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "manuscript" / "inputs"
MEASURE_TEX = ROOT / "manuscript" / "measure" / "main.tex"
SINGLE_ROADNET = ROOT / "scenarios" / "hangzhou_1x1_bc-tyc_18041610_1h" / "roadnet.json"
HZ4X4_ROADNET = ROOT / "scenarios" / "hangzhou_4x4_gudang_18041610_1h" / "roadnet_4X4.json"
LM_DIR = Path("/usr/share/texmf/fonts/opentype/public/lm")

PNG_META = {"Software": None}
PDF_META = {"Creator": None, "Producer": None, "CreationDate": None}
MINUS = "−"

# ---- shared palette (the mockups' tokens) -----------------------------------------------------------------------
INK1, INK2, INK3 = "#191919", "#666666", "#8a8a8a"
BOXF, BOXE = "#f4f4f4", "#c2c2c2"
DATA, LIGHT, ARR = "#a6a6a6", "#d6d6d6", "#7a7a7a"
ACCENT = "#6a4ce2"  # Fig. overview: the evaluation path (the one colour of that figure)
SURFACE = "#ffffff"
NET_INK, NET_INK2, ROAD, BLUE, GREY = "#1a1a1a", "#555555", "#cfcfcf", "#257de0", "#a5a5a5"


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _values(out_dir: Path) -> dict[str, float]:
    """Every element's value by id (sources.json), for positions; the printed strings come from the data files."""
    src = _load(out_dir / "sources.json")
    return {eid: e["value"] for block in src["objects"].values() for eid, e in block["elements"].items()}


def _number(label: str) -> float:
    return float(label.replace(MINUS, "-").replace(",", ""))


def _save(fig: plt.Figure, out_dir: Path, name: str, tight: bool = False) -> None:
    """PNG at 300 dpi and PDF; ``tight`` crops to the drawn content as the mockup of that figure did."""
    target = out_dir / "figures"
    target.mkdir(parents=True, exist_ok=True)
    crop = {"bbox_inches": "tight", "pad_inches": 0.05} if tight else {}
    fig.savefig(target / f"{name}.png", dpi=300, facecolor=SURFACE, metadata=PNG_META, **crop)
    fig.savefig(target / f"{name}.pdf", facecolor=SURFACE, metadata=PDF_META, **crop)
    plt.close(fig)


def _sans() -> None:
    plt.rcdefaults()
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.hashsalt": "m4"})


def _latin_modern() -> None:
    """As the mockups' r3_common.py: Latin Modern Roman from the TeX tree, Computer Modern mathtext."""
    plt.rcdefaults()
    for f in ("lmroman10-regular.otf", "lmroman10-bold.otf", "lmroman10-italic.otf"):
        font_manager.fontManager.addfont(str(LM_DIR / f))
    plt.rcParams.update({"font.family": "Latin Modern Roman", "mathtext.fontset": "cm", "axes.linewidth": 0.6})


# ---- Fig. overview (as r16_overview.py, v10) ----------------------------------------------------------------------
def draw_overview(out_dir: Path) -> None:
    data = _load(out_dir / "data" / "fig_overview.json")
    t_ = data["text"]
    val = _values(out_dir)
    n_grid = math.isqrt(int(val[data["numbers"]["grid_intersections"]]))
    n_hz = math.isqrt(int(val[data["numbers"]["hz4x4_intersections"]]))
    if n_grid * n_grid != int(val[data["numbers"]["grid_intersections"]]) or n_hz * n_hz != int(
            val[data["numbers"]["hz4x4_intersections"]]):
        raise ValueError("a 4x4 network whose intersection count is not a square")

    _sans()
    W, H = 6.75, 3.20
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x0: float, y0: float, w: float, h: float, fc: str = BOXF, ec: str = BOXE, lw: float = 0.6,
            r: float = 0.035, z: int = 1) -> None:
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                    zorder=z))

    def arrow(p0: tuple[float, float], p1: tuple[float, float], color: str = ARR, lw: float = 0.9, ms: float = 7,
              z: int = 2) -> None:
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, shrinkA=0,
                                     shrinkB=0, zorder=z, joinstyle="miter"))

    def line(xs: list[float], ys: list[float], color: str = ARR, lw: float = 0.9, z: int = 2) -> None:
        ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter", zorder=z)

    def text(x: float, y: float, s: str, size: float = 7.0, color: str = INK1, ha: str = "center",
             va: str = "center", weight: str = "normal", **kw: Any) -> Any:
        return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=5, **kw)

    def grid_glyph(cx: float, cy: float, size: float, n: int) -> None:
        step = size / (n - 1)
        x0, y0 = cx - size / 2, cy - size / 2
        ext = step * 0.30
        for i in range(n):
            line([x0 - ext, x0 + size + ext], [y0 + i * step] * 2, color="#c8c8c8", lw=0.6, z=3)
            line([x0 + i * step] * 2, [y0 - ext, y0 + size + ext], color="#c8c8c8", lw=0.6, z=3)
        for i in range(n):
            for j in range(n):
                ax.plot([x0 + i * step], [y0 + j * step], marker="o", markersize=1.7, color="#4d4d4d",
                        markeredgewidth=0, zorder=4)

    def single_glyph(cx: float, cy: float, size: float) -> None:
        h = size / 2 + size * 0.2
        line([cx - h, cx + h], [cy, cy], color="#c8c8c8", lw=0.6, z=3)
        line([cx, cx], [cy - h, cy + h], color="#c8c8c8", lw=0.6, z=3)
        ax.plot([cx], [cy], marker="o", markersize=1.9, color="#4d4d4d", markeredgewidth=0, zorder=4)

    A0, A1 = 0.17, 1.35
    B1 = 3.44
    C0, C1 = 3.84, 4.42
    D0, D1 = 4.80, 6.67
    ytop, bh, gap = 2.66, 0.235, 0.065
    ys = [ytop - bh - i * (bh + gap) for i in range(4)]
    ybot = ys[-1]
    ymid = (ytop + ybot) / 2
    yhead = 3.04
    for x, key in (((A0 + A1) / 2, "head_policies"), (2.63, "head_datasets"), ((C0 + C1) / 2, "head_methods"),
                   ((D0 + D1) / 2, "head_evaluation")):
        text(x, yhead, t_[key], size=8.2, weight="bold")

    for i, y in enumerate(ys):
        box(A0, y, A1 - A0, bh)
        text((A0 + A1) / 2, y + bh / 2, t_[f"policy_{i}"])
    text((A0 + A1) / 2, ybot - 0.10, t_["kinds"], size=6.6, color=INK2)

    cx = [2.02, 2.63, 3.22]
    yh = ytop + 0.135
    for i, x in enumerate(cx):
        text(x, yh, t_[f"net_{i}"], size=6.2, color=INK2, linespacing=1.0)
    sq, q = 0.15, 0.265
    xa1 = cx[0] - q - sq / 2 - 0.05

    def square(xc: float, yc: float, fc: str = DATA) -> None:
        ax.add_patch(Rectangle((xc - sq / 2, yc - sq / 2), sq, sq, fc=fc, ec="none", zorder=3))

    for r, y in enumerate(ys):
        yc = y + bh / 2
        arrow((A1 + 0.04, yc), (xa1, yc), ms=5, lw=0.7)
        for c in range(3):
            if r == 2 and c == 0:
                x0, y0 = cx[0] - sq / 2, yc - sq / 2
                square(cx[0] - q, yc, fc=LIGHT)
                ax.add_patch(Polygon([(x0, y0), (x0, y0 + sq), (x0 + sq, y0 + sq)], closed=True, fc=LIGHT,
                                     ec="none", zorder=3))
                ax.add_patch(Polygon([(x0, y0), (x0 + sq, y0), (x0 + sq, y0 + sq)], closed=True, fc=DATA,
                                     ec="none", zorder=3))
                square(cx[0] + q, yc)
                for xq, key in ((cx[0] - q, "sq_short"), (cx[0], "sq_mixed"), (cx[0] + q, "sq_long")):
                    text(xq, yc - sq / 2 - 0.014, t_[key], size=5.6, color=INK1, va="top")
            else:
                square(cx[c], yc)
    text((A1 + xa1) / 2 + 0.02, ys[0] + bh / 2 + 0.075, t_["collect"], size=6.4, color=INK2)
    tx = cx[1]
    text(tx, ybot - 0.10, t_["datasets_line"], size=6.8)
    text(tx, ybot - 0.27, t_["mappo_note"], size=6.0, color=INK2, linespacing=1.2)

    xc = C0 - 0.08
    arrow((B1 + 0.05, ymid), (xc, ymid))
    text((B1 + xc) / 2, ymid + 0.07, t_["train"], size=6.6, color=INK2, va="bottom", linespacing=1.1)
    text((C0 + C1) / 2, ybot - 0.10, t_["one_at_a_time"], size=6.6, color=INK2)
    for y in ys:
        line([xc, C0], [y + bh / 2] * 2)
    line([xc, xc], [ys[-1] + bh / 2, ys[0] + bh / 2])

    for i, y in enumerate(ys):
        box(C0, y, C1 - C0, bh)
        text((C0 + C1) / 2, y + bh / 2, t_[f"method_{i}"])
    xd = C1 + 0.08
    for y in ys:
        line([C1, xd], [y + bh / 2] * 2)
    line([xd, xd], [ys[-1] + bh / 2, ys[0] + bh / 2])
    arrow((xd, ymid), (D0 - 0.05, ymid))

    box(D0, ybot, D1 - D0, ytop - ybot, fc=SURFACE, ec="#9a9a9a", lw=0.8)
    xe = (D0 + D1) / 2
    text(xe, ytop - 0.17, t_["flows"], size=7.2)
    text(xe, ytop - 0.33, t_["metric"], size=6.8, color=INK2)
    yb, hb = ytop - 0.7575, 0.44
    claim = ax.text(0, yb, t_["claim"], fontsize=7.0, color=INK1, ha="left", va="center", fontweight="bold",
                    linespacing=1.3, zorder=5)
    tw = claim.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    bw, g = 0.028, 0.09
    x0 = xe - (bw + g + tw) / 2
    ax.add_patch(Rectangle((x0, yb - hb / 2), bw, hb, fc=ACCENT, ec="none", zorder=4))
    claim.set_x(x0 + bw + g)

    yp = ybot - 0.455
    xin = D0 + 0.42
    xl = A0 - 0.08
    for y in ys:
        line([xl, A0], [y + bh / 2] * 2, color=ACCENT, lw=1.0)
    line([xl, xl], [ys[0] + bh / 2, yp], color=ACCENT, lw=1.0)
    line([xl, xin], [yp, yp], color=ACCENT, lw=1.0)
    arrow((xin, yp), (xin, ybot), color=ACCENT, lw=1.0, ms=7)
    text(xl + 0.10, yp - 0.07, t_["accent_path"], size=6.8, color=INK1, ha="left", va="top", linespacing=1.25)

    I0, I1, J0, J1 = 3.40, 6.67, 0.09, 0.99
    box(I0, J0, I1 - I0, J1 - J0, fc="#fafafa", ec=BOXE, lw=0.6)
    text(I0 + 0.09, J1 - 0.11, t_["inset_title"], size=7, weight="bold", ha="left")
    rows = [J1 - 0.335, J1 - 0.545, J1 - 0.755]
    gx = I0 + 0.20
    single_glyph(gx, rows[0], 0.13)
    grid_glyph(gx, rows[1], 0.13, n_grid)
    grid_glyph(gx, rows[2], 0.13, n_hz)
    nx, cxn = I0 + 0.40, I0 + 1.58
    for i, y in enumerate(rows):
        text(nx, y, t_[f"inset_name_{i}"], size=7, ha="left")
        text(cxn, y, t_[f"inset_count_{i}"], size=6.8, color=INK2, ha="left")
    S0, S1 = I1 - 0.52, I1 - 0.10
    box(S0, rows[1] - 0.09, S1 - S0, rows[0] - rows[1] + 0.18, fc=SURFACE, ec="#9a9a9a", lw=0.7)
    text((S0 + S1) / 2, (rows[0] + rows[1]) / 2, t_["sumo"], size=7, weight="bold")
    xa = I0 + 2.40
    for y in rows[:2]:
        arrow((xa, y), (S0 - 0.03, y), ms=6)
    text((xa + S1) / 2, rows[0] + 0.155, t_["zero_shot"], size=6.8, color=INK2)
    _save(fig, out_dir, "fig_overview")


# ---- Fig. networks (as r6_hz_map.py v3, with r4_networks.py) ---------------------------------------------------
SIDE = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
LEFT_OF = {"W": "N", "N": "E", "E": "S", "S": "W"}
MAP_CENTRE = (30.2875, 120.105)  # the view's centre (lat, lon), as the mockup
MAP_VIEW = (-1.62, 2.42, -1.48, 1.52)  # xmin, xmax, ymin, ymax in km around MAP_CENTRE, as the mockup
SCALE_KM = 1.0  # the scale bar's length; its label is read from the data file and must say the same
OSM_UNITS = 1e5  # the compact extract's coordinate unit (inputs/osm/NOTICE.md)
OSM_STYLE = {"U": ("#e0e0e0", 0.45, 1), "R": ("#c8c8c8", 0.8, 2), "S": ("#ababab", 1.2, 3),
             "P": ("#959595", 1.6, 4), "T": ("#959595", 1.6, 4), "M": ("#959595", 1.6, 4), "W": ("#bcd7ee", 0.8, 0)}


def _signalised(rn: dict) -> list[dict]:
    return [i for i in rn["intersections"] if i["roadLinks"] and not i.get("virtual", False)]


def _side_of(rn: dict, road_id: str, centre: tuple[float, float]) -> str:
    rd = next(r for r in rn["roads"] if r["id"] == road_id)
    x, y = rd["points"][0]["x"] - centre[0], rd["points"][0]["y"] - centre[1]
    ang = int(round((math.degrees(math.atan2(y, x)) % 360) / 90.0)) * 90 % 360
    return {0: "E", 90: "N", 180: "W", 270: "S"}[ang]


def _phases(rn: dict) -> list[list[tuple[str, str]]]:
    i0 = _signalised(rn)[0]
    c = (i0["point"]["x"], i0["point"]["y"])
    links = i0["roadLinks"]
    out = []
    for ph in i0["trafficLight"]["lightphases"]:
        mv = [(_side_of(rn, links[k]["startRoad"], c), links[k]["type"]) for k in ph["availableRoadLinks"]]
        if mv:
            out.append(mv)
    return out


def _phase_arrow(ax: Any, side: str, kind: str, r: float, off: float, color: str, lw: float) -> None:
    sx, sy = SIDE[side]
    hx, hy = -sx, -sy
    rx, ry = hy, -hx
    start = (sx * r + rx * off, sy * r + ry * off)
    if kind == "go_straight":
        end = (-sx * r + rx * off, -sy * r + ry * off)
        cs = "arc3,rad=0"
    else:
        ex, ey = SIDE[LEFT_OF[side]]
        end = (ex * r + ey * off, ey * r - ex * off)
        cs = "arc3,rad=0.38"
    ax.add_patch(FancyArrowPatch(start, end, connectionstyle=cs, arrowstyle="-|>", mutation_scale=6, color=color,
                                 lw=lw, shrinkA=0, shrinkB=0, zorder=4))


def _draw_phase(ax: Any, mv: list[tuple[str, str]], color: str) -> None:
    ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ec="#c4c4c4", lw=0.6))
    for side, kind in mv:
        _phase_arrow(ax, side, kind, 0.92, 0.3, color, 1.15)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_single(ax: Any) -> None:
    w, L = 0.55, 3.0
    ax.add_patch(Rectangle((-w, -L), 2 * w, 2 * L, color=ROAD, lw=0, zorder=1))
    ax.add_patch(Rectangle((-L, -w), 2 * L, 2 * w, color=ROAD, lw=0, zorder=1))
    for s in (-1, 1):
        ax.plot([s * w, s * L], [0, 0], color="white", lw=0.9, zorder=2)
        ax.plot([0, 0], [s * w, s * L], color="white", lw=0.9, zorder=2)
        for q in (-1, 1):
            ax.plot([s * w, s * L], [q * w / 2, q * w / 2], color="white", lw=0.5, zorder=2, dashes=(2.5, 2))
            ax.plot([q * w / 2, q * w / 2], [s * w, s * L], color="white", lw=0.5, zorder=2, dashes=(2.5, 2))
    ax.scatter([0], [0], s=30, color=NET_INK, zorder=5, linewidths=0)
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_aspect("equal")
    ax.axis("off")


def _km_factory(crossings: dict) -> Any:
    k = crossings["km_per_degree"]
    kx = math.cos(math.radians(k["lon_at_lat"])) * k["lon_factor"]
    ky = k["lat"]

    def km(lat: float, lon: float) -> tuple[float, float]:
        return (lon - MAP_CENTRE[1]) * kx, (lat - MAP_CENTRE[0]) * ky

    return km


def _osm_ways(crossings: dict) -> list[tuple[str, str, list[tuple[float, float]]]]:
    lat0, lon0 = crossings["origin_lat_lon"]
    out = []
    for raw in (INPUTS / "osm" / "hz4x4_osm_compact.txt").read_text(encoding="utf-8").split("\n"):
        if not raw:
            continue
        cls, pts = raw.split("|")
        xy = [tuple(int(v) for v in p.split(",")) for p in pts.split(" ")]
        out.append((cls[0], cls[1:], [(lat0 + y / OSM_UNITS, lon0 + x / OSM_UNITS) for x, y in xy]))
    return out


def _numbered_dot(ax: Any, x: float, y: float, k: int) -> None:
    ax.scatter([x], [y], s=78, color=NET_INK, zorder=6, linewidths=0)
    ax.text(x, y, str(k), ha="center", va="center", fontsize=5.6, color="white", zorder=7, fontweight="bold")


def _draw_map(ax: Any, data: dict, crossings: dict) -> None:
    t_ = data["text"]
    km = _km_factory(crossings)
    for cls, flag, ll in _osm_ways(crossings):
        if cls == "A" or len(ll) < 2 or flag == "t":
            continue
        c, w, z = OSM_STYLE.get(cls, OSM_STYLE["U"])
        xs, ys = zip(*[km(a, b) for a, b in ll])
        ax.plot(xs, ys, color=c, lw=w, zorder=z, solid_capstyle="round", solid_joinstyle="round")
    pts = data["crossings"]
    k = 0
    for row in pts:
        for la, lo in row:
            k += 1
            _numbered_dot(ax, *km(la, lo), k)
    xmin, xmax, ymin, ymax = MAP_VIEW
    label_box = dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85)
    for i in range(len(pts)):
        _, y = km(*pts[i][0])
        ax.text(xmin + 0.04, y + 0.08, t_[f"row_street_{i}"], ha="left", va="bottom", fontsize=6.3, color=NET_INK2,
                zorder=8, bbox=label_box)
    for j in range(len(pts[0])):
        x, _ = km(*pts[0][j])
        ax.text(x + 0.05, ymax - 0.04, t_[f"column_street_{j}"], ha="left", va="top", fontsize=6.3, color=NET_INK2,
                zorder=8, bbox=label_box)
    if _number(t_["scale_bar"].split(" ")[0]) != SCALE_KM or not t_["scale_bar"].endswith(" km"):
        raise ValueError(f"the scale bar's label {t_['scale_bar']!r} does not say {SCALE_KM} km")
    ax.plot([xmax - 0.15 - SCALE_KM, xmax - 0.15], [ymin + 0.14, ymin + 0.14], color=NET_INK, lw=1.2, zorder=9)
    ax.text(xmax - 0.15 - SCALE_KM / 2, ymin + 0.19, t_["scale_bar"], ha="center", va="bottom", fontsize=6.6,
            color=NET_INK, zorder=9, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    ax.add_patch(FancyArrowPatch((xmax - 0.12, ymax - 0.55), (xmax - 0.12, ymax - 0.25), arrowstyle="-|>",
                                 mutation_scale=7, color=NET_INK, lw=0.9, zorder=9))
    ax.text(xmax - 0.12, ymax - 0.62, t_["north"], ha="center", va="top", fontsize=6.6, color=NET_INK, zorder=9)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#bdbdbd")
        s.set_linewidth(0.6)


def _draw_grid(ax: Any, roadnet: dict, data: dict, val: dict[str, float]) -> None:
    t_ = data["text"]
    pts = {i["id"]: (i["point"]["x"] / 1000, i["point"]["y"] / 1000) for i in roadnet["intersections"]}
    done = set()
    for rd in roadnet["roads"]:
        key = tuple(sorted((rd["startIntersection"], rd["endIntersection"])))
        if key in done:
            continue
        done.add(key)
        (x0, y0), (x1, y1) = pts[key[0]], pts[key[1]]
        ax.plot([x0, x1], [y0, y1], color="#9a9a9a", lw=1.5, solid_capstyle="butt", zorder=1)
    sig = _signalised(roadnet)
    xs = sorted({i["point"]["x"] / 1000 for i in sig})
    ys = sorted({i["point"]["y"] / 1000 for i in sig}, reverse=True)
    for name, gap in (("spacing_x_m", xs[1] - xs[0]), ("spacing_y_m", ys[0] - ys[1])):
        if not math.isclose(gap * 1000, val[data["facts"][f"hz4x4.{name}"]], abs_tol=1e-6):
            raise ValueError(f"the drawn {name} differs from the element")
    k = 0
    for y in ys:
        for x in xs:
            k += 1
            _numbered_dot(ax, x, y, k)
    arrows = dict(arrowstyle="<->", color=NET_INK, lw=0.8, shrinkA=0, shrinkB=0)
    ax.annotate("", xy=(xs[1], ys[-1] - 0.33), xytext=(xs[0], ys[-1] - 0.33), arrowprops=arrows)
    ax.text((xs[0] + xs[1]) / 2, ys[-1] - 0.38, t_["dim_x"], ha="center", va="top", fontsize=6.6, color=NET_INK)
    ax.annotate("", xy=(xs[-1] + 0.33, ys[0]), xytext=(xs[-1] + 0.33, ys[1]), arrowprops=arrows)
    ax.text(xs[-1] + 0.4, (ys[0] + ys[1]) / 2, t_["dim_y"], ha="left", va="center", fontsize=6.6, color=NET_INK)
    ax.set_aspect("equal")
    ax.set_xlim(xs[0] - 0.95, xs[-1] + 1.0)
    ax.set_ylim(ys[-1] - 0.85, ys[0] + 0.85)
    ax.axis("off")


def draw_networks(out_dir: Path) -> None:
    data = _load(out_dir / "data" / "fig_networks.json")
    crossings = _load(INPUTS / "hz4x4_crossings.json")
    val = _values(out_dir)
    t_ = data["text"]
    single, hz = _load(SINGLE_ROADNET), _load(HZ4X4_ROADNET)
    phases = _phases(single)
    if len(phases) != int(val[data["facts"]["single.greens"]]):
        raise ValueError("the drawn phases differ from the counted greens")
    if len(_signalised(hz)) != int(val[data["facts"]["hz4x4.signalised"]]):
        raise ValueError("the drawn grid differs from the counted intersections")

    _latin_modern()
    fig = plt.figure(figsize=(6.5, 4.6))
    _draw_map(fig.add_axes([0.0, 0.345, 0.56, 0.60]), data, crossings)
    _draw_grid(fig.add_axes([0.60, 0.345, 0.40, 0.60]), hz, data, val)
    fig.text(0.28, 0.985, t_["title_map"], ha="center", va="top", fontsize=8.6, color=NET_INK)
    fig.text(0.80, 0.985, t_["title_grid"], ha="center", va="top", fontsize=8.6, color=NET_INK)
    fig.text(0.0, 0.335, t_["attribution"], ha="left", va="top", fontsize=6.0, color="#7a7a7a")
    _draw_single(fig.add_axes([0.02, 0.0, 0.17, 0.27]))
    for k, mv in enumerate(phases):
        _draw_phase(fig.add_axes([0.205 + k * 0.052, 0.085, 0.046, 0.115]), mv, BLUE if k == 1 else GREY)
    fig.text(0.215, 0.27, t_["title_single"], ha="left", va="top", fontsize=8.6, color=NET_INK)
    fig.text(0.215, 0.225, t_["single_line"], ha="left", va="top", fontsize=6.6, color=NET_INK2, linespacing=1.25)
    _save(fig, out_dir, "fig_networks", tight=True)


# ---- Fig. context (as r17_context.py, sketch v1) ---------------------------------------------------------------
def draw_context(out_dir: Path) -> None:
    data = _load(out_dir / "data" / "fig_context.json")
    t_ = data["text"]
    val = _values(out_dir)
    shown = {v["id"]: v["shown"] for v in data["values"]}
    RULE, BAND = "#c2c2c2", "#f4f4f4"
    W, H = 6.5, 1.95
    VMIN, VMAX = -1.0, 3.2
    X0, X1 = 2.45, 4.60

    def x_of(v: float) -> float:
        return X0 + (v - VMIN) / (VMAX - VMIN) * (X1 - X0)

    _sans()
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def t(x: float, y: float, s: str, **kw: Any) -> None:
        kw.setdefault("fontsize", 7.4)
        kw.setdefault("color", INK1)
        kw.setdefault("va", "center")
        ax.text(x, y, s, zorder=5, **kw)

    xs = [X0 + 0.25 + i * 0.86 for i in range(len(data["k_means"]))]
    t(0.08, 1.80, t_["strip_title"], color=INK2)
    t(0.08, 1.60, t_["strip_ylabel"], color=INK2)
    for i, (x, km) in enumerate(zip(xs, data["k_means"])):
        t(x, 1.80, shown[f"fig_context.level.{i}"], ha="center", fontweight="bold")
        t(x, 1.60, shown[km["id"]], ha="center")
    ax.plot([0.08, W - 0.05], [1.45, 1.45], color=RULE, lw=0.6)

    z = x_of(0)
    t(0.08, 1.28, t_["header"], color=INK2)
    t(z - 0.07, 1.28, t_["left"], ha="right", color=INK2, fontsize=6.8)
    t(z + 0.07, 1.28, t_["right"], ha="left", color=INK2, fontsize=6.8)
    xn = 5.55
    t(xn, 1.28, t_["interval_header"], ha="center", color=INK2)
    for row, y, value_key in zip(data["rows"], (1.02, 0.74), ("value_trend", "value_k20_minus_k1")):
        p, lo, hi = val[row["point"]], val[row["low"]], val[row["high"]]
        if not VMIN <= lo <= hi <= VMAX:
            raise ValueError(f"{row['key']} falls outside the drawn axis")
        ax.add_patch(Rectangle((0.05, y - 0.12), W - 0.10, 0.24, fc=BAND, ec="none", zorder=0))
        t(0.08, y, row["label"])
        ax.plot([x_of(lo), x_of(hi)], [y, y], color=INK1, lw=1.2, solid_capstyle="butt", zorder=3)
        for e in (lo, hi):
            ax.plot([x_of(e), x_of(e)], [y - 0.045, y + 0.045], color=INK1, lw=1.0, zorder=3)
        ax.plot([x_of(p)], [y], marker="o", markersize=5.2, color=INK1, markeredgecolor="white",
                markeredgewidth=0.6, zorder=4)
        t(xn, y, t_[value_key], ha="center")
    ax.plot([z, z], [0.56, 1.18], color=INK2, lw=0.9, zorder=2)
    ax.plot([X0, X1], [0.52, 0.52], color=RULE, lw=0.6)
    for label in data["scale_labels"]:
        v = _number(label)
        ax.plot([x_of(v)] * 2, [0.52, 0.49], color=RULE, lw=0.6)
        t(x_of(v), 0.41, label, ha="center", fontsize=6.8, color=INK2)
    t((X0 + X1) / 2, 0.25, t_["axis"], ha="center", fontsize=6.8, color=INK2)
    _save(fig, out_dir, "fig_context")


def draw_all(out_dir: Path) -> None:
    draw_overview(out_dir)
    draw_networks(out_dir)
    draw_context(out_dir)
    print(f"figures: 3 PDF and 3 PNG in {out_dir / 'figures'}")


# ---- previews: each table and figure float as it sets on a 6.5 in text width -------------------------------------
PREVIEW_DOC = r"""\documentclass{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{booktabs}
\usepackage{caption}
\usepackage{graphicx}
\makeatletter
\renewenvironment{table}[1][]{\def\@captype{table}}{\par}
\renewenvironment{figure}[1][]{\def\@captype{figure}}{\par}
\makeatother
\begin{document}
\begin{minipage}{6.5in}
\input{object.tex}
\end{minipage}
\end{document}
"""


def _tex_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update({"SOURCE_DATE_EPOCH": "0", "FORCE_SOURCE_DATE": "1"})
    return env


def _pdflatex(cwd: Path, name: str, env: dict[str, str]) -> None:
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=cwd, env=env,
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def previews(out_dir: Path) -> None:
    target = out_dir / "previews"
    target.mkdir(parents=True, exist_ok=True)
    sources = sorted((out_dir / "tables").glob("*.tex")) + sorted((out_dir / "figures").glob("*.tex"))
    env = _tex_env()
    with tempfile.TemporaryDirectory(prefix="m4-preview-") as tmp:
        work = Path(tmp)
        (work / "figures").mkdir()
        for pdf in (out_dir / "figures").glob("*.pdf"):
            shutil.copyfile(pdf, work / "figures" / pdf.name)
        (work / "preview.tex").write_text(PREVIEW_DOC, encoding="utf-8")
        for src in sources:
            shutil.copyfile(src, work / "object.tex")
            _pdflatex(work, "preview", env)
            subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", "preview.pdf", str(target / src.stem)],
                           cwd=work, check=True)
    print(f"previews: {len(sources)} PNG in {target}")


# ---- the measurement: the seven objects in the TMLR template ----------------------------------------------------
OBJECTS = (("fig_overview", "figures/fig_overview"), ("fig_networks", "figures/fig_networks"),
           ("tab_status", "tables/tab_status"), ("tab_results", "tables/tab_results"),
           ("fig_context", "figures/fig_context"), ("tab_spatial_attention", "tables/tab_spatial_attention"),
           ("tab_transfer", "tables/tab_transfer"))
PT_PER_IN = 72.27


def measure(out_dir: Path) -> None:
    style_dir = os.environ.get("TMLR_STYLE_DIR")
    if not style_dir:
        raise SystemExit("--measure needs TMLR_STYLE_DIR (the TMLR style checkout)")
    style = Path(style_dir)
    sty_sha = hashlib.sha256((style / "tmlr.sty").read_bytes()).hexdigest()
    commit = subprocess.run(["git", "-C", str(style), "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    env = _tex_env()
    env["TEXINPUTS"] = f".:{style}//:"
    with tempfile.TemporaryDirectory(prefix="m4-measure-") as tmp:
        work = Path(tmp)
        shutil.copyfile(MEASURE_TEX, work / "main.tex")
        shutil.copyfile(out_dir / "numbers.tex", work / "numbers.tex")
        for sub in ("tables", "figures"):
            (work / sub).mkdir()
            for f in (out_dir / sub).iterdir():
                if f.suffix in (".tex", ".pdf"):
                    shutil.copyfile(f, work / sub / f.name)
        _pdflatex(work, "main", env)
        log = (work / "main.log").read_text(encoding="latin-1")
        (out_dir / "measure").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "main.pdf", out_dir / "measure" / "main.pdf")
    found = dict(re.findall(r"^M4DIM (\S+) ([0-9.]+)pt$", log, flags=re.M))
    sep = float(found["floatsep"])
    objects: dict[str, dict[str, Any]] = {}
    for name, _ in OBJECTS:
        box, body = float(found[f"height.{name}"]), float(found[f"body.{name}"])
        entry: dict[str, Any] = {"box_in": round(box / PT_PER_IN, 3), "body_in": round(body / PT_PER_IN, 3),
                                 "caption_in": round((box - body) / PT_PER_IN, 3),
                                 "height_in": round((box + sep) / PT_PER_IN, 3)}
        if f"width.{name}" in found:
            natural = float(found[f"width.{name}"]) / PT_PER_IN
            entry["natural_width_in"] = round(natural, 3)
            entry["scale_to_text_width"] = round(float(found["textwidth"]) / PT_PER_IN / natural, 3)
        objects[name] = entry
    text_height = round(float(found["textheight"]) / PT_PER_IN, 3)
    total = round(sum(o["height_in"] for o in objects.values()), 3)
    heights = {
        "format_version": "m4-measure/1.0",
        "what": ("the height of each of the seven objects set in the TMLR template at the text width: the box height "
                 "plus depth (caption included) plus the float separation \\textfloatsep (natural length); body_in is "
                 "the object set without its caption and caption_in the difference (the caption with its skip); "
                 "figures at the text width, so a figure wider than the text is scaled down (scale_to_text_width)"),
        "tmlr_commit": commit,
        "tmlr_sty_sha256": sty_sha,
        "text_height_in": text_height,
        "text_width_in": round(float(found["textwidth"]) / PT_PER_IN, 3),
        "float_separation_in": round(sep / PT_PER_IN, 3),
        "objects": objects,
        "total_in": total,
        "total_pages": round(total / text_height, 3),
    }
    (out_dir / "measure" / "heights.json").write_text(json.dumps(heights, indent=1) + "\n", encoding="utf-8")
    print(f"measurement: {total} in = {heights['total_pages']} pages of {text_height} in")
