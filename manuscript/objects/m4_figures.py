"""M4: the three figures, the previews and the measurement (format ``m4-figures/1.0``).

Imported by ``make_objects.py`` only when it runs without ``--data-only``; it needs matplotlib (the session's
``/home/filip/venv-m4``), and the previews and the measurement need ``pdflatex`` and ``pdftoppm``. Nothing here is a
source of numbers: every string a figure prints is read from ``data/<figure>.json`` and every position from
``sources.json`` (the element values) or from a committed scenario file. The look follows the approved mockups (Fig.
overview v10, Fig. networks v3 with the bottom panel of r26, approved on 2026-12-17) and the sketch of Fig. context
(v1); the differences are listed in the Return Packet. Fig. networks' bottom panel is r26's ``draw_intersection`` and
its helpers and r26's layout, transcribed (round 2, E); its texts come from the data layer, whose ``panel_facts`` is
r26's ``facts()``. Round 3 (C): the note under the phase icons has two lines, and its smallest gap to the drawn content
is measured before saving (``_note_gaps``); the measurement counts each main caption's lines (``measure``). Round 4 (C,
D): Fig. context's trend label has a second line, its weights, in bands grown to fit it (``draw_context`` returns the
bands); the map places each street label as ``street_labels`` says, "Xueyuan Rd" at the right edge. Each label's drawn
box is measured against the map's frame before saving (``_street_label_gaps``), and a label crossing the frame stops
the build. The revised round-4 brief: pdflatex runs twice on the measurement document and on each preview
(``LATEX_PASSES``), so a reference between objects of one document shows its number; ``measure`` records every
reference of the seven objects with what it shows (``_references``). Round 5 (the decisions of 2026-12-19): Fig.
networks draws with the two Latin Modern files ``inputs/fonts.json`` pins by path and sha256, checked before drawing
and selected by file whatever matplotlib's font cache holds (``_latin_modern``); after each figure's PDF is saved, the
faces it embeds must be exactly that figure's set in ``fonts.json`` (``_check_faces``), or the build stops.

Alignment convention: a figure draws exactly the elements its data file names, at the values ``sources.json`` holds,
so the figure, the caption and the number check read one store. Output is deterministic: the PDF and PNG metadata carry
no date and no tool version. Since round 5 the faces are fixed too, by the pinned files and the check; before it, Fig.
networks' face came from matplotlib's font cache, and its bytes reproduced only with one old cache.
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
from matplotlib import font_manager, ft2font  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "manuscript" / "inputs"
MEASURE_TEX = ROOT / "manuscript" / "measure" / "main.tex"
SINGLE_ROADNET = ROOT / "scenarios" / "hangzhou_1x1_bc-tyc_18041610_1h" / "roadnet.json"
HZ4X4_ROADNET = ROOT / "scenarios" / "hangzhou_4x4_gudang_18041610_1h" / "roadnet_4X4.json"
FONTS = INPUTS / "fonts.json"   # round 5: the pinned font files and each figure's embedded faces
BASEFONT = re.compile(rb"/BaseFont\s*/([^\s/\[\]<>(){}%]+)")
SUBSET_TAG = re.compile(r"^[A-Z]{6}\+")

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
    _check_faces(target / f"{name}.pdf", name)


def _embedded_faces(pdf: Path) -> list[str]:
    """The faces a PDF embeds: its fonts' ``/BaseFont`` names, read from the bytes, the six-letter subset tag removed
    (a composite font names its face twice, so the names form a set)."""
    names = {m.group(1).decode("ascii") for m in BASEFONT.finditer(pdf.read_bytes())}
    return sorted({SUBSET_TAG.sub("", n) for n in names})


def _check_faces(pdf: Path, name: str) -> None:
    """Round 5 (A.3c): the faces a saved figure's PDF embeds must be exactly that figure's set in ``fonts.json``; any
    other face (another Latin Modern size, or DejaVu Sans in place of Liberation Sans) stops the build."""
    expected = sorted(_load(FONTS)["figures"][name]["faces"])
    found = _embedded_faces(pdf)
    if found != expected:
        raise SystemExit(f"{name}: the PDF embeds the faces {found}, but inputs/fonts.json lists {expected}; the "
                         "build stops (round 5, A.3c)")


def _sans() -> None:
    plt.rcdefaults()
    plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.hashsalt": "m4"})


def _pinned_fonts(fonts: dict[str, Any]) -> list[dict[str, Any]]:
    """Round 5 (A.3a): the files ``fonts.json`` pins, each checked before drawing: it must exist and have its sha256
    and its PostScript name; a missing file or a different sum stops the build."""
    for entry in fonts["pinned"]:
        path = Path(entry["path"])
        if not path.is_file():
            raise SystemExit(f"the pinned {entry['role']} font file {path} is missing (inputs/fonts.json)")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise SystemExit(f"the pinned {entry['role']} font file {path} has sha256 {digest}; inputs/fonts.json "
                             f"pins {entry['sha256']}")
        postscript = ft2font.FT2Font(str(path)).postscript_name
        if postscript != entry["postscript_name"]:
            raise SystemExit(f"the pinned {entry['role']} font file {path} is {postscript}; inputs/fonts.json says "
                             f"{entry['postscript_name']}")
    return fonts["pinned"]


def _latin_modern() -> None:
    """Fig. networks' text in the two Latin Modern files ``inputs/fonts.json`` pins (round 5). Before round 5 this
    added the ``lmroman10`` files and asked for the family by name, as the mockups' r3_common.py did; every Latin Modern
    design size carries that name, so the face came from the order of matplotlib's font list. Now every entry of the
    font list that carries the family's name is removed, whatever cache it came from, and only the two pinned files are
    added; the family must then resolve to the pinned regular file at its weight and to the pinned bold file at its,
    or the build stops. Computer Modern mathtext, as before."""
    plt.rcdefaults()
    fonts = _load(FONTS)
    family = fonts["family"]
    pinned = _pinned_fonts(fonts)
    manager = font_manager.fontManager
    manager.ttflist = [entry for entry in manager.ttflist if entry.name.lower() != family.lower()]
    for entry in pinned:
        manager.addfont(entry["path"])
    named = sorted({entry.fname for entry in manager.ttflist if entry.name.lower() == family.lower()})
    if named != sorted(e["path"] for e in pinned):
        raise SystemExit(f"the family {family} names other files than the pinned ones: {named}")
    for entry in pinned:
        found = manager.findfont(font_manager.FontProperties(family=family, style="normal", weight=entry["weight"]),
                                 fallback_to_default=False)
        if found != entry["path"]:
            raise SystemExit(f"the family {family} at weight {entry['weight']} resolves to {found}, not to the pinned "
                             f"{entry['role']} file {entry['path']}")
    print(f"fonts: Fig. networks draws with {', '.join(e['path'] for e in pinned)} (sha256 checked)")
    plt.rcParams.update({"font.family": family, "mathtext.fontset": "cm", "axes.linewidth": 0.6})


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


# Round 4 (D): a street label's place, as fig_networks.json names it, turned into map coordinates with round 3's
# offsets (km): this far inside a map edge, right of a column street, above a row street.
LABEL_EDGE_KM, LABEL_BESIDE_KM, LABEL_ABOVE_KM = 0.04, 0.05, 0.08


def _draw_map(ax: Any, data: dict, crossings: dict) -> dict[str, Any]:
    """The street map with its numbered crossings, street labels, scale bar and north arrow; returns each street
    label's text artist by its words (round 4, D: placed as ``street_labels`` in the data says)."""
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
    entries = data["street_labels"]
    keys = sorted(k for k in t_ if k.startswith(("row_street_", "column_street_")))
    if sorted(e["key"] for e in entries) != keys or any(t_[e["key"]] != e["text"] for e in entries):
        raise ValueError("the street labels' places do not match the street names of the data")
    street_y = [km(*pts[i][0])[1] for i in range(len(pts))]
    street_x = [km(*pts[0][j])[0] for j in range(len(pts[0]))]
    labels = {}
    for e in entries:
        kind, n = e["key"].rsplit("_", 1)
        if e["x"] == "its street" and kind == "column_street":
            x = street_x[int(n)] + LABEL_BESIDE_KM
        else:
            x = {"map left edge": xmin + LABEL_EDGE_KM, "map right edge": xmax - LABEL_EDGE_KM}[e["x"]]
        if e["y"] == "its street" and kind == "row_street":
            y = street_y[int(n)] + LABEL_ABOVE_KM
        else:
            y = {"map top edge": ymax - LABEL_EDGE_KM}[e["y"]]
        labels[e["text"]] = ax.text(x, y, e["text"], ha=e["ha"], va=e["va"], fontsize=6.3, color=NET_INK2, zorder=8,
                                    bbox=label_box)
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
    return labels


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


# ---- Fig. networks, bottom panel (mockup r26, transcribed) --------------------------------------------------------
LANE = 1.0          # lane width, the drawing's unit
CORNER = 0.6        # kerb rounding at the corners, in lanes
KERB = "#9a9a9a"
PAINT = "#4d4d4d"   # painted lane arrows: dark, readable on the light road
MARK = "white"      # centre line, lane lines, stop lines
HALF_SPAN = 5.4     # lanes from the centre to the frame, the same in both drawings (one scale)
DRAW_IN = 1.45      # each drawing, inches


def _vec(side: str) -> tuple[float, float]:
    return SIDE[side]


def _lane_point(side: str, t: float, off: float, incoming: bool) -> tuple[float, float]:
    """Point on an arm at distance t from the centre, `off` lanes right of the centre line (driver's view)."""
    sx, sy = _vec(side)
    hx, hy = (-sx, -sy) if incoming else (sx, sy)   # direction of travel
    rx, ry = hy, -hx                                 # driver's right
    return sx * t + rx * off, sy * t + ry * off


def _intersection(rn: dict) -> tuple[dict, dict, tuple[float, float]]:
    i0 = _signalised(rn)[0]
    roads = {r["id"]: r for r in rn["roads"]}
    return i0, roads, (i0["point"]["x"], i0["point"]["y"])


def _lanes_by_side(rn: dict) -> tuple[dict, dict, dict]:
    """{side: n incoming lanes}, {side: n outgoing lanes}, {(side, lane): [movement types]} from the file."""
    i0, roads, c = _intersection(rn)
    n_in, n_out, moves = {}, {}, {}
    for rid in i0["roads"]:
        rd = roads[rid]
        side = _side_of(rn, rid, c) if rd["endIntersection"] == i0["id"] else None
        if side is not None:
            n_in[side] = len(rd["lanes"])
        else:
            # an outgoing road: its far end lies on the side it leaves to
            x, y = rd["points"][-1]["x"] - c[0], rd["points"][-1]["y"] - c[1]
            side_out = "E" if abs(x) > abs(y) and x > 0 else "W" if abs(x) > abs(y) else "N" if y > 0 else "S"
            n_out[side_out] = len(rd["lanes"])
    for rl in i0["roadLinks"]:
        side = _side_of(rn, rl["startRoad"], c)
        for ll in rl["laneLinks"]:
            moves.setdefault((side, ll["startLaneIndex"]), set()).add(rl["type"])
    return n_in, n_out, {k: sorted(v) for k, v in moves.items()}


def _selected_moves(rn: dict, k_selected: int) -> list[tuple[str, str, int]]:
    """(side, type, start lane) for each road link of the k-th non-empty phase (the icons' indexing)."""
    i0, _, c = _intersection(rn)
    phases = [ph for ph in i0["trafficLight"]["lightphases"] if ph["availableRoadLinks"]]
    out = []
    for k in phases[k_selected]["availableRoadLinks"]:
        rl = i0["roadLinks"][k]
        out.append((_side_of(rn, rl["startRoad"], c), rl["type"], rl["laneLinks"][0]["startLaneIndex"]))
    return out


def _paint_arrow(ax: Any, side: str, lane: int, kind: str, H: float) -> None:
    """The arrow painted on an incoming lane just before the stop line."""
    sx, sy = _vec(side)
    hx, hy = -sx, -sy
    lx, ly = -hy, hx                                   # driver's left
    t0, t1 = H + 1.95, H + 0.35
    if kind == "go_straight":
        p0 = _lane_point(side, t0, lane + 0.5, True)
        p1 = _lane_point(side, t1, lane + 0.5, True)
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=6.5, color=PAINT, lw=1.0,
                                     shrinkA=0, shrinkB=0, zorder=4))
    elif kind == "turn_left":
        # as painted on real roads: a long straight stem, a short right-angle bend, the head pointing sideways
        # on a short straight neck, its front edge level with the straight arrow's tip in the next lane
        off, bend, reach, t_head = lane + 0.78, 0.16, 0.62, H + 0.5
        p0 = _lane_point(side, t0, off, True)
        p1 = _lane_point(side, t_head + bend, off, True)
        corner = _lane_point(side, t_head, off, True)
        p2 = (corner[0] + lx * bend, corner[1] + ly * bend)
        p3 = (corner[0] + lx * reach, corner[1] + ly * reach)
        path = MPath([p0, p1, corner, p2, p3],
                     [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO])
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=6.5, color=PAINT, lw=1.0,
                                     joinstyle="round", zorder=4))
    elif kind == "turn_right":
        # the mirror of the left-turn arrow: the head points to the driver's right
        rx, ry = hy, -hx
        off, bend, reach, t_head = lane + 0.22, 0.16, 0.62, H + 0.5
        p0 = _lane_point(side, t0, off, True)
        p1 = _lane_point(side, t_head + bend, off, True)
        corner = _lane_point(side, t_head, off, True)
        p2 = (corner[0] + rx * bend, corner[1] + ry * bend)
        p3 = (corner[0] + rx * reach, corner[1] + ry * reach)
        path = MPath([p0, p1, corner, p2, p3],
                     [MPath.MOVETO, MPath.LINETO, MPath.CURVE3, MPath.CURVE3, MPath.LINETO])
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=6.5, color=PAINT, lw=1.0,
                                     joinstyle="round", zorder=4))
    else:
        raise ValueError(f"no painted arrow for {kind!r}")


def _phase_path(ax: Any, side: str, kind: str, lane: int, H: float) -> None:
    """One movement of the selected phase, from its lane across the junction into the exit arm."""
    start = _lane_point(side, H + 0.05, lane + 0.5, True)
    enter = _lane_point(side, H, lane + 0.5, True)
    if kind == "go_straight":
        out_side = {"N": "S", "S": "N", "E": "W", "W": "E"}[side]
        leave = _lane_point(out_side, H, lane + 0.5, False)
        end = _lane_point(out_side, H + 1.0, lane + 0.5, False)
        path = MPath([start, enter, leave, end], [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO])
    elif kind == "turn_right":
        out_side = {"W": "S", "S": "E", "E": "N", "N": "W"}[side]
        leave = _lane_point(out_side, H, lane + 0.5, False)
        end = _lane_point(out_side, H + 1.0, lane + 0.5, False)
        hx, hy = -_vec(side)[0], -_vec(side)[1]
        ox, oy = _vec(out_side)
        k = 0.55 * ((leave[0] - enter[0]) ** 2 + (leave[1] - enter[1]) ** 2) ** 0.5
        c1 = (enter[0] + hx * k, enter[1] + hy * k)
        c2 = (leave[0] - ox * k, leave[1] - oy * k)
        path = MPath([start, enter, c1, c2, leave, end],
                     [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO])
    else:
        out_side = LEFT_OF[side]
        leave = _lane_point(out_side, H, lane + 0.5, False)
        end = _lane_point(out_side, H + 1.0, lane + 0.5, False)
        hx, hy = -_vec(side)[0], -_vec(side)[1]
        c1 = (enter[0] + hx * H * 0.9, enter[1] + hy * H * 0.9)
        ox, oy = _vec(out_side)
        c2 = (leave[0] - ox * H * 0.9, leave[1] - oy * H * 0.9)
        path = MPath([start, enter, c1, c2, leave, end],
                     [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=9, color=BLUE, lw=1.9, zorder=6,
                                 joinstyle="round", capstyle="round"))


def selected_movements(rn: dict, k_selected: int = 1) -> set[tuple[str, str]]:
    """The movements (side, type) of the k-th non-empty phase of a file without right turns (the single)."""
    return {(side, kind) for side, kind, _ in _selected_moves(rn, k_selected)}


def draw_intersection(ax: Any, rn: dict, chosen: set[tuple[str, str]], half_span: float) -> None:
    """One intersection of a roadnet file at a common scale: `half_span` lanes from the centre to the frame.
    `chosen`: the straight and left movements of the selected phase. The one phase of this file that holds exactly
    them is found, and every movement it opens is drawn in blue, right turns included."""
    n_in, n_out, moves = _lanes_by_side(rn)
    sides = ("N", "E", "S", "W")
    if set(n_in) != set(sides) or set(n_out) != set(sides):
        raise ValueError("the drawing expects four arms with incoming and outgoing roads")
    H = max(n_in[s] for s in sides) * LANE
    L = half_span
    if L - H < 2.2:
        raise ValueError("the arms are too short for the painted arrows")
    lane_of = {(s, kinds[0]): lane for (s, lane), kinds in moves.items()}
    i0, _, c = _intersection(rn)
    links = i0["roadLinks"]
    found = [ph for ph in i0["trafficLight"]["lightphases"]
             if {(_side_of(rn, links[k]["startRoad"], c), links[k]["type"]) for k in ph["availableRoadLinks"]
                 if links[k]["type"] != "turn_right"} == chosen]
    if len(found) != 1:
        raise ValueError(f"{len(found)} phases of this file hold the selected movements {sorted(chosen)}")
    _draw_body(ax, n_in, n_out, moves, H, L)
    opened = sorted({(_side_of(rn, links[k]["startRoad"], c), links[k]["type"])
                     for k in found[0]["availableRoadLinks"]})
    for side, kind in opened:                       # all the phase opens in this file, right turns included
        _phase_path(ax, side, kind, lane_of[(side, kind)], H)
    ax.set_xlim(-L, L)
    ax.set_ylim(-L, L)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_body(ax: Any, n_in: dict, n_out: dict, moves: dict, H: float, L: float) -> None:
    sides = ("N", "E", "S", "W")
    road = ROAD
    # road surface: two arms crossing, the junction box between them
    ax.add_patch(Rectangle((-H, -L), 2 * H, 2 * L, color=road, lw=0, zorder=1))
    ax.add_patch(Rectangle((-L, -H), 2 * L, 2 * H, color=road, lw=0, zorder=1))
    r = CORNER
    for qx in (-1, 1):
        for qy in (-1, 1):
            cx, cy = qx * (H + r), qy * (H + r)
            ax.add_patch(Rectangle((min(qx * H, cx), min(qy * H, cy)), r, r, color=road, lw=0, zorder=1))
            ax.add_patch(Circle((cx, cy), r, color=SURFACE, lw=0, zorder=1.5))
            a0 = {(1, 1): 180, (-1, 1): 270, (-1, -1): 0, (1, -1): 90}[(qx, qy)]
            ax.add_patch(Arc((cx, cy), 2 * r, 2 * r, theta1=a0, theta2=a0 + 90, color=KERB, lw=0.7, zorder=3))
            ax.plot([cx, qx * L], [qy * H, qy * H], color=KERB, lw=0.7, zorder=3, solid_capstyle="butt")
            ax.plot([qx * H, qx * H], [cy, qy * L], color=KERB, lw=0.7, zorder=3, solid_capstyle="butt")
    for s in sides:
        # centre line, lane lines (incoming and outgoing), stop line across the incoming lanes
        a, b = _lane_point(s, H, 0, True), _lane_point(s, L, 0, True)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=MARK, lw=0.9, zorder=2, solid_capstyle="butt")
        for k in range(1, n_in[s]):
            a, b = _lane_point(s, H, k, True), _lane_point(s, L, k, True)
            ax.plot([a[0], b[0]], [a[1], b[1]], color=MARK, lw=0.5, zorder=2, dashes=(2.5, 2))
        for k in range(1, n_out[s]):
            a, b = _lane_point(s, H, k, False), _lane_point(s, L, k, False)
            ax.plot([a[0], b[0]], [a[1], b[1]], color=MARK, lw=0.5, zorder=2, dashes=(2.5, 2))
        a, b = _lane_point(s, H, 0.04, True), _lane_point(s, H, n_in[s] - 0.04, True)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=MARK, lw=1.5, zorder=2, solid_capstyle="butt")
        for lane in range(n_in[s]):
            kinds = moves.get((s, lane), [])
            if len(kinds) != 1:
                raise ValueError(f"lane {s}{lane} allows {kinds}; the drawing paints one movement per lane")
            _paint_arrow(ax, s, lane, kinds[0], H)


def draw_networks(out_dir: Path) -> dict[str, Any]:
    """Fig. networks: the map and the grid on top (v3, their size and place in inches unchanged), and r26's bottom
    panel: [the single intersection] [title, line, the 8 phases, the note] [one Hangzhou 4x4 intersection]. Since
    round 3 the note has two lines; since round 4 (D) "Xueyuan Rd" ends at the map's right edge. Returns the note's
    smallest gaps to the drawn content (``_note_gaps``) and every street label's gaps to the map's frame
    (``_street_label_gaps``)."""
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
    chosen = selected_movements(single, 1)
    W, H_OLD, B_OLD = 6.5, 4.6, 0.27 * 4.6
    LABEL = 0.36                                   # room above the drawings for their two-line labels
    B = DRAW_IN + LABEL
    Hf = H_OLD - B_OLD + B
    up = B - B_OLD

    def fx(x_in: float) -> float:
        return x_in / W

    def fy(y_in: float) -> float:
        return y_in / Hf

    _latin_modern()
    fig = plt.figure(figsize=(W, Hf))
    map_ax = fig.add_axes([0.0, fy(0.345 * H_OLD + up), 0.56, fy(0.60 * H_OLD)])
    street_labels = _draw_map(map_ax, data, crossings)
    _draw_grid(fig.add_axes([0.60, fy(0.345 * H_OLD + up), 0.40, fy(0.60 * H_OLD)]), hz, data, val)
    fig.text(0.28, fy(0.985 * H_OLD + up), t_["title_map"], ha="center", va="top", fontsize=8.6, color=NET_INK)
    fig.text(0.80, fy(0.985 * H_OLD + up), t_["title_grid"], ha="center", va="top", fontsize=8.6, color=NET_INK)
    fig.text(0.0, fy(0.335 * H_OLD + up), t_["attribution"], ha="left", va="top", fontsize=6.0, color="#7a7a7a")
    # the two drawings, at the two ends of the row, one scale
    drawings = {}
    for key, x_in, rn, head, sub in (("single", 0.0, single, t_["label_single"], t_["label_single_sub"]),
                                     ("hz4x4", W - DRAW_IN, hz, t_["label_hz4x4"], t_["label_hz4x4_sub"])):
        drawings[key] = fig.add_axes([fx(x_in), 0.0, fx(DRAW_IN), fy(DRAW_IN)])
        draw_intersection(drawings[key], rn, chosen, HALF_SPAN)
        # labels flush with the figure's outer edge, so a long label runs inwards, never past the frame
        ha, lx = ("left", fx(x_in)) if x_in == 0.0 else ("right", fx(x_in + DRAW_IN))
        fig.text(lx, fy(B), head, ha=ha, va="top", fontsize=7.6, color=NET_INK)
        fig.text(lx, fy(B - 0.15), sub, ha=ha, va="top", fontsize=6.4, color=NET_INK2)
    # the centre: title, line, the 8 icons, centred between the drawings
    pitch, icon = 0.052 * W, 0.046 * W             # inches, as the branch
    row = len(phases) * pitch - (pitch - icon)
    left = DRAW_IN + ((W - 2 * DRAW_IN) - row) / 2
    mid = DRAW_IN / 2
    ih = icon                                       # square icons
    icons = []
    for k, mv in enumerate(phases):
        icons.append(fig.add_axes([fx(left + k * pitch), fy(mid - ih / 2 - 0.16), fx(icon), fy(ih)]))
        _draw_phase(icons[-1], mv, BLUE if k == 1 else GREY)
    cx = fx(W / 2)
    # Round 3 (C): the note in two lines centred under the icons; the first line stands where round 2's one line
    # stood (its top found from that line, measured at 300 dpi), the second follows at the panel's line pitch.
    note_y = fy(mid - ih / 2 - 0.27)
    note_style = {"ha": "center", "fontsize": 6.6, "color": NET_INK2}
    note_top = _top_of_line(fig, cx, note_y, t_["note_right_1"], note_style)
    note = fig.text(cx, note_top, f"{t_['note_right_1']}\n{t_['note_right_2']}", va="top", multialignment="center",
                    linespacing=1.3, **note_style)
    fig.text(cx, fy(mid + ih / 2 + 0.52), t_["title_single"], ha="center", va="top", fontsize=8.6, color=NET_INK)
    fig.text(cx, fy(mid + ih / 2 + 0.30), t_["single_line"], ha="center", va="top", fontsize=6.6,
             color=NET_INK2, linespacing=1.3)
    gaps = _note_gaps(fig, note, {"hz4x4": [drawings["hz4x4"]], "single": [drawings["single"]], "icons": icons})
    if min(g["in"] for g in gaps.values()) <= 0:
        raise ValueError(f"Fig. networks: the note touches a drawing: {gaps}")
    labels = _street_label_gaps(fig, map_ax, street_labels, data["street_labels"])
    _save(fig, out_dir, "fig_networks", tight=True)
    note_record = {
        "dpi": MEASURE_DPI, "lines": [t_["note_right_1"], t_["note_right_2"]],
        **{f"gap_to_{key}_{unit}": g[unit] for key, g in gaps.items() for unit in ("in", "px")},
        "method": ("the smallest distance between the note's text extent and the extent of every patch, line and "
                   "text drawn in each set of axes (the drawing of Hangzhou 4x4, the drawing of the single "
                   "intersection, the eight phase icons), each clipped to its axes and padded by half its line "
                   "width, at 300 dpi before saving; px are pixels of the 300-dpi PNG (the crop moves, never "
                   "scales); a gap of zero or less stops the build")}
    return {"note": note_record, "street_labels": labels}


MEASURE_DPI = 300


def _at_dpi(fig: plt.Figure, dpi: float) -> Any:
    """A renderer for ``fig`` at ``dpi``; the caller restores the figure's own dpi before saving."""
    fig.set_dpi(dpi)
    return fig.canvas.get_renderer()


def _top_of_line(fig: plt.Figure, x: float, y: float, line: str, style: dict) -> float:
    """The top, in figure coordinates, of one line of text set with ``va="center"`` at (x, y): where round 2's note
    stood. Measured on a probe text that is removed again."""
    own = fig.dpi
    probe = fig.text(x, y, line, va="center", **style)
    renderer = _at_dpi(fig, MEASURE_DPI)
    top = probe.get_window_extent(renderer).y1
    probe.remove()
    fig_top = fig.transFigure.inverted().transform((0.0, top))[1]
    fig.set_dpi(own)
    return float(fig_top)


def _drawn_extents(ax: Any, renderer: Any, dpi: float) -> list[Any]:
    """Every patch, line and text drawn in ``ax`` (axis lines are off): its display extent, clipped to the axes and
    padded by half its line width, so a gap measured to it is never overstated."""
    from matplotlib.transforms import Bbox

    frame = ax.get_window_extent(renderer)
    boxes = []
    for artist in list(ax.patches) + list(ax.lines) + list(ax.texts) + list(ax.collections):
        if not artist.get_visible():
            continue
        extent = artist.get_window_extent(renderer)
        clipped = Bbox.intersection(extent, frame)
        if clipped is None:
            continue
        lw = artist.get_linewidth() if hasattr(artist, "get_linewidth") else 0.0
        lw = float(max(lw)) if hasattr(lw, "__len__") else float(lw or 0.0)
        pad = lw / 72.0 * dpi / 2.0
        boxes.append(Bbox.from_extents(clipped.x0 - pad, clipped.y0 - pad, clipped.x1 + pad, clipped.y1 + pad))
    return boxes


def _box_gap(a: Any, b: Any) -> float:
    """The distance between two boxes; zero or less where they touch or overlap (minus the smaller overlap)."""
    dx = max(b.x0 - a.x1, a.x0 - b.x1)
    dy = max(b.y0 - a.y1, a.y0 - b.y1)
    if dx > 0 and dy > 0:
        return math.hypot(dx, dy)
    return max(dx, dy)


def _note_gaps(fig: plt.Figure, note: Any, groups: dict[str, list[Any]]) -> dict[str, dict[str, float]]:
    """The smallest gap from the note to the drawn content of each group of axes, at 300 dpi, in inches and px."""
    own = fig.dpi
    renderer = _at_dpi(fig, MEASURE_DPI)
    text = note.get_window_extent(renderer)
    out = {}
    for key, axes in groups.items():
        boxes = [b for ax in axes for b in _drawn_extents(ax, renderer, MEASURE_DPI)]
        if not boxes:
            raise ValueError(f"no drawn content found in {key}")
        gap_in = round(min(_box_gap(text, b) for b in boxes) / MEASURE_DPI, 4)
        out[key] = {"in": gap_in, "px": round(gap_in * MEASURE_DPI, 1)}
    fig.set_dpi(own)
    return out


def _street_label_gaps(fig: plt.Figure, ax: Any, texts: dict[str, Any], entries: list[dict]) -> dict[str, Any]:
    """Round 4 (D.2): each street label's drawn box (its text and its white box) against the map's frame, at 300 dpi
    after a full draw, so the map's equal aspect is applied and every white box is placed. The frame's inner edge is
    the map axes' box less half the spine width. Per label: the four gaps, the smallest and its side, in inches and in
    px of the 300-dpi PNG. A label not named as moved at zero or less stops the build (the brief: stop and report);
    a moved label must lie inside, at least as far from the frame as the other labels at the map's top edge."""
    from matplotlib.transforms import Bbox

    own = fig.dpi
    fig.set_dpi(MEASURE_DPI)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    half = max(s.get_linewidth() for s in ax.spines.values()) / 72.0 * MEASURE_DPI / 2.0
    inner = Bbox.from_extents(frame.x0 + half, frame.y0 + half, frame.x1 - half, frame.y1 - half)
    exact, labels = {}, {}
    for e in entries:
        text = texts[e["text"]]
        box = Bbox.union([text.get_window_extent(renderer), text.get_bbox_patch().get_window_extent(renderer)])
        gaps = {"left": box.x0 - inner.x0, "right": inner.x1 - box.x1, "bottom": box.y0 - inner.y0,
                "top": inner.y1 - box.y1}
        exact[e["text"]] = min(gaps.values()) / MEASURE_DPI
        gaps_in = {side: round(g / MEASURE_DPI, 4) for side, g in gaps.items()}
        smallest = min(gaps_in.values())
        labels[e["text"]] = {"gaps_in": gaps_in, "smallest_gap_in": smallest,
                             "smallest_gap_px": round(smallest * MEASURE_DPI, 1),
                             "side": min(gaps_in, key=gaps_in.get)}
    fig.set_dpi(own)
    crossing = {n: exact[n] for n in exact if n not in {e["text"] for e in entries if "moved" in e} and exact[n] <= 0}
    if crossing:
        raise ValueError(f"Fig. networks: a street label crosses the map's frame (stop and report): {crossing}")
    top_row = [e["text"] for e in entries if e["y"] == "map top edge" and "moved" not in e]
    required = max(exact[n] for n in top_row)
    for e in entries:
        if "moved" in e and (exact[e["text"]] <= 0 or exact[e["text"]] < required - 1e-6):
            raise ValueError(f"Fig. networks: {e['text']!r} lies {exact[e['text']]:.6f} in inside the frame; the "
                             f"other labels at its edge lie {required:.6f} in inside")
    return {"dpi": MEASURE_DPI, "required_in": max(labels[n]["smallest_gap_in"] for n in top_row),
            "labels": labels,
            "method": ("each street label's drawn box (the union of its text extent and its white box) against the "
                       "inner edge of the map's frame (the map axes' box less half the spine width), on all four "
                       "sides, at 300 dpi after a full draw before saving; px are pixels of the 300-dpi PNG (the crop "
                       "moves, never scales); required_in is the largest smallest gap of the other labels at the map's "
                       "top edge, which the moved label must reach; a gap of zero or less stops the build")}


# ---- Fig. context (as r17_context.py, sketch v1) ---------------------------------------------------------------
LABEL_SIZE = 7.4    # Fig. context's row labels, pt


def _label_heights(one: str, two: str) -> tuple[float, float]:
    """The heights, in inches at 300 dpi, of a row label of Fig. context in one line and in two lines, in the label's
    font; measured on probe texts in a probe figure that is closed again."""
    probe = plt.figure(figsize=(1.0, 1.0))
    texts = [probe.text(0.5, 0.5, s, ha="left", va="center", fontsize=LABEL_SIZE, color=INK1) for s in (one, two)]
    renderer = _at_dpi(probe, MEASURE_DPI)
    heights = [t.get_window_extent(renderer).height / MEASURE_DPI for t in texts]
    plt.close(probe)
    return heights[0], heights[1]


def draw_context(out_dir: Path) -> dict[str, Any]:
    """Fig. context: the means of K in a strip, then the trend and K = 20 minus K = 1 with their intervals on one
    axis. Round 4 (C, gate R4 remark 3): the trend's label takes a second line, its weights, in the label's font, and
    the axis names its quantity. Both bands grow by the second line's measured height (the two-line label against the
    one-line label, at 300 dpi), so the label keeps round 3's padding; the figure grows by twice that. What stands above
    the bands keeps its distance from the top, what stands below them its distance from the bottom, and the gap
    between the bands stays. Returns the bands and the figure's height for the measurement."""
    data = _load(out_dir / "data" / "fig_context.json")
    t_ = data["text"]
    val = _values(out_dir)
    shown = {v["id"]: v["shown"] for v in data["values"]}
    RULE, BAND = "#c2c2c2", "#f4f4f4"
    W, H3, BAND3, BETWEEN = 6.5, 1.95, 0.24, 0.04     # round 3's height and band; the gap between the bands
    VMIN, VMAX = -1.0, 3.2
    X0, X1 = 2.45, 4.60

    def x_of(v: float) -> float:
        return X0 + (v - VMIN) / (VMAX - VMIN) * (X1 - X0)

    _sans()
    trend, k20 = data["rows"]
    trend_label = f"{trend['label']}\n{t_['row_trend_weights']}"
    one, two = _label_heights(trend["label"], trend_label)
    band = round(BAND3 + (two - one), 4)
    H = round(H3 + 2 * (band - BAND3), 4)
    up = H - H3
    y_trend = 1.14 + up - band / 2                  # round 3: the trend band's top at 1.14, 0.81 in under the top
    y_k20 = y_trend - band - BETWEEN                # its band's bottom stays at 0.62
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def t(x: float, y: float, s: str, **kw: Any) -> None:
        kw.setdefault("fontsize", LABEL_SIZE)
        kw.setdefault("color", INK1)
        kw.setdefault("va", "center")
        ax.text(x, y, s, zorder=5, **kw)

    xs = [X0 + 0.25 + i * 0.86 for i in range(len(data["k_means"]))]
    t(0.08, 1.80 + up, t_["strip_title"], color=INK2)
    t(0.08, 1.60 + up, t_["strip_ylabel"], color=INK2)
    for i, (x, km) in enumerate(zip(xs, data["k_means"])):
        t(x, 1.80 + up, shown[f"fig_context.level.{i}"], ha="center", fontweight="bold")
        t(x, 1.60 + up, shown[km["id"]], ha="center")
    ax.plot([0.08, W - 0.05], [1.45 + up, 1.45 + up], color=RULE, lw=0.6)

    z = x_of(0)
    t(0.08, 1.28 + up, t_["header"], color=INK2)
    t(z - 0.07, 1.28 + up, t_["left"], ha="right", color=INK2, fontsize=6.8)
    t(z + 0.07, 1.28 + up, t_["right"], ha="left", color=INK2, fontsize=6.8)
    xn = 5.55
    t(xn, 1.28 + up, t_["interval_header"], ha="center", color=INK2)
    for row, y, label, value_key in ((trend, y_trend, trend_label, "value_trend"),
                                     (k20, y_k20, k20["label"], "value_k20_minus_k1")):
        p, lo, hi = val[row["point"]], val[row["low"]], val[row["high"]]
        if not VMIN <= lo <= hi <= VMAX:
            raise ValueError(f"{row['key']} falls outside the drawn axis")
        ax.add_patch(Rectangle((0.05, y - band / 2), W - 0.10, band, fc=BAND, ec="none", zorder=0))
        t(0.08, y, label)
        ax.plot([x_of(lo), x_of(hi)], [y, y], color=INK1, lw=1.2, solid_capstyle="butt", zorder=3)
        for e in (lo, hi):
            ax.plot([x_of(e), x_of(e)], [y - 0.045, y + 0.045], color=INK1, lw=1.0, zorder=3)
        ax.plot([x_of(p)], [y], marker="o", markersize=5.2, color=INK1, markeredgecolor="white",
                markeredgewidth=0.6, zorder=4)
        t(xn, y, t_[value_key], ha="center")
    ax.plot([z, z], [0.56, 1.18 + up], color=INK2, lw=0.9, zorder=2)
    ax.plot([X0, X1], [0.52, 0.52], color=RULE, lw=0.6)
    for label in data["scale_labels"]:
        v = _number(label)
        ax.plot([x_of(v)] * 2, [0.52, 0.49], color=RULE, lw=0.6)
        t(x_of(v), 0.41, label, ha="center", fontsize=6.8, color=INK2)
    t((X0 + X1) / 2, 0.25, t_["axis"], ha="center", fontsize=6.8, color=INK2)
    _save(fig, out_dir, "fig_context")
    return {"dpi": MEASURE_DPI, "round3_height_in": H3, "round3_band_in": BAND3,
            "one_line_label_in": round(one, 4), "two_line_label_in": round(two, 4),
            "band_in": band, "trend_band_in": band, "k20_band_in": band, "gap_between_bands_in": BETWEEN,
            "figure_height_in": H,
            "method": ("the trend's label in one line and in two lines (with its weights), measured in the label's "
                       "font at 300 dpi; each band is round 3's 0.24 in plus the difference, rounded to 1e-4 in, so "
                       "the label keeps round 3's padding; the figure grows by twice the band's growth")}


def draw_all(out_dir: Path) -> dict[str, Any]:
    """The three figures; returns what the measurement records of their layout (round 3: Fig. networks' note;
    round 4: Fig. networks' street labels and Fig. context's bands)."""
    draw_overview(out_dir)
    networks = draw_networks(out_dir)
    bands = draw_context(out_dir)
    note, labels = networks["note"], networks["street_labels"]["labels"]
    print(f"figures: 3 PDF and 3 PNG in {out_dir / 'figures'}; Fig. networks' note: "
          f"{note['gap_to_hz4x4_in']} in ({note['gap_to_hz4x4_px']} px) from the Hangzhou 4x4 drawing; street labels' "
          f"smallest gaps (in): { {n: g['smallest_gap_in'] for n, g in labels.items()} }; Fig. context: bands "
          f"{bands['band_in']} in, height {bands['figure_height_in']} in")
    return {"fig_networks_note": note, "fig_networks_street_labels": networks["street_labels"],
            "fig_context_bands": bands}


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


LATEX_PASSES = 2   # round 4, the revised brief (MEASUREMENT): a second pass resolves references within one document


def _pdflatex(cwd: Path, name: str, env: dict[str, str]) -> None:
    """pdflatex on one document, ``LATEX_PASSES`` times: the second pass reads the labels the first wrote, so a
    reference between objects of the same document shows its number, and a reference to an object outside it stays
    "??" (round 4, the revised brief). A preview's second pass reads only its own .aux, written by its first."""
    for _ in range(LATEX_PASSES):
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


MARKS = ("s0", "s1", "t1")   # round 3 (A.5): caption start, end of the sentence, caption end
SENTENCE_LINE_LIMIT = 2


def _caption_span(tex: str) -> tuple[int, int]:
    """Start and end (exclusive) of the argument of a float's one ``\\caption{...}``, by brace matching."""
    if tex.count("\\caption{") != 1:
        raise ValueError("a float must hold exactly one \\caption")
    start = tex.index("\\caption{") + len("\\caption{")
    depth, i = 1, start
    while depth:
        depth += {"{": 1, "}": -1}.get(tex[i], 0) if tex[i - 1] != "\\" else 0
        i += 1
    return start, i - 1


def _marked(tex: str, name: str, sentence_tex: str) -> str:
    """A main object's float with the three position marks in its caption (round 3, A.5); nothing else changes."""
    start, end = _caption_span(tex)
    caption = tex[start:end]
    if not caption.startswith(sentence_tex + " "):
        raise ValueError(f"{name}: the caption does not open with its sentence")
    mark = {m: f"\\mfourmark{{{name}.{m}}}" for m in MARKS}
    body = mark["s0"] + sentence_tex + mark["s1"] + caption[len(sentence_tex):] + mark["t1"]
    return tex[:start] + body + tex[end:]


def _references(out_dir: Path, aux: str, log: str) -> list[dict[str, str]]:
    """Round 4, the revised brief: every \\ref in the seven main objects, in the order the measured pages set them, and
    what it shows in main.pdf after the second pass: the label's number when an object of the document defines it
    (read from main.aux), otherwise "??". The labels the second pass's log reports undefined must be exactly those
    shown as "??", or the build stops."""
    labels = dict(re.findall(r"^\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux, flags=re.M))
    out = []
    for name, rel in OBJECTS:
        tex = (out_dir / f"{rel}.tex").read_text(encoding="utf-8")
        for label in re.findall(r"\\ref\{([^}]*)\}", tex):
            out.append({"object": name, "label": label, "shows": labels.get(label, "??")})
    undefined = set(re.findall(r"Reference `([^']*)' on page", log.replace("\n", "")))
    if undefined != {r["label"] for r in out if r["shows"] == "??"}:
        raise ValueError(f"the measurement's references and its log disagree: {out}; undefined: {sorted(undefined)}")
    return out


def _lines(y_first: float, y_last: float, baselineskip: float, what: str) -> int:
    """Lines from the first mark's baseline down to the last's, both counted; the drop must be whole baselines."""
    steps = (y_first - y_last) / baselineskip
    if abs(steps - round(steps)) > 0.05 or steps < -0.05:
        raise ValueError(f"{what}: the marks are {y_first - y_last:.3f} pt apart, not a whole number of "
                         f"baselines of {baselineskip} pt")
    return int(round(steps)) + 1


def measure(out_dir: Path, layout: dict[str, Any] | None = None) -> None:
    style_dir = os.environ.get("TMLR_STYLE_DIR")
    if not style_dir:
        raise SystemExit("--measure needs TMLR_STYLE_DIR (the TMLR style checkout)")
    style = Path(style_dir)
    sty_sha = hashlib.sha256((style / "tmlr.sty").read_bytes()).hexdigest()
    commit = subprocess.run(["git", "-C", str(style), "rev-parse", "HEAD"], check=True, capture_output=True,
                            text=True).stdout.strip()
    sentences = _load(out_dir / "data" / "conclusions.json")["sentences"]
    env = _tex_env()
    env["TEXINPUTS"] = f".:{style}//:"
    with tempfile.TemporaryDirectory(prefix="m4-measure-") as tmp:
        work = Path(tmp)
        shutil.copyfile(MEASURE_TEX, work / "main.tex")
        shutil.copyfile(out_dir / "numbers.tex", work / "numbers.tex")
        for sub in ("tables", "figures"):
            (work / sub).mkdir()
            (work / "marked" / sub).mkdir(parents=True)
            for f in (out_dir / sub).iterdir():
                if f.suffix in (".tex", ".pdf"):
                    shutil.copyfile(f, work / sub / f.name)
        for name, rel in OBJECTS:
            tex = (out_dir / f"{rel}.tex").read_text(encoding="utf-8")
            (work / "marked" / f"{rel}.tex").write_text(_marked(tex, name, sentences[name]["tex"]), encoding="utf-8")
        _pdflatex(work, "main", env)
        log = (work / "main.log").read_text(encoding="latin-1")
        aux = (work / "main.aux").read_text(encoding="latin-1")
        (out_dir / "measure").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "main.pdf", out_dir / "measure" / "main.pdf")
    references = _references(out_dir, aux, log)
    found = dict(re.findall(r"^M4DIM (\S+) ([0-9.]+)pt$", log, flags=re.M))
    marks = re.findall(r"^M4POS (\S+) (-?\d+)$", log, flags=re.M)
    positions = {key: int(sp) / 65536.0 for key, sp in marks}
    if len(marks) != len(positions) or set(positions) != {f"{n}.{m}" for n, _ in OBJECTS for m in MARKS}:
        raise ValueError(f"each position mark must be written exactly once: {sorted(k for k, _ in marks)}")
    sep = float(found["floatsep"])
    baselineskip = float(found["smallbaselineskip"])
    objects: dict[str, dict[str, Any]] = {}
    for name, _ in OBJECTS:
        box, body = float(found[f"height.{name}"]), float(found[f"body.{name}"])
        if float(found[f"marked.{name}"]) != box:
            raise ValueError(f"{name}: the marked copy is {found[f'marked.{name}']} pt high, the object {box} pt")
        entry: dict[str, Any] = {"box_in": round(box / PT_PER_IN, 3), "body_in": round(body / PT_PER_IN, 3),
                                 "caption_in": round((box - body) / PT_PER_IN, 3),
                                 "height_in": round((box + sep) / PT_PER_IN, 3)}
        if f"width.{name}" in found:
            natural = float(found[f"width.{name}"]) / PT_PER_IN
            entry["natural_width_in"] = round(natural, 3)
            entry["natural_height_in"] = round(float(found[f"naturalheight.{name}"]) / PT_PER_IN, 3)
            entry["scale_to_text_width"] = round(float(found["textwidth"]) / PT_PER_IN / natural, 3)
        y = {m: positions[f"{name}.{m}"] for m in MARKS}
        entry["sentence_lines"] = _lines(y["s0"], y["s1"], baselineskip, f"{name}, sentence")
        entry["technical_lines"] = _lines(y["s1"], y["t1"], baselineskip, f"{name}, technical part")
        entry["caption_lines"] = _lines(y["s0"], y["t1"], baselineskip, f"{name}, caption")
        objects[name] = entry
    too_long = {n: o["sentence_lines"] for n, o in objects.items() if o["sentence_lines"] > SENTENCE_LINE_LIMIT}
    text_height = round(float(found["textheight"]) / PT_PER_IN, 3)
    total = round(sum(o["height_in"] for o in objects.values()), 3)
    heights = {
        "format_version": "m4-measure/1.0",
        "what": ("the height of each of the seven objects set in the TMLR template at the text width: the box height "
                 "plus depth (caption included) plus the float separation \\textfloatsep (natural length); body_in is "
                 "the object set without its caption and caption_in the difference (the caption with its skip); "
                 "figures at the text width, so a figure wider than the text is scaled down (scale_to_text_width; "
                 "natural_width_in and natural_height_in: the figure file's own size). Round 3: sentence_lines, "
                 "technical_lines (counting the line the sentence ends on) and caption_lines are counted on the "
                 "pages of main.pdf from position marks in each caption, with \\small's baselineskip "
                 "(caption_baselineskip_pt); fig_networks_note: the note's smallest gaps to the drawn content, "
                 "measured in the figure layer. Round 4: fig_networks_street_labels, each street label's drawn box "
                 "against the map's frame, and fig_context_bands, Fig. context's bands and height, both measured in "
                 "the figure layer; latex_passes, the pdflatex passes over the measurement document and over each "
                 "preview, and references, every reference in the seven objects with what it shows in main.pdf (a "
                 "number inside the document, \"??\" outside it)"),
        "tmlr_commit": commit,
        "tmlr_sty_sha256": sty_sha,
        "text_height_in": text_height,
        "text_width_in": round(float(found["textwidth"]) / PT_PER_IN, 3),
        "float_separation_in": round(sep / PT_PER_IN, 3),
        "caption_baselineskip_pt": baselineskip,
        "objects": objects,
        "total_in": total,
        "total_pages": round(total / text_height, 3),
        "latex_passes": LATEX_PASSES,
        "references": references,
    }
    for key in ("fig_networks_note", "fig_networks_street_labels", "fig_context_bands"):
        if layout and key in layout:
            heights[key] = layout[key]
    (out_dir / "measure" / "heights.json").write_text(json.dumps(heights, indent=1) + "\n", encoding="utf-8")
    print(f"measurement: {total} in = {heights['total_pages']} pages of {text_height} in; sentence lines "
          f"{ {n: o['sentence_lines'] for n, o in objects.items()} }")
    if too_long:
        raise SystemExit(f"a conclusion sentence takes more than {SENTENCE_LINE_LIMIT} lines: {too_long} "
                         "(round 3, A.5: stop and report; no sentence is changed to fit)")
