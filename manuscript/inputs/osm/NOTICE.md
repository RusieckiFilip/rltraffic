# The OpenStreetMap extract in this folder

`hz4x4_osm_compact.txt` is an extract of OpenStreetMap data. It is © OpenStreetMap contributors and is available
under the Open Database License (ODbL). **It is not covered by this repository's licence.**

The attribution, word for word as every figure drawn from the extract prints it:

Map data © OpenStreetMap contributors, available under the Open Database License (https://www.openstreetmap.org/copyright).

## What the file is

- **Source:** OpenStreetMap, fetched through the Overpass API on 2026-12-16: the roads and the waterways of the area
  of Hangzhou 4x4 (Gudang Sub-district, Hangzhou).
- **This copy:** a byte copy of the paper master's extract, 30,994 bytes, no final newline,
  sha256 `c2b67d3e8e8443ebc151da5048f8aceab6a4fbbd2a069c04a3f90be5dad348d6`
  (checked by `tests/test_m4_generated.py`).
- **Format:** one line per way, `class|x,y x,y ...`, with integer coordinates
  `x = (lon - 120.08) * 10^5` and `y = (lat - 30.27) * 10^5`.
- **Classes:** `U`, `R`, `S`, `P`, `T` and `M` are road classes; the figure draws them from the lightest (`U`) to
  the heaviest (`P`, `T` and `M` alike). `W` is a waterway. A suffix after the class letter marks a bridge (`b`) or a
  tunnel (`t`); tunnels are not drawn. Class `A` (water polygons) is skipped.

The crossing coordinates in `../hz4x4_crossings.json` are positions of OpenStreetMap nodes (the shared nodes of the
named roads), so the same attribution and licence apply to them.

## Where it is used

`manuscript/objects/m4_figures.py` draws the street map of Fig. networks from this file and prints the attribution
above under the map. Nothing else reads it.
