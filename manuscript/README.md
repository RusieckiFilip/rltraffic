# manuscript/ — the figures and tables of paper module 4 (drafts)

This folder makes the drafts of the paper's seven main objects and of the appendix tables from committed files. Every
number an object prints is taken from a record under `docs/data/` (or a scenario file under `scenarios/`) by a rule
that `generated/sources.json` names; nothing is typed by hand, and no statistic is computed beyond what the module's
briefs allow: three reductions (the means of Fig. context, the seed spread of Tab. spatial attention and, since round
2, the plain mean of an arm's rows after its self-check, `generated/data/appendix_self_check.json`) and the seven
exploratory leader differences of Tab. results (`objects/m4_separation.py`, the p8_1 method unchanged, written to
`generated/data/leader_separation_exploratory.json` and labelled "exploratory, added after the results, changing no
registered verdict"). Each of the seven main captions opens with its conclusion sentence as the author accepted it on
2026-12-18 (round 3; `inputs/conclusions.json`: the sentence, the same with a slot for each counted number, and each
slot's element and rule), followed by a short technical part (at most 50 words; Tab. results 56). Each appendix
caption still opens with a two-line placeholder for its sentence. `generated/data/captions.json` counts the words,
and `generated/data/conclusions.json` records each printed sentence and the checks of its claims on the records.

Round 4 (2026-12-18, the fixes after gate R4) changed four things and nothing else:
- Tab. results' sentence, as the author changed it that day; `inputs/conclusions.json` records the change with its
  reasons.
- In Tab. status, H3's second clause on Grid 4×4 points to Tab. transfer. The data layer checks that the register's
  status cell still gives both reasons.
- Fig. context's trend names its weights, the coefficients of the trend's arms in p8_1, checked against the
  figure's K averages; its axis names its quantity.
- In Fig. networks, "Xueyuan Rd" ends inside the map's frame. Every street label's gap to the frame is measured
  in `generated/measure/heights.json`.

Round 5 (2026-12-19, after the first `/review` before the merge) pinned the fonts and changed no generated file. Fig.
networks draws its text with two Latin Modern files pinned by path and sha256 in `inputs/fonts.json`, and the build
checks the faces each figure's PDF embeds. Before round 5, Fig. networks' face came from the order of matplotlib's
font cache (see "The command").

Round 6 (2026-12-19, after the second `/review`) changed documentation only. It added `figure_environment.txt`, the
figure environment on the author's machine, and corrected this README on the two environments, on matplotlib's font
cache and on the conditions under which the figures come out byte for byte (see "The command").

The seven objects: Fig. overview, Fig. networks, Tab. status, Tab. results, Fig. context, Tab. spatial attention and
Tab. transfer. The appendix drafts (`appendix_*`) sit outside the page measurement.

## Layout

| Path | What it holds |
|---|---|
| `inputs/` | Transcriptions from the paper master's files (`status_table.json`, `names.json`, `hz4x4_crossings.json`, `register_anchors.json`), each with its source's sha256 and version or title line; `conclusions.json` (round 3), the author's accepted sentences, which transcribe no file; `fonts.json` (round 5), Fig. networks' two pinned font files (path, sha256, PostScript name) and the faces each figure's PDF embeds, read by the figure layer only, which transcribes no file either; `osm/` holds a byte copy of the OpenStreetMap extract with its licence notice (`osm/NOTICE.md`: ODbL, not this repository's licence). |
| `objects/make_objects.py` | The one command (below). |
| `objects/m4_data.py`, `m4_numbers.py`, `m4_appendix.py` | The data layer: every shown number as an element with its rule, the tables' LaTeX, the figures' strings, `numbers.tex`. Standard library and numpy only. |
| `objects/m4_separation.py` | The round-2 driver: the leader separation of the seven rows of Tab. results without a final interval in p8_1. Imports `offline/final_statistic.py` (and through it torch); imported only inside `build_all`. |
| `objects/m4_figures.py` | The figure layer (matplotlib) with its font checks (round 5), the previews (`pdflatex`, `pdftoppm`) and the page measurement (the TMLR style). |
| `objects/check_numbers.py` | Sorts every printed number against the register (below). |
| `measure/main.tex` | The measurement document: the seven objects in the TMLR template, no prose; since round 3 it also counts each caption's lines from position marks in marked copies of the seven objects. |
| `figure_environment.txt` | The figure environment on the author's machine, read on 2026-12-19 (round 6): Python and every package of venv-m4 with its version, pdfTeX and poppler, the Liberation Sans files, and where the TMLR style and the Latin Modern files are recorded. A record only: no code reads it. |
| `generated/` | Everything the command writes; committed, never edited by hand. |

There is no `__init__.py` anywhere under `manuscript/`: it is not a package and is not shipped.

## The command

From the repository root, with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. The paths are those of the author's machine:

```bash
OUT="$(mktemp -d)"                    # a new, empty output folder: a check never writes into manuscript/generated
.venv/bin/python manuscript/objects/make_objects.py --data-only --out "$OUT"
                                      # text outputs only: numbers.tex, sources.json, tables/*.tex, figures/*.tex,
                                      # data/*.json
MPLCONFIGDIR="$(mktemp -d)" \
TMLR_STYLE_DIR=/home/filip/tmlr-style-file \
/home/filip/venv-m4/bin/python \
    manuscript/objects/make_objects.py --figures-only --measure --out "$OUT"
                                      # figures/*.pdf, *.png, previews/*.png, measure/heights.json and
                                      # measure/main.pdf, with matplotlib's font cache built afresh (below)
RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper \
.venv/bin/python manuscript/objects/check_numbers.py --generated "$OUT"     # writes numbers_check.json there
diff -r manuscript/generated "$OUT"   # prints nothing when every file came out byte for byte
```

The one command runs in two interpreters (round 2). `--data-only` needs numpy and the project's own dependencies:
since round 2 it imports `offline/final_statistic.py`, and through it torch, so it runs with the project's
interpreter. The figures need matplotlib 3.11.0, which the repository already pins: the optional `viz` extra in
`pyproject.toml` and `requirements-frozen.txt` pin it (since `7aee68f`), and module 4 changes neither file. The
drafts are drawn with it from a separate environment without torch, `/home/filip/venv-m4`. The project's `.venv` also
has matplotlib 3.11.0. Drawn there, `fig_overview.pdf`, `fig_context.pdf` and `measure/main.pdf` come out with other
bytes, while the faces, the PNGs, the previews and `heights.json` stay the same. The two environments differ in
fontTools (4.63.0 in the `.venv`, 4.69.1 in venv-m4), which matplotlib uses to subset the PDFs' Type 42 fonts, and
also in Pillow, contourpy, kiwisolver, pyparsing, packaging and python-dateutil (the `.venv` has the versions
`requirements-frozen.txt` pins). So the figure step runs in venv-m4, whose package set `figure_environment.txt`
records (round 6).

`--figures-only` draws from the text outputs already in the output folder, after checking that every committed file
`sources.json` names still has the sha256 recorded there. Without either flag both layers run in one interpreter that
has both. The previews and the measurement need `pdflatex` and `pdftoppm`; the TMLR style is read from
`TMLR_STYLE_DIR` and never copied here. Since round 4 each document is compiled twice, so a reference
between objects of one document shows its number (in `measure/main.pdf`, Tab. status's pointer to Tab. transfer); a
reference to an object outside the document, as in every preview, stays "??". `generated/measure/heights.json`
records each reference with what it shows.

**The output folder.** `--out DIR` and `check_numbers.py --generated DIR` name it, and both default to
`manuscript/generated`, the committed files. A build that stops leaves the files it has already written in its output
folder: each figure's PNG and PDF are written before its faces are checked. So a check builds into a new folder given
with `--out`, as above, never into `manuscript/generated`. To rewrite the committed files, run the same commands
without `--out` and `--generated`, once they have passed into a new folder.

**matplotlib's font cache.** The figure step gives matplotlib a new, empty `MPLCONFIGDIR`, so that matplotlib builds
its font cache afresh for the run. A cache written before Liberation Sans was installed does not list it, and
matplotlib never rescans a cache of its own version: it then draws in DejaVu Sans, its fallback, where Liberation Sans
belongs, and the build stops. On the author's machine, `~/.cache/matplotlib/fontlist-v3.11.0.json` is such a cache:
it dates from 2026-06-24, and `fonts-liberation` was installed on 2026-12-17. With that cache matplotlib first warns,
many times, `findfont: Font family 'Liberation Sans' not found.`, and the build stops at the first figure, with:

```
fig_overview: the PDF embeds the faces ['DejaVuSans', 'DejaVuSans-Bold'], but inputs/fonts.json lists ['LiberationSans', 'LiberationSans-Bold']; the build stops (round 5, A.3c)
```

DejaVu faces in this message mean that matplotlib did not find Liberation Sans. If the figure step ran without a new
`MPLCONFIGDIR`, its cache may be stale: run it again as above. If the message comes with a cache built afresh,
Liberation Sans is not installed where matplotlib looks. Either way the stopped build has left Fig. overview's PNG and
PDF, drawn in DejaVu Sans, in its output folder.

The text outputs are deterministic: a second run writes the same bytes. `tests/test_m4_generated.py` runs
`--data-only` into a temporary folder and requires every committed text file to come out byte for byte.

The figures, the previews and the measurement come out byte for byte under these conditions, all of them those of the
author's machine:
- the two pinned Latin Modern files: `inputs/fonts.json` (paths and sha256);
- Liberation Sans 2.1.5 (the package `fonts-liberation`), known to matplotlib's font cache;
- venv-m4's package set: `figure_environment.txt`;
- pdfTeX and poppler as `figure_environment.txt` records them;
- the TMLR style's commit and the `.sty`'s sha256: `generated/measure/heights.json`.

On another machine the build still checks the faces, and no number depends on any of these conditions, but the bytes
may differ. The build checks the pinned files and the faces, and stops otherwise:
- `inputs/fonts.json` gives the pinned files' paths and sha256. Before drawing, each file must exist with its sha256,
  and Fig. networks' family resolves to these two files alone, whatever matplotlib's font cache holds.
- After saving, each figure's PDF must embed exactly the faces `fonts.json` lists for it: LM Roman 6 Regular and LM
  Roman 5 Bold in Fig. networks, Liberation Sans and Liberation Sans Bold in the other two. Liberation Sans silently
  replaced by DejaVu Sans stops the build too.

The PDF and PNG metadata carry no date and no tool version.

Before round 5, Fig. networks' face came from the order of matplotlib's font cache. Its bytes, and those of its
preview and of the measurement, reproduced only with one old font cache, the one every build of rounds 1–4 used.

## The number check

`check_numbers.py` reads the register (`LOGIC_M2_v2.26.md` in `RLTRAFFIC_PAPER_DIR`) and sorts every printed number
into one of three classes:

1. **agrees**: the register states it, at the register's rounding (`inputs/register_anchors.json` names the row and
   quotes the place; the sign is reversed only for K = 20 minus K = 1, and recorded so; K = 20 minus K = 2, the
   second reversal, is class 3 and recorded the same way in the report's `reversals`);
2. **disagrees**: the command exits non-zero, and the disagreement is reported, never resolved by choosing a side;
3. **not stated by the register**: the number comes from a record that the register's Evidence column names for one of
   the number's rows, or it is a design number or a scenario fact taken from a committed file, or (round 3) a count
   for a conclusion sentence by the rule `inputs/conclusions.json` names; these are listed for the paper master.

It also checks every transcription in `inputs/` against its source (sha256, version line, quotes); `conclusions.json`
and `fonts.json` are not transcriptions. The result, with the register's sha256 and version line, is
`generated/numbers_check.json`.

## The tests

`tests/test_m4_generated.py`, `tests/test_m4_objects.py`, `tests/test_m4_round2.py`, `tests/test_m4_round3.py`,
`tests/test_m4_round4.py` and `tests/test_m4_round5.py` read only committed files: no simulator, no corpus, no
`output/`, no `paper/`, no matplotlib and no TeX, so they run in CI as they are and none skips. `test_m4_round2.py`
imports the driver (and through it torch, a declared dependency) for its reproduction test. `test_m4_round3.py` holds
the seven accepted sentences itself and checks each counted number and each claim check by its own route.
`test_m4_round4.py` checks round 4's four fixes. `test_m4_round5.py` reads the faces each committed figure PDF embeds
from its bytes and compares them with `inputs/fonts.json`; it also ties every cell of Tab. results to the method its
header names, and compares `numbers_check.json` entry by entry with `sources.json`. The drawn checks of the figures,
a street label against the map's frame and the bands of Fig. context, run at build time in the figure layer, and the
tests read what `generated/measure/heights.json` records of them. The font checks also run at build time, but
`heights.json` does not record them; `test_m4_round5.py` reads the faces from the committed PDFs instead.

## Names and markers

The reader-visible names follow the paper's list (the fixed-time plan, the MaxPressure controller, per-link and
per-lane MaxPressure, the normalised score ρ, unseen perturbed traffic flows, the mixed dataset, context length K,
target return, spatial attention, the single intersection, Grid 4×4, Hangzhou 4×4, the 4×4 networks, behaviour
policy). The double dagger marks what was added after the results: Hangzhou 4×4, the random data collected again,
per-lane MaxPressure and equal exposure on the 4×4 networks.
