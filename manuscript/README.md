# manuscript/ — the figures and tables of paper module 4 (drafts)

This folder makes the drafts of the paper's seven main objects and of the appendix tables from committed files. Every
number an object prints is taken from a record under `docs/data/` (or a scenario file under `scenarios/`) by a rule
that `generated/sources.json` names; nothing is typed by hand, and no statistic is computed beyond two reductions the
module's brief allows (the means of Fig. context and the seed spread of Tab. spatial attention). The captions carry
only their technical part, marked **DRAFT**; each caption's conclusion sentence is a placeholder that the paper
master writes with the author.

The seven objects: Fig. overview, Fig. networks, Tab. status, Tab. results, Fig. context, Tab. spatial attention and
Tab. transfer. The appendix drafts (`appendix_*`) sit outside the page measurement.

## Layout

| Path | What it holds |
|---|---|
| `inputs/` | Transcriptions from the paper master's files (`status_table.json`, `names.json`, `hz4x4_crossings.json`, `register_anchors.json`), each with its source's sha256 and version or title line; `osm/` holds a byte copy of the OpenStreetMap extract with its licence notice (`osm/NOTICE.md`: ODbL, not this repository's licence). |
| `objects/make_objects.py` | The one command (below). |
| `objects/m4_data.py`, `m4_numbers.py`, `m4_appendix.py` | The data layer: every shown number as an element with its rule, the tables' LaTeX, the figures' strings, `numbers.tex`. Standard library and numpy only. |
| `objects/m4_figures.py` | The figure layer (matplotlib), the previews (`pdflatex`, `pdftoppm`) and the page measurement (the TMLR style). |
| `objects/check_numbers.py` | Sorts every printed number against the register (below). |
| `measure/main.tex` | The measurement document: the seven objects in the TMLR template, no prose. |
| `generated/` | Everything the command writes; committed, never edited by hand. |

There is no `__init__.py` anywhere under `manuscript/`: it is not a package and is not shipped.

## The command

From the repository root, with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`:

```bash
python manuscript/objects/make_objects.py --data-only   # text outputs only: numbers.tex, sources.json,
                                                        # tables/*.tex, figures/*.tex, data/*.json
python manuscript/objects/make_objects.py               # also figures/*.pdf, *.png and previews/*.png
TMLR_STYLE_DIR=/path/to/tmlr-style-file \
python manuscript/objects/make_objects.py --measure     # also measure/heights.json and measure/main.pdf
RLTRAFFIC_PAPER_DIR=/path/to/paper \
python manuscript/objects/check_numbers.py              # writes generated/numbers_check.json
```

`--data-only` needs the standard library and numpy (the project's interpreter). The figures need matplotlib, which is
**not** a dependency of this repository: the drafts were drawn with matplotlib 3.11.0 in a separate environment, and
nothing about it enters `pyproject.toml` or `requirements-frozen.txt`. The previews and the measurement need
`pdflatex` and `pdftoppm`; the TMLR style is read from `TMLR_STYLE_DIR` and never copied here. `--out DIR` writes
somewhere else.

The output is deterministic: a second run writes the same bytes (the PDF and PNG metadata carry no date and no tool
version). `tests/test_m4_generated.py` runs `--data-only` into a temporary folder and requires every committed text
file to come out byte for byte.

## The number check

`check_numbers.py` reads the register (`LOGIC_M2_v2.26.md` in `RLTRAFFIC_PAPER_DIR`) and sorts every printed number
into one of three classes:

1. **agrees**: the register states it, at the register's rounding (`inputs/register_anchors.json` names the row and
   quotes the place; the sign is reversed only for K = 20 minus K = 1, and recorded so);
2. **disagrees**: the command exits non-zero, and the disagreement is reported, never resolved by choosing a side;
3. **not stated by the register**: the number comes from a record that the register's Evidence column names for one of
   the number's rows, or it is a design number or a scenario fact taken from a committed file; these are listed for
   the paper master.

It also checks every transcription in `inputs/` against its source (sha256, version line, quotes). The result, with
the register's sha256 and version line, is `generated/numbers_check.json`.

## The tests

`tests/test_m4_generated.py` and `tests/test_m4_objects.py` read only committed files: no simulator, no corpus, no
`output/`, no `paper/`, no matplotlib and no TeX, so they run in CI as they are and none skips.

## Names and markers

The reader-visible names follow the paper's list (the fixed-time plan, the MaxPressure controller, per-link and
per-lane MaxPressure, the normalised score ρ, unseen perturbed traffic flows, the mixed dataset, context length K,
target return, spatial attention, the single intersection, Grid 4×4, Hangzhou 4×4, the 4×4 networks, behaviour
policy). The double dagger marks what was added after the results: Hangzhou 4×4, the random data collected again,
per-lane MaxPressure and equal exposure on the 4×4 networks.
