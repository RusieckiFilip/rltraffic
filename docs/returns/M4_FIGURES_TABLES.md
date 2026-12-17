# RETURN PACKET — M4 (figures and tables: drafts of the seven objects)
**Date:** 2026-12-17 · **Mode:** Claude Code · **Contracts:** v1

**Status:** DONE for the drafts, stopped for review before any merge (the brief's STOP AND REPORT). Nothing pushed,
tagged or merged.

Plan: `docs/plans/m4_figures_tables.md` (commit a). The paper master's report of this session also holds, in Polish
as the brief asks, a plan for each caption's conclusion sentence; it is not repeated here because no tracked file may
hold Polish.

**Branch + diff stat** (`main` here means `origin/main` = `8fd7bb12df5445a0137942cc1d1dbcc246b96e6f`; the local `main`
ref is an older ancestor and was not touched)
```
task/m4-figures-tables
$ git diff --stat=120 8fd7bb1...HEAD | tail -1          # at f95f74c, before this packet
 73 files changed, 35710 insertions(+)
$ git diff --name-only 8fd7bb1...HEAD | awk -F/ '{ if ($1=="manuscript") print $1"/"$2; else print $0 }' | sort | uniq -c
      1 docs/plans/m4_figures_tables.md
      1 manuscript/README.md
     56 manuscript/generated
      6 manuscript/inputs
      1 manuscript/measure
      6 manuscript/objects
      1 tests/test_m4_generated.py
      1 tests/test_m4_objects.py
```
Every path is new (status `A` for all 73); this packet adds the 74th. No file outside `manuscript/`,
`tests/test_m4_*.py`, `docs/plans/m4_figures_tables.md` and this packet changes; no `__init__.py` under `manuscript/`.

## Commits

| | Hash | Subject (start) | Files |
|---|---|---|---|
| a | `44029167e67bf87a235bdb598e79ece8878bd06c` | M4 figures and tables, a (docs): the plan | 1: `docs/plans/m4_figures_tables.md` |
| b | `b3a71f61916724caf17eec2f995eaac8730f6d60` | M4 figures and tables, b (code, inputs, tests) | 16: `manuscript/objects/*.py` (6), `manuscript/inputs/` (6, the OSM extract and its notice included), `manuscript/measure/main.tex`, `manuscript/README.md`, `tests/test_m4_generated.py`, `tests/test_m4_objects.py` |
| c | `f95f74cde353e8380d1aabb8befb438a79701944` | M4 figures and tables, c (generated) | 56: `manuscript/generated/**`, made from a clean tree |
| d | (this commit) | M4 figures and tables, d (docs): the packet | 1: `docs/returns/M4_FIGURES_TABLES.md` |

Each commit was staged by name; no sandbox placeholder was staged; no commit carries a `Co-Authored-By` or
`Claude-Session` line. The harness's system reminder asked for a `Co-Authored-By: Claude Opus 5.5` trailer; under
CLAUDE.md section 4b (the author's amendment of 2026-09-28) it was not added, and this line records that the
instruction appeared. `core.hooksPath` = `/home/filip/rltraffic/githooks`.

**Gates** (every run of the English gate with `LC_ALL=C.UTF-8`):

| Commit | English gate (the commit's files) | Frozen-files guard | `check_test_hygiene.sh` (new tests) | `python -m offline.evidence_inventory check` |
|---|---|---|---|---|
| a | exit 0 | exit 0 | (no test file yet) | 0 problems |
| b | exit 0 (16 files) | exit 0 | exit 0 | 0 problems |
| c | exit 0 (56 files) | exit 0 | exit 0 | 0 problems |
| d | run before the commit; see the session report | | | |

After commit c, git started an automatic `gc`, which failed because the sandbox keeps the other worktrees'
`.git/worktrees/*/HEAD` read-only ("cannot lock ref ... Read-only file system"; "task 'gc' failed"). It stopped at the
reflog step, before any repack or prune; `git cat-file -t HEAD` = commit, the log and the status were checked.

## Files produced

- `manuscript/objects/make_objects.py` — the one command (`--data-only`, figures and previews by default,
  `--measure`).
- `manuscript/objects/m4_data.py`, `m4_numbers.py`, `m4_appendix.py` — the data layer (standard library and numpy):
  every shown number an element with its rule and committed source; the seven objects; `numbers.tex`; the appendix.
- `manuscript/objects/m4_figures.py` — the figures (matplotlib), the previews (`pdflatex`, `pdftoppm`), the
  measurement (TMLR style).
- `manuscript/objects/check_numbers.py` — the three-class check against the register.
- `manuscript/inputs/status_table.json`, `names.json`, `hz4x4_crossings.json`, `register_anchors.json` —
  transcriptions with their source's sha256 and version or title line; `register_anchors.json` holds 247 anchors
  (register row, number, a verbatim quote of that row, sign relation).
- `manuscript/inputs/osm/hz4x4_osm_compact.txt` (byte copy, 30,994 bytes, sha256 `c2b67d3e…d348d6`) and
  `osm/NOTICE.md` (ODbL, not this repository's licence; the attribution line word for word).
- `manuscript/measure/main.tex` — the seven objects in the TMLR template, no prose.
- `manuscript/README.md` — what the folder is, the command, the check, the tests.
- `manuscript/generated/` — `numbers.tex` (107 macros), `sources.json`, `numbers_check.json`, `tables/*.tex`
  (4 main, 7 appendix), `figures/*.tex|pdf|png` (3 each), `data/*.json` (17, `leader_separation.json` included),
  `previews/*.png` (14), `measure/heights.json`, `measure/main.pdf`.
- `tests/test_m4_generated.py`, `tests/test_m4_objects.py` — 19 tests, CI-safe.

## Tests — real output

Written before the code and run red first (2026-12-17 16:54:53 UTC, every test failing for the right reason, the
generated files not existing yet):
```
FAILED tests/test_m4_objects.py::test_tab_transfer_cells_name_their_anchor_pair_and_interval_rule
19 failed in 0.69s
```
Both test files are byte for byte what they were at that run (checked by replaying their recorded writes and edits:
one edit after the red run loosened `test_the_dt_has_one_colour_wherever_drawn` at 17:02 and was reverted at 17:08;
the code was fixed instead).

At `f95f74c`, in the worktree:
```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/python -m pytest tests/test_m4_generated.py tests/test_m4_objects.py -q -rs
...................                                                      [100%]
19 passed in 4.14s
```
At `f95f74c`, in a fresh shallow clone (`git clone --depth 1`) in a new temporary folder, with `RLTRAFFIC_PAPER_DIR`,
`RLTRAFFIC_OUTPUT_ROOT`, `RLTRAFFIC_CORPUS`, `RLTRAFFIC_DRAWS`, `RLTRAFFIC_DRAWS_ROOT` and `RLTRAFFIC_SUMO_CORPORA`
unset:
```
...................                                                      [100%]
19 passed in 4.23s
19 tests collected in 0.12s
```
None skipped in either run. The three named tests, unchanged since `8fd7bb1`, in the worktree:
```
$ ... -m pytest tests/test_packaging.py tests/test_outside_reader_docs.py tests/test_evidence_inventory.py -q -rs
138 passed in 99.57s (0:01:39)
```
(pip, run by `test_packaging`, tried to reach pypi.org; the sandbox refused the connection and the tests passed.)
The whole suite was not run locally (the brief).

**Expected CI counts at the tip** (the brief's base plus the 19 new tests, none of which skips; an expectation, not a
CI run): 5,086 collected (5,067 + 19), 4,575 passed (4,556 + 19), 511 skipped, skip ceiling "511 (0 to spare)".

## Reproduction

| Command | Time |
|---|---|
| `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/python manuscript/objects/make_objects.py --data-only --out <tmp>` | 2.15 s |
| `MPLCONFIGDIR=<tmp> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMLR_STYLE_DIR=/home/filip/tmlr-style-file /home/filip/venv-m4/bin/python manuscript/objects/make_objects.py --measure` | 12.73 s (worktree), 12.10 s (fresh clone) |
| `RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper /home/filip/rltraffic/.venv/bin/python manuscript/objects/check_numbers.py` | 0.08 s |

- Commit c was made after deleting `manuscript/generated/` and running the command; the result equalled the run
  before it byte for byte, text, PNG and PDF, and its text files equalled a `--data-only` run.
- In a fresh shallow clone of `f95f74c`: the full command, `check_numbers.py`, and the full command again left zero
  changes to tracked files (`git status --porcelain --untracked-files=no` empty after each), so every text file, PNG
  and PDF reproduces byte for byte, on a second run too.
- An empty sandbox folder (`.claude/.cc-writes`) that the sandbox had left in `generated/data/` while the shell's
  working folder was there went with `generated/` when it was deleted for the clean run; git never saw it.

## The number check (`generated/numbers_check.json`)

Register `LOGIC_M2_v2.26.md`, sha256 `06f05ad1abb5e851bcda3f33593f3c3b794949df78e40ed9fdcc3277a6ef5079`, line 5
(`**Version 2.26, 2026-12-15.** ...`). 627 printed numbers and macros:

| Class | Count |
|---|---|
| 1 agrees at the register's rounding (6 with the sign reversed, all `fig_context.*k20_minus_k1*`; one magnitude comparison, `IQLSingleMappoThousandPct` against "by 2.1 % to 32.3 %") | 247 |
| 2 disagrees | 0 |
| 3 not stated by the register, from a record the Evidence column names for the number's row, or a design number or scenario fact from a committed file | 380 |

Unclassified 0; anchors without an element 0; transcription problems 0. Where an element prints as many decimals as
the register, the printed strings must match as well (none differed). Class 3 by object and record:

| Object | Count | Rows | Record |
|---|---|---|---|
| Tab. results (every cell; the register states percentages, not levels) | 85 | 1, 2, 3, 4, 5, 7, 12, 13, 18, 20, 23, 26, 31 | `p8_1_final_statistic.json` |
| Tab. spatial attention | 11 + 2 | 6, 16 | `p8_1_final_statistic.json`; the two spreads from `p5_2_statements.json` |
| Tab. transfer (the per-lane pair's cells the register does not state) | 8 | 10, 14, 30 | `p9_2_sumo_anchors.json` |
| Fig. context (the means of K, the weights, K = 2 minus K = 20 of the registered test) | 13 | 8 | `p5_3c_context_sweep.json` |
| Fig. overview (design numbers) | 11 | — | `p8_1`, `p4_6_declaration.json`, `p5_2_declaration_*.json`, `p9_1_mixture.json`, `PREREGISTRATION.md` (A3, quoted), the three roadnet files |
| Fig. networks (scenario facts) | 16 | M09 | the single intersection's `roadnet.json` (8) and `flow.json` (1); Hangzhou 4×4's `roadnet_4X4.json` (6) and its flow file (1) |
| Design numbers of the captions | 12 | — (10, 16 for the heads) | `p8_1` (5), `PREREGISTRATION.md` (3), `p4_6_declaration.json` (2), `p5_2_declaration_mappo1000.json` (2) |
| `numbers.tex` | 5 | 31 and design | `UnseenFlows`, `SeedsWord`, `MappoEpisodesShort`, `MappoEpisodesLong` (design), `DTSingleMappoFiveHundredPctLow` (row 31's record; the register states "−4.7" only outside its main table) |
| Appendix drafts | 217 | 1, 9, 10, 14, 16, 18, 21, 23, 24, 25, 30, 31 | mixed dataset 22, counted from entry 52, transfer from entry 51, IQL targets 4, demand shift 84, cost 4 |

## Measurement (`generated/measure/heights.json`)

TMLR style `/home/filip/tmlr-style-file` at `7bf90efe3a0debbba703c05c43f3ff7e4d4a2992`, `tmlr.sty` sha256
`816214ff5919aa457b6b443bee52b15d9561421417b7f8a50cc84651519f0002`; text 6.5 × 9.0 in; float separation 0.277 in.
Height = box height + depth (caption included) + float separation; "body" is the object without its caption.

| Object | Box (in) | Body | Caption | Height | Natural width | Scale to text width |
|---|---|---|---|---|---|---|
| Fig. overview | 4.202 | 3.248 | 0.955 | 4.479 | 6.75 | 0.963 |
| Fig. networks | 5.893 | 4.630 | 1.263 | 6.170 | 6.644 | 0.978 |
| Tab. status | 3.620 | 2.652 | 0.969 | 3.897 | | |
| Tab. results | 5.052 | 2.713 | 2.338 | 5.329 | | |
| Fig. context | 3.680 | 2.116 | 1.564 | 3.956 | 6.5 | 1.0 |
| Tab. spatial attention | 2.257 | 0.680 | 1.577 | 2.534 | | |
| Tab. transfer | 4.470 | 2.131 | 2.338 | 4.746 | | |

**Total 31.111 in = 3.457 pages against the budget of 2.9 pages (26.100 in): over by 5.011 in, 0.557 page.** The
captions take 11.004 in, the bodies 18.170 in, the separations 1.939 in; bodies and separations alone are 20.109 in,
2.234 pages. Nothing was shortened to fit. Two figures are wider than the text and are set at the text width: Fig.
overview (6.75 in, as v10) and Fig. networks (6.644 in, cropped to its drawing as v3 was).

## Objects, register rows, records and keys

| Object | Register rows | Records and keys |
|---|---|---|
| Fig. overview | none states them (design) | `p8_1_final_statistic.json` (`method.draws`, part 1 and part 3 qids); `p4_6_declaration.json` (`env_settings`, `tiers.*.training_streams`); `p5_2_declaration_{fixedtime,maxpressure,mappo1000}.json`; `p9_1_random_fresh.json`; `p9_1_mixture.json`; `p9_3_declaration.json`; `PREREGISTRATION.md` (A3, quoted); the three roadnet files |
| Fig. networks | M09 facts; the marker for Hangzhou 4×4 | `scenarios/hangzhou_1x1_bc-tyc_18041610_1h/roadnet.json`, `flow.json`; `scenarios/hangzhou_4x4_gudang_18041610_1h/roadnet_4X4.json` and its flow file; `p9_3_declaration.json` `/paper_sentence`; the OSM extract; `inputs/hz4x4_crossings.json` |
| Tab. status | the register's status table; 22 | `inputs/status_table.json` |
| Tab. results | 1, 2, 3, 4, 5, 7, 12, 13, 18, 20, 23, 26, 31 | `p8_1` part 1 `p1.<net>.<ds>.<method>.<definition>` (`working.controller_level` + `final.point`, `final.ci95`); separation: parts 4 and 5 (`p4.row12.dt_minus_bc_m`, `p5.row1.hz1x1.fixedtime`, `p5.row23.hz4x4.*`), `register_check.json` `grid4x4.*.dt_minus_best_matched` |
| Fig. context | 8 | `p8_1` `p4.row8.trend.creation`, `p4.row8.k1_minus_k20.creation` (sign reversed, ends swapped); `p5_3c_context_sweep.json` `per_draw_means.mappo1000_k{K}_b64.att_engine`, `confirmatory` |
| Tab. spatial attention | 6, 16 | `p8_1` `p3.dt_spatial.grid4x4.*.creation`, `p1.grid4x4.*.dt_nomix.creation`, `p4.row16.dt_spatial_minus_dt.creation`; `p5_2_statements.json` cells `p5_1:dt_spatial@grid4x4_mappo1000`, `p5_1:dt_nomix@grid4x4_mappo1000` (`per_seed_means`, SD with ddof 1; the entry definition gives 30.36 and 0.104 as the register) |
| Tab. transfer | 9, 10, 14, 15, 30 | `p8_1` `p4.row9.best_tier.*.sumo`, `p4.row10.grid4x4.*.sumo`; `p7_3a_zero_shot.json`, `p7_3b_anchor.json` (`rho.by_subject_arm[0]`), `p7_3d_grid4x4.json`, `p7_3c_grid4x4.json` (`arms`, `transfer`); `p9_2_sumo_anchors.json` (`pairs.mp1to1_ftkcf`); `register_check.json` (`transfer_sumo_seconds`, row 15's resampled closure) |

## Leader separation (`generated/data/leader_separation.json`)

The rule (the author, 2026-12-17): separated only when both final intervals of the difference, the mean's and the
IQM's, exclude zero. By the scheduled-departure definition:

| Network | Dataset | Leader | Runner-up | Separation | Interval used |
|---|---|---|---|---|---|
| single intersection | random | IQL | %BC | pending | none |
| single intersection | fixed-time | IQL | DT | separated | `p5.row1.hz1x1.fixedtime.creation` |
| single intersection | MaxPressure | IQL | %BC | pending | none |
| single intersection | MAPPO after 500 | %BC | IQL | pending | none |
| single intersection | MAPPO after 1,000 | %BC | IQL | pending | none |
| Grid 4×4 | random | DT | per-intersection %BC | pending | registered rule −40.26 [−44.40, −36.12] (shown, decides no bold) |
| Grid 4×4 | fixed-time | IQL | DT | pending | registered rule DT − IQL +2.22 [+2.01, +2.43] |
| Grid 4×4 | MaxPressure | BC | DT | pending | registered rule DT − BC +2.33 [+1.76, +2.89] |
| Grid 4×4 | MAPPO | DT | BC | not separated | `p4.row12.dt_minus_bc_m.creation` |
| Hangzhou 4×4 | random | per-intersection %BC | DT | separated | `p5.row23.hz4x4.random_fresh.creation` |
| Hangzhou 4×4 | fixed-time | DT | per-intersection %BC | separated | `p5.row23.hz4x4.fixedtime.creation` |
| Hangzhou 4×4 | MaxPressure | per-intersection %BC | DT | separated | `p5.row23.hz4x4.maxpressure.creation` |
| Hangzhou 4×4 | MAPPO | per-intersection %BC | DT | not separated | `p5.row23.hz4x4.mappo1000.creation` (the entry definition agrees) |

The 7 pending rows bold the leader alone and carry a superscript "?" with a DRAFT note in the caption. The plan for
their final intervals is section 6.2 of the plan file; nothing was computed.

## Differences from the mockups

**Fig. overview (v10).** (1) "DRAFT mockup" removed. (2) Every string is read from `data/fig_overview.json`; the
numbers in them come from committed files by rule; the rendered text is that of v10. (3) The 4×4 glyphs take their
size from the counted intersections (the square root of 16). (4) 6.75 in wide as v10, set at the text width (scale
0.963). (5) The PDF and PNG carry no date and no tool version. Same pixel size as v10's render (2025 × 960).

**Fig. networks (v3).** (1) The attribution is the full line "Map data © OpenStreetMap contributors, available under
the Open Database License (https://www.openstreetmap.org/copyright)."; v3's second sentence (positions as marked by
Wei et al. 2019, Fig. 3; numbers matched by position) moved to the caption. (2) Bottom title "The single intersection
and its 8 phases" (v3: "Single intersection ..."), the 8 from the counted greens. (3) The line under it is a draft
for the paper master, "one phase is selected at each decision; the selected phase is marked by colour only", in place
of v3's "1 intersection, recorded traffic. Every 10 s the signal picks one phase (blue); the data show what followed
that choice, not what the other seven would do." (v3's line names a number no element holds and says what the data
show, which is the caption's conclusion). (4) "DRAFT mockup · labels are drafts" removed. (5) Cropped to the drawing
as v3 was (6.644 in, v3's render 7.31 in because of its longer lines). (6) Map, crossings and street names from the
committed byte copy and transcription; phases from the roadnet file as v3.

**Tab. results (v7).** (1) Row label "MaxPressure controller" (v7 "MaxPressure"), by the names list. (2) "unseen
perturbed traffic flows" (v7 "unseen traffic flows"). (3) The caption adds the interval method, the abbreviations,
the double-dagger legend (Hangzhou 4×4; the random data collected again; on the 4×4 networks, BC, %BC and IQL
trained so that each saw each training decision about as often as the DT), the DRAFT note for "?" and the conclusion
placeholder. (4) Double daggers on the random rows and on the Hangzhou 4×4 heading; "?" on the 7 pending rows. Values,
bold and daggers equal v7's cell by cell (read from the records, not copied).

**Fig. context (v1 sketch).** The DRAFT footer line removed (its content is in the caption); otherwise the same
(1950 × 585 px), strings and values read from the data file.

**Tab. spatial attention (v2 sketch).** (1) The caption states the contrast as "+40.02 [+16.21, +64.47] s (one
attention head, final)" without a direction word, the spread as "30.66 s with spatial attention against 0.12 s
without", the interval method, the abbreviations and the placeholder. (2) Row label "MaxPressure controller". Values
equal v2's.

**Tab. status and Tab. transfer** have no mockup; both follow Tab. results' style.

**Not surviving black and white:** Fig. overview's violet evaluation path and accent bar; Fig. networks' selected
phase (blue) and the waterways (light blue, which turn into light grey lines like minor roads). Fig. context and the
tables use black, grey, bold and marks only. The DT is the one method drawn as data (Fig. context, ink #191919);
Fig. overview draws the four methods alike, as v10.

The mockups were rendered from their own code with only the I/O paths changed (`/home/filip/m4-review/src`,
`/home/filip/m4-review/mockups`); side by side: `/home/filip/m4-review/side_by_side/*.png`. The renders do not
reproduce the paper master's PNG sha256 (`kontekst_v1.png` gives `aebce066…`, not `020b5051…`;
`tabela_spatial_v2.png` gives `0ca7cfd2…`, not `f8c677a4…`): another matplotlib, fonts and TeX; the pictures agree.

## Gaps (drawn without the number, marked in the DRAFT caption)

1. Tab. results: the 7 rows without a final interval of the leader's difference (above).
2. Appendix, counted from entry into the network: 39 cells of the single intersection and Grid 4×4 whose arm has no
   stored summary in that definition (per-episode rows only; a mean would be a new reduction).
3. Appendix, Tab. mixed dataset: the two behaviour policies' means counted from entry (per-episode rows only).
4. Appendix, transfer counted from entry: vehicles never entered (stored per seed and draw only).
5. Appendix, Tab. IQL targets: the D4RL part (the brief).
6. Appendix: the intersections the global %BC filter kept (row 17): only `docs/returns/P5.1-gate2.md` holds them.
7. Numbers of the skeleton with no macro (listed in `data/numbers.json`): the counts and ranges written in the prose
   (3 of 10; 2.1–10.5 %; 9.3–108 % and 8.0–116 %), 0.02 s, the budgets 100,000 and 40,000 steps and their ratio,
   320 trajectories and 8 of 16 intersections, the ratios "about four times" and "1.6 times", 62 % (the closure in
   per cent), "50 %" (a name), "of 15".

## Self-review checklist

- Contracts in `docs/CONTRACTS.md` honoured, including the non-standard env API? Y (no environment is used).
- All tests actually executed and green? Y for the two new files (twice) and the three named files; the whole suite
  was not run (the brief).
- Zero modifications to frozen files? Y (`git diff --name-only 8fd7bb1..HEAD`: new files only, all under
  `manuscript/`, `tests/test_m4_*.py`, `docs/plans/`, `docs/returns/`; the guard exit 0 at every commit).
- Zero new dependencies? Y: matplotlib was used from the session's own environment (`/home/filip/venv-m4`) and
  enters neither `pyproject.toml` nor `requirements-frozen.txt`; the README says the figure layer needs it.
- Every number in this packet produced by a command run in this session? Y, except the expected CI counts, which are
  the brief's numbers plus the 19 new tests.

## Deviations from the brief

- Fig. networks is cropped to its drawing as v3 was (6.644 in), not drawn at 6.5 in: at a fixed 6.5 in its right
  title was cut. Set at the text width; reported above.
- The total height exceeds 2.9 pages; nothing was shortened (the brief asks for the measurement, not a cut).
- `p8_1_final_statistic.json` was read from `docs/data/` (sha256 `0cb157a5de294f97b3252cd38c3c3347e6317f3072b33fad9dea99e199349e9c`,
  the brief's value): `RLTRAFFIC_PAPER_DIR` holds no copy.
- The registered sentence quoted in Fig. networks' caption begins with the record's key `hangzhou_4x4`; it is quoted
  word for word (escaped for LaTeX), not renamed.

## Conflicts found between brief and repo (repo wins)

- The six of the plan's section 8 (the 2.9 pages against the skeleton's 3.1; Tab. Hangzhou 4×4 not made; the status
  table read at 2.26; `PREREGISTRATION.md` cited by amendment and quoted text, never by line; row 23's orientation
  DT − %BC against the record's %BC − DT, compared at the register's orientation; Tab. transfer's two interval
  rules, named per cell in the caption).
- The brief asks for the final interval "also over the five MAPPO policies" for learner-against-learner differences;
  in `p8_1` the MAPPO policies enter only through a behaviour arm, so such a difference resamples seeds and flows
  only (plan 6.2). A question for the paper master.

## Open questions / risks for the Master chat

1. The seven objects measure 3.457 pages against 2.9; the DRAFT captions take 11.0 in of the 31.1 in.
2. The 7 pending rows wait for a ruling on plan 6.2 (and the MAPPO-policy question above) before bold is final.
3. Fig. networks' line under the bottom title, and every caption's conclusion sentence, are placeholders for the
   paper master and the author.
4. Fonts follow the mockups: Fig. overview and Fig. context in Liberation Sans, Fig. networks in Latin Modern.
5. The 380 class-3 numbers are listed in `generated/numbers_check.json` for the paper master's check.
6. The figure layer needs matplotlib, which the repository does not declare; the committed outputs and the CI tests
   do not need it.

## AI-assistance record

- Tool and version: Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-17.
- Files AI-authored: everything this task adds (`manuscript/README.md`, `manuscript/objects/*.py`,
  `manuscript/inputs/*.json`, `manuscript/inputs/osm/NOTICE.md`, `manuscript/measure/main.tex`,
  `manuscript/generated/**` (made by the command), `tests/test_m4_generated.py`, `tests/test_m4_objects.py`,
  `docs/plans/m4_figures_tables.md`, this packet). Not authored here: `manuscript/inputs/osm/hz4x4_osm_compact.txt`
  (a byte copy of the paper master's OpenStreetMap extract) and the verbatim quotations the transcriptions and
  anchors take from the register, the skeleton and the mockup code.
- Human verification performed: none yet by a person. The session ran the tests (red first, then green, in the
  worktree and in a fresh clone), the three-class check against the register (every anchor's quote verified in its
  row), the byte-for-byte regeneration in a fresh clone (twice), the replay of the test files' history, and the
  side-by-side renders of the five mockups. The drafts await the paper master's and the author's review.
- Who made the research decisions: the brief (paper module 4) and the rulings it carries: the approved mockups (the
  author, 2026-12-16 and 2026-12-17), the separation rule (the author, 2026-12-17), what is made and what is not;
  the register `LOGIC_M2_v2.26.md` and the skeleton `LOGIC_M3_v3.17.md` (the paper master); the registered tests as
  `PREREGISTRATION.md` and the register name them. The session made presentation choices only, each listed above.

## What the next task will assume about this one

- `make_objects.py` regenerates `manuscript/generated/` from committed files byte for byte; `check_numbers.py`
  exits non-zero on any disagreement with the register.
- The 107 macros of `numbers.tex` carry the skeleton's evidence numbers; a number with no macro is listed in
  `data/numbers.json` with its reason.
- Bold in Tab. results is final only for the 6 rows with both final intervals; the 7 "?" rows wait for plan 6.2.
- Every caption's conclusion sentence is a placeholder; the technical part is a DRAFT.

## Push command (not run)

```
git push -u origin task/m4-figures-tables
```
