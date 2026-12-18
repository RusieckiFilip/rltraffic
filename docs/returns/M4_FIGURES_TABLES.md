# RETURN PACKET — M4 (figures and tables: drafts of the seven objects)
**Date:** 2026-12-17 · **Mode:** Claude Code · **Contracts:** v1

**Round 2 (2026-12-18)** is the section "Round 2" at the end of this file; where it differs from a round-1 section,
it holds.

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

---

# Round 2 (2026-12-18): the seven rows, the appendix, short captions, the new bottom panel of Fig. networks

**Date:** 2026-12-18 · **Mode:** Claude Code · **Contracts:** v1 · **Brief:** "PAPER MODULE 4, ROUND 2" (decisions of
2026-12-17) · **Plan:** `docs/plans/m4_figures_tables.md`, section "Round 2" (commit e).

**Status:** DONE, stopped for review before any merge (the brief's STOP AND REPORT). Nothing pushed, tagged or merged.
The round-1 sections above are left as they were recorded at `8e4b8c2`; where round 2 changes a fact, this section
holds.

## R2 Commits

| | Hash | Subject (start) | Files |
|---|---|---|---|
| e | `88e15275aedb721f60a47b2cf3015fab90cea163` | M4 round 2, e (docs): the plan's round-2 section | 1: `docs/plans/m4_figures_tables.md` |
| f | `2a688580a2f09e9a7b1d2e70896ebb50a21da6de` | M4 round 2, f (code, inputs, tests) | 12: `manuscript/objects/m4_separation.py` (new), `make_objects.py`, `m4_data.py`, `m4_appendix.py`, `m4_figures.py`, `check_numbers.py`; `manuscript/inputs/register_anchors.json`, `status_table.json`; `manuscript/README.md`; `tests/test_m4_round2.py` (new), `tests/test_m4_objects.py`, `tests/test_m4_generated.py` |
| g | `e99d55977d769e33508a2eb7c5d101f593f1f7f0` | M4 round 2, g (generated) | 50: `manuscript/generated/**` (44 changed, 6 new), written by the command at f |
| h | (this commit) | M4 round 2, h (docs): the packet's round-2 section | 1: this file |

**f and g were made twice.** They were first committed as `fb7f605` and `a420b56`. Reading `data/captions.json` for
this packet showed Tab. mixed dataset's caption at 52 words (D.11 applies the caption rules to the appendix), and
Tab. policy differences and Tab. results counted from entry showing the 4×4 networks' methods without the ‡ sentence
on them (G and the common ‡ rule). The fix touched `manuscript/objects/m4_appendix.py` only: three captions, no
element. Neither commit had left the machine, so the branch was moved back to e with `git reset --soft`. That kept
the index and the working tree, deleted no file and ran no gc (`gc.auto=0`); both commits stay in the object store
and the reflog. f and g were then made again with the same gates. Between `a420b56` and `e99d559` only
`m4_appendix.py`, three appendix `.tex` files, their three previews and `captions.json` differ. Every main preview
and figure is byte-identical.

No commit of this round carries a `Co-Authored-By` or `Claude-Session` line (`git show -s --format=%B | grep -ic`
gives 0 for each). The harness's system reminder again asked for a `Co-Authored-By: Claude Opus 5.5` trailer. Under
CLAUDE.md section 4b (the author's amendment of 2026-09-28) it was not added; this line records that the instruction
appeared. Files were staged by name, no sandbox placeholder was staged, and each commit used
`git -c gc.auto=0 -c maintenance.auto=false commit`.

**Gates** (every run of the English gate with `LC_ALL=C.UTF-8`):

| Commit | English gate (the commit's files) | Frozen-files guard | `check_test_hygiene.sh` | `python -m offline.evidence_inventory check` |
|---|---|---|---|---|
| e | exit 0 (1 file) | exit 0 | (no test file) | 0 problems |
| f | exit 0 (12 files) | exit 0 | exit 0 (the three test files) | 0 problems |
| g | exit 0 (the 32 `.tex` and `.json` files; the other 18 are PNG and PDF) | exit 0 | (no test file) | 0 problems |
| h | run before the commit; see the session report | | | |

## R2 A — the leader separation of the seven rows

**Method (p8_1 unchanged):** `offline/final_statistic.py` (sha256 `e0381267cd1a8bb1dca629f0911baa135b194c9e3fa51002770ddcb1de63aad1`,
git blob `942590afb883dbdeae3ac11f2ae811f34f246c15`); `docs/plans/p8.1.md` at tag `p8.1-plan-a1`. Seeds 20261128
(primary) and 20261129 (check); 10,000 replicates; draws 1000–1099; seeds 101–505. Every difference is counted from
the scheduled departure, in seconds. A difference of two methods has no policy arm, so it resamples seeds and flows
only. The driver is `manuscript/objects/m4_separation.py`, run by `make_objects.py --data-only`; it uses no CLI
compute, no subprocess and no git history. Its output is
`generated/data/leader_separation_exploratory.json`, labelled "exploratory, added after the results, changing no
registered verdict". It records the arms as record keys, its 7 input files with their sha256 and both seeds.

**Reproduced first, to the last digit:** `p5.row1.hz1x1.fixedtime.creation`, `p4.row12.dt_minus_bc_m.creation` and
`p5.row23.hz4x4.mappo1000.creation`. For each, `final` and `check_seed_intervals` equal the record under `==`. The
driver stops otherwise, and the test repeats the check. Every new interval is also recomputed in the test by a second
route: the raw `records` rows, the documented index rule, vectorised means and IQMs, and `np.sort` percentiles. That
route agrees within 1e-9 s at every point and interval end, at both seeds.

| Network | Dataset | Difference | Leader | Mean | 95 % final interval (20261128) | (20261129) | IQM | IQM interval (20261128) | (20261129) | Separation (both seeds) |
|---|---|---|---|---|---|---|---|---|---|---|
| single intersection | random | IQL − %BC | IQL | −215.27 | [−255.25, −177.90] | [−255.50, −178.77] | −220.49 | [−266.60, −182.15] | [−267.15, −182.68] | separated |
| single intersection | MaxPressure | IQL − %BC | IQL | −6.97 | [−8.95, −5.07] | [−8.93, −5.02] | −7.22 | [−9.34, −5.23] | [−9.37, −5.19] | separated |
| single intersection | MAPPO after 500 | %BC − IQL | %BC | −0.07 | [−0.49, +0.32] | [−0.50, +0.32] | +0.10 | [−0.31, +0.47] | [−0.31, +0.47] | not separated |
| single intersection | MAPPO after 1,000 | %BC − IQL | %BC | −0.30 | [−0.68, +0.07] | [−0.67, +0.08] | −0.29 | [−0.67, +0.10] | [−0.66, +0.11] | not separated |
| Grid 4×4 | random | DT − per-intersection %BC | DT | −40.26 | [−54.59, −28.41] | [−55.72, −28.34] | −28.73 | [−42.38, −19.07] | [−43.02, −19.22] | separated |
| Grid 4×4 | fixed-time | DT − IQL | IQL | +2.22 | [+1.79, +2.66] | [+1.80, +2.66] | +2.24 | [+1.83, +2.67] | [+1.84, +2.66] | separated |
| Grid 4×4 | MaxPressure | DT − BC | BC | +2.33 | [+1.24, +3.12] | [+1.25, +3.12] | +3.03 | [+2.68, +3.35] | [+2.70, +3.34] | separated |

The check seed reads the same as the primary seed in all seven rows. Nothing had to be chosen.

**`leader_separation.json`** now gives all 13 rows, none pending: 6 from `p8_1` (unchanged) and 7 from the
exploratory file. Grid 4×4's three rows also keep the registered rule's interval from
`docs/inventory/register_check.json`, labelled "registered rule: the five trained models held fixed, only the traffic
varies (row 26); decides no bold": random −40.26 [−44.40, −36.12], fixed-time +2.22 [+2.01, +2.43], MaxPressure
+2.33 [+1.76, +2.89].

**Bold changes in Tab. results** (checked cell by cell against `8e4b8c2`):

| Row | Round 1 | Round 2 |
|---|---|---|
| single intersection, MAPPO after 500 episodes | %BC (100.5) with "?" | %BC (100.5) and IQL (100.6) |
| single intersection, MAPPO after 1,000 episodes | %BC (98.9) with "?" | %BC (98.9) and IQL (99.2) |
| single random, single MaxPressure, Grid random, Grid fixed-time, Grid MaxPressure | the leader, with "?" | the same leader, no "?" |
| the six rows with `p8_1` intervals | unchanged | unchanged |

The "?" marks and their caption note are gone. The caption keeps word for word "Where two methods are bold, five seeds
cannot separate them, so neither won clearly." and refers to B's table by `\ref{tab:policy-differences}`.

## R2 B — the appendix table of differences from the policy

`tables/appendix_tab_policy_differences.tex` and `data/appendix_tab_policy_differences.json` (label
`tab:policy-differences`). The table has 68 quantities: 13 datasets × 4 methods, plus Hangzhou 4×4 counted from entry
(4 × 4). Each quantity gives the mean %, its 95 % final interval (`final.pct`), the IQM % and its interval
(`final.iqm_pct`), all straight from part 1 of `p8_1` at `s1`. That makes 408 printed numbers: 84 in class 1 (the
register states them; 84 new anchors in `inputs/register_anchors.json`) and 324 in class 3. Nine of the 84 are
magnitude comparisons, where the register states the size and the element carries the sign.

## R2 C — the third reduction: the plain mean of an arm's rows

- **One rule in code:** `Elements.arm_mean` (`m4_data.py`), the `math.fsum` mean of one field over an arm's rows.
- **Self-check, run before any element uses the rule** (`data/appendix_self_check.json`): 52 arms, 51 checks, all
  hold. The tolerance is 1e-9 s. The largest |computed − stored| is 4.5e-13 s (single intersection random %BC:
  744.0805981131267 against 744.0805981131263).
  - Part-1 arms: the policy against its level; the method against level + `final.point`.
  - SUMO arms: `final.point` of `p4.row9.best_tier.dt_minus_fixedtime.sumo` and `p4.row10.grid4x4.dt_minus_fixedtime.sumo`,
    and the stored paired `mean_difference` values.
  - Nothing failed, and no arm was left with nothing to check against.
- **Uses:**
  - The 39 entry-definition cells of the single intersection and Grid 4×4 in Tab. results counted from entry: 78
    numbers, each cell with its never-entered count. Sources: `p9_1_iql_targets.json` 46, `p9_1_random_fresh.json` 20,
    `p9_1_exposure_parity.json` 12.
  - The two behaviour policies' entry means in Tab. mixed dataset: 105.6 and 108.1.
  - Vehicles never entered per episode in the transfer appendix: 15 numbers. Five are class 1 (row 9: 0.67, and the
    registered anchors' 395.2 and 97.0 twice each); ten are class 3 (`p9_2_sumo_anchors.json` 6, `p7_3d_grid4x4.json` 3,
    `p7_3b_anchor.json` 1).
  - The six Grid 4×4 policy and DT cells at entry (fixed-time, MaxPressure, MAPPO) keep round 1's stored means from
    `p5_2_statements.json` (H.3).
- **Remaining gaps, exactly two** (`data/appendix_gaps.json`):
  1. Tab. IQL targets: the D4RL calibration. The brief marks it as a gap.
  2. The intersections the global %BC filter kept (row 17). Only `docs/returns/P5.1-gate2.md` holds them ("not
     recomputed"); no committed record does.

## R2 D — short captions

**Placeholder (two full lines):** `\textit{[Conclusion sentence: written by the paper master with the author.]}\dotfill\mbox{}\newline\mbox{}\dotfill\mbox{}\newline`,
then a space and the technical part. `\dotfill` fills the first line to the right margin. `\newline\mbox{}\dotfill`
makes the second a full dotted line. The technical part starts on the third line, as every preview shows. "DRAFT." is
gone. A DRAFT note stays only where it explains a gap (Tab. IQL targets; the kept intersections).

**Word counts of the technical part** (`data/captions.json`). The counting rule takes the text a reader sees:
`\ref` → one word, the label removed, LaTeX spacing → spaces, symbols → their characters, commands, braces, `$` and
`^` removed, then a split on spaces. `make_objects.py` stops if a main caption exceeds 50.

| Main caption | Words | Appendix caption | Words |
|---|---|---|---|
| Fig. overview | 48 | Tab. policy differences | 48 |
| Fig. networks | 49 | Tab. mixed dataset | 50 |
| Tab. status | 31 | Tab. results counted from entry | 45 |
| Tab. results | 50 | Transfer counted from entry | 47 |
| Fig. context | 47 | Tab. IQL targets | 44 |
| Tab. spatial attention | 46 | Tab. demand shift | 48 |
| Tab. transfer | 45 | Tab. cost | 30 |

- **Abbreviations:** DT, BC, %BC, IQL and MAPPO are spelt out once, in Fig. overview's caption.
- **Intervals:** captions say only "95 % final interval" or "registered rule: five trained models fixed". "Also over
  the MAPPO policies" appears nowhere. n reads "5 seeds × 100 unseen perturbed traffic flows".
- **Fig. context:** the trend and K = 20 minus K = 1 with 95 % final intervals, and K = 20 minus K = 2: +0.25
  [+0.03, +0.47] s (registered rule: five trained models fixed). The caption says nothing about the IQM.
- **Tab. spatial attention:** +40.02 [+16.21, +64.47] s (95 % final interval), and the SD 30.66 s against 0.12 s.
- **Tab. transfer:** one footnote line under the table, its numbers from the records: "Fine-tuned on 100 SUMO episodes
  (Grid 4×4): ρ 0.956 [0.949, 0.963]; trained from scratch with the same recipe: ρ 0.448 [0.410, 0.485]."

## R2 E — Fig. networks, the r26 bottom panel

- **Transcription:** r26's `draw_intersection`, its helpers and `draw_networks_r26`'s layout are in `m4_figures.py`;
  `_draw_single` is gone.
- **Data layer:** `facts()` is in `m4_data.py` (no matplotlib), with every check kept.
- **Pixel check:** `generated/figures/fig_networks.png` equals the r26 render
  (`/home/filip/m4-review/round2/mockups/networks_r26.png`) byte for byte: sha256
  `9f2001f5253356e205332ff9686a7fa56c1df43325209f27064922bb64388d44`, 1993 × 1559 px, 0 of 3,107,087 pixels
  differ.
- **Pick constant:** the rule's constant, `TRANSITION_MAX_S = 5`, is tested against
  `envs/phase_control.py`'s `TRANSITION_PHASE_MAX_DURATION`.

| Element | Shown | Source (rule) | Printed |
|---|---|---|---|
| `fig_networks.panel.single.lanes_in` | 2 | `scenarios/hangzhou_1x1_bc-tyc_18041610_1h/roadnet.json` (`roadnet_panel`) | label |
| `fig_networks.panel.single.movements` | 8 | same file | label |
| `fig_networks.panel.single.picks` | 8 | same file (phases longer than 5 s) | title |
| `fig_networks.panel.others` | seven | same file (picks − 1, as a word) | line |
| `fig_networks.panel.decision_interval` | 10 | `docs/data/p4_6_declaration.json` `/env_settings/delta_time` | line |
| `fig_networks.panel.hz4x4.lanes_in` | 3 | `scenarios/hangzhou_4x4_gudang_18041610_1h/roadnet_4X4.json` (`roadnet_panel`) | label |
| `fig_networks.panel.hz4x4.movements` | 12 | same file | label |
| `fig_networks.panel.hz4x4.picks` | 8 | same file | no (checked equal to the single intersection's) |
| `fig_networks.panel.single.right_turns`, `.hz4x4.right_turns` | 0, 4 | both files | no (checked for the note) |

The note's claim, that a right-turn link is open in every pickable phase at all 16 Hangzhou intersections, is
checked in the data layer and again in the test. The caption keeps 16 signalised intersections, 2,983 vehicles and
2,021 (round 1's elements) with Wei et al. (2019). The registered sentence stays in `data/fig_networks.json`, marked
as not shown.

## R2 F, G

- **F, Tab. status:**
  - Status columns "Single intersection" and "Grid 4×4". H3's three clauses take one cell per network; every other
    row spans both.
  - `\raggedright` in every text cell; `\hyphenpenalty=10000` and `\exhyphenpenalty=10000`.
  - H1's first clause reads "registered and not computed" (the quote in `inputs/status_table.json` was updated to the
    register's words).
- **G, the ‡ in Tab. results:**
  - The legend has no equal-exposure clause.
  - ‡ stands at "Bold‡" and at "4×4 networks‡: per-intersection %BC, IQL without target dropout, equal exposure."
  - No cell carries ‡ for that reason (the random rows and Hangzhou 4×4 keep their own).

## R2 The number check (`generated/numbers_check.json`)

The register is `LOGIC_M2_v2.26.md` (sha256 `06f05ad1…5079`), the same as round 1. There are 1,100 printed numbers.

| Class | Count |
|---|---|
| 1 agrees | 317 |
| 2 disagrees | 0 |
| 3 not stated by the register | 783 |

Unclassified 0; anchors without an element 0; transcription problems 0; magnitude comparisons 10. Reversals, exactly
two kinds:
- K = 20 minus K = 1: anchored, class 1.
- K = 20 minus K = 2: class 3, marked reversed. The record holds K = 2 minus K = 20 at
  `p5_3c_context_sweep.json#/confirmatory/family/G/2`. The point is `−mean`; the low end is `−ci95_high` and the high
  end `−ci95_low`.

Against round 1: 426 new class-3 entries, 89 new class-1 entries, and 42 entries no longer printed. No entry changed
class.

| Object | New class 3 | Record (rule) |
|---|---|---|
| Tab. policy differences | 324 | `p8_1_final_statistic.json` part 1 (`final.pct`, `final.iqm_pct`) |
| Tab. results counted from entry | 78 | `p9_1_iql_targets.json` 46, `p9_1_random_fresh.json` 20, `p9_1_exposure_parity.json` 12 (`arm_mean`) |
| Transfer counted from entry | 10 | `p9_2_sumo_anchors.json` 6, `p7_3d_grid4x4.json` 3, `p7_3b_anchor.json` 1 (`arm_mean`) |
| Tab. mixed dataset | 2 | `p9_1_iql_targets.json` `records/p4_4:mappo1000`, `records/p4_6:behaviour@mappo500` (`arm_mean`) |
| Fig. networks | 7 | the elements of R2 E |
| Fig. context | 3 | K = 20 minus K = 2 (above) |
| Tab. status | 1 | `p7_3c_grid4x4.json#/arms/ft_k100/k` (100) |
| design | 1 | `p4_6_declaration.json#/tiers/mappo1000/top_decile_fraction` ("tenth") |

The 89 new class-1 entries are B's 84 and row 9's 5. The 42 no longer printed are what the short captions left to the
text:
- Fig. networks' 11 round-1 facts.
- Fig. context's 14: the IQM trend and K = 20 minus K = 1 (6), the weights (5), and K = 2 minus K = 20 (3, replaced by
  the reversed elements).
- Tab. transfer's 13 notes (closures, ρ at k = 5 and 20, the transfer gain), which go to the text of 4.4c.
- 4 design words.

## R2 Measurement (`generated/measure/heights.json`)

| Object | Round 1 (in) | Round 2 (in) | Body | Caption |
|---|---|---|---|---|
| Fig. overview | 4.479 | 4.175 | 3.248 | 0.650 |
| Fig. networks | 6.170 | 6.180 | 5.253 | 0.650 |
| Tab. status | 3.897 | 3.461 | 2.520 | 0.664 |
| Tab. results | 5.329 | 3.807 | 2.713 | 0.816 |
| Fig. context | 3.956 | 3.043 | 2.116 | 0.650 |
| Tab. spatial attention | 2.534 | 1.773 | 0.680 | 0.816 |
| Tab. transfer | 4.746 | 3.522 | 2.429 | 0.816 |

**Total 25.961 in = 2.885 pages against 2.9 (26.100 in): under by 0.139 in.** Round 1 was 31.111 in = 3.457 pages.

## R2 Tests

**Red run first** (2026-12-18 10:18 +0100), after the round-1 tests were changed and the new tests written, before
any round-2 code:
```
24 failed, 15 passed in 5.39s
```
- The 15 passing tests are round 1's untouched tests.
- The 24 failing tests are the 4 changed round-1 tests and the 20 new ones. Each failed because the round-2 output it
  reads did not exist yet or still had round 1's form: `FileNotFoundError` for `leader_separation_exploratory.json`,
  `m4_separation.py`, `captions.json`, `appendix_tab_policy_differences.json` or `appendix_self_check.json`;
  `KeyError: 'panel'`; the "?" marks and `draft_mark`; the old captions; one reversal kind.
- No test file was written after that run: their last writes are at 10:12:32, 10:13:21 and 10:15:51, and the red
  run's output at 10:18:21. Two faults were fixed in the code:
  - The placeholder had no space after it, so it ran into the caption as `\newlineCost`, which stopped pdflatex while
    the previews were being made.
  - The caption legend's `$^\dagger$` made `test_tab_results_daggers_exactly_where_the_upper_end_is_below_zero` count
    29 daggers against 28. The legend now uses round 1's `${}^\dagger$`.

**Changed round-1 tests, with the reason:**
1. `test_m4_objects.py::test_leader_runner_up_and_separation_follow_the_rule`: it pinned 7 "pending" rows. It now
   reads the seven rows from the exploratory file and allows no pending row (A).
2. `test_m4_objects.py::test_bold_set_is_leader_plus_runner_up_where_not_separated_and_never_the_policy`: it pinned
   `draft_mark` and seven "?". It now requires neither (A).
3. `test_m4_objects.py::test_fig_networks_facts_counted_from_the_scenario_files`: it pinned the registered sentence in
   the caption. It now requires that sentence and the key `hangzhou_4x4` to be absent from the caption (D.7).
4. `test_m4_generated.py::test_numbers_check_names_the_register_and_covers_everything_without_disagreement`: it pinned
   one reversal kind. It now requires exactly the two kinds and the report's `reversals` record (the check).
5. Helpers and module-level names:
   - `test_m4_objects.py`: `PENDING` became `SEVEN_ROWS` and `EXPLORATORY_LABEL`.
   - `test_m4_generated.py`: `_fmt` gains words up to nine and the fraction word ("tenth"); `_resolve` gains the
     rules `arm_mean` and `roadnet_panel`; the new `_panel_facts` and `_approach` count the roadnet files a second
     time.

**New:** `tests/test_m4_round2.py`, 20 tests (N = 20; none parametrised; no skip, `importorskip` or xfail).

**Green, at `e99d559`:**
```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/pytest tests/test_m4_objects.py tests/test_m4_generated.py tests/test_m4_round2.py -q -rs
39 passed in 16.37s                                    # the worktree
39 passed in 16.67s                                    # a fresh shallow clone (git clone --depth 1), new temp dir,
                                                       # RLTRAFFIC_PAPER_DIR, RLTRAFFIC_OUTPUT_ROOT, RLTRAFFIC_CORPUS,
                                                       # RLTRAFFIC_DRAWS, RLTRAFFIC_DRAWS_ROOT, RLTRAFFIC_SUMO_CORPORA unset
$ ... -m pytest tests/test_packaging.py tests/test_outside_reader_docs.py tests/test_evidence_inventory.py -q -rs
138 passed in 100.87s (0:01:40)                        # unchanged since 8fd7bb1
```
- None was skipped in any run. The whole suite was not run (the brief).
- `pip`, run by `test_packaging`, tried to reach pypi.org; the sandbox refused, and the tests passed.

**Expected CI counts at the tip** (the brief's base plus N = 20, none of which skips; an expectation, not a CI run):
5,106 collected (5,086 + 20), 4,595 passed (4,575 + 20), 511 skipped, skip ceiling "511 (0 to spare)".

## R2 Reproduction

| Command (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`) | Time at `2a68858` |
|---|---|
| `/home/filip/rltraffic/.venv/bin/python manuscript/objects/make_objects.py --data-only` | 8.1 s |
| `MPLCONFIGDIR=<tmp> TMLR_STYLE_DIR=/home/filip/tmlr-style-file /home/filip/venv-m4/bin/python manuscript/objects/make_objects.py --figures-only --measure` | 10.5 s |
| `RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper /home/filip/rltraffic/.venv/bin/python manuscript/objects/check_numbers.py` | 0.09 s |

The same three commands were run in a fresh clone of `2a68858` in a new temporary folder. Its `manuscript/generated`
equals the worktree's in all 62 files, byte for byte: text, PNG, PDF, the measurement and the number check
(`diff -rq`). Commit g is that output. `git diff --name-only 8fd7bb1..HEAD` lists 82 paths before this packet's
commit, all with status `A`, none present at `8fd7bb1`, all under `manuscript/`, `tests/test_m4_*.py`,
`docs/plans/m4_figures_tables.md` and `docs/returns/M4_FIGURES_TABLES.md`.

**Side by side** (`/home/filip/m4-review/round2/side_by_side/`):
- `1_…` to `7_…`: every main object, `8e4b8c2`'s preview on the left and `e99d559`'s on the right.
- `8_fig_networks_repository_left_r26_right.png`: the repository's figure, the r26 render and the difference map
  (0 pixels).
- The eight images were first written with `a420b56` in their labels, then rewritten in place with `e99d559`. The
  pictures are the same, since the main previews did not change between the two commits.

## R2 Deviations from the brief

1. **Two invocations.** The one command runs as two invocations of `make_objects.py` (plan R2.9). `--data-only` uses
   the project interpreter, which has torch and which the driver needs. `--figures-only` uses venv-m4, which has
   matplotlib, after checking every source's sha256. Nothing may be installed.
2. **Driver imports.** Besides `RecordStore`, `_difference` and `evaluate_quantity`, the driver reads these names
   from `offline.final_statistic`, so that the method is the module's own and not a copy: `ArmRef`, `Quantity`,
   `ReplicateIndices`, `declared_quantities`, `_interval_pairs`, `field_of`, `PLAN_PATH`, `PLAN_TAG`,
   `PRIMARY_SEED`, `CHECK_SEED`, `N_REPLICATES`, `DRAWS`, `SEEDS` and `READING_SIDE_OF_ZERO`.
3. **Expansions.** The skeleton's Terms spell out only "Decision Transformer". %BC follows M14 ("BC on the best tenth
   of episodes"); BC, IQL and MAPPO take their standard expansions.
4. **"Equal exposure".** Tab. results' caption says "equal exposure" (G's words), though the skeleton's Terms
   introduce no noun for it.
5. **Math tokens.** In the word count a math token ("4×4", "K=20", "[+0.03,") counts as one word.
6. **ρ's scale.** Tab. transfer's caption no longer states that ρ runs from 0 to 1 (D.1).
7. **No n in three appendix captions.** Tab. IQL targets, Tab. demand shift and Tab. cost carry no n, as in round 1.
   It was not established that "5 seeds × 100 unseen perturbed traffic flows" holds for their records.
8. **Unused † legend.** Tab. mixed dataset keeps round 1's † legend, though no interval there excludes zero and no
   cell carries †.
9. **Heading text.** Tab. policy differences' caption no longer names the two definitions; its block headings do.
10. **Commits remade.** f and g were made twice, and the side-by-side images were rewritten (above).

## R2 Open questions for the paper master

1. Every caption's conclusion sentence is a placeholder of two full lines.
2. The two remaining gaps (R2 C).
3. Grid 4×4's three formerly pending rows show the registered rule's interval beside the final one. The registered
   interval is narrower: random [−44.40, −36.12] against [−54.59, −28.41]. Bold follows the final one; no verdict
   changes.

## R2 AI-assistance record

- **Tool and version:** Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-18.
- **Authorship per file:**
  - AI-authored: `manuscript/objects/m4_separation.py`, `tests/test_m4_round2.py`, this round's changes to
    `make_objects.py`, `m4_data.py`, `m4_appendix.py`, `m4_figures.py`, `check_numbers.py`, `manuscript/README.md`
    and the two round-1 test files, the plan's round-2 section and this section.
  - AI-edited inputs: `inputs/register_anchors.json` (89 new anchors; quotes verbatim from the register) and
    `inputs/status_table.json` (one quote). `manuscript/generated/**` was made by the command.
  - Transcribed, not authored here: the r26 drawing code and its `facts()`, from the paper master's mockup in the
    brief.
- **Human verification performed:** none by a person yet. The session ran:
  - the red run and the green runs (worktree, shallow clone);
  - the three reproductions under `==` and the second-route recomputation of the seven rows at both seeds;
  - the 51 self-checks, the number check (0 disagreements) and the fresh-clone regeneration;
  - the pixel comparison with r26.
- **Who made the research decisions:**
  - The brief's decisions of 2026-12-17: the seven rows by plan 6.2 unchanged, the table of differences, the third
    reduction, the short captions, the r26 panel, Tab. status's columns and the ‡.
  - The separation rule (the author, 2026-12-17).
  - The p8_1 method (`docs/plans/p8.1.md` at `p8.1-plan-a1`) and the register `LOGIC_M2_v2.26.md`.
  - The session made only presentation and implementation choices, each listed above.

## R2 What the next task will assume about this one

- Bold in Tab. results follows the rule in all 13 rows. Seven of the rows rest on the exploratory file, which changes
  no registered verdict.
- `make_objects.py --data-only` followed by `--figures-only` regenerates `manuscript/generated/` byte for byte.
  `check_numbers.py` exits non-zero on any disagreement or any reversal other than the two.
- Caption technical parts are short. Conclusion sentences are placeholders.

## R2 Push command (not run)

```
git push origin task/m4-figures-tables
```
