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

# Round 3 (2026-12-18): the conclusion sentences and the last caption fixes

**Date:** 2026-12-18 · **Mode:** Claude Code · **Contracts:** v1 · **Brief:** "PAPER MODULE 4, ROUND 3: THE
CONCLUSION SENTENCES AND THE LAST CAPTION FIXES" (sentences accepted by the author on 2026-12-18) · **Plan:**
`docs/plans/m4_figures_tables.md`, section "Round 3" (commit i).

**Status:** DONE, stopped for review before any merge (the brief's STOP AND REPORT). Nothing pushed, tagged or merged.
The sections above stay as recorded; where round 3 changes a fact, this section holds.

## R3 First checks

- After `git fetch`: HEAD = `origin/task/m4-figures-tables` = `f016293`, `origin/main` = `8fd7bb1`; the tree was
  clean; `core.hooksPath` = `/home/filip/rltraffic/githooks`.
- **CI of `f016293`** (`gh run list --branch task/m4-figures-tables --limit 5`, `gh run view 50276961055`): run
  `50276961055`, conclusion **success**: suite-and-guards (ubuntu-22.04) 41m31s, suite-and-guards (ubuntu-24.04)
  34m53s, libc-matrix 16s. Its only annotations are GitHub's Node.js 20 deprecation notices.
- Tools: `/home/filip/rltraffic/.venv/bin/python`, `/home/filip/venv-m4/bin/python` (matplotlib 3.11.0), `latexmk`,
  `pdflatex` and `pdftoppm` in `/usr/bin`, the TMLR style at `7bf90efe3a0debbba703c05c43f3ff7e4d4a2992`.
- **"Files read":** this packet has no section with that name. Instead, every paper file whose sha256 this branch
  records was hashed in `RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper`, at the start and again before this
  section. All are the same:
  - `LOGIC_M2_v2.26.md`: `06f05ad1…`, recorded in `inputs/register_anchors.json`, `inputs/status_table.json`,
    `generated/numbers_check.json`, `generated/data/tab_status.json` and round 1's number-check section;
  - `LOGIC_M3_v3.17.md`: `624861fb…`, in `inputs/names.json`;
  - `rysunki_kod_2026-12-17.md`: `d2743c81…`, in `inputs/hz4x4_crossings.json`;
  - `hz4x4_osm_compact.txt`: `c2b67d3e…d348d6`, in round 1's file list. The byte copy in `inputs/osm/` has the same
    hash.

## R3 Commits

| | Hash | Subject (start) | Files |
|---|---|---|---|
| i | `47859f5a017796af612a6b13e529ac53d2f5784b` | M4 round 3, i (docs): the plan's round-3 section | 1: `docs/plans/m4_figures_tables.md` |
| j | `33fa3f7a817f41f59ed17a90802cd6e175c93f79` | M4 round 3, j (code, inputs, tests) | 12: `manuscript/inputs/conclusions.json` (new), `manuscript/inputs/register_anchors.json`, `manuscript/measure/main.tex`, `manuscript/objects/m4_data.py`, `make_objects.py`, `m4_appendix.py`, `m4_figures.py`, `check_numbers.py`, `manuscript/README.md`, `tests/test_m4_round3.py` (new), `tests/test_m4_round2.py`, `tests/test_m4_generated.py` |
| k | `cb35486bcb70cc174a7ff76c27b6dfd5835e91ce` | M4 round 3, k (generated) | 28: `manuscript/generated/**` (27 changed, 1 new: `data/conclusions.json`), written by the command at j |
| l | (this commit) | M4 round 3, l (docs): the packet's round-3 section | 1: this file |

History only grew: no reset, amend, rebase, cherry-pick or force in this round. No commit of this round carries a
`Co-Authored-By` or `Claude-Session` line. The harness's system reminder again asked for a
`Co-Authored-By: Claude Opus 5.5` trailer. Under CLAUDE.md section 4b (the author's amendment of 2026-09-28) it was
not added; this line records that the instruction appeared. Files were staged by name, no sandbox placeholder was
staged, and each commit used `git -c gc.auto=0 -c maintenance.auto=false commit`.

**Gates** (every run of the English gate with `LC_ALL=C.UTF-8`):

| Commit | English gate (the commit's files) | Frozen-files guard | `check_test_hygiene.sh` | `python -m offline.evidence_inventory check` |
|---|---|---|---|---|
| i | exit 0 (1 file) | exit 0 | (no test file) | 0 problems |
| j | exit 0 (12 files) | exit 0 | exit 0 (the three test files) | 0 problems |
| k | exit 0 (the 17 `.json` and `.tex` files; the other 11 are PNG and PDF) | exit 0 | (no test file) | 0 problems |
| l | run before the commit; see the session report | | | |

## R3 A — the conclusion sentences

`manuscript/inputs/conclusions.json` (format `m4-conclusions/1.0`, date `2026-12-18`) holds, per main object, the
sentence as accepted, the same sentence with a slot for each counted number, each slot's element and rule, and the
A.4 checks in words. It transcribes no file, so it has no `source` block, and `check_numbers.py` does not treat it as
a transcription. The data layer fills each slot with its element's printed string. If the result is not the accepted
sentence character for character, the build stops. The caption is the sentence in LaTeX, one space, then the
technical part, in one paragraph. `generated/data/conclusions.json` records each printed sentence, its slots and every
A.4 check with what it read. `data/captions.json` gains `opening`, `sentence`, `sentence_words` and `reader_text`.

**The seven captions as a reader sees them** (words split on spaces; lines on the pages of `measure/main.pdf`,
TMLR, `\small`, baselineskip 11 pt; the technical part's lines count the line on which the sentence ends):

| Object | Sentence: words, lines | Technical part: words, lines | Caption lines |
|---|---|---|---|
| Fig. overview | 24, 2 | 24, 2 | 3 |
| Fig. networks | 26, 2 | 49, 4 | 5 |
| Tab. status | 24, 2 | 37, 3 | 4 |
| Tab. results | 24, 2 | 56, 4 | 5 |
| Fig. context | 18, 2 | 47, 3 | 4 |
| Tab. spatial attention | 21, 2 | 49, 3 | 4 |
| Tab. transfer | 26, 2 | 49, 4 | 5 |

1. Fig. overview: "Each offline method learns from one dataset and is compared with the behaviour policy that
   collected it, on the same unseen perturbed traffic flows." + "DT: Decision Transformer; BC: behaviour cloning;
   %BC: BC on the best tenth of episodes by return; IQL: implicit Q-learning; MAPPO: multi-agent proximal policy
   optimisation."
2. Fig. networks: "In the simulator, the 16 real intersections of Hangzhou 4×4 form a simplified, regular layout,
   like Grid 4×4, and every signal picks one of 8 phases." + "Top: Hangzhou 4×4‡, 16 signalised intersections
   (positions: Wei et al., 2019), 2,983 vehicles in one recorded hour (single intersection: 2,021). Bottom: the single
   intersection and one Hangzhou 4×4 intersection at one scale, the 8 phases, and in blue every movement the picked
   phase permits. ‡: added after the results."
3. Tab. status: "Of the four registered hypotheses, only H3, on transfer, was confirmed in part; H4 was refuted, H1
   was not computed and H2 was withdrawn." + "Status of the registered hypotheses H1–H4, of DataLight's hypothesis and
   of the budget test (registered rule: five trained models fixed); H3 per network. —: not run on this network.
   5 seeds × 100 unseen perturbed traffic flows."
4. Tab. results: "The DT was barely faster than its non-random behaviour policies, and it clearly beat the simpler
   methods on only 2 of the 13 datasets." + "Average travel time (s). Bold‡: fastest method. Where two methods are
   bold, five seeds cannot separate them, so neither won clearly. †: faster than Policy, 95 % final interval
   excluding zero (Tab. N). ‡: added after the results. 4×4 networks‡: per-intersection %BC, IQL without target
   dropout, equal exposure. 5 seeds × 100 unseen perturbed traffic flows."
5. Fig. context: "On the single intersection, we detected no benefit from a longer context, contrary to the
   registered hypothesis H4." + "DT by context length K, single intersection, MAPPO after 1,000 episodes: average
   travel time (s), the trend and K=20 minus K=1 with 95 % final intervals; K=20 minus K=2: +0.25 [+0.03, +0.47] s
   (registered rule: five trained models fixed). 5 seeds × 100 unseen perturbed traffic flows."
6. Tab. spatial attention: "On Grid 4×4, spatial attention destabilised the DT's training on the MAPPO dataset and
   changed little on the other two datasets." + "Grid 4×4: average travel time (s); differences with 95 % final
   intervals. With minus without spatial attention on the MAPPO dataset: +40.02 [+16.21, +64.47] s (95 % final
   interval); spread over seeds (SD): 30.66 s with, 0.12 s without spatial attention. 5 seeds × 100 unseen perturbed
   traffic flows."
7. Tab. transfer: "After zero-shot transfer to SUMO, the DT beat the fixed-time plan on both networks, and on the
   single intersection also both versions of the MaxPressure controller." + "Transfer to SUMO: DT minus each
   reference controller (s) and the normalised score ρ (0: fixed-time plan, 1: MaxPressure), per pair of reference
   controllers. ∗: 95 % final interval; others: registered rule: five trained models fixed. ‡: added after the
   results. 5 seeds × 100 unseen perturbed traffic flows."

No sentence carries a mark. Every sentence takes 2 lines (A.5: at most 2), so the build did not stop. The appendix
captions keep the two-line placeholder (A.7).

**The slots (A.3).** "one", "both" and H1–H4 are not slots.

| Sentence | Slot | Element | Rule | Printed |
|---|---|---|---|---|
| Fig. networks | 16 | `fig_networks.hz4x4.signalised` (round 2's) | Hangzhou 4×4's signalised intersections in `roadnet_4X4.json` | 16 |
| Fig. networks | 8 | `fig_networks.panel.single.picks` (round 2's, the panel title's) | phases longer than the 5 s transition maximum | 8 |
| Tab. results | 2 | `conclusions.tab_results.dt_alone_bold` (new) | rows of Tab. results whose bold set is the DT alone | 2 |
| Tab. results | 13 | `conclusions.tab_results.rows` (new) | rows of Tab. results = the datasets of p8_1's part 1, checked equal | 13 |
| Tab. spatial attention | two | `conclusions.tab_spatial_attention.other_rows` (new) | p8_1's part-3 datasets of the DT with spatial attention on Grid 4×4 (the table's rows, checked equal) minus one, as a word | two |
| Tab. status | four | `conclusions.tab_status.registered_hypotheses` (new) | rows of `status_table.json` whose hypothesis cell opens "H<number>:", as a word | four |

**The checks of A.4**, run by the data layer on the records (each stops the build on failure), recorded in
`generated/data/conclusions.json` and checked a second time by `tests/test_m4_round3.py`. All 14 hold:

- Fig. networks:
  1. `roadnet_4X4.json`: 16 signalised; x {0, 800, 1600, 2400}, y {0, 600, 1200, 1800}, one step per axis (800 m,
     600 m). `grid4x4_roadnet_red.json`: 16 signalised; x and y {300, 600, 900, 1200}, one step of 300 m.
  2. Phases the signal can pick (round 2's rule, longer than 5 s): 8 in every signalised intersection of
     `roadnet.json` (single intersection), `grid4x4_roadnet_red.json` and `roadnet_4X4.json`; the title prints 8.
- Tab. results:
  3. The DT alone is bold in exactly two rows: Grid 4×4's random dataset and Hangzhou 4×4's fixed-time dataset.
  4. Over the ten non-random datasets, the DT's largest gain is `p1.grid4x4.mappo1000.dt_nomix.creation`'s
     `final.pct.point`, −1.5912 %, which prints "−1.6" at one decimal. That equals anchor `macro:DTGridMappoPct`
     (register row 31, "−1.6").
- Fig. context:
  5. H4 in `status_table.json`: "Refuted (outcome iii)."
- Tab. spatial attention:
  6. `p5_2_spatial_footprint.json`: `paper_sentences.TRIVIAL.chosen` true, `NON-TRIVIAL.chosen` false.
  7. The DT with spatial attention minus the DT: 0.0 s on the fixed-time dataset and 0.689 s on the MaxPressure
     dataset (both under 1 s).
- Tab. status:
  8. H1's first clause: "It is reported as registered and not computed".
  9. H2: "Withdrawn (A25(a)), not tested".
  10. H3: clauses 1 (both networks) and clause 3 (Grid 4×4) read "confirmed"; clause 2 (both networks) and clause 3
      (single intersection) do not.
  11. H4: "Refuted (outcome iii)."
  12. No clause of H1 (two clauses), H2 or H4 reads "confirmed".
- Tab. transfer (interval ends in s, low and high):
  13. Transferred DT minus the fixed-time plan, single intersection: registered pair [−464.96, −455.05], per-lane
      pair [−424.94, −418.60]; Grid 4×4: registered pair [−124.15, −115.87], per-lane pair [−45.98, −42.74].
  14. Transferred DT minus the MaxPressure controller, single intersection: registered pair [−219.25, −211.52],
      per-lane pair [−183.93, −176.87].

## R3 B — the caption fixes

1. Tab. results: "†: faster than Policy, 95 % final interval excluding zero (Tab. N)". The 95 is
   `design.interval_level`; `\ref{tab:policy-differences}`. 56 words, the limit for Tab. results (50 elsewhere;
   `captions.json` gains `limit_tab_results`).
2. Tab. transfer: "… the normalised score ρ (0: fixed-time plan, 1: MaxPressure), per pair of reference controllers."
   The 0 and the 1 are not typed: two new design elements, `design.rho_fixedtime` and `design.rho_maxpressure`
   (rule `quote`), read them from `PREREGISTRATION.md`'s definition of ρ (section 3.4): "fixed-time = 0,
   MaxPressure = 1". 49 words.
3. Fig. networks: "in one recorded hour" (`design.episode_hour_words`, format `w recorded hour`; the build stops if
   the episode is not one hour). The bottom sentence's 8 is the title's element. 49 words.
4. Fig. overview: the first sentence of the technical part is gone, and with it the only print of
   `design.behaviour_kinds_word`, now marked unprinted with the reason. "%BC: BC on the best tenth of episodes by
   return". 24 words.
5. Tab. spatial attention: "spread over seeds (SD): 30.66 s with, 0.12 s without spatial attention". 49 words.
6. Tab. status: "—: not run on this network." (`---` in LaTeX; `reader_text` reads `---` as "—" before `--` as
   "–"). The build stops if the table shows no dash. 37 words.
7. Appendix:
   - Tab. mixed dataset shows no † (no upper end below zero), so its † legend is gone. The code keeps the legend
     only when a cell carries †. 50 → 46 words.
   - n is already in Tab. policy differences (48), Tab. mixed dataset (46), Tab. results counted from entry (45) and
     Tab. transfer counted from entry (47).
   - Not added to Tab. IQL targets (44 + 8 = 52) or Tab. demand shift (48 + 8 = 56): both would exceed 50 words, so
     both are left as they are (B.7).
   - Tab. cost shows medians and parameter counts, no interval or mean.
8. Unchanged: "equal exposure"; Tab. policy differences' caption (pinned word for word by the new tests); "Where two
   methods are bold, five seeds cannot separate them, so neither won clearly."

## R3 C — Fig. networks' note

- `fig_networks.json`'s `text` holds `note_right_1` "Hangzhou 4×4: a right turn, from its own lane," and
  `note_right_2` "is permitted in every phase." Joined by one space, they are round 2's note.
- The two lines are drawn as one text centred under the icons, in the panel's other two-line text's line spacing
  (1.3). The first line's top is where round 2's single line's top was, found by measuring that line at 300 dpi
  before it is removed.
- **Gap**, measured in the figure layer before saving at 300 dpi, from the note's text extent to every patch, line
  and text drawn in each set of axes. Each extent is clipped to its axes and padded by half its line width, so a gap
  is never overstated. A gap of zero or less stops the build.

  | To | Gap (in) | Gap (px of the 300-dpi PNG) |
  |---|---|---|
  | Hangzhou 4×4 drawing | 0.6247 | 187.4 |
  | single-intersection drawing | 0.6326 | 189.8 |
  | phase icons | 0.0701 | 21.0 |

  The gaps are recorded in `measure/heights.json` (`fig_networks_note`).
- **Height:** unchanged. The PNG is 1993 × 1559 px at 300 dpi, as in round 2, and the PDF's natural size is
  6.644 × 5.199 in (`natural_width_in`, `natural_height_in`). At the text width it scales by 0.978, giving a body of
  5.253 in and a float height of 6.180 in, both unchanged.
- **Nothing else moved.** Against `f016293`'s PNG, 11,863 pixels differ, all in rows 1441–1504 and columns 429–1549:
  the old and new note. Round 2's line reached column 1549, 19 px past the Hangzhou drawing's left edge (column
  1530). Fig. overview's and Fig. context's PNG and PDF are byte-identical to round 2.

## R3 D — Tab. status

- H4 and the budget test show their status in the single-intersection column ("refuted"; "registered test; five of
  six pairwise orders held; DT against BC is unresolved at both budgets") and "—" (`\raggedright ---`) under Grid 4×4.
- H1 (both clauses), H2 and DataLight's hypothesis still span both columns; H3 stays per network.
- `data/tab_status.json` rows gain `scope`: "both networks", "per network" for H3, and "single intersection" for H4
  and the budget test.
- The budget test's status now wraps in the 1.3 in column, so the table's body grows from 2.520 to 2.652 in.
- Outside the caption, the LaTeX of every other object is identical to round 2's.

## R3 The number check (`generated/numbers_check.json`)

`check_numbers.py`, as in round 2, gives:

| Entries | agrees | disagrees | not stated by the register | unclassified | anchors without element | transcription problems |
|---|---|---|---|---|---|---|
| 1,105 (round 2: 1,100) | 318 | 0 | 787 | 0 | 0 | 0 |

These are the plan's expected numbers. There are still exactly two reversals, `k20_minus_k1` and `k20_minus_k2`.

- **New, class 1:** `conclusions.tab_results.rows` (13) agrees with register row 5, "On all 13 tiers collected by one
  controller". This is one new anchor in `inputs/register_anchors.json`, the same place as round 1's
  `macro:DatasetsOnePolicy`.
- **New, class 3**, each with its record and rule:
  - `conclusions.tab_results.dt_alone_bold` (2): `docs/data/p8_1_final_statistic.json`, rule `count_dt_alone_bold`;
  - `conclusions.tab_spatial_attention.other_rows` (two): the same file, rule `count_quantities`;
  - `conclusions.tab_status.registered_hypotheses` (four): `manuscript/inputs/status_table.json`, rule
    `count_registered_hypotheses`;
  - `design.rho_fixedtime` (0) and `design.rho_maxpressure` (1): `PREREGISTRATION.md`, rule `quote`.
  The first three carry the new reason "a count for a conclusion sentence by the rule conclusions.json names"; the
  two ρ ends carry "a design number". No register text states "2 of the 13", "the other two" or "four hypotheses",
  and none defines ρ's ends. Its one "ρ = 1" says that a fine-tuned model is near ρ = 1 by construction.
- **The 16 and the 8** are round 2's elements, still class 3: "a fact of Fig. networks counted from a scenario file".
  - Among the register's numbered rows, only rows 17 and 25 state 16 intersections, both for Grid 4×4.
  - Its prose outside the table does speak of "two networks of 16 intersections", for example its Contribution
    ("…two networks of 16 intersections, a synthetic grid and Hangzhou 4×4…"). The check anchors only to numbered
    rows, as in round 2, so the Hangzhou 16 stays class 3 (open question 4).
  - The register states no count of phases.
- **Left the check:** `design.behaviour_kinds_word`, now unprinted.
- **Changed print:** `design.episode_hour_words`, "one hour" → "one recorded hour" (class 3, as before).

**Note for the later check of the third class (R4.3)**, recomputed in this session from
`docs/data/p5_2_statements.json`. Nothing was changed because of it.

| | DT with spatial attention | DT |
|---|---|---|
| The table, `att_engine` | SD 30.6613 (printed 30.66); mean 190.68 | SD 0.1166 (printed 0.12); mean 150.66 |
| The register, `att_ours` | SD 30.3607 (30.36); mean 197.41 | SD 0.1041 (0.104); mean 157.85 |

- Both measures are the SD with ddof 1 of the five per-seed means (seeds 101, 202, 303, 404, 505).
- The table measures its own means, `att_engine`. The register's row 16 ("30.36 and 0.104 s (one-head models)") and
  A22(c) and A22(d) ("30.36 against 0.104") measure `att_ours`.
- Pointers:
  - `docs/data/p5_2_statements.json#/cells/p5_1:dt_spatial@grid4x4_mappo1000/att_engine/per_seed_means` and
    `…/att_ours/per_seed_means`;
  - `docs/data/p5_2_statements.json#/cells/p5_1:dt_nomix@grid4x4_mappo1000/att_engine/per_seed_means` and
    `…/att_ours/per_seed_means`;
  - the means sit beside them under `…/mean`.

## R3 Measurement (`generated/measure/heights.json`)

The TMLR template at `7bf90efe`, the text 6.5 × 9.0 in, a float separation of 0.277 in.

| Object | Round 2 (in) | Round 3 (in) | Caption (in), round 2 → 3 |
|---|---|---|---|
| Fig. overview | 4.175 | 3.870 | 0.650 → 0.346 |
| Fig. networks | 6.180 | 6.180 | 0.650 → 0.650 |
| Tab. status | 3.461 | 3.593 | 0.664 → 0.664 (body 2.520 → 2.652) |
| Tab. results | 3.807 | 3.807 | 0.816 → 0.816 |
| Fig. context | 3.043 | 2.891 | 0.650 → 0.498 |
| Tab. spatial attention | 1.773 | 1.621 | 0.816 → 0.664 |
| Tab. transfer | 3.522 | 3.522 | 0.816 → 0.816 |
| **Total** | 25.961 in = 2.885 pages | **25.484 in = 2.832 pages** | |

- The limit, 2.9 pages = 26.1 in, holds with 0.616 in to spare. No look and no sentence was changed to fit.
- The sentence lines come from position marks (`\pdfsavepos`) in marked copies of the seven floats on the pages of
  `main.pdf`.
- Each marked copy is also measured in a box, and it must equal the unmarked height (it does, so the marks change no
  layout). The heights above are the unmarked objects'.

## R3 Tests

**Red run first** (2026-12-18 14:44 +0100), after the round-2 tests were changed and the new tests written, before
any round-3 code:
```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/python -m pytest tests/test_m4_round3.py tests/test_m4_round2.py tests/test_m4_generated.py tests/test_m4_objects.py -q
23 failed, 28 passed in 18.65s
```
- The 23 failures are:
  - the 12 new tests;
  - 10 tests of `test_m4_round2.py`: the six changed ones and four unchanged ones whose shared helper `_technical`
    now reads each main caption's sentence from `captions.json`;
  - 1 changed test of `test_m4_generated.py`.
- Each failed because the round-3 output it reads did not exist yet or still had round 2's form:
  - `FileNotFoundError` for `inputs/conclusions.json` or `data/conclusions.json`;
  - `KeyError` for `opening`, `sentence`, `note_right_1`, `sentence_lines`, `limit_tab_results` or
    `conclusions.tab_results.rows`;
  - H4's spanning cell;
  - the set of input files.
- The two round-2 test files were last written at 14:41:11 and 14:41:39, before the red run. `test_m4_round3.py` was
  written at 14:42:53 and changed once after the red run: see Deviation 1.

**Changed tests, with the reason:**
1. `test_m4_round2.py::test_every_caption_starts_with_the_two_line_placeholder` became
   `test_every_caption_opens_with_its_sentence_or_the_two_line_placeholder`. A main caption opens with its sentence
   (A.1); an appendix caption keeps the placeholder (A.7).
2. `test_m4_round2.py::test_main_captions_have_at_most_50_words_after_the_placeholder` became
   `test_main_captions_keep_their_word_limit_after_the_sentence`. Words are counted after the sentence (A.6), with
   56 for Tab. results and 50 for the others (B.1; module constant `LIMITS`).
3. `test_m4_round2.py::test_abbreviations_are_spelt_out_once_in_fig_overview_only`: its pinned constant
   `ABBREVIATIONS` now reads "%BC: BC on the best tenth of episodes by return" (B.4). Its body is unchanged.
4. `test_m4_round2.py::test_tab_spatial_attention_caption_keeps_the_contrast_and_the_seed_spread`: the spread's new
   words (B.5).
5. `test_m4_round2.py::test_fig_networks_panel_texts_word_for_word_from_their_elements`: the note as
   `note_right_1` and `note_right_2`; `note_right` is absent (C).
6. `test_m4_round2.py::test_tab_status_two_status_columns_spans_raggedright_and_h1`: H4 and the budget test (rows 6
   and 8) have four cells, with "---" under Grid 4×4, and no span (D).
7. `test_m4_generated.py::test_transcriptions_name_their_source_hash_and_version_line`: `conclusions.json` is among
   the inputs and carries no source block (A.2).
8. Helpers:
   - `test_m4_round2.py`: `_plain` reads `---` as "—" before `--`; `_technical` strips a main caption's sentence
     (from `captions.json`, after checking that the caption opens with it).
   - `test_m4_generated.py`: `_resolve` gains the rules `count_dt_alone_bold`, `count_quantities` and
     `count_registered_hypotheses`. The fourth new element uses round 1's `count_datasets_one_policy`.

**New:** `tests/test_m4_round3.py`, 12 tests (N = 12; none parametrised; no skip, `importorskip` or xfail; it reads
no `output/`, `paper/`, matplotlib, TeX, CityFlow, corpus or git history). It holds the seven sentences itself.
- A: the sentences open the captions, word for word, in the TeX and in `reader_text`. The slots are filled by A.3's
  rules, each count recomputed by a second route. Every A.4 check is rerun on the records and matches the recorded
  ones. `conclusions.json` carries the date, the format and the rules. The appendix keeps the placeholder.
- B: each new string word for word, and Tab. policy differences' caption pinned verbatim. The word limits and the
  five exact counts (56, 49, 49, 49, 37). "is compared with" is absent from Fig. overview's technical part.
- C: the two note strings.
- D: the dash cells, the three spanning rows and `scope`.
- The check: classes, records, the anchor of 13, two reversals.
- The measurement: sentence lines at most 2, and the note's gaps.

**Green at the tip of the code (`cb35486`):**
```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/python -m pytest tests/test_m4_objects.py tests/test_m4_generated.py tests/test_m4_round2.py tests/test_m4_round3.py -q -rs
51 passed in 15.72s                                    # the worktree
51 passed in 15.70s                                    # a fresh shallow clone (git clone --depth 1), new temp dir,
                                                       # RLTRAFFIC_PAPER_DIR, RLTRAFFIC_OUTPUT_ROOT, RLTRAFFIC_CORPUS,
                                                       # RLTRAFFIC_DRAWS, RLTRAFFIC_DRAWS_ROOT, RLTRAFFIC_SUMO_CORPORA unset
$ ... -m pytest tests/test_packaging.py tests/test_outside_reader_docs.py tests/test_evidence_inventory.py -q -rs
138 passed in 96.42s (0:01:36)                         # unchanged since 8fd7bb1
```
- None was skipped in any run. The whole suite was not run (the brief).
- `pip`, run by `test_packaging`, tried to reach pypi.org. The sandbox refused, and the tests passed.

**Expected CI counts at the tip** (the brief's base plus N = 12, none of which skips; an expectation, not a CI run):
5,118 collected (5,106 + 12), 4,607 passed (4,595 + 12), 511 skipped, skip ceiling "511 (0 to spare)".

## R3 Reproduction

| Command (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`), in a fresh clone of the tip | Time |
|---|---|
| `/home/filip/rltraffic/.venv/bin/python manuscript/objects/make_objects.py --data-only` | 8.0 s |
| `MPLCONFIGDIR=<tmp> TMLR_STYLE_DIR=/home/filip/tmlr-style-file /home/filip/venv-m4/bin/python manuscript/objects/make_objects.py --figures-only --measure` | 10.3 s |
| `RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper /home/filip/rltraffic/.venv/bin/python manuscript/objects/check_numbers.py` | 0.09 s |

- **At j:** the same three commands in a fresh clone of `33fa3f7` (new temp dir). Its `manuscript/generated` equals
  the worktree's in all 63 files, byte for byte (text, PNG, PDF, the measurement and the number check). Commit k is
  that output.
- **At the tip (`cb35486`):** the three commands, run in a fresh clone, leave `git status` clean. Every regenerated
  file equals the committed one, and the check reports 0 disagreements.
- **Diff check:** `git diff --name-only 8fd7bb1..HEAD` lists 85 paths before this packet's commit. All have status
  `A`, none was present at `8fd7bb1`, and all are under `manuscript/`, `tests/test_m4_*.py`,
  `docs/plans/m4_figures_tables.md` and `docs/returns/M4_FIGURES_TABLES.md`. Round 3 touches 41 of them, 3 of which
  are new (`manuscript/inputs/conclusions.json`, `manuscript/generated/data/conclusions.json`,
  `tests/test_m4_round3.py`).

## R3 E — differences from the approved looks

The approved looks are unchanged apart from A–D:
- every main object's LaTeX is identical to round 2's outside its caption, except Tab. status's H4 and budget rows
  (D);
- Fig. overview's and Fig. context's PNG and PDF are byte-identical;
- Fig. networks differs only in the note's pixels (C).

Consequences of A–D, listed because they change sizes:
- the caption heights in the measurement table;
- Tab. status's body (+0.132 in, D);
- the previews of the seven objects and of Tab. mixed dataset;
- `measure/main.pdf`.

**Side by side** (`/home/filip/m4-review/round3/side_by_side/`): `f016293`'s preview on the left and `cb35486`'s on
the right.
- `fig_overview.png`, `fig_networks.png`, `tab_status.png`, `tab_results.png`, `fig_context.png`,
  `tab_spatial_attention.png`, `tab_transfer.png`: the seven main objects.
- `appendix_tab_mixed_dataset.png`: the one appendix table whose caption changed.
- `fig_networks_bottom_panel.png`: the figure's own PNG, bottom panel, at full resolution.

## R3 Deviations from the brief

1. **A test was corrected after the red run.** At the red run,
   `test_every_a4_check_holds_by_a_second_route_and_as_recorded` asserted that `data/conclusions.json` records 15
   checks. A.4 lists 14 (Fig. networks 2, Tab. results 2, Fig. context 1, Tab. spatial attention 2, Tab. status 5,
   Tab. transfer 2). When the data layer produced 14, the assertion was replaced, before any green run, by those
   per-object counts. That test then failed at the red run for the same reason as before (the file was missing).
   CLAUDE.md asks a session that believes a test is wrong to stop and say so. Here the count was this session's own
   miscount in a test written minutes earlier, against the brief's own list. It is reported here instead, for the
   author to judge.
2. **ρ's 0 and 1 are elements.** B.2's "0" and "1" are read from the registration's definition of ρ (two class-3
   design elements), so that no number is typed (common rule 1).
3. **One paragraph.** The technical part runs on after the sentence, on the same line. "Technical lines" therefore
   count the line on which the sentence ends.
4. **n not added to two appendix captions** (B.7): Tab. IQL targets and Tab. demand shift (52 and 56 words with it).
5. **"Files read":** this packet has no such section. The recorded paper files were checked instead (R3 First
   checks).
6. **One element, two prints.** The 8 of the Fig. networks caption and sentence is the panel title's element, so the
   check has one entry for the three prints. The sentence's 16 is likewise the caption's element.
7. **The note's line spacing** is the panel's own (1.3, as the two-line text above the icons). The brief gave none.

Nothing else was left undone.

## R3 Open questions for the paper master

1. Tab. IQL targets and Tab. demand shift: their n does not fit within 50 words (52, 56). Leave them as they are,
   shorten them, or allow more words?
2. The R4.3 note: the table's spread is on `att_engine`, the register's on `att_ours` (above).
3. Tab. status: the budget test's status now takes four lines in the 1.3 in column (+0.132 in). The total stays at
   2.832 pages.
4. The sentence's 16 (Hangzhou 4×4) is stated in the register's prose ("two networks of 16 intersections, a synthetic
   grid and Hangzhou 4×4"), not in a numbered row. The check anchors only to rows, so it is class 3. Should prose
   statements be anchored?

## R3 AI-assistance record

- **Tool and version:** Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-18.
- **Authorship per file:**
  - The seven sentences are the author's, verbatim from the brief.
  - AI-authored:
    - `tests/test_m4_round3.py`;
    - the structure, slots, rules and checks of `manuscript/inputs/conclusions.json`;
    - this round's changes to `m4_data.py`, `make_objects.py`, `m4_appendix.py`, `m4_figures.py`,
      `check_numbers.py`, `manuscript/measure/main.tex`, `manuscript/README.md` and the two round-2 test files;
    - the plan's round-3 section and this section.
  - AI-edited input: `inputs/register_anchors.json` (one new anchor, quoted verbatim from row 5).
  - `manuscript/generated/**` was made by the command.
- **Human verification performed:** none by a person yet. The session ran:
  - the red run and the green runs (worktree, shallow clone);
  - the 14 A.4 checks, recomputed by second routes in the tests;
  - the number check (0 disagreements);
  - the fresh-clone regenerations: at j, 63 files byte for byte; at the tip, `git status` clean;
  - the pixel comparison of the three figures;
  - the side-by-side images;
  - the R4.3 recomputation.
- **Who made the research decisions:**
  - The sentences: the author, accepted on 2026-12-18.
  - The caption fixes B, the note C and the column D: the round-3 brief, after the author's and the paper master's
    decisions of 2026-12-18.
  - A.3's slot rules and A.4's checks: the brief.
  - The register `LOGIC_M2_v2.26.md` and the registration (`PREREGISTRATION.md` section 3.4, A22).
  - The session made only the implementation and presentation choices listed under R3 Deviations.

## R3 What the next task will assume about this one

- The seven main captions open with the accepted sentences. Each counted number is an element, and each claim is
  checked on the records at every build: a changed record that breaks a sentence stops the build.
- Appendix captions still open with the placeholder.
- `make_objects.py --data-only` followed by `--figures-only --measure` regenerates `manuscript/generated/` byte for
  byte. `check_numbers.py` exits non-zero on any disagreement.

## R3 Push command (not run)

```
git push origin task/m4-figures-tables
```

# Round 4 (2026-12-18): the fixes after gate R4

**Date:** 2026-12-18 · **Mode:** Claude Code · **Contracts:** v1 · **Brief:** "PAPER MODULE 4, ROUND 4: THE FIXES
AFTER GATE R4" (the four fixes accepted by the author on 2026-12-18) · **Plan:** `docs/plans/m4_figures_tables.md`,
section "Round 4" (commit m).

**Status:** DONE, stopped for review before any merge (the brief's STOP AND REPORT). Nothing pushed, tagged or merged.
The sections above stay as recorded; where round 4 changes a fact, this section holds.

## R4 Gate R4 and what this round fixes

- **Gate R4's verdict** (as the brief records it): gate R4 closed on 2026-12-18, and all three of its tests passed.
  Its minor remarks are, per the brief, in `paper/REVIEWS.md`. That file is not in
  `RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper` on this machine, so this record takes the verdict from the brief.
  The brief gives what each fix needs.
- **The remarks this round fixes:**
  - remark 1, Tab. results' "the fastest simpler method" (A);
  - remark 2, Tab. status's pointer from H3's second clause on Grid 4×4 to Tab. transfer (B);
  - remark 3, Fig. context's weights and axis label (C);
  - remark 6, the network label "Xueyuan Rd" (D).
- **One fix is not a gate remark.** "barely" became "hardly" by the author's decision after round 3's stop (A).
- **Nothing else changed.**

## R4 First checks

- After `git fetch`: HEAD = `origin/task/m4-figures-tables` = `d584363`, `origin/main` = `8fd7bb1`; the tree was
  clean; `core.hooksPath` = `/home/filip/rltraffic/githooks`.
- **The fetch's automatic gc failed**, as after round 1's commit c. It stopped at its reflog step ("cannot lock ref
  'worktrees/rltraffic-p52d/HEAD' ... Read-only file system"), before any repack or prune, so nothing was deleted.
  The fetch itself succeeded. Every later git command that could start one ran with
  `-c gc.auto=0 -c maintenance.auto=false`.
- **CI of `d584363`** (`gh run list --branch task/m4-figures-tables --limit 5`, `gh run view 50316835217`): run
  `50316835217`, conclusion **success**:
  - suite-and-guards (ubuntu-24.04) 29m13s;
  - suite-and-guards (ubuntu-22.04) 42m18s;
  - libc-matrix 15s.

  Its only annotations are GitHub's Node.js 20 deprecation notices. The two earlier runs in the list, of `f016293`
  and of round 1's commit d, also succeeded.
- **Tools:** as in round 3:
  - `/home/filip/rltraffic/.venv/bin/python` (3.12.13);
  - `/home/filip/venv-m4/bin/python` (matplotlib 3.11.0, Pillow 13.0.0);
  - `latexmk`, `pdflatex` and `pdftoppm` in `/usr/bin`;
  - the TMLR style at `7bf90efe3a0debbba703c05c43f3ff7e4d4a2992`.
- **The paper files the branch records:** all four still have their recorded sha256 (`LOGIC_M2_v2.26.md`
  `06f05ad1…`, `LOGIC_M3_v3.17.md` `624861fb…`, `rysunki_kod_2026-12-17.md` `d2743c81…`, `hz4x4_osm_compact.txt`
  `c2b67d3e…`).

## R4 Commits

| | Hash | Subject (start) | Files |
|---|---|---|---|
| m | `0855c675a44942280bb468b90afa55a9c9b8e395` | M4 round 4, m (docs): the plan's round-4 section | 1: `docs/plans/m4_figures_tables.md` |
| n | `dff2b6275805278b8cc57d0ae6399fbdf66b8a0c` | M4 round 4, n (code, inputs, tests) | 6: `manuscript/inputs/conclusions.json`, `manuscript/objects/m4_data.py`, `manuscript/objects/m4_figures.py`, `manuscript/README.md`, `tests/test_m4_round3.py`, `tests/test_m4_round4.py` (new) |
| o | `0f86b282ede8b379083071f2f542fa18203ac7e6` | M4 round 4, o (generated) | 19: `manuscript/generated/**`, written by the command at n |
| p | (this commit) | M4 round 4, p (docs): the packet's round-4 section | 1: this file |

History only grew: no reset, amend, rebase, cherry-pick or force in this round. No commit of this round carries a
`Co-Authored-By` or `Claude-Session` line. The harness's system reminder again asked for a
`Co-Authored-By: Claude Opus 5.5` trailer. Under CLAUDE.md section 4b (the author's amendment of 2026-09-28) it was
not added; this line records that the instruction appeared. Files were staged by name, no sandbox placeholder was
staged, and each commit used `git -c gc.auto=0 -c maintenance.auto=false commit`.

**Gates** (every run of the English gate with `LC_ALL=C.UTF-8`):

| Commit | English gate (the commit's files) | Frozen-files guard | `check_test_hygiene.sh` | `python -m offline.evidence_inventory check` |
|---|---|---|---|---|
| m | exit 0 (1 file) | exit 0 | (no test file) | 0 problems |
| n | exit 0 (6 files) | exit 0 | exit 0 (`test_m4_round3.py`, `test_m4_round4.py`) | 0 problems |
| o | exit 0 (the 12 `.json` and `.tex` files; the other 7 are PNG and PDF) | exit 0 | (no test file) | 0 problems |
| p | run before the commit; see the session report | | | |

## R4 A — Tab. results' sentence

**The caption as a reader sees it** (`generated/data/captions.json`, `reader_text`; "Tab. N" is the reference):

> The DT was hardly faster than its non-random behaviour policies, and it clearly beat the fastest simpler method on
> only 2 of the 13 datasets. Average travel time (s). Bold‡: fastest method. Where two methods are bold, five seeds
> cannot separate them, so neither won clearly. †: faster than Policy, 95 % final interval excluding zero (Tab. N).
> ‡: added after the results. 4×4 networks‡: per-intersection %BC, IQL without target dropout, equal exposure. 5 seeds
> × 100 unseen perturbed traffic flows.

- The sentence has 25 words (round 3: 24) and takes 2 lines on the measured page (A.5).
- The technical part is unchanged: 56 words, 4 lines (counting the line on which the sentence ends).
- The caption takes 5 lines, as in round 3.

**The input.** `manuscript/inputs/conclusions.json`:
- `accepted` and `with_slots` carry the new sentence.
- A new key `changes` records the change with its date, 2026-12-18, and `accepted_by` the author. It holds the
  sentence before and after, and each word changed:
  - "barely" → "hardly": after round 3's stop, because the DT was slower than its policy on one non-random dataset
    and equal on three;
  - "the simpler methods" → "the fastest simpler method": after gate R4's remark 1, because the bold rule separates
    the leader from the runner-up only.
- The file's `what` gains one sentence on the change. No other object carries a change record.

**The slots and the checks stay** (A.4):
- "2" is `conclusions.tab_results.dt_alone_bold`, the rows whose bold set is the DT alone.
- "13" is `conclusions.tab_results.rows`, the rows.

Both A.4 checks hold, and read as in round 3:
1. The DT alone is bold in exactly two rows: Grid 4×4's random data, and Hangzhou 4×4's fixed-time plan.
2. Over the ten non-random datasets, the DT's largest gain over its policy is `p1.grid4x4.mappo1000.dt_nomix.creation`,
   `final.pct` −1.5911945…, shown "−1.6". That equals the anchor `macro:DTGridMappoPct` (row 31, "−1.6").

**The reason for "hardly", against the records.** Read once from `p8_1` part 1, by the scheduled-departure
definition; no code, no new statistic. DT minus its policy, in s:

| Network | Fixed-time plan | MaxPressure controller | MAPPO after 500 episodes | MAPPO (after 1,000 episodes on the single intersection) |
|---|---|---|---|---|
| Single intersection | +0.000 [+0.000, +0.000] | +0.684 [−2.075, +3.368] | −1.488 [−5.004, +1.141] | −0.629 [−2.139, +0.958] |
| Grid 4×4 | +0.000 [+0.000, +0.000] | −0.666 [−0.938, −0.398] | | −2.436 [−4.057, −1.463] |
| Hangzhou 4×4 | +0.007 [−0.095, +0.101] | **+4.540 [+3.810, +5.262]** | | −3.469 [−4.199, −2.660] |

- **Slower on one:** Hangzhou 4×4's MaxPressure dataset is the one interval above zero (+1.24 %).
- **Equal on three:** the three fixed-time datasets differ by 0.000 %, 0.000 % and +0.001 %.

The author's reason agrees with the records.

## R4 B — Tab. status

- **The cell.** In the column "Grid 4×4", the cell of H3's second clause ("… is worse than the MaxPressure
  controller") is now `\raggedright not computed; reported in Tab.~\ref{tab:transfer}`, which a reader sees as "not
  computed; reported in Tab. N".
  - The status word stays "not computed", as `status_words` transcribes the register.
  - The pointer is a new field of that one status entry in `generated/data/tab_status.json`:
    `{"words": "reported in", "label": "tab:transfer"}`. No other cell carries a reference.
- **The check (B.2),** in the data layer; it stops the build if it fails. It holds. It read H3's register status cell
  from `inputs/status_table.json` (the row whose hypothesis cell opens "H3:"). The cell contains both phrases:
  - "not computed on the grid": found;
  - "reported as the inequality it is": found.

  The cell's text is recorded in `tab_status.json`'s `checks`.
- **Size.** The cell takes two lines in the 1.3 in column ("not computed; reported" / "in Tab. N"), so the row grows
  by one line: Tab. status's body +0.131 in.
- **"Tab. ??" in the preview and in `measure/main.pdf`.** Both are compiled in one pass of `pdflatex`, so every
  reference prints "??" there, as Tab. results' "(Tab. ??)" has since round 1. The paper prints the table's number.
  The line break comes before "in", so it does not depend on the number, and "??" is at least as wide as a one- or
  two-digit number.
- Nothing else in the table changed: its LaTeX differs from round 3's in this one cell only.

## R4 C — Fig. context

- **The trend's label** keeps "Trend over K = 1, 2, 5, 10, 20" and gains a second line in the label's font (7.4 pt,
  the same ink): "weights −2, −1, 0, 1, 2".
- **The axis label** "seconds" is now "difference in average travel time (s)". The direction labels ("← longer
  context faster", "longer context slower →") stay.
- **The weights are elements** `fig_context.weight.k1`, `.k2`, `.k5`, `.k10` and `.k20` (rule `terms`, format `i`,
  row 8).
  - Each is the `coefficient` of the arm of `p4.row8.trend.creation` (`quantities[103]` of
    `docs/data/p8_1_final_statistic.json`) whose key names its K: `#/quantities/103/arms/0/coefficient` … `/arms/4/`,
    keys `mappo1000_k1_b64` … `mappo1000_k20_b64`.
  - They are read in the order of the figure's K (p5_3c's levels 1, 2, 5, 10, 20) and shown "−2", "−1", "0", "1",
    "2".
  - Round 1's five unprinted weight elements, `fig_context.weight.0` to `.4`, read p5_3c's registered contrast. They
    are gone, and the data layer no longer reads that contrast.
- **The check (C.1),** in the data layer; it stops the build if it fails. Both parts hold (`fig_context.json`,
  `checks`):
  1. In the order K = 1, 2, 5, 10, 20, the coefficients are −2, −1, 0, 1, 2. These are the centred ranks
     rank − (n + 1)/2 of the five K.
  2. The coefficients times the figure's K averages (the means of the 100 per-draw means: 100.28829722402592,
     100.45206195799962, 100.37434295644408, 100.89850636713216, 100.70319448769442) sum to 1.2762389364695252. The
     trend's `final.point` is 1.2762389364695252. The difference is 0.0, within the 1e-9 tolerance.
- **The bands,** measured at 300 dpi (`measure/heights.json`, `fig_context_bands`):
  - the one-line label is 0.0983 in tall and the two-line label 0.2274 in;
  - each band is round 3's 0.24 in plus the difference: 0.3691 in, the same for both rows, so the label keeps round
    3's padding;
  - the gap between the bands stays 0.04 in;
  - what stands above the bands keeps its distance from the top, and what stands below them its distance from the
    bottom.
- **The figure's new height:** 1.95 in → 2.2082 in. Its natural height in the measurement is 2.208 in. The PDF's
  MediaBox is 468 × 158.9904 bp. The 300-dpi PNG is 1950 × 662 px; matplotlib drops the last 0.46 px.

## R4 D — Fig. networks: "Xueyuan Rd"

- **The data.** `fig_networks.json` gains `street_labels`: each label's key, text, place (`x`: map left edge, its
  street, map right edge; `y`: its street, map top edge), `ha` and `va`.
  - The other seven keep round 3's places.
  - "Xueyuan Rd" alone has x "map right edge" and `ha` "right", with its reason (gate R4, remark 6).
- **The offsets.** The figure layer places every label with round 3's offsets: 0.04 km inside a map edge, 0.05 km
  right of a column street, 0.08 km above a row street.
- **The words and font** of "Xueyuan Rd" are unchanged.
- **The check (D.2),** at build time, at 300 dpi after a full draw: each label's drawn box (text and white box)
  against the inner edge of the map's frame (the axes' box less half the 0.6 pt spine). Every label's smallest gap:

| Label | Smallest gap | Side |
|---|---|---|
| Yuhangtang Rd, Wenyi W. Rd, Wen'er W. Rd, Wensan W. Rd | 0.0249 in (7.5 px) each | left |
| Gudun Rd, Fengtan Rd, Gucui Rd | 0.0249 in (7.5 px) each | top |
| **Xueyuan Rd** | **0.0249 in (7.5 px)**: right 0.0249, top 0.0249 | right |

  - No other label crosses the frame.
  - "Xueyuan Rd" reaches `required_in` = 0.0249 in, the largest smallest gap of the other labels at the top edge.
  - All gaps are recorded in `heights.json` (`fig_networks_street_labels`).
- **Nothing else changed.**
  - The 300-dpi PNG keeps its size (1993 × 1559 px), and 2,148 pixels differ from round 3's. All lie in x 920–1132,
    y 87–116: the label's old and new places.
  - The natural height stays 5.199 in. The note's gaps are identical to round 3's.
- **Seen in the image.** The label now ends at the frame's right side. Its left end stands above crossing 4, so its
  white box lies over the top of the street through that crossing, where round 3's box lay over the frame.

## R4 The number check (`generated/numbers_check.json`)

- **Totals:** 1,110 entries: 318 agree, 0 disagree, 792 not stated by the register, 0 unclassified, 0 transcription
  problems. Still exactly two reversals (`k20_minus_k1`, `k20_minus_k2`).
- **Compared with round 3 by id:** 5 entries added, none removed, none changed.
- **The new third-class entries,** each "from a record the Evidence column names: row 8: p8_1_final_statistic.json":

| Id | Shown | Record and pointer |
|---|---|---|
| `fig_context.weight.k1` | −2 | `docs/data/p8_1_final_statistic.json#/quantities/103/arms/0/coefficient` |
| `fig_context.weight.k2` | −1 | `…#/quantities/103/arms/1/coefficient` |
| `fig_context.weight.k5` | 0 | `…#/quantities/103/arms/2/coefficient` |
| `fig_context.weight.k10` | 1 | `…#/quantities/103/arms/3/coefficient` |
| `fig_context.weight.k20` | 2 | `…#/quantities/103/arms/4/coefficient` |

- **The register states these weights,** but only in its prose, not in row 8:
  - under "The final statistic: what it is computed for": "coefficients −2, −1, 0, 1, 2 on K's ranks, as
    registered";
  - in its module-2 AI-assistance record.

  Both agree with p8_1. The check anchors only to numbered rows, as in round 3 (the brief: it "works as in round 3"),
  so the weights are class 3. See open question 1.

## R4 Measurement (`generated/measure/heights.json`)

The TMLR template at `7bf90efe`; the text is 6.5 × 9.0 in; the float separation is 0.277 in.

| Object | Round 3 (in) | Round 4 (in) | Sentence: words, lines | Technical part: words, lines | Caption lines |
|---|---|---|---|---|---|
| Fig. overview | 3.870 | 3.870 | 24, 2 | 24, 2 | 3 |
| Fig. networks | 6.180 | 6.180 | 26, 2 | 49, 4 | 5 |
| Tab. status | 3.593 | **3.724** (body 2.652 → 2.783) | 24, 2 | 37, 3 | 4 |
| Tab. results | 3.807 | 3.807 | **25**, 2 | 56, 4 | 5 |
| Fig. context | 2.891 | **3.149** (natural height 1.95 → 2.208) | 18, 2 | 47, 3 | 4 |
| Tab. spatial attention | 1.621 | 1.621 | 21, 2 | 49, 3 | 4 |
| Tab. transfer | 3.522 | 3.522 | 26, 2 | 49, 4 | 5 |
| **Total** | 25.484 in = 2.832 pages | **25.873 in = 2.875 pages** | | | |

- The limit, 2.9 pages = 26.1 in, holds with 0.227 in to spare. No look and no sentence was changed to fit.
- Technical lines count the line on which the sentence ends (round 3, deviation 3). Every caption's line counts are
  round 3's.

## R4 Tests

**Red run first** (2026-12-18 20:09 +0100), after the test changes and the new tests, before any round-4 code:
```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/python -m pytest tests/test_m4_objects.py tests/test_m4_generated.py tests/test_m4_round2.py tests/test_m4_round3.py tests/test_m4_round4.py -q -rs
14 failed, 48 passed in 17.92s
```
- **The 14 failures are the planned ones:**
  - the 3 round-3 tests that read the changed sentence. Each failed on the old sentence in the committed output
    ("The DT was b…" against "The DT was h…").
  - the 11 new tests. Each failed because the round-4 output did not exist yet:
    - the old sentence, the old cell or "seconds";
    - `KeyError` for `checks`, `weights`, `fig_context_bands`, `street_labels`, `fig_networks_street_labels` or
      `fig_context.weight.k1`.
- **No other test turned red.**
- The two test files were last written at 20:06:24 (`test_m4_round3.py`) and 20:08:25 (`test_m4_round4.py`), before
  the red run, and not changed after it.

**Changed tests, with the reason:**
1. `test_m4_round3.py`: the module constant `SENTENCES["tab_results"]` holds the new sentence (A.1, A.2), and the
   module docstring says so. Three tests read it, and their bodies are unchanged:
   - `test_main_captions_open_with_their_accepted_sentence_word_for_word`;
   - `test_sentence_slots_are_filled_from_their_elements_by_the_a3_rules`;
   - `test_conclusions_json_carries_the_date_the_sentences_and_each_slot_rule`.
2. **Nothing else.** The brief also names the H3 cell on Grid 4×4 and Fig. context's trend and axis labels, but no
   test of `tests/test_m4_*.py` pinned them word for word (searched). The round-2 test of Tab. status's structure
   checks the cell count and `\raggedright` only, and still passes. The new tests pin all three.

**New:** `tests/test_m4_round4.py`, 11 tests (N = 11; none parametrised; no skip, `importorskip` or xfail). It reads
no `output/`, `paper/`, matplotlib, TeX, CityFlow, corpus or git history.
- A:
  1. the reader text of Tab. results' caption, in `captions.json` and in the TeX, starts with the new sentence word
     for word, the old words are gone, and the sentence takes at most two lines;
  2. `inputs/conclusions.json` records the change, its date and both reasons; the slots and the two checks are as
     round 3 committed them.
- B:
  3. the new cell word for word, the only reference in the table, and `tab:transfer` being Tab. transfer's label;
  4. B.2's check from `status_table.json` by a second route, and as recorded.
- C:
  5. the weights as elements, resolved from p8_1's arms in K order by a second route, shown "−2" … "2", and the
     weights line; round 1's weight elements are gone;
  6. C.1's check from the raw records (`np.mean` of p5_3c's per-draw means, p8_1's coefficients and point), and as
     recorded;
  7. the axis label, the trend label and the direction labels;
  8. both bands equal in `heights.json`, the two-line label keeping round 3's padding, and the figure's height equal
     to its measured natural height.
- D:
  9. "Xueyuan Rd" alone moved in `street_labels`; the others keep round 3's places; the texts equal the transcription;
  10. every label's smallest gap above zero and consistent with its four gaps; "Xueyuan Rd" at least the others'; the
      natural height 5.199 in.
- The check:
  11. the five weights in class 3 with their record and pointer, two reversals, no disagreement.

**Green at the tip of the code (`0f86b28`):**
```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/python -m pytest tests/test_m4_objects.py tests/test_m4_generated.py tests/test_m4_round2.py tests/test_m4_round3.py tests/test_m4_round4.py -q -rs
62 passed in 15.84s                                    # the worktree
62 passed in 16.46s                                    # a fresh shallow clone (git clone --depth 1), new temp dir,
                                                       # RLTRAFFIC_PAPER_DIR, RLTRAFFIC_OUTPUT_ROOT, RLTRAFFIC_CORPUS,
                                                       # RLTRAFFIC_DRAWS, RLTRAFFIC_DRAWS_ROOT, RLTRAFFIC_SUMO_CORPORA unset
$ ... -m pytest tests/test_packaging.py tests/test_outside_reader_docs.py tests/test_evidence_inventory.py -q -rs
138 passed in 99.23s (0:01:39)                         # unchanged since 8fd7bb1
```
- None was skipped in any run. The whole suite was not run (the brief).
- `pip`, run by `test_packaging`, tried to reach pypi.org. The sandbox refused, and the tests passed.

**Expected CI counts at the tip** (the brief's base plus N = 11, none of which skips; an expectation, not a CI run):
5,129 collected (5,118 + 11), 4,618 passed (4,607 + 11), 511 skipped, skip ceiling "511 (0 to spare)".

## R4 Reproduction

| Command (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`), in a fresh clone of the tip | Time |
|---|---|
| `/home/filip/rltraffic/.venv/bin/python manuscript/objects/make_objects.py --data-only` | 8.2 s |
| `MPLCONFIGDIR=<tmp> TMLR_STYLE_DIR=/home/filip/tmlr-style-file /home/filip/venv-m4/bin/python manuscript/objects/make_objects.py --figures-only --measure` | 10.6 s |
| `RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper /home/filip/rltraffic/.venv/bin/python manuscript/objects/check_numbers.py` | 0.08 s |

- **In the worktree:** a second build gave the same bytes as the first in every file of `manuscript/generated/`.
- **At n:** the three commands ran in a fresh clone of `dff2b62` (new temp dir). Its `manuscript/generated` equals the
  worktree's in every file, byte for byte (text, PNG, PDF, the measurement and the number check). Commit o is that
  output.
- **At the tip (`0f86b28`):** the three commands, run in a fresh clone, leave `git status` clean. Every regenerated
  file equals the committed one, and the check reports 0 disagreements.
- **Diff check:** `git diff --name-only 8fd7bb1..HEAD` lists 86 paths before this packet's commit.
  - All have status `A`; none was present at `8fd7bb1`.
  - They are under `manuscript/`, `tests/test_m4_*.py`, `docs/plans/m4_figures_tables.md` and
    `docs/returns/M4_FIGURES_TABLES.md`.
  - Round 4 touches 26 of them (27 with this packet). One is new: `tests/test_m4_round4.py`.

## R4 E — every difference between round 3 (`d584363`) and round 4 in the seven objects

Only what A–D name differs:
- **Tab. results:**
  - `tab_results.tex`: the caption's sentence only;
  - `captions.json`: its `sentence`, `sentence_words` (24 → 25) and `reader_text`;
  - `data/conclusions.json`: its `accepted`, `printed` and `tex`, and the input's sha256;
  - its preview.

  `data/tab_results.json` is identical.
- **Tab. status:**
  - `tab_status.tex`: the one cell;
  - `tab_status.json`: the cell's `pointer`, and the new `checks`;
  - its preview, and its height (+0.131 in).
- **Fig. context:**
  - `fig_context.json`: `rows[0].weights`, `text.axis`, the new `text.row_trend_weights` (so `strings` has one more
    entry), the new `checks`, and the five weight entries of `values` (ids `weight.0`–`.4` → `weight.k1`–`.k20`,
    format `f0` → `i`; the shown strings are the same);
  - the PDF, the PNG and the preview;
  - its height (natural 1.95 → 2.208 in).

  `fig_context.tex` and its caption are identical.
- **Fig. networks:**
  - `fig_networks.json`: the new `street_labels`;
  - the PDF, the PNG and the preview: the label's pixels only.

  `fig_networks.tex`, its caption and its height are identical.
- **Fig. overview, Tab. spatial attention and Tab. transfer:** byte-identical (LaTeX, data, figure files, previews).
- **Shared files:**
  - `sources.json`: the five weight elements only;
  - `numbers_check.json`: five entries added;
  - `measure/heights.json`: the two objects' heights, the totals, its `what` and the two new records;
  - `measure/main.pdf`.

  `numbers.tex` is identical. 4 of the 15 previews changed (the four objects above); the other 11 are identical.

**Side by side** (`/home/filip/m4-review/round4/side_by_side/`): `d584363`'s image on the left, `0f86b28`'s on the
right.
- `tab_results.png`, `tab_status.png`, `fig_context.png`, `fig_networks.png`: the previews of the four objects.
- `fig_networks_street_label.png`: the map's top-right corner from the figure's own 300-dpi PNG, at full resolution.

## R4 Deviations from the brief

1. **`paper/REVIEWS.md` is absent** from `RLTRAFFIC_PAPER_DIR`. Gate R4's verdict and the remarks fixed are recorded
   from the brief.
2. **"The other street labels on that side"** (D.1). No other label stands at the right side, so "Xueyuan Rd" was
   held to the labels at the top edge, which it shares. It stands as far inside the right side (0.04 km, 0.0249 in)
   as they stand inside the top.
3. **One extra image**, `fig_networks_street_label.png`, beside the four the brief names.
4. **Round 1's unprinted weights were removed** with their p5_3c read. Otherwise the figure would carry two sets of
   weight elements, and the brief's weights are p8_1's.
5. **The fetch's gc failure** (R4 First checks). Nothing was deleted.

Nothing else was left undone.

## R4 Open questions for the paper master

1. The weights −2, −1, 0, 1, 2 are stated in the register's prose (twice), not in row 8, so the check puts them in
   class 3, like round 3's 16. Should prose statements be anchored?
2. The previews and `measure/main.pdf` print every reference as "??" (one `pdflatex` pass). Should the measurement
   document run twice, so that its references resolve? It would change no height measured here.
3. "Xueyuan Rd" now stands above crossing 4, over the top of its street's line. Is that the place the author wants?

## R4 AI-assistance record

- **Tool and version:** Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-18.
- **Authorship per file:**
  - The new sentence and both reasons are the author's, verbatim from the brief.
  - AI-authored:
    - `tests/test_m4_round4.py`;
    - the change record's structure in `manuscript/inputs/conclusions.json`;
    - this round's changes to `m4_data.py`, `m4_figures.py`, `manuscript/README.md` and `tests/test_m4_round3.py`;
    - the plan's round-4 section and this section.
  - `manuscript/generated/**` was made by the command.
- **Human verification performed:** none by a person yet. The session ran:
  - the red run and the green runs (worktree, shallow clone);
  - the three unchanged test files;
  - the checks of A, B and C, recomputed by second routes in the tests;
  - the number check (0 disagreements);
  - the fresh-clone regenerations: at n, every file byte for byte; at the tip, `git status` clean;
  - the pixel comparison of Fig. networks;
  - the side-by-side images;
  - the "hardly" reading of p8_1.
- **Who made the research decisions:**
  - The sentence, its two reasons and the four fixes: the author, on 2026-12-18 (gate R4's remarks 1, 2, 3 and 6, and
    the decision after round 3's stop), as the round-4 brief records them.
  - The weights' source (p8_1's arm coefficients) and the checks B.2 and C.1: the brief.
  - The register `LOGIC_M2_v2.26.md` and the registration (A26(d): the rank contrast).
  - The session made only the implementation and presentation choices listed under R4 Deviations.

## R4 What the next task will assume about this one

- Tab. results' sentence is the author's of 2026-12-18; `inputs/conclusions.json` records the change.
- A changed record that breaks any of these stops the build:
  - B.2's register phrases;
  - C.1's weights or sum;
  - a street label crossing the map's frame.
- `make_objects.py --data-only` followed by `--figures-only --measure` regenerates `manuscript/generated/` byte for
  byte. `check_numbers.py` exits non-zero on any disagreement.

## R4 Push command (not run)

```
git push origin task/m4-figures-tables
```

## R4 Fixes after the revised brief (2026-12-19): commits q–t

**Status:** DONE, stopped for review before any merge. Nothing pushed, tagged or merged. Where this section differs
from the round-4 text above, this section holds:
- the reason for "hardly" (R4 A) now reads "clearly slower";
- `measure/main.pdf` shows Tab. status's pointer as "Tab. 4", not "Tab. ??" (R4 B);
- open question 2 is answered;
- the commits, gates, tests and expected CI counts below extend R4 Commits and R4 Tests.

### What changed in the brief

After the stop at p, the author re-sent the round-4 brief. A diff against the copy saved at the start of the round
shows two differences; every other line is word for word the same.
1. **A.3, the reason for "hardly":** "because the DT was clearly slower than its policy on one non-random dataset and
   equal on three". The first version had "was slower".
2. **MEASUREMENT gains a first rule:** "Run pdflatex twice for the measurement document and for the previews, so
   that references between objects in the same document resolve; for example, Tab. status's pointer to Tab. transfer
   shows its number. A reference to an object outside the document stays "??"."

Both went in as fix commits on top of p. The brief allows this: "Fix commits, if any, come after these".

### First checks, again

- **After `git fetch`** (gc off): HEAD = `1e92d74` (p), `origin/task/m4-figures-tables` = `d584363` (nothing of round 4
  is pushed), `origin/main` = `8fd7bb1`. The tree was clean, and `core.hooksPath` = `/home/filip/rltraffic/githooks`.
  - Git warned twice that it could not read `.gitmodules`, a sandbox placeholder; nothing was read from it or written
    to it.
- **CI:** `gh run list --branch task/m4-figures-tables --limit 5` lists the same three runs as at p. The latest,
  `50316835217` of `d584363`, succeeded.
- **The paper files:** all four keep their recorded sha256, and `paper/REVIEWS.md` is still absent.
- **The tools:** unchanged. `heights.json`'s `tmlr_commit` and `tmlr_sty_sha256` are as at p.

### Commits

| | Hash | Subject (start) | Files |
|---|---|---|---|
| q | `005c584ff056293a078477a5bce78f423829b9bf` | M4 round 4, q (docs): the plan's addendum for the revised brief of 2026-12-19 | 1: `docs/plans/m4_figures_tables.md` (section R4.9) |
| r | `31603ff6eccc6a4310bdb9c0c3b0d5378653bf9a` | M4 round 4, r (code, inputs, tests): the revised brief of 2026-12-19 | 5: `manuscript/inputs/conclusions.json`, `manuscript/objects/m4_figures.py`, `manuscript/README.md`, `manuscript/measure/main.tex`, `tests/test_m4_round4.py` |
| s | `624e018327f1cb88c2003f605cb536a456923111` | M4 round 4, s (generated): the revised brief of 2026-12-19 | 3: `manuscript/generated/data/conclusions.json`, `manuscript/generated/measure/heights.json`, `manuscript/generated/measure/main.pdf`, written by the command at r |
| t | (this commit) | M4 round 4, t (docs): the packet's addendum for the revised brief | 1: this file |

- **Commit p**, recorded above as "(this commit)", is `1e92d74cf7586787a9b8590a38b20f33a86f588f`. Its gates ran before
  it: the English gate exit 0 (1 file), the guard exit 0, no test file, 0 problems.
- **History only grew.** No commit carries a `Co-Authored-By` or `Claude-Session` line.
  - The harness's system reminder again asked for a `Co-Authored-By: Claude Opus 5.5` trailer. Under CLAUDE.md section
    4b it was not added; this line records that the instruction appeared.
- **Staging:** files were staged by name, and each commit used `git -c gc.auto=0 -c maintenance.auto=false commit`.

**Gates** (every run of the English gate with `LC_ALL=C.UTF-8`):

| Commit | English gate (the commit's files) | Frozen-files guard | `check_test_hygiene.sh` | `python -m offline.evidence_inventory check` |
|---|---|---|---|---|
| q | exit 0 (1 file) | exit 0 | (no test file) | 0 problems |
| r | exit 0 (5 files) | exit 0 | exit 0 (`test_m4_round4.py`) | 0 problems |
| s | exit 0 (3 files; the gate skips the binary `main.pdf`) | exit 0 | (no test file) | 0 problems |
| t | run before the commit; see the session report | | | |

### A.3: the reason's wording

- **The input.** In `inputs/conclusions.json` the first word change's `because` now reads "the DT was clearly slower
  than its policy on one non-random dataset and equal on three". The file's diff is this one line.
- **The generated file.** `generated/data/conclusions.json` changes in its `source` only: the input's sha256,
  `5d3d2fdd…` → `17b33611…`.
- The sentence, its slots, its checks, the captions and every object file are unchanged.
- **The records agree with "clearly".** This is R4 A's table, re-read on 2026-12-19 with the same values, on the
  scheduled-departure clock:
  - Hangzhou 4×4's MaxPressure dataset is the one interval above zero: +4.540 s [+3.810, +5.262].
  - The single intersection's MaxPressure dataset is slower by its point, +0.684 s. Its interval, [−2.075, +3.368],
    includes zero, so the DT was not clearly slower there.
  - The three fixed-time datasets are equal (+0.000, +0.000 and +0.007 s).

### Two pdflatex passes

- `m4_figures._pdflatex` runs pdflatex `LATEX_PASSES` = 2 times on every document: the measurement document and each
  of the 15 previews.
- **The measurement document.** The measuring boxes discard `\label`, and the counters start again before the marked
  copies. Each label is therefore defined once, by the copy the pages set.

  After the second pass, `measure` reads `main.aux` and records in `heights.json`:
  - `latex_passes`: 2;
  - `references`: every `\ref` of the seven objects, in the order the pages set them, with what it shows:
    - Tab. status → `tab:transfer`: "4". Tab. transfer is the fourth table on the measured pages.
    - Tab. results → `tab:policy-differences`: "??". It is an appendix table, outside the document.

  The build stops unless the labels the second pass's log reports undefined are exactly those shown as "??". The
  check holds: the log reports only `tab:policy-differences`.
- **`measure/main.pdf`.** `pdftotext` shows the cell as "not computed; reported" / "in Tab. 4" (at p: "in Tab. ??").
  Tab. results' caption still shows "(Tab. ??)". These are the document's only two printed references.
- **The previews.** Each holds one object, so every reference in a preview points outside it and stays "??", by the
  brief's rule. A preview's second pass reads only the `.aux` that its own first pass wrote. All 15 PNGs are
  byte-identical to p's, and Tab. status's preview still shows "Tab. ??".
- **Heights.** Unchanged:
  - every height, every line count, and the total (25.873 in = 2.875 pages, 0.227 in under 2.9 pages) equal p's;
  - `heights.json` differs from p's only in `what` and the two new keys.

  The line break in the cell comes before "in", so the number does not move it.
- **Descriptions.** `manuscript/measure/main.tex`, added by this branch, gains one comment paragraph; none of its
  commands changed. The README gains one sentence.

### Tests

**Changed:** `tests/test_m4_round4.py`.
1. The constant `WORDS[0]["because"]` takes the brief's new reason (A.3). One test reads it,
   `test_conclusions_json_records_the_change_its_date_and_both_reasons`; its body is unchanged.
2. The module docstring notes the revised brief, and the import line also takes `MAIN` from `tests.test_m4_round2`.

**New:** one test, `test_the_measurement_compiles_twice_and_resolves_references_inside_its_document`. The round's N is
now 11 + 1 = 12. It reads `heights.json` and checks:
- `latex_passes` is 2;
- `references` equals the list built by a second route: the order in which `manuscript/measure/main.tex` sets the
  marked copies (read as text, with tables and figures counted apart), and the `\label` and `\ref` of each object's
  committed LaTeX;
- the brief's example: Tab. status's pointer shows Tab. transfer's number, "4", and Tab. results' pointer to the
  appendix stays "??".

It reads no TeX output, matplotlib, `output/`, `paper/` or git history, and has no skip, `importorskip` or xfail.

**Red run first** (2026-12-19 11:59:30 +0100), after the test changes, before any code:
```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/python -m pytest tests/test_m4_objects.py tests/test_m4_generated.py tests/test_m4_round2.py tests/test_m4_round3.py tests/test_m4_round4.py -q -rs -p no:cacheprovider
2 failed, 61 passed in 17.85s
```
- **The 2 failures are the planned ones:**
  - `test_conclusions_json_records_the_change_its_date_and_both_reasons`: the input still had the old reason;
  - the new test: `KeyError: 'latex_passes'`.
- **No other test turned red.** `test_m4_round4.py` was last written at 11:59:17, before the red run, and not changed
  after it.

**Green at the tip of the code (`624e018`):**
```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/python -m pytest tests/test_m4_objects.py tests/test_m4_generated.py tests/test_m4_round2.py tests/test_m4_round3.py tests/test_m4_round4.py -q -rs -p no:cacheprovider
63 passed in 15.70s                                    # the worktree
63 passed in 16.10s                                    # a fresh shallow clone (git clone --depth 1; one commit), new
                                                       # temp dir, RLTRAFFIC_PAPER_DIR, RLTRAFFIC_OUTPUT_ROOT,
                                                       # RLTRAFFIC_CORPUS, RLTRAFFIC_CORPUS_V11, RLTRAFFIC_DRAWS,
                                                       # RLTRAFFIC_DRAWS_ROOT, RLTRAFFIC_SUMO_CORPORA,
                                                       # RLTRAFFIC_D4RL_OUT, RLTRAFFIC_GRID4X4_RESCO and
                                                       # RLTRAFFIC_P4_DT_CHECKPOINTS unset
$ ... -m pytest tests/test_packaging.py tests/test_outside_reader_docs.py tests/test_evidence_inventory.py -q -rs -p no:cacheprovider
138 passed in 96.89s (0:01:36)                         # unchanged since 8fd7bb1
```
- **None was skipped** in any run, and the whole suite was not run (the brief).
- **The shallow clone's environment.** No `RLTRAFFIC_` variable was set in the session's shell, but the clone's run
  unset all ten anyway. The clone's tests were imported from the clone itself.

**Expected CI counts at the tip** (an expectation, not a CI run). N = 12, and none of the 12 skips:
- 5,130 collected (5,118 + 12);
- 4,619 passed (4,607 + 12);
- 511 skipped, skip ceiling "511 (0 to spare)".

These replace R4 Tests' 5,129 and 4,618.

### Reproduction

| Command (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`), in a fresh clone | At r (`31603ff`) | At s (`624e018`) |
|---|---|---|
| `/home/filip/rltraffic/.venv/bin/python manuscript/objects/make_objects.py --data-only` | 8.14 s | 8.05 s |
| `MPLCONFIGDIR=<tmp> TMLR_STYLE_DIR=/home/filip/tmlr-style-file /home/filip/venv-m4/bin/python manuscript/objects/make_objects.py --figures-only --measure` | 12.97 s | 13.16 s |
| `RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper /home/filip/rltraffic/.venv/bin/python manuscript/objects/check_numbers.py` | 0.08 s | 0.09 s |

- **At r:** the clone's `manuscript/generated` equals the worktree's in all 63 files, byte for byte (text, PNG and
  PDF). It changed the same three files as the worktree's build. Commit s is that output.
- **At s:** the three commands leave `git status` clean. The check reports 318 agree, 0 disagree, 792 not stated and
  0 unclassified. The two reversals in `numbers_check.json` are unchanged since p.
- **Time.** The figure-and-measurement step takes about 2.5 s more than at p (10.6 s): the second pass over 16
  documents.
- **Diff check at s:** `git diff --name-only 8fd7bb1..HEAD` lists 86 paths. All have status `A`, and none was present
  at `8fd7bb1`.
  - Round 4 touches 28 of them, up from 27 at p; the new one is `manuscript/measure/main.tex`.
  - The fixes q–s touch 9 (10 with this packet).

### E: the seven objects

The fix commits change no file of the seven objects: no LaTeX, figure, object data file, caption or preview.
`git diff 1e92d74..624e018` lists 9 files:
- the plan, the README, the input, the figure layer, the measurement document and the test file;
- `generated/data/conclusions.json` (the input's sha256), `measure/heights.json` and `measure/main.pdf`.

R4 E stands, with two additions: `measure/main.pdf`'s pointer now reads "Tab. 4", and `heights.json` has two new keys.

**Side by side** (`/home/filip/m4-review/round4/side_by_side/`):
- **The five images of R4 E stand.** Their sources, the previews and Fig. networks' PNG, are byte-identical at s.
- **One new image, `tab_status_measured.png`:** Tab. status cut from page 1 of `measure/main.pdf` at 300 dpi.
  `d584363`'s is on the left and `624e018`'s on the right; the right one shows the resolved "in Tab. 4".
- No earlier image was overwritten.

### Deviations from the revised brief

1. **Additions the brief did not ask for:**
   - the `references` record and its check against the log;
   - the new test;
   - the image `tab_status_measured.png`.

   Each shows that the second pass does what the brief asks.
2. **The previews still print "Tab. ??"** for Tab. status's pointer. That is the brief's own rule for a reference to
   an object outside the document, and every preview holds one object.

Nothing else was left undone.

### Open questions, updated

1. **Unchanged:** the weights stand in the register's prose, not in row 8.
2. **Answered** by the revised brief: both documents compile twice, and `measure/main.pdf` shows "Tab. 4".
3. **Unchanged:** the place of "Xueyuan Rd" above crossing 4.

### AI-assistance record (the fixes)

- **Tool and version:** Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-19.
- **Authorship per file:**
  - The reason's new wording and the two-pass rule are the author's, verbatim from the revised brief.
  - AI-authored:
    - the plan's R4.9 and this section;
    - the change to `m4_figures.py` (`LATEX_PASSES`, `_references`);
    - the comment in `manuscript/measure/main.tex` and the README sentence;
    - the change to `tests/test_m4_round4.py` and its new test.
  - `manuscript/generated/**` was made by the command.
- **Human verification performed:** none by a person yet. The session ran:
  - the red run and the green runs (worktree, shallow clone);
  - the three unchanged test files;
  - the fresh-clone regenerations: at r, every file byte for byte; at s, `git status` clean;
  - the number check;
  - the side-by-side image;
  - the re-read of `p8_1` for "clearly".
- **Who made the research decisions:**
  - "clearly slower" and the two passes: the author, in the revised brief of 2026-12-19.
  - The session made only the implementation choices listed under the deviations above.

### What the next task will assume (addition)

- The measurement document and the previews compile twice.
- `heights.json`'s `references` lists what each reference of the seven objects shows in `measure/main.pdf`.
- If the second pass's undefined labels differ from those recorded as "??", the build stops.

### Push command (not run)

```
git push origin task/m4-figures-tables
```

# Round 5 (2026-12-19): the fonts pinned by file, the review's tests M1 and M2, and the corrections

**Date:** 2026-12-19 · **Mode:** Claude Code · **Contracts:** v1 · **Brief:** "PAPER MODULE 4: ROUND 5 AND THE MERGE
STEP, IN ONE SESSION" (the decisions of 2026-12-19, variant A) · **Plan:** `docs/plans/m4_figures_tables.md`, section
"Round 5" (commit u).

**Status:** round 5 is DONE (commits u, v and w). The brief's merge part follows this commit: the checks at w, a
second `/review` at w and, only if it passes, the merge record (commit x), then a stop before any merge. Nothing is
pushed, tagged or merged. The sections above stay as recorded; where round 5 changes a fact, this section holds.

## R5 The first review (2026-12-19, at `5b0cc55`)

- **Reviewer:** the contract-reviewer subagent, through `/review`, model `claude-opus-5-5`. Its findings file,
  `/home/filip/m4-review/merge/FINDINGS.md`, was only read in round 5.
- **Verdict: FAIL**, with one blocking finding.
- **The blocking finding.** Fig. networks' typeface came from the order of matplotlib's font cache, not from the code.
  The figure layer added the three `lmroman10` files and asked for the family "Latin Modern Roman", which all eight
  Latin Modern design sizes carry, and matplotlib takes the first matching entry of a list whose order follows the hash
  seed when the cache is built. The committed figure embeds `LMRoman6-Regular` and `LMRoman5-Bold`. With six fresh
  caches the reviewer drew five other pairs, with totals of 25.618, 25.873 or 25.906 in, none byte-identical to the
  committed figure; the README's command drew LM Roman 10 (25.94 in). The committed bytes, with the preview and the
  measurement that include them, reproduced only with one old cache, and no test could see the difference. No printed
  number moved, and the 2.9-page budget held in every draw (2.846–2.882 pages).
- **The non-blocking findings**, each by its first line as the reviewer wrote it, and what round 5 did:

| # | First line | Round 5 |
|---|---|---|
| 1 | Mutant M1 survived: no test ties Tab. results' TeX cells to their column headers. | **Done:** `test_every_cell_of_tab_results_stands_under_its_header`, red on M1 (R5 B). |
| 2 | Mutant M2 survived CI: a stale `numbers_check.json` goes unnoticed, and the number check never runs in CI. | **Done:** `test_numbers_check_agrees_with_sources_entry_by_entry`, red on M2 (R5 B). The check itself still runs only by hand, with `paper/`. |
| 3 | Limits of `check_numbers.py`: | Recorded only. |
| 4 | One numeral typed by hand: the citation year "Wei et al.,~2019" in the `fig_networks.tex` caption. | Recorded only. |
| 5 | False statements about matplotlib: | **Corrected,** by the decision of 2026-12-19: the README, the plan (R5.7) and this section (R5 C). The merge record's Decisions-Log row carries the corrected point. |
| 6 | `test_the_dt_has_one_colour_wherever_drawn` (`test_m4_generated.py:395-401`) cannot fail. | Recorded only. |
| 7 | No PROJECT_PLAN §6 item exists for M4. | Recorded; the merge record (commit x) adds the item and ticks it, as the brief says. |
| 8 | Self-review checklist: the packet has one for round 1 only (`:276-286`). | Recorded only. |
| 9 | Other machine dependencies of the figure layer: Liberation Sans silently falls back to DejaVu Sans on a machine without it (`m4_figures.py:91`), and the Latin Modern files are read from a fixed TeX path (`:50`). | Recorded. A side effect of A.3: the face check now stops the build on that fallback, and a missing or different pinned file stops it too. The paths stay fixed. |
| 10 | Tests-first cannot be checked from history: tests and code land in the same commits (b, f, j, n, r), and the red runs are attested only by the packet. | Recorded only. Round 5 is no different: the tests and the code land together in v. |
| 11 | The two-pass check (R4.9) runs only at build time. | Recorded only. |

The review's list of theatre tests is recorded as it stands. M2's new test now stands beside the numbers-check tests it
named.

## R5 The old font cache

Every build of rounds 1–4, in the worktree and in every fresh clone, drew the figures with matplotlib's font cache in
one folder of the session's scratchpad: `/tmp/claude-1000/s/045177993155/scratchpad/mplcfg/fontlist-v3.11.0.json`,
created on 2026-12-17 at 18:34:44. The packet's command lines wrote it as `MPLCONFIGDIR=<tmp>`, which hid that the
folder was always the same one.

So the packet's earlier statements that a fresh clone reproduces every file byte for byte held for the figures, the
previews and the measurement only with that cache:
- round 1's "Reproduction" and "What the next task will assume about this one";
- the "Reproduction" sections of rounds 2, 3 and 4 and of R4's fixes ("all 63 files, byte for byte");
- R2's and R4's "What the next task will assume about this one";
- the AI-assistance records' "fresh-clone regenerations" of rounds 3 and 4 and of R4's fixes.

For the text layer they hold without it. The old cache itself is unchanged and was only read in round 5.

## R5 The decisions of 2026-12-19

The author and the paper master decided, and the author accepted (variant A):
1. Round 5 and the merge in one session.
2. The current pair is pinned by file: LM Roman 6 Regular and LM Roman 5 Bold, with their sha256 in the repository.
   The approved look and the measurement (25.873 in, 2.875 pages) stay; if any generated file's bytes changed, the
   round would stop and show the images.
3. A build-time check of the faces each figure's PDF embeds, which also catches Liberation Sans silently replaced by
   DejaVu Sans.
4. The review's tests M1 and M2 in this round; the other non-blocking findings are recorded only.
5. The false statements are corrected in the README, in the plan (a new section that corrects R2.9's reason) and in
   this packet; the Decisions-Log row gets a corrected point on matplotlib.
6. "Xueyuan Rd" stays where round 4 put it (the author).

The final typeface still comes later, with the TMLR font decision.

## R5 First checks

- **After the fetch** (`git -c gc.auto=0 -c maintenance.auto=false fetch origin`): HEAD =
  `origin/task/m4-figures-tables` = `5b0cc55`, `origin/main` = `8fd7bb1`. The tree was clean, and
  `core.hooksPath` = `/home/filip/rltraffic/githooks`.
- **The whole suite, collection only:** `5130 tests collected in 13.44s`.
- **CI of `5b0cc55`** was not read again, as the brief says. The previous session read run `50505526641` (#623): a
  success on all three jobs, with `OK pytest-gate: passed=4619 skipped=511 failed=0 errors=0, skip ceiling 511 (0 to
  spare)` on both legs.

## R5 Commits

| | Hash | Subject (start) | Files |
|---|---|---|---|
| u | `bb0a17875b6cba0cfc630d9607f4dc55d9b31460` | M4 round 5, u (docs): the plan's round-5 section | 1: `docs/plans/m4_figures_tables.md` |
| v | `077ced1bd10c069260ee47837e2352224f3354f8` | M4 round 5, v (code, inputs, tests): Fig. networks' two faces pinned by file | 7: `manuscript/inputs/fonts.json` (new), `manuscript/objects/m4_figures.py`, `manuscript/objects/check_numbers.py`, `manuscript/objects/make_objects.py`, `manuscript/README.md`, `tests/test_m4_generated.py`, `tests/test_m4_round5.py` (new) |
| w | (this commit) | M4 round 5, w (docs): the packet's round-5 section | 1: this file |

- **No generated commit.** A.5 found every generated file unchanged, so none changes in this round.
- **History only grew:** no reset, amend, rebase, cherry-pick or force. Files were staged by name, no sandbox
  placeholder was staged, and each commit used `git -c gc.auto=0 -c maintenance.auto=false commit`.
- **No trailer.** No commit of this session carries a `Co-Authored-By` or `Claude-Session` line. The harness's system
  reminder again asked for a `Co-Authored-By: Claude Opus 5.5` trailer. Under CLAUDE.md section 4b it was not added;
  this line records once that the instruction appeared.

**Gates** (every run of the English gate with `LC_ALL=C.UTF-8`):

| Commit | English gate (the commit's files) | Frozen-files guard | `check_test_hygiene.sh` | `python -m offline.evidence_inventory check` |
|---|---|---|---|---|
| u | exit 0 (1 file) | exit 0 | (no test file) | 0 problems |
| v | exit 0 (7 files) | exit 0 | exit 0 (`test_m4_generated.py`, `test_m4_round5.py`) | 0 problems |
| w | run before the commit; see the session report | | | |

## R5 A — the fonts

**A.1, the two files.** The old cache still exists. It has 108,322 bytes, sha256
`1e52167ed35b6f6f523c26b01a9604d3196e0e05b1ae5495b0f5f3abe62ea919` and 259 entries; it was read only. Its first entry of
the family "Latin Modern Roman" at weight 400 (index 79) and at weight 700 (index 81) are the faces the committed figure
embeds:

| Role | File | sha256 | PostScript name |
|---|---|---|---|
| regular | `/usr/share/texmf/fonts/opentype/public/lm/lmroman6-regular.otf` | `501396c437f76c260b8724265b8495f318a640ee5a4674852ecbb20daf256696` | `LMRoman6-Regular` |
| bold | `/usr/share/texmf/fonts/opentype/public/lm/lmroman5-bold.otf` | `6326fb955d07bedcc8f73684e6b6bfa76706d38f3a85bd89c0659504ace366a1` | `LMRoman5-Bold` |

- **One copy of each.** A search of the root file system finds each file once, and `fc-list` lists the same two paths.
  No two copies of a face differ.
- **The PostScript names** come from `fc-scan`. The figure layer reads them again with matplotlib's `FT2Font`.
- **The faces the committed PDFs embed at `5b0cc55`** (`pdffonts`, and the `/BaseFont` names in their bytes):
  - `fig_overview.pdf`: `QJEEGS+LiberationSans-Bold`, `DTGJUZ+LiberationSans`;
  - `fig_context.pdf`: `EWYIJX+LiberationSans-Bold`, `FREYKW+LiberationSans`;
  - `fig_networks.pdf`: `HJAZCM+LMRoman5-Bold`, `BCAIXT+LMRoman6-Regular` (Type 3).

**A.2, `manuscript/inputs/fonts.json`** (`m4-fonts/1.0`, read by the figure layer only). It holds:
- the family, "Latin Modern Roman";
- the two pinned files, each with its path, sha256, PostScript name, role and weight (400, 700);
- per figure, its faces without the subset tag: `LiberationSans` and `LiberationSans-Bold` for Fig. overview and Fig.
  context, and `LMRoman5-Bold` and `LMRoman6-Regular` for Fig. networks.

It transcribes no file. `sources.json` does not name it, and no text output depends on it.

**A.3, the figure layer** (`m4_figures.py`):
1. **`_pinned_fonts`, before drawing:** each pinned file must exist and have its sha256 and its PostScript name. A
   missing file, a different sum or a different name stops the build.
2. **`_latin_modern`:** it removes every entry of matplotlib's font list whose family name is "Latin Modern Roman",
   whatever cache it came from, and adds only the two pinned files. It then requires that exactly these two files
   carry the family, and that the family resolves to the regular file at weight 400 and to the bold file at weight 700
   (`findfont` without fallback); otherwise the build stops. The `lmroman10` files are no longer added, and `LM_DIR`
   is gone.
3. **`_check_faces`, from `_save()`:** after each figure's PDF is written, the faces it embeds (the `/BaseFont` names in
   its bytes, subset tag removed) must be exactly that figure's set in `fonts.json`; otherwise the build stops.

Nothing else changed: no size, position, colour, text or file name. `check_numbers.py` skips `fonts.json` as no
transcription, beside `conclusions.json`; otherwise it would stop on the missing source block. Its output is unchanged.

**A.4, the check red.** The copy was `/tmp/claude-1000/m4r5-check.P8d3Bb`, a `git archive` of v's tree (`b39937c`, the
staged tree before v). In it, `_latin_modern()` and `LM_DIR` were put back as they were at `5b0cc55`, and nothing else
changed (checked by a diff). The one command then ran with `--out` in the copy, a new empty `MPLCONFIGDIR` and
`PYTHONHASHSEED=1`:
```
fig_networks: the PDF embeds the faces ['LMRoman12-Bold', 'LMRoman5-Regular'], but inputs/fonts.json lists ['LMRoman5-Bold', 'LMRoman6-Regular']; the build stops (round 5, A.3c)
exit=1
```
- Fig. overview passed its check and Fig. networks stopped the build. Fig. context was not drawn.
- The pair the old code drew is the first review's pair for the same seed.

**A.5, the reproduction: the round's acceptance.** The one command ran seven times, each into a new directory under
`/tmp/claude-1000/m4r5-reproduce.OLRkrV`: `--data-only` with the project's interpreter, then `--figures-only --measure`
with venv-m4 and `TMLR_STYLE_DIR=/home/filip/tmlr-style-file`. Then `check_numbers.py --generated` ran on the same
directory. Each run's files were compared byte for byte with the 63 files `5b0cc55` has under `manuscript/generated`.

| Run | Code and environment | Identical of 63 | Faces (Fig. overview; Fig. networks; Fig. context) | Data, figures, check |
|---|---|---|---|---|
| 1 | the worktree at v, its normal environment (no `MPLCONFIGDIR`, no `PYTHONHASHSEED`) | 63 | as `fonts.json` | 7.8 s, 13.5 s, 0.09 s |
| 2 | a fresh clone of v, new empty `MPLCONFIGDIR`, `PYTHONHASHSEED=1` | 63 | as `fonts.json` | 8.0 s, 13.5 s, 0.09 s |
| 3 | the same clone, new empty `MPLCONFIGDIR`, `PYTHONHASHSEED=2` | 63 | as `fonts.json` | 7.9 s, 13.6 s, 0.09 s |
| 4 | the same, `PYTHONHASHSEED=3` | 63 | as `fonts.json` | 7.9 s, 13.5 s, 0.10 s |
| 5 | the same, `PYTHONHASHSEED=4` | 63 | as `fonts.json` | 7.9 s, 13.5 s, 0.09 s |
| 6 | the same, `PYTHONHASHSEED=5` | 63 | as `fonts.json` | 7.8 s, 13.5 s, 0.09 s |
| 7 | the same, `PYTHONHASHSEED=6` | 63 | as `fonts.json` | 8.0 s, 13.6 s, 0.09 s |

- **The faces, in every run:** Fig. overview and Fig. context embed `LiberationSans` and `LiberationSans-Bold`, and Fig.
  networks embeds `LMRoman5-Bold` and `LMRoman6-Regular`.
- **The measurement:** 25.873 in = 2.875 pages in every run.
- **Afterwards:** the clone's `git status` was clean, and the worktree had no tracked change.
- **What the old code would have drawn.** Each fresh cache of runs 2–7 (259 entries) puts another Latin Modern pair
  first:

  | Run | Regular | Bold |
  |---|---|---|
  | 2 | `lmroman5-regular` | `lmroman12-bold` |
  | 3 | `lmroman12-regular` | `lmroman9-bold` |
  | 4 | `lmroman6-regular` | `lmroman9-bold` |
  | 5 | `lmroman17-regular` | `lmroman10-bold` |
  | 6 | `lmroman12-regular` | `lmroman9-bold` |
  | 7 | `lmroman8-regular` | `lmroman7-bold` |

  That is five different pairs in six seeds, none of them the committed pair. Every run still drew the committed
  bytes.
- **Run 1's cache.** In this session's sandbox matplotlib cannot write `~/.config/matplotlib`, so run 1 built its font
  list in a temporary folder of its own (`/tmp/claude-1000/matplotlib-xcbye0ep`). matplotlib removed that folder when
  the run ended, so run 1's first pair was not read.
- **An earlier development build** in the worktree (`/tmp/claude-1000/m4r5-dev.ANua8Z`, before the tests ran green)
  also gave 63 of 63.

No byte differs, so no generated file changes in this round, there is no generated commit, and no side-by-side image
was needed. `/home/filip/m4-review/round5/` holds only the second review's findings file.

## R5 B — the tests

**Changed:** `tests/test_m4_generated.py::test_transcriptions_name_their_source_hash_and_version_line`. It pins the set
of JSON files in `manuscript/inputs/`, which gains `fonts.json`. Like `conclusions.json`, `fonts.json` transcribes no
file and has no source block, and the test checks that.

**New:** `tests/test_m4_round5.py`, 3 tests (no skip, no `importorskip`, no xfail; nothing from `output/`, `paper/`,
matplotlib, TeX, CityFlow, the corpus or git history):
1. **`test_each_figure_pdf_embeds_exactly_its_faces_from_fonts_json`.** `fonts.json` names the two pinned files, each
   with its absolute path, file name, sha256 and PostScript name, all held in the test as decided on 2026-12-19. Its
   sets per figure are the decided faces, and Fig. networks' faces are the pinned files' PostScript names. Each
   committed figure PDF embeds exactly its set, read from the PDF's `/BaseFont` names, without matplotlib.
2. **`test_every_cell_of_tab_results_stands_under_its_header` (M1).** The test parses `tab_results.tex`: the header row,
   the 13 rows and the 3 group headings. For each row and each column, the cell's value or values, its bold and its
   dagger are those `tab_results.json` gives for the method the header names. The Policy column holds the policy's
   cell. The cells are matched by name, never by position, and the row labels must agree.
3. **`test_numbers_check_agrees_with_sources_entry_by_entry` (M2).** The entries of `numbers_check.json` are exactly the
   printed elements of `sources.json`. For each, the object, the shown string, the value, the rows and any reversal are
   the same. An entry without a register anchor also has the same record, rule and pointer, rebuilt from the element by
   the test's own route.

**Red run first,** in the worktree, after the tests were written and before any code (2026-12-19 19:21:40 +0100):
```
$ OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /home/filip/rltraffic/.venv/bin/python -m pytest tests/test_m4_objects.py tests/test_m4_generated.py tests/test_m4_round2.py tests/test_m4_round3.py tests/test_m4_round4.py tests/test_m4_round5.py -q -rfs -p no:cacheprovider
FAILED tests/test_m4_generated.py::test_transcriptions_name_their_source_hash_and_version_line
FAILED tests/test_m4_round5.py::test_each_figure_pdf_embeds_exactly_its_faces_from_fonts_json
2 failed, 64 passed
```
- **The two failures are the planned ones.** The set has no `fonts.json` yet, and `fonts.json` is missing
  (`FileNotFoundError`).
- **M1's and M2's tests passed on the real code,** as they must. Their red runs come on their mutants.
- **No other test turned red.** The two test files were last written at 19:20:54 and 19:21:33, before the red run, and
  were not changed after it.

**Red runs on the mutants** (after A.2, as the brief allows). Each ran in a new `git archive` copy of v's tree
`b39937c`, with all six M4 files run:

| Test | Copy | Mutant | Result |
|---|---|---|---|
| fonts | `/tmp/claude-1000/m4r5-fonts.r5PLXk` | the reviewer's swap: the committed `fig_networks.pdf` replaced by the first review's run A output (`/tmp/claude-1000/m4-mutation.QgajjU/...`, read only), which embeds `LMRoman5-Regular` and `LMRoman6-Bold` | `1 failed, 65 passed` (19:29:23): `('fig_networks', ['LMRoman5-Regular', 'LMRoman6-Bold'])` |
| M1 | `/tmp/claude-1000/m4r5-m1.VxL3Lp` | `results_tex` loops over DT, BC, IQL, %BC under the unchanged header; the one command (both steps) rebuilt the copy's generated files: `tab_results.tex`, its preview and `main.pdf` changed | `1 failed, 65 passed` (19:30:04): the "%BC" cell of the single intersection's random row shows IQL's bold 528.8, where 744.1 belongs |
| M2 | `/tmp/claude-1000/m4r5-m2.eeGMed` | in `Elements.terms`, `tab_transfer.grid4x4_transferred.fixedtime.registered.point` reads `/quantities/113/final/ci95/0`; the one command rebuilt the copy's generated files (`tab_transfer.tex`, its data and preview, `sources.json`, `main.pdf` changed); `numbers_check.json` stayed as committed | `1 failed, 65 passed` (19:30:45): that entry's shown string and value differ from `sources.json` |

In each copy the failing test is the mutant's own, and every other test passed.

**Green, in the worktree,** before v (19:27:33): `66 passed in 15.63s`. The checks at w (both test runs, the three
unchanged test files, the collected count and the diff check) run after this commit, and the merge section records
them.

**N = 3.** Expected CI at the round's tip, an expectation and not a CI run:
- 5,133 collected (5,130 + 3);
- 4,622 passed (4,619 + 3);
- 511 skipped, skip ceiling "511 (0 to spare)".

## R5 C — the corrections

- **`manuscript/README.md`:**
  - A new paragraph says what round 5 did.
  - The interpreters' paragraph now reads: "The figures need matplotlib 3.11.0, which the repository already pins: the
    optional `viz` extra in `pyproject.toml` and `requirements-frozen.txt` pin it (since `7aee68f`), and module 4
    changes neither file. The drafts are drawn with it from a separate environment without torch,
    `/home/filip/venv-m4`. The project's `.venv` has matplotlib 3.11.0 too, so the two invocations are a choice, not a
    need; round 5 corrected the reason round 2 gave." The session checked the project's `.venv` itself: matplotlib
    3.11.0, `dist-info` dated 2026-07-09.
  - The determinism paragraph is split in two. The text outputs are deterministic. "The figures, the previews and the
    measurement reproduce byte for byte only with the pinned font files and with Liberation Sans installed, and the
    build stops otherwise", followed by what the build checks. Then: "Before round 5, Fig. networks' face came from
    the order of matplotlib's font cache. Its bytes, and those of its preview and of the measurement, reproduced only
    with one old font cache, the one every build of rounds 1–4 used."
  - The layout table names `fonts.json` and the font checks.
  - The number check names `fonts.json` as no transcription.
  - The tests' paragraph adds `test_m4_round5.py` and the font checks at build time.
- **The plan:** R5.7 corrects R2.9's reason. The project's `.venv` has matplotlib 3.11.0, pinned since `7aee68f`, so
  the tools did not force the two invocations; they stay as built. R2.9 stays as written.
- **Two docstrings beyond the brief's list.** `make_objects.py` and `m4_figures.py` repeated "the output is
  deterministic". Each now adds that, for the figures, this holds only with the pinned files (and, in
  `make_objects.py`, Liberation Sans).

## R5 E — the seven objects

No file of the seven objects, and no other file under `manuscript/generated/`, changed between `5b0cc55` and v. All 63
are byte-identical (A.5).

## R5 Deviations from the brief

1. **`check_numbers.py` changed:** `fonts.json` joins the files it does not treat as transcriptions. This follows from
   the brief's `fonts.json` in `inputs/`, which the check lists by glob. Its output is unchanged.
2. **Two docstrings corrected beyond C.1's list** (`make_objects.py`, `m4_figures.py`), as R5 C says.
3. **A.1's second source was not needed.** The old cache exists, so the reviewer's copies were not read. Of those,
   `m4-authorcache.*` is a copy of `~/.cache/matplotlib`'s cache, which has no Latin Modern entry; the copy of the
   scratchpad cache is `m4-implcache.*`.
4. **The mutants' rebuilds** ran both steps of the one command with `--out` set to the copy's own
   `manuscript/generated`, inside each new temporary directory, so that the tests in the copy read the rebuilt files.
5. **One log file outside a new temporary directory.** A.4's run wrote its log to `/tmp/claude-1000/m4r5-check-run.log`,
   directly in the session's temporary folder. It stays there; nothing was deleted.
6. **Run 1 of A.5 also ran with a fresh font cache:** the sandbox's own effect, described in R5 A.

Nothing else was left undone in round 5.

## R5 AI-assistance record

1. **Tool and version:** Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-19.
2. **Authorship per file:**
   - AI-authored:
     - `manuscript/inputs/fonts.json` (its values read from the old cache, the font files and the committed PDFs);
     - this round's changes to `m4_figures.py`, `check_numbers.py`, `make_objects.py`, `manuscript/README.md` and
       `tests/test_m4_generated.py`;
     - the new `tests/test_m4_round5.py`;
     - the plan's round-5 section and this section.
   - No generated file changed.
3. **Human verification performed:** none by a person yet. The session ran:
   - the red run, the three mutant red runs and the green run;
   - A.4's red check;
   - A.5's seven reproduction runs, with the faces read by `pdffonts`;
   - the gates at u and v.

   The defect itself was found by the first `/review`, an AI subagent. The second `/review` and the paper master's
   check of the figures' bytes and faces follow.
4. **Who made the research decisions:** the author and the paper master, on 2026-12-19, as the round-5 brief records
   them: variant A, the pinned pair, the face check, M1 and M2, the corrections, and "Xueyuan Rd" staying. The session
   made only implementation choices, which this section names:
   - selection by removing the family's other entries from matplotlib's font list;
   - the face check by the PDF's `/BaseFont` names;
   - the tests' routes.

## R5 What the next task will assume

- Fig. networks' faces are fixed by `inputs/fonts.json`. A missing or different pinned file, or any other embedded face
  in any figure, stops the build.
- `manuscript/generated/` is `5b0cc55`'s, byte for byte.
- `tests/test_m4_round5.py` ties Tab. results' cells to their headers, `numbers_check.json` to `sources.json`, and each
  figure PDF's faces to `fonts.json`.

## R5 Push command (not run)

```
git push origin task/m4-figures-tables
```

# Round 6 (2026-12-19): documentation only, after the second `/review`

**Date:** 2026-12-19 · **Mode:** Claude Code · **Contracts:** v1 · **Rulings:** "RULINGS ON THE STOP AT w
(2026-12-19)", from the experiments master, accepted by the author and the paper master · **Plan:**
`docs/plans/m4_figures_tables.md`, section "Round 6".

**Status:** round 6 is commit y, documentation only: no code, test or generated file changed. The merge record (commit
x) follows it. The author pushed u–w; the session pushed, tagged and merged nothing. The sections above stay as
recorded; where round 6 changes a fact, this section holds.

## R6 The second review (2026-12-19, at `68a848e`)

- **Reviewer:** the contract-reviewer subagent, through `/review`, model `claude-opus-5-5`. Its findings file,
  `/home/filip/m4-review/round5/FINDINGS.md` (43,503 bytes, sha256
  `96d2d94f1b552445726afdad52d932cfe894e4b15534969fd59632c3c317290e`, 24 of 24 items ticked), passes the English gate.
- **Verdict: PASS-WITH-NOTES,** with no blocking finding.
- **The first review's blocking finding is resolved on this machine.** The reviewer rebuilt everything in copies:
  - the README's exact form;
  - six fresh font caches (hash seeds 0, 3, 7, 42, 4294967295 and a random one);
  - a crafted cache with three fake Latin Modern entries first;
  - a copy of the old scratchpad cache.

  All gave 63 of 63 files identical, the committed faces and subset tags, and 25.873 in = 2.875 pages. Putting back
  the old family-name selection stops the build, and so does one changed hex digit of a sha256 in `fonts.json`.
- **Its own test run:** `66 passed in 15.78s` in the worktree, none skipped. It found the font test and M1's and M2's
  tests load-bearing, and no round-5 test theatre.
- **The non-blocking findings**, each by its first line as the reviewer wrote it, and what round 6 did:

| # | First line | Round 6 |
|---|---|---|
| 1 | The README's figure command stops when matplotlib's default font cache is stale, which is the case on the author's machine. | **Done in documentation (y).** The README's figure command sets `MPLCONFIGDIR` to a new empty folder, and the README says why and how to read the stop. |
| 2 | Round 5's correction "a choice, not a need" (README :68-69, plan R5.7) does not hold for the bytes. | **Done in documentation (y).** The README states the facts, the plan's R6.2 corrects R5.7, and `figure_environment.txt` records venv-m4's package set. The merge record's Decisions-Log row says it in point (1), as ruling 2d words it. |
| 3 | README :81-82 overstates byte identity. | **Done in documentation (y).** The README lists the five conditions on the author's machine, and says that elsewhere the bytes may differ. |
| 4 | The face check runs after the files are written (`m4_figures.py:90-93`). | **Recorded.** The README now says that a stopped build leaves its files in `--out`, and that a check builds into a new folder. The code stays. |
| 5 | The font test reads the PDFs with the same `/BaseFont` regex as the code (`tests/test_m4_round5.py:45-46` = `m4_figures.py:55-56`), so it is not an independent parser. | Recorded only. |
| 6 | Limits of the M2 test (:137-162). | Recorded only. |
| 7 | Small documentation items: | **Partly done.** README :119-121 is corrected in y: `heights.json` does not record the font checks. The plan's R5.8 file list and the packet's `git diff --stat` are recorded only. |

- **The session's confirmation, at w.** It read files only, plus one build into a new temporary folder.
  - **Finding 1:** `~/.cache/matplotlib/fontlist-v3.11.0.json` is dated 2026-06-24 and has 70 entries, none of them
    Liberation Sans. `fonts-liberation` 2.1.5 was installed on 2026-12-17 at 14:42.
  - **Finding 2:** the figure step, run with the project's `.venv` into `/tmp/claude-1000/m4x-venvcheck.HjUukM`, exits
    0 with the same faces, subset tags and measurement (2.875 pages). But 3 of the 63 files differ:

    | File | `.venv` | Committed |
    |---|---|---|
    | `fig_overview.pdf` | 31,509 bytes | 32,654 bytes |
    | `fig_context.pdf` | 29,149 bytes | 30,230 bytes |
    | `measure/main.pdf` | 308,127 bytes | 310,355 bytes |
- **The session's recommendation at w: fix first.** Findings 1 and 2 showed round 5's corrections to be wrong or
  incomplete, and the merge record would have repeated "a choice" in the Decisions Log. The session stopped and made no
  merge record.

## R6 The rulings of 2026-12-19

The experiments master ruled on the stop at w, and the author and the paper master accepted the rulings:
1. **Fix now, in documentation only:** one docs commit y on w, before the merge record x. No code, test or generated
   file changes, and there is no third `/review`; x records this.
2. **The two environments (finding 2).**
   - A new `manuscript/figure_environment.txt` records the figure environment on the author's machine.
   - The README's sentence on "a choice, not a need" gives way to the facts.
   - The plan gets a round-6 section that corrects R5.7, which stays as written.
   - Point (1) of the Decisions-Log row is worded as the rulings give it.
3. **The stale font cache (finding 1).**
   - The README's figure command sets `MPLCONFIGDIR` to a new empty directory, and the README says why and how to read
     the stop.
   - The README also says that a stopped build leaves its files in `--out`, whose default is `manuscript/generated`, so
     a check builds into a new directory.
   - The code and its stop message stay, and `~/.cache/matplotlib` is not touched.
4. **The conditions for byte identity (finding 3).** The README lists all five, as the conditions on the author's
   machine, and says that elsewhere the build still checks the faces and no number depends on them, but the bytes may
   differ. README :119-121 say that the font checks are not recorded in `heights.json` (finding 7).
5. **Findings 4–7** are otherwise recorded only, here and in the review file.
6. **Proof for y:** the README's new figure command, exactly as written, once into a new directory, and the same
   command with `MPLCONFIGDIR` at a copy of the author's stale cache.
7. **Commit y** touches only the README, `figure_environment.txt`, the plan and this packet, and passes the gates.
   At y, the M4 tests pass twice, the suite collects 5,133, and the diff against `8fd7bb1` lists only additions.
8. **Then the merge,** as the round-5 brief's steps 7–10:
   - x builds on y, and the packet's merge section and the Decisions-Log row also name round 6;
   - both reports and both findings files are filed verbatim;
   - CI is expected at 5,133 collected, 4,622 passed and 511 skipped.
9. **Part 2** is unchanged.

## R6 First checks

- **After the fetch** (`git -c gc.auto=0 -c maintenance.auto=false fetch origin`, exit 0):
  - HEAD = `origin/task/m4-figures-tables` = `68a848e`: the author had pushed u–w;
  - `origin/main` = `8fd7bb1`;
  - the tracked tree was clean (the only untracked entries were the sandbox's placeholders);
  - `core.hooksPath` = `/home/filip/rltraffic/githooks`.
- **CI of `68a848e`:** run `50538415977` (#624) was in progress when this section was written: both suite-and-guards
  legs were running. The rulings did not ask for it, and the merge section records how it ended.

## R6 What y changed

- **`manuscript/figure_environment.txt` (new).** It holds the figure environment on the author's machine, read on
  2026-12-19:

  | What | As read |
  |---|---|
  | Python | `/home/filip/venv-m4/bin/python`, `3.12.13 (main, May  6 2026, 18:46:41) [GCC 15.2.0]` |
  | venv-m4's 12 packages | contourpy 1.4.0, cycler 0.12.1, fonttools 4.69.1, kiwisolver 1.5.1, matplotlib 3.11.0, numpy 2.5.1, packaging 26.4, pillow 13.0.0, pip 25.0.1, pyparsing 3.3.4, python-dateutil 4.0.0, tzdata 2026.6 |
  | How they were read | `importlib.metadata`; `pip freeze --all`, with the index off, lists the same 12 |
  | pdfTeX | `pdfTeX 3.141592653-2.6-1.40.28 (TeX Live 2025/Debian)`, kpathsea version 6.4.1 |
  | poppler | `pdftoppm version 26.01.0` |
  | Pointers | `generated/measure/heights.json` for the TMLR commit and the `.sty`'s sha256; `inputs/fonts.json` for the Latin Modern files |
  | Liberation Sans | `fonts-liberation 1:2.1.5-3build1`; `LiberationSans-Regular.ttf` (sha256 `075e71be…28d8`) at weight 400 and `LiberationSans-Bold.ttf` (sha256 `b72c65e5…4bf3`) at weight 700, as matplotlib resolves them with a fresh cache; recorded only |

  - **For comparison,** the project's `.venv` has: contourpy 1.3.3, cycler 0.12.1, fonttools 4.63.0, kiwisolver 1.5.0,
    matplotlib 3.11.0, numpy 2.5.1, packaging 26.2, pillow 12.3.0, pyparsing 3.3.2 and python-dateutil 2.9.0.post0.
    These are the versions `requirements-frozen.txt` pins. Its pip is 26.1.2, and it has no tzdata.
  - **So the environments differ** in fontTools, Pillow, contourpy, kiwisolver, pyparsing, packaging and
    python-dateutil (and pip and tzdata).
- **`manuscript/README.md`:**
  - **A note on round 6**, and a layout row for `figure_environment.txt`.
  - **The command block.** All three commands now write into a new folder, `OUT="$(mktemp -d)"`, through `--out "$OUT"`
    and `--generated "$OUT"`, and the block ends with `diff -r manuscript/generated "$OUT"`. The figure command reads:
    ```bash
    MPLCONFIGDIR="$(mktemp -d)" \
    TMLR_STYLE_DIR=/home/filip/tmlr-style-file \
    /home/filip/venv-m4/bin/python \
        manuscript/objects/make_objects.py --figures-only --measure --out "$OUT"
    ```
    The paths are now the author's, where they were placeholders before, so that the block runs as written.
  - **The two environments** (in place of "a choice, not a need"): "The project's `.venv` also has matplotlib 3.11.0.
    Drawn there, `fig_overview.pdf`, `fig_context.pdf` and `measure/main.pdf` come out with other bytes, while the
    faces, the PNGs, the previews and `heights.json` stay the same. The two environments differ in fontTools (4.63.0 in
    the `.venv`, 4.69.1 in venv-m4), which matplotlib uses to subset the PDFs' Type 42 fonts, and also in Pillow,
    contourpy, kiwisolver, pyparsing, packaging and python-dateutil (the `.venv` has the versions
    `requirements-frozen.txt` pins). So the figure step runs in venv-m4, whose package set `figure_environment.txt`
    records (round 6)."
  - **The output folder:** "A build that stops leaves the files it has already written in its output folder: each
    figure's PNG and PDF are written before its faces are checked. So a check builds into a new folder given with
    `--out`, as above, never into `manuscript/generated`."
  - **matplotlib's font cache:** why the figure step gets a new, empty `MPLCONFIGDIR`, the author's stale cache (dated
    2026-06-24; `fonts-liberation` installed on 2026-12-17), the `findfont` warnings, the stop message verbatim, and how
    to read it.
  - **The conditions:** "The figures, the previews and the measurement come out byte for byte under these conditions,
    all of them those of the author's machine", namely:
    - the pinned Latin Modern files (`fonts.json`);
    - Liberation Sans 2.1.5, known to matplotlib's font cache;
    - venv-m4's package set and pdfTeX and poppler (`figure_environment.txt`);
    - the TMLR commit and the `.sty` (`heights.json`).

    Then: "On another machine the build still checks the faces, and no number depends on any of these conditions, but
    the bytes may differ."
  - **The tests' paragraph:** "The font checks also run at build time, but `heights.json` does not record them;
    `test_m4_round5.py` reads the faces from the committed PDFs instead."
- **The plan:** the round-6 section, whose R6.2 corrects R5.7.
- **This packet:** this section.

## R6 The proof

Both runs used the proof folder `/tmp/claude-1000/m4r6-proof.pXkVxm`. In it, `clone/` is a shallow clone of the branch
at `68a848e` (w), whose code y does not change. A clone has no `.venv`, so `clone/.venv` links to
`/home/filip/rltraffic/.venv`. The README's command block was taken from the edited README by a script, not retyped:
`readme_block.sh`, sha256 `3403b20fcbdaa7246a692d9fc95e0c55b6c09ca124d6c43811e2b70bf965f653`. It ran from the clone's
root with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, and `TMPDIR` pointed into the run's own folder.

**Run 1: the block, exactly as written** (2026-12-19 22:04:54 +0100, 24.3 s, exit 0).
- **The figure step's font cache.** Its `MPLCONFIGDIR` (`tmp1/tmp.5j8o65oFx0`) started empty, and matplotlib wrote a
  new `fontlist-v3.11.0.json` there.
- **The output, from the block's own lines:**
  - 39 text outputs;
  - the font line `Fig. networks draws with .../lmroman6-regular.otf, .../lmroman5-bold.otf (sha256 checked)`;
  - every street label 0.0249 in from the frame;
  - `measurement: 25.873 in = 2.875 pages of 9.0 in`;
  - the number check: 318 agree, 0 disagree, 792 not stated, 0 unclassified, 0 transcription problems.
- **The block's last line** (`diff -r manuscript/generated "$OUT"`) printed nothing and exited 0.
- **An independent check,** against the 63 files of `git archive 68a848e manuscript/generated`: 63 of 63 identical by
  sha256, none missing, none extra.
- **The faces (`pdffonts`),** the committed faces with the committed subset tags:
  - Fig. overview: `QJEEGS+LiberationSans-Bold`, `DTGJUZ+LiberationSans`;
  - Fig. networks: `HJAZCM+LMRoman5-Bold`, `BCAIXT+LMRoman6-Regular` (Type 3);
  - Fig. context: `EWYIJX+LiberationSans-Bold`, `FREYKW+LiberationSans`.

**Run 2: the same figure command with the author's stale cache** (22:05:45, 9.1 s).
- **The cache copy.** The author's cache, `~/.cache/matplotlib/fontlist-v3.11.0.json` (35,569 bytes, modified
  2026-06-24 12:46:43 +0200, sha256 `fb48d83be106b2077ea4c69e79163bb686b0ef5d670fef1149450d7a8a9ea44d`), was copied
  into the new folder `run2/mplcfg`. The copy has version 3.11.0 and 70 entries: no Liberation Sans, 6 of DejaVu Sans.
- **The script** was the same block, with one change and one cut:
  - `MPLCONFIGDIR="$(mktemp -d)"` was replaced by `MPLCONFIGDIR="/tmp/claude-1000/m4r6-proof.pXkVxm/run2/mplcfg"`;
  - the block was cut after the figure command, because the number check and the diff have nothing to check after a
    stop.
- **The run:**
  - the data step wrote its 39 files;
  - matplotlib then warned 254 times `findfont: Font family 'Liberation Sans' not found.`;
  - the figure step stopped with exit 1, at the first figure, with the README's message:
    ```
    fig_overview: the PDF embeds the faces ['DejaVuSans', 'DejaVuSans-Bold'], but inputs/fonts.json lists ['LiberationSans', 'LiberationSans-Bold']; the build stops (round 5, A.3c)
    ```
- **What the stop left behind.** The output folder holds 41 files: the 39 text outputs, plus `figures/fig_overview.png`
  and `figures/fig_overview.pdf`. That PDF embeds `GIQACZ+DejaVuSans-Bold`, `CSWEVR+DejaVuSans-Bold`,
  `DTGJUZ+DejaVuSans` and `CXEJLU+DejaVuSans`, as finding 4 and the README say.
- **Afterwards:** the copy's sha256 is unchanged. The original's sha256, size and modification time are unchanged too;
  it was read only, to make the copy.

Both runs gave what the rulings expected. Since y changes no code, the seven runs of A.5 were not repeated.

## R6 Commit y

| | Hash | Subject (start) | Files |
|---|---|---|---|
| y | (this commit) | M4 round 6, y (docs): documentation only, after the second /review | 4: `manuscript/README.md`, `manuscript/figure_environment.txt` (new), `docs/plans/m4_figures_tables.md`, this file |

- **Commit hygiene.** y is staged by name and made with `git -c gc.auto=0 -c maintenance.auto=false commit`. It
  carries no `Co-Authored-By` or `Claude-Session` line; R5 "Commits" records once that the harness asks for one.
- **Its gates** (the English gate, the frozen-files guard and the inventory check; no test file changes, so the
  hygiene script has nothing to check) run before the commit. The checks at y run after it:
  - the M4 tests twice;
  - the collected count;
  - the diff against `8fd7bb1`.

  The merge section records both.
- **Expected CI at y** (an expectation, not a CI run): y changes no test, so the counts are round 5's. That is 5,133
  collected, 4,622 passed and 511 skipped, skip ceiling "511 (0 to spare)".

## R6 Deviations from the rulings

1. **The README names two more packages.** The ruling listed Pillow, contourpy, kiwisolver and pyparsing beside
   fontTools. packaging (26.2 against 26.4) and python-dateutil (2.9.0.post0 against 4.0.0), both matplotlib
   dependencies, differ too, so the README names them as well.
2. **`figure_environment.txt` holds more than the ruling listed.** It also records the Liberation Sans package and the
   two files matplotlib resolves, with their sha256, marked as recorded only.
3. **The whole command block changed, not only the figure command.** All three commands write into a new folder and
   the block ends with a `diff -r`. Its paths are the author's, not placeholders, so that it runs exactly as written.
4. **The README mentions matplotlib's `findfont` warnings** as a sign of the stop. They were seen in run 2.
5. **Where the proof ran.** It ran in a fresh clone of w with a `.venv` link, because the worktree has no `.venv`. It
   ran before y was committed, because this section, which records it, is part of y. The plan's round-6 section was
   written after the proof, and the plan says so.
6. **CI of w was read** (`gh run view`, read only) though the rulings did not ask for it.

## R6 AI-assistance record

1. **Tool and version:** Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-19.
2. **Authorship per file:** AI-authored:
   - `manuscript/figure_environment.txt`, its values read from the machine;
   - this round's changes to `manuscript/README.md`;
   - the plan's round-6 section;
   - this section.

   No code, test or generated file changed.
3. **Human verification performed:** none by a person yet.
   - The second `/review` (an AI subagent) raised findings 1–3, and the session confirmed findings 1 and 2 itself.
   - The session ran the two proof runs, the gates and the checks at y.
   - The paper master's check of the figures' bytes and faces follows, before `main` moves.
4. **Who made the decisions:** the rulings of 2026-12-19, by the experiments master (an AI chat), which the author and
   the paper master accepted. They decided:
   - documentation only;
   - the README's content (rulings 2b, 3 and 4);
   - `figure_environment.txt`;
   - the Decisions-Log wording (2d);
   - no third review.

   The session made only the choices this section lists as deviations.

## R6 What the next task will assume

- The README's command block builds into a new folder, with a font cache built afresh, and ends with a `diff -r`
  against `manuscript/generated`. On the author's machine it gives every committed file byte for byte.
- `manuscript/figure_environment.txt` records the figure environment those bytes came from.
- `manuscript/generated/` is still `5b0cc55`'s, byte for byte.

# The merge (2026-12-19)

**Date:** 2026-12-19 · **Mode:** Claude Code · **Brief:** "PAPER MODULE 4: ROUND 5 AND THE MERGE STEP, IN ONE SESSION",
its merge part, with the "RULINGS ON THE STOP AT w (2026-12-19)"; after rounds 5 and 6 (the sections above).

**Status:** this commit is the one `main` fast-forwards to, once CI is green here and the paper master has checked the
figures. The author fast-forwards `main`; the session pushed, tagged and merged nothing.

## Merge: the first attempt

- **CI of `5b0cc55`:** run `50505526641` (#623), a success on all three jobs: suite-and-guards on ubuntu-22.04 and on
  ubuntu-24.04, and libc-matrix. Both legs reported `OK pytest-gate: passed=4619 skipped=511 failed=0 errors=0, skip
  ceiling 511 (0 to spare)`. The previous session read it on 2026-12-19; this session did not read it again, as the
  brief says.
- **The first `/review`, at `5b0cc55`: VERDICT: FAIL,** with one blocking finding. Fig. networks' typeface came from
  the order of matplotlib's font cache, not from the code (R5 "The first review"). The previous session stopped there
  and made no commit.
- **The decision of 2026-12-19:** the author and the paper master chose variant A, round 5 and the merge in one session
  (R5 "The decisions of 2026-12-19"). Round 5 is commits u `bb0a178`, v `077ced1` and w `68a848e`.

## Merge: the second `/review`, at `68a848e`

- **Reviewer:** the `contract-reviewer` subagent, through `/review`, model `claude-opus-5-5`, with a fresh context. Its
  findings file, `/home/filip/m4-review/round5/FINDINGS.md`, is filed verbatim as
  `docs/reviews/M4_FIGURES_TABLES/review_2_FINDINGS.md`.
- **Verdict: PASS-WITH-NOTES,** with 0 blocking and 7 non-blocking findings. It names four tests load-bearing (round
  5's three new tests and its changed test) and no round-5 test theatre; the first review's lists stand as recorded.
- **The review file:** `docs/reviews/M4_FIGURES_TABLES.md`, with both reports verbatim and both findings files beside
  it.
- **The session's recommendation:** "fix first" at `68a848e`, because findings 1 and 2, which the session confirmed,
  showed round 5's corrections to be wrong or incomplete; "merge" after round 6.
- **The non-blocking findings,** each by its first line:
  1. The README's figure command stops when matplotlib's default font cache is stale, which is the case on the
     author's machine.
  2. Round 5's correction "a choice, not a need" (README :68-69, plan R5.7) does not hold for the bytes.
  3. README :81-82 overstates byte identity.
  4. The face check runs after the files are written (`m4_figures.py:90-93`).
  5. The font test reads the PDFs with the same `/BaseFont` regex as the code (`tests/test_m4_round5.py:45-46` =
     `m4_figures.py:55-56`), so it is not an independent parser.
  6. Limits of the M2 test (:137-162).
  7. Small documentation items:

  This step fixes none of them. Round 6 carried out findings 1–3 in documentation, by the rulings; findings 4–7 are
  recorded (R6 "The second review").

## Merge: round 6

- **Commit y,** `f6d5317018da9ce151ada052d8907878df1916e4`, documentation only, was made after the second review, by
  the rulings of 2026-12-19; there was no third review. Its four files: `manuscript/README.md`,
  `manuscript/figure_environment.txt` (new), the plan and this packet. The section "Round 6" above records what it
  changed and its proof.
- **The gates at y,** before the commit:
  - the English gate (`LC_ALL=C.UTF-8`) on its four files: exit 0;
  - the frozen-files guard: exit 0;
  - `python -m offline.evidence_inventory check`: 0 problems;
  - no test file changed, so `check_test_hygiene.sh` had nothing to check.
- **The checks at y:**
  - `tests/test_m4_*.py` in the worktree: `66 passed in 15.95s`, none skipped;
  - the same in a shallow clone of y (one commit, `/tmp/claude-1000/m4r6-aty.R4EUGg`), with `RLTRAFFIC_PAPER_DIR`,
    `RLTRAFFIC_OUTPUT_ROOT` and the corpus variables unset: `66 passed in 16.33s`, none skipped;
  - the whole suite, collection only: `5133 tests collected in 12.00s`;
  - `git diff --name-status 8fd7bb1..HEAD`: 89 additions (81 under `manuscript/`, 6 test files, the plan and the
    packet) and nothing else, in 24 commits on `8fd7bb1`.
- **CI of `68a848e` (w),** which the author pushed: run `50538415977` (#624), was still in progress when this commit was
  made: both suite-and-guards legs had been running since 20:53 UTC. The rulings did not ask for it, and the session's
  report gives how it ended.

## Merge: gate R4 and the author's decisions

`paper/REVIEWS.md` is a document of the paper project, not a file on this machine. The brief gives its facts, and this
section restates them.
- **Gate R4 is closed:** on 2026-12-18, at `d584363`. Its reviewer was a fresh Claude session, read only. Tests R4.1,
  R4.2 and R4.3 passed; the reviewer made six minor remarks, none of them blocking.
- **The author's decisions after the gate,** carried out in round 4 (`0855c67` to `5b0cc55`):
  - **Remark 1:** the bold rule stays (the author's rule of 2026-12-01, register row 23, decision 12). Tab. results'
    sentence says what the rule checks, "the fastest simpler method", and "hardly" replaces "barely".
  - **Remark 2:** the register's word "not computed" stays, and the cell gains "reported in Tab. N" (A20(e)).
  - **Remark 3:** accepted. The trend's weights are elements, and the axis names its quantity.
  - **Remark 6:** "Xueyuan Rd" is inside the map's frame. The "(Tab. ??)" in Tab. results' caption resolves when the
    paper is assembled (paper module 10).
  - **Remarks 4 and 5:** no change now; they belong to paper modules 5 and 6.
- **After the gate's reviewer read round 4's report (2026-12-19):**
  - the two `pdflatex` passes and "clearly slower" were done in commits q–t;
  - pinning the font files had been deferred to "before the figures' final versions", and the decision of 2026-12-19
    moved it into round 5.
- **"Xueyuan Rd" stays where round 4 put it** (the author, 2026-12-19).

## Merge: round 4's open questions, answered

1. **The register's prose as anchors of the weights: no.** The paper master and gate R4's reviewer answered on
   2026-12-19 that the weights are compared directly with their record and a test holds them, so they stay third
   class.
2. **"Xueyuan Rd" above crossing 4: it stays** (the author, 2026-12-19).

The third question, the two `pdflatex` passes, was answered earlier, by round 4's revised brief (R4's fixes).

## Merge: the tools

As in the Decisions-Log row of 2026-12-19 (`docs/PROJECT_PLAN.md` section 8), agreed by the author on 2026-12-17:
1. **matplotlib.** matplotlib 3.11.0 is already pinned, by the optional `viz` extra in `pyproject.toml` and in
   `requirements-frozen.txt` (`7aee68f`), and module 4 changes neither file. The figure layer runs in a separate
   environment, `/home/filip/venv-m4`, whose package set `manuscript/figure_environment.txt` records. The project's
   `.venv` also has matplotlib 3.11.0, but with its other packages (fontTools among them) two figure PDFs and the
   measurement come out with different bytes, so the separate environment is needed for byte identity.
2. **`pdflatex`, `pdftoppm` and the TMLR style file** make the previews, the measurement and the images.
   - The style is read from `TMLR_STYLE_DIR` and never copied into the repository.
   - Its commit and the `.sty`'s sha256 are recorded in `manuscript/generated/measure/heights.json`.
   - For now the style serves only to measure.
3. **Two passes.** `pdflatex` runs twice on the measurement document and on each preview, so that references inside a
   document resolve. This holds since round 4's revised brief of 2026-12-19.
4. **torch.** The data layer (`make_objects.py --data-only`) imports `offline/final_statistic.py` and, through it,
   torch, which is already a dependency. So it runs with the project's `.venv`.
5. **The fonts.** Fig. networks draws its text with two Latin Modern files pinned by file: `lmroman6-regular` and
   `lmroman5-bold` from the TeX tree, with their sha256 in `manuscript/inputs/fonts.json`. The build stops if a pinned
   file is missing or differs, or if a figure's PDF embeds any face other than its listed ones. The final typeface
   comes with the TMLR font decision.
6. **CI** reads none of these tools. The tests read only committed files and none skips. One test reads the faces
   embedded in the committed figure PDFs from their bytes.

## Merge: out of scope, recorded

- **Dependabot's alerts on `main`** (85, shown by GitHub at the push of `5b0cc55`). They concern pinned dependencies,
  not this branch. Handle them separately, at the latest at the code release (paper module 12).
- **The final typeface,** which comes with the TMLR font decision.

## Merge: commit x, its gates and tests

| | Hash | Subject (start) | Files |
|---|---|---|---|
| x | (this commit) | M4 merge, x (docs): the merge record | 5: `docs/reviews/M4_FIGURES_TABLES.md` (new), `docs/reviews/M4_FIGURES_TABLES/review_1_FINDINGS.md` (new), `docs/reviews/M4_FIGURES_TABLES/review_2_FINDINGS.md` (new), this file, `docs/PROJECT_PLAN.md` |

- **`docs/PROJECT_PLAN.md`:**
  - the version line reads 3.58, last updated 2026-12-19;
  - section 6 gains the ticked item M4_FIGURES_TABLES under Phase P10, directly after EVIDENCE_INVENTORY;
  - section 8 gains the row of 2026-12-19 at the top.
- **The review file and the findings files.** Both reports are copied from the subagent's own text, and both findings
  files byte for byte from their folders, and each copy was compared with its source.
- **Commit hygiene.** x is staged by name and made with `git -c gc.auto=0 -c maintenance.auto=false commit`. It
  carries no `Co-Authored-By` or `Claude-Session` line; R5 "Commits" records once that the harness asks for one.

**The gates before this commit,** on its five files:
- the English gate (`LC_ALL=C.UTF-8`): exit 0, the two findings files included;
- the frozen-files guard: exit 0;
- `python -m offline.evidence_inventory check`: 0 problems;
- the test files that read `docs/returns/` at run time, found by grep under `tests/` (none reads `docs/PROJECT_PLAN.md`
  or `docs/reviews/`), run with `RLTRAFFIC_OUTPUT_ROOT` unset as at w:
  - `test_compute_table.py`, `test_tier_statements.py` and `test_p8_4b_remeasure_result.py`:
    `268 passed, 42 skipped in 43.52s`, the same counts as at `5b0cc55` and at w;
  - `test_p8_4b_remeasure.py`: `46 passed in 2.16s`;
- the three unchanged test files (`test_packaging.py`, `test_outside_reader_docs.py` and `test_evidence_inventory.py`,
  which also reads packets): `138 passed in 98.02s`, none skipped. The sandbox again refused `pip wheel`'s calls to
  pypi.org in `test_packaging.py`, as in earlier rounds, and the tests passed.

No test file changes in x, so the hygiene script has nothing to check.

**Expected CI counts here** (an expectation, not a CI run). Neither y nor x changes a test, so the counts are round
5's: 5,133 collected, 4,622 passed and 511 skipped, skip ceiling "511 (0 to spare)".

The checks at x run after this commit, and the session's report holds their results:
- `tests/test_m4_*.py` in the worktree and in a shallow clone of x;
- the collected count;
- the two diff checks;
- the messages of this session's commits.

## Merge: AI-assistance record

1. **Tool and version:** Claude Code, model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-19. Both reviews were run by
   the `contract-reviewer` subagent, model `claude-opus-5-5`.
2. **Authorship per file:**
   - The two review reports and the two findings files were written by the `contract-reviewer` subagent and are filed
     verbatim: the reports in `docs/reviews/M4_FIGURES_TABLES.md`, the findings files in
     `docs/reviews/M4_FIGURES_TABLES/`.
   - Everything else in this commit was written by the session (Claude Code):
     - the review file's heading, paragraph, note, recommendation and summaries of the two reviews;
     - this section;
     - the version line, the section-6 item and the Decisions-Log row in `docs/PROJECT_PLAN.md`.
3. **Human verification performed:**
   - **The author's decisions of 2026-12-19:** variant A, the pinned pair, and "Xueyuan Rd" staying where it is. The
     author and the paper master also accepted the rulings on the stop at w, which made round 6.
   - **The paper master (an AI chat)** verified round 4 on GitHub on 2026-12-19.
   - **The experiments master (an AI chat)** checked `5b0cc55` on GitHub on 2026-12-19, in its own environment:
     - 86 files, all new and in the allowed places; round 4's 8 commits linear, with no trailer;
     - the data layer regenerated 39 of 39 text files byte for byte;
     - `check_numbers.py` with its own copy of the register: 318 agree, 0 disagree, 792 not stated, 0 transcription
       problems, and `numbers_check.json` identical;
     - 63 M4 tests passed in a fresh shallow clone, with the paper, output and corpus variables unset, and 138 passed
       in the three unchanged test files;
     - the data layer and both test runs used a stand-in for torch that only lets the import succeed, so torch
       computed nothing;
     - `check` gave "0 problems".
   - **The experiments master (an AI chat) also rebuilt Fig. networks with fresh font caches.**
     - With 6 hash seeds it got 6 different pairs of faces, none of them the committed pair.
     - With only `lmroman6-regular` and `lmroman5-bold` left among the Latin Modern faces, it got the committed pair
       with 3 of 3 seeds, at the same size and with identical bytes between the seeds.
     - It ran matplotlib 3.11.2, so it made no comparison with the committed bytes.
4. **Who made the decisions:**
   - the paper master's merge request and the decisions of 2026-12-19, which the author accepted;
   - the rulings of 2026-12-19 on the stop at w, the experiments master's (an AI chat), which the author and the paper
     master accepted;
   - the author's decisions after gate R4;
   - the tools, agreed by the author on 2026-12-17 (the paper master's answer 4 of that day);
   - the merge procedure, the experiments master's (an AI chat).

## Merge: what the next task will assume

- **`main` at this commit,** after the author's fast-forward.
- **The records of this merge** go into the next repository task's packet, as for the earlier merges: CI here, the
  paper master's check, the fast-forward, and CI on `main`.

## Merge: push command (not run)

```
git push origin task/m4-figures-tables
```
