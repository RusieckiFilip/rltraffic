# M4 — figures and tables: drafts of the seven main-text objects (plan)

**Task:** paper module 4, the brief "PAPER MODULE 4: FIGURES AND TABLES, DRAFTS OF THE SEVEN OBJECTS" (2026-12-17).
**Branch:** `task/m4-figures-tables`, from `main` at `8fd7bb12df5445a0137942cc1d1dbcc246b96e6f`.
**Status of this file:** the plan, committed before any code (the brief's "How"). Nothing in it is a result.

## 0. What the session reads, and what it may not do

- **The register** `LOGIC_M2_v2.26.md` (sha256 `06f05ad1…6ac68c` in full in the packet; line 5 begins
  "**Version 2.26"), the source of truth for every number. `LOGIC_M2.md` beside it is version 2.21 and is not used.
- **The skeleton** `LOGIC_M3_v3.17.md` (version 3.17): the Evidence column of 4.0–4.4e (the macros of
  `numbers.tex`), the Terms, the limits under 3.2, the page budget 3.1, the objects table and the notes for module 4.
  Where the skeleton and the brief differ, the brief holds; every difference is in section 8.
- **The mockups** (`rysunki_kod_2026-12-17.md`, `rysunki_kod_schemat_2026-12-17.md`,
  `rysunki_kod_szkice_2026-12-17.md`) are the model for the look only. No number is copied from them.
- **The map extract** `hz4x4_osm_compact.txt` (sha256 `c2b67d3e…48d6`, 30,994 bytes, no final newline) is copied
  byte for byte into `manuscript/inputs/osm/`.
- All are read through `RLTRAFFIC_PAPER_DIR`; nothing is written under `paper/` or `output/`.
- **Records:** only committed files at `8fd7bb1` — `docs/data/*.json`, `docs/inventory/register_check.json`, the
  scenario files, and `PREREGISTRATION.md` (by amendment, with the quoted text found by content, never by line
  number: CLAUDE.md section 2 forbids line pins, and the brief's "at a quoted line" is met by quoting the line).
- **New files only.** No existing file changes, `docs/PROJECT_PLAN.md` included; nothing under `offline/`,
  `docs/data/`, `docs/inventory/`; `pyproject.toml` and `requirements-frozen.txt` unchanged.

## 1. Objects, rows, records, form, place

Values in tables are "level + final point" of `p8_1_final_statistic.json` part 1 (`working.controller_level +
final.point`) unless said otherwise. "Final" = the hierarchical bootstrap over seeds and flows (and on the MAPPO
datasets over the five MAPPO policies); "registered rule" = five trained models fixed, only traffic varies.

| Object | Register rows | Records and keys | Form | Place |
|---|---|---|---|---|
| Fig. overview | 4.0's design facts (no register row states them) | number of behaviour-policy kinds and of datasets: `p8_1_final_statistic.json` part 1 qids + part 3 `p3.overlap.*` (14 = 13 + the mixed dataset); 200 episodes: `p4_6_declaration.json` `tiers.*.training_streams`, `p9_1_random_fresh.json` `declarations.*`, `p5_2_declaration_*.json`, `p9_3_declaration.json` `tiers.*.episode_count`, `p9_1_mixture.json` `declaration.design_facts.pool`; one hour: `p4_6_declaration.json` `env_settings` (`max_steps` × `delta_time` = 3,600 s); 500 and 1,000 MAPPO episodes: `PREREGISTRATION.md` A3 (quoted); 100 flows: `p8_1` `method.draws`; 1/16/16 intersections: the three scenario roadnet files | as mockup v10 without "DRAFT mockup" | intro, 0.4 page, 6.75 in (wider than the text width: reported) |
| Fig. networks | M09 facts; marker for Hangzhou 4×4 (row 23's network) | `scenarios/hangzhou_1x1_bc-tyc_18041610_1h/roadnet.json`, `flow.json`; `scenarios/hangzhou_4x4_gudang_18041610_1h/roadnet_4X4.json` and its base flow file; `p9_3_declaration.json` `paper_sentence`; the OSM extract; positions and street names transcribed from `r6_hz_map.py` | as mockup v3: map beside simulator grid, single intersection and its 8 phases, selected phase by colour only, full ODbL attribution line | methods M09, 0.55 page |
| Tab. status | status table of the register (H1–H4, DataLight's hypothesis); row 22 (the budget test) | `manuscript/inputs/status_table.json`, a transcription checked against the register | plain table in the style of Tab. results | 4.0, 0.35 page |
| Tab. results | 1–5, 7, 12, 13, 20, 26, 31; Hangzhou also 23, 18 | `p8_1` part 1 (both clocks on Hangzhou 4×4); leader separation: `p8_1` parts 4 and 5, `register_check.json` `grid4x4.*.dt_minus_best_matched` | as mockup v7 (`\one`, `\pair`, `@{}lccccc@{}`, `\footnotesize`, `\tabcolsep` 4.2 pt) | 4.1–4.2, 0.45 page |
| Fig. context | 8 | `p8_1` `p4.row8.trend.creation`, `p4.row8.k1_minus_k20.creation` (sign reversed: K = 20 − K = 1); `p5_3c_context_sweep.json` `per_draw_means.mappo1000_k{K}_b64.att_engine` (mean of 100 values, allowed reduction 1) and `confirmatory` (the registered test, K = 2 vs K = 20) | forest plot as draft v1 | 4.3, 0.25 page |
| Tab. spatial attention | 16 | `p8_1` part 3 `p3.dt_spatial.grid4x4.*.creation`, part 1 (Grid 4×4 levels and DT), part 4 `p4.row16.dt_spatial_minus_dt.creation`; `p5_2_statements.json` cells `p5_1:dt_spatial@grid4x4_mappo1000`, `p5_1:dt_nomix@grid4x4_mappo1000` (`per_seed_means`, SD with ddof 1: allowed reduction 2) | as draft v2 | 4.3b, 0.2 page |
| Tab. transfer | 9, 10, 14, 15, 30 | registered pair: `p8_1` `p4.row9.best_tier.*`, `p4.row10.grid4x4.*` (final), `register_check.json` `transfer_sumo_seconds` (over the draws), `p7_3b_anchor.json` `rho.by_subject_arm[0]` (the DT trained in SUMO); per-lane pair: `p9_2_sumo_anchors.json` `pairs.mp1to1_ftkcf` (blocks `p7_3a`, `p7_3b`), `sentence_values`, `register_check.json` `transfer_sumo_seconds.*_kcf`, `*_1to1`; notes: `p7_3c_grid4x4.json` (`arms`, `transfer`), `register_check.json` `register_row_15_gap_closure_resampled` | new, in the style of Tab. results | 4.4, 0.35 page |

**Appendix drafts (outside the measurement):** Tab. mixed dataset (rows 1, 31; `p8_1` part 3 `p3.overlap.*`,
behaviour levels from part 1); every main-text table counted from entry into the network (Hangzhou from `p8_1`
entry quantities; the single intersection and Grid 4×4 only where a record the register names stores the value,
otherwise a marked gap, never bold, never a dagger); vehicles never entered per episode beside every travel time
where a record stores the mean (`p9_3_hz4x4.json` `cells.*.companions.never_entered_mean`,
`p5_2_statements.json`), otherwise a marked gap (section 7); Tab. IQL targets (row 21; `p9_1_iql_targets.json`
`twelve_tiers`; the D4RL part is a marked gap); Tab. demand shift (row 24; `p9_2_demand_shift.json`); Tab. cost
(row 25; `p8_2_compute.json`); the list of intersections kept by the global %BC filter (row 17; no committed record
holds it: marked gap). Tab. Hangzhou 4×4 is not made (the brief).

## 2. Directory, command, layers

```
manuscript/                      no __init__.py anywhere (tests/test_packaging.py)
  README.md                      what is here, the commands
  objects/make_objects.py        the one command; --data-only, --measure
  objects/m4_data.py             data layer: stdlib + numpy only; reads committed files only
  objects/m4_figures.py          matplotlib layer (figures, previews); imported only without --data-only
  objects/check_numbers.py       the check against the register
  inputs/status_table.json       transcription: the register's status table (+ row 22's status words)
  inputs/names.json              transcription: reader-facing names (rule 4) against the skeleton's Terms
  inputs/hz4x4_crossings.json    transcription: crossing positions and street names of r6_hz_map.py
  inputs/register_anchors.json   transcription: where each number stands in the register (for the check)
  inputs/osm/hz4x4_osm_compact.txt, inputs/osm/NOTICE.md
  measure/main.tex               the measurement document (TMLR template, objects only, no prose)
  generated/                     committed outputs (below)
```

- `make_objects.py --data-only [--out DIR]`: writes the text outputs only — `numbers.tex`, `tables/*.tex`,
  `data/*.json` (incl. `leader_separation.json`), `sources.json`. Imports only stdlib and numpy. This is the CI layer.
- `make_objects.py` (no flag): the same, then the figures (`figures/*.pdf`, `*.png`) and the previews
  (`previews/`: every object as PDF and PNG; tables through `pdflatex` + `pdftoppm`). Matplotlib 3.11.0 from
  `/home/filip/venv-m4`.
- `make_objects.py --measure`: also compiles `manuscript/measure/main.tex` with `TMLR_STYLE_DIR` on `TEXINPUTS`
  and writes `generated/measure/` (heights as JSON, the PDF).
- `check_numbers.py`: reads `RLTRAFFIC_PAPER_DIR/LOGIC_M2_v2.26.md` and the generated text outputs, verifies the
  transcriptions in `inputs/` against their sources, sorts every macro and printed number into the three classes,
  writes `generated/numbers_check.json` (with the register's sha256 and version line); exit non-zero on any
  disagreement.
- Figures are drawn only from `generated/data/fig_*.json`: every string a figure prints is preformatted in the data
  layer, so the tests check printed text without matplotlib.

## 3. Tests (written first, red first; CI-safe)

`tests/test_m4_*.py`: no skip, no `importorskip`, nothing from `output/`, `paper/`, matplotlib, TeX, CityFlow, the
corpus or git history. They load `manuscript/objects/m4_data.py` by path (`importlib`), never as a package.

1. `--data-only` into a new temporary directory reproduces every text file the data layer writes to
   `manuscript/generated/` byte for byte (`numbers.tex`, `tables/*.tex`, `data/*.json`, `sources.json`).
   `numbers_check.json` (written by the check, which needs the register) and `measure/heights.json` (needs TeX) have
   their own tests (6, 12).
2. Every value in `data/*.json`, `tables/*.tex` and `numbers.tex` resolves through `sources.json` to a committed
   file and a JSON pointer, and the shown string follows from the record value by the object's format rule
   (recomputed in the test from the raw JSON, not by calling the data layer's formatter).
3. Tab. results: 13 rows × 5 columns; each value = level + final point (recomputed from the raw record); dagger
   exactly where `final.ci95[1] < 0` (each Hangzhou half on its own); bold set = the leader, plus the runner-up
   exactly where the row is "not separated"; the Policy column never bold, never a dagger; the 7 pending rows carry
   the draft mark; every other row's separation follows the rule from its mean and IQM intervals; on Hangzhou 4×4
   the entry definition gives the same leader, runner-up and separation.
4. Fig. context: 2 rows; K = 20 − K = 1 is the record's `k1_minus_k20` with the sign reversed and the ends
   swapped; the weighted means sum to the trend's point; mean(K = 20) − mean(K = 1) equals the second row's point;
   mean(K = 20) equals Tab. results' DT on the single intersection's MAPPO dataset after 1,000 episodes at table
   rounding.
5. Tab. spatial attention: the differences are part 3's; the spread rule on `att_ours` gives 30.36 and 0.104.
6. `numbers_check.json` names version 2.26 and the register's sha256, covers every macro and every printed number,
   and holds no disagreement.
7. No forbidden word (learner, demonstrator, logs, tier, att_engine, att_ours, clock, level, creation) as a whole
   word, any case, in reader-visible strings (tables, captions, figure strings, macro values).
8. The map copy's sha256 is `c2b67d3e…48d6` and `NOTICE.md` carries the attribution line word for word.
9. The DT has one colour wherever drawn (the figure style table in the data layer).
10. Fig. networks: the counted facts from the scenario files (1, 8, 16, 8, 9, 2,021; 16, 80, 240, 8, 2,983).
11. Fig. overview: every design number has a rule and a source in `sources.json`.
12. `measure/heights.json` exists, names the TMLR commit and `tmlr.sty`'s sha256, and its total is the sum of its
    objects.
13. Transcriptions: each file in `inputs/` names its source's sha256 and version or title line.

## 4. `numbers.tex` and the check

One macro per number in the Evidence column of 4.0–4.4e, letters-only names (e.g. `\TransferSingleRho`), each from
a record by a rule; a number no record yields by rule gets no macro and is listed. Section numbers, row numbers,
dates and counts of the prose ("2 of 13") are not evidence numbers; counts that are data ("476 of 500") are.

The check sorts each macro and each printed number into: (1) agrees with a register number at the register's
rounding — found at an anchor in the cited row (`inputs/register_anchors.json`); a reversed sign only where the
brief says so (K = 20 − K = 1), recorded in `numbers_check.json`; (2) disagrees → exit non-zero, stop, report;
(3) not stated by the register but taken from a record the register's evidence column names for that row (the
check verifies the file name stands in that row), or a design number of Fig. overview or a fact of Fig. networks
whose source is the committed file named in `sources.json` → listed for the paper master. Axis tick labels are
scale, not quantities, and are listed apart.

## 5. Measurement

`manuscript/measure/main.tex`: TMLR template (`\documentclass[10pt]{article}`, `\usepackage{tmlr}`), the seven
objects at target size with their captions, no prose; each object's height (box height + depth + float
separation) is written to the log and collected into `generated/measure/heights.json`; total against the skeleton's
budget (section 8, item 1). Each figure at the text width (6.5 in) or its own width if narrower; Fig. overview
(6.75 in) is wider and is reported, not shrunk silently.

## 6. Leader separation

**Rule (author, 2026-12-17):** a row's leader and runner-up are separated only when BOTH final intervals of their
difference (the mean's and the IQM's) exclude zero. Intervals are collected in this order: the final interval of
the difference (`p8_1` parts 4 and 5); otherwise the registered-rule interval (`register_check.json`
`grid4x4.*.dt_minus_best_matched`, row 26), which is shown but decides no bold.

### 6.1 The 13 rows as collected (leader, runner-up by the scheduled-departure definition)

| Network | Dataset | Leader | Runner-up | Final mean / IQM interval | Separation |
|---|---|---|---|---|---|
| single intersection | random | IQL | %BC | none | pending |
| single intersection | fixed-time | IQL | DT | DT − IQL +10.08 [+7.85, +12.36], IQM [+8.21, +12.76] (`p5.row1.hz1x1.fixedtime.creation`) | separated |
| single intersection | MaxPressure | IQL | %BC | none | pending |
| single intersection | MAPPO after 500 | %BC | IQL | none | pending |
| single intersection | MAPPO after 1,000 | %BC | IQL | none | pending |
| Grid 4×4 | random | DT | per-intersection %BC | none; registered rule DT − %BC −40.26 [−44.40, −36.12] | pending |
| Grid 4×4 | fixed-time | IQL | DT | none; registered rule DT − IQL +2.22 [+2.01, +2.43] | pending |
| Grid 4×4 | MaxPressure | BC | DT | none; registered rule DT − BC +2.33 [+1.76, +2.89] | pending |
| Grid 4×4 | MAPPO | DT | BC | DT − BC −0.73 [−2.23, +0.31], IQM [−0.01, +1.04] (`p4.row12.dt_minus_bc_m.creation`) | not separated |
| Hangzhou 4×4 | random | per-intersection %BC | DT | %BC − DT −55.08 [−68.42, −42.16], IQM [−70.36, −45.62] | separated |
| Hangzhou 4×4 | fixed-time | DT | per-intersection %BC | %BC − DT +51.59 [+40.11, +65.37], IQM [+33.32, +48.58] | separated |
| Hangzhou 4×4 | MaxPressure | per-intersection %BC | DT | −11.32 [−12.02, −10.65], IQM [−12.08, −10.61] | separated |
| Hangzhou 4×4 | MAPPO | per-intersection %BC | DT | −0.16 [−0.29, −0.02], IQM −0.14 [−0.30, +0.01] | not separated |

Hangzhou intervals: `p5.row23.hz4x4.*.creation`; the entry definition gives the same leaders, runners-up and
separation (`p5.row23.hz4x4.*.entry`; test 3). These values were read from the records in this session and agree
with the brief's reading.

In the draft, each pending row bolds the leader alone and carries a visible mark (a superscript "?" after the row
label); the DRAFT note of the caption says what it means.

### 6.2 Plan for the 7 rows without a final interval (nothing computed in this round)

**The rule first.** For each row, one new quantity: leader − runner-up (or the orientation of row 1's part-5
quantities, DT − other, where the DT is one of the two), counted from the scheduled departure, evaluated by the
committed method of `p8_1` unchanged: `docs/plans/p8.1.md` at tag `p8.1-plan-a1` (commit `0f7e2f94…`) and
`offline/final_statistic.py` as committed (unchanged since that tag); primary seed 20261128 and the record's own
check seed 20261129; 10,000 replicates; held-out draws 1000–1099; interval = the ceil(0.025 B)-th and
ceil(0.975 B)-th sorted replicate values; the IQM interval beside the mean's; seed groups as the arms carry them in
part 1. The separation rule of 6 is then applied as written. On the MAPPO datasets the five MAPPO policies enter
the final statistic only through a behaviour arm; a learner − learner difference has none, so — as in `p8_1`'s own
part-5 MAPPO rows and `p4.row12` — it resamples seeds and flows only. **This is a question for the paper master**
(the brief asks for "also over the five MAPPO policies").

| Row | Left arm (record key, group) | Right arm (record key, group) | Input files (sha256 at `8fd7bb1`) |
|---|---|---|---|
| single, random | `p9_1:hz1x1:iql@random_fresh` (`p9_1:p9_1:hz1x1:iql@random_fresh`) | `p9_1:hz1x1:bc_top10@random_fresh` (`p9_1:p9_1:hz1x1:bc_top10@random_fresh`) | `p9_1_random_fresh.json` `b49ebefd…f8b103` |
| single, MaxPressure | `p4_6:iql@maxpressure` (`p9_1:p4_6:iql@maxpressure`) | `p4_6:bc_top10@maxpressure` (`p9_1:p4_6:bc_top10@maxpressure`) | `p9_1_iql_targets.json` `28a7cbeb…ddb16a` |
| single, MAPPO after 500 | `p4_6:bc_top10@mappo500` | `p4_6:iql@mappo500` | `p9_1_iql_targets.json`, `p9_1_mixture.json` `3f95a302…4c28a` |
| single, MAPPO after 1,000 | `p4_4:bc_top10` (`p9_1:p4_4:bc_top10`) | `p4_4:iql` (`p9_1:p4_4:iql`) | `p9_1_iql_targets.json`, `p9_1_mixture.json`, `p9_1_budget.json` `444a7005…c1c3` |
| Grid, random | `p9_1:grid4x4:dt_nomix@random_fresh` | `p9_1:grid4x4:bc_top10_perix_m@random_fresh` | `p9_1_random_fresh.json` |
| Grid, fixed-time | `p5_2:dt_nomix@fixedtime` | `p9_1:grid4x4:iql_m@fixedtime` | `p9_1_iql_targets.json`, `p9_1_random_fresh.json`, `p9_1_exposure_parity.json` `d49088c3…6adf8` |
| Grid, MaxPressure | `p5_2:dt_nomix@maxpressure` | `p9_1:grid4x4:bc_m@maxpressure` | `p9_1_iql_targets.json`, `p9_1_random_fresh.json`, `p9_1_exposure_parity.json` |

(Full sha256 values in the packet.)

- **Can committed code compute it from committed records with no new run?** Yes, by reading: every arm above is a
  part-1 arm of `p8_1`, which `RecordStore(docs/data)` resolves, and `offline.final_statistic._difference` +
  `evaluate_quantity` + `ReplicateIndices` evaluate a difference of two such arms. What is missing: a driver (the
  committed CLI's `compute` writes `docs/data/p8_1_final_statistic.json` once and refuses a second write; it must
  not be reused). `_difference` is private; the driver would call it as `p8_1`'s own builder does.
- **Where the result would be written:** a new file, `manuscript/generated/data/leader_separation_exploratory.json`
  (format `m4-leader-separation-exploratory/1.0`); `docs/data` does not change.
- **Label:** exploratory, added after the results, changing no registered verdict.
- **Time:** the whole `p8_1` (129 quantities, both seeds) took 22.7 s (`docs/returns/P8.1.md`); 7 quantities at
  both seeds: under a minute. **Tests:** (i) the driver reproduces three committed part-5 quantities of `p8_1` to
  the last digit (`p5.row1.hz1x1.fixedtime.creation`, `p4.row12.dt_minus_bc_m.creation`,
  `p5.row23.hz4x4.mappo1000.creation`) before computing anything new; (ii) each new interval is recomputed by a
  second route from the raw per-episode rows; (iii) the check seed's intervals are stored beside the primary's.
- Grid 4×4's three rows keep the registered-rule interval beside the final one, labelled as holding the five
  trained models fixed.

## 7. Where the brief asks for something no record holds (gaps, drawn without the number)

1. Vehicles never entered per episode beside the appendix travel times on the single intersection and on Grid 4×4's
   matched-exposure arms: the `p9_1_*.json` records store `never_entered` per episode only. The mean over the
   episodes would be a new reduction, which the brief forbids ("the only reductions allowed are the means of
   Fig. context and the seed-to-seed spread of Tab. spatial attention"). Gap marked; the one-line rule (the mean of
   `never_entered` over an arm's 500 episodes) is offered to the paper master.
2. Average travel time counted from entry into the network on the single intersection and Grid 4×4 for arms whose
   records store it only per episode: the same conflict, the same treatment. Values stored as summaries (levels in
   `register_check.json`, `p5_2_statements.json` cells, `p9_1_mixture.json` `levels`) are used where they are the
   same arm (checked: the stored scheduled-departure mean equals the arm's `p8_1` level + point).
3. The D4RL calibration of Tab. IQL targets: a marked gap (the brief).
4. The list of intersections the global %BC filter kept (row 17): only `docs/returns/P5.1-gate2.md` holds it,
   "not recomputed" (the register); no committed record → gap.
5. Tab. status has no status-table row for the budget test: its status words come from row 22 of the register.

## 8. Differences between the skeleton, the brief and the repo (the brief holds; each reported)

1. **"2.9 pages".** The skeleton's 3.1 estimates the seven objects at 2.55 pages within a 12-page main text whose
   total estimate is 11.45 pages; 2.9 does not appear there (12 − (11.45 − 2.55) = 3.1). The measurement reports the
   total against 2.9 (the brief) and names the skeleton's numbers.
2. The skeleton's appendix lists Tab. Hangzhou 4×4; the brief says it is not made. Not made.
3. The skeleton's objects table cites the register's status table as "(2.25)"; the register read is 2.26.
4. `PREREGISTRATION.md` "at a quoted line" (brief) against CLAUDE.md's rule to cite by amendment and never by line
   number: sources name the amendment and the quoted text; the code finds the text by content.
5. Register row 23 writes Hangzhou 4×4's fixed-time difference as "DT − per-intersection %BC −51.59"; the record
   stores %BC − DT +51.59. The check compares at the register's orientation and records the reversal.
6. Tab. transfer mixes final intervals (DT − fixed-time plan and ρ under the registered pair) with intervals over
   the draws (all other cells); the caption says which rule holds for which cell.

## 9. Commits and gates

(a) this plan; (b) code, inputs (with the map), the measurement document, README, tests (red first); (c) the
generated objects, written by the command from a clean tree; (d) the packet. Each subject begins with "M4"; files
are staged by name; no trailer. At every commit: the English gate (`LC_ALL=C.UTF-8`) on the commit's files, the
frozen-files guard, `scripts/check_test_hygiene.sh` on new test files, `python -m offline.evidence_inventory check`.
At the tip: the regeneration from a clean tree, the check, the new tests twice (worktree; shallow clone with
`RLTRAFFIC_PAPER_DIR`, `RLTRAFFIC_OUTPUT_ROOT` and the corpus variables unset), `tests/test_packaging.py`,
`tests/test_outside_reader_docs.py`, `tests/test_evidence_inventory.py`, and `git diff --name-only 8fd7bb1..HEAD`.
Nothing is pushed, tagged or merged.
