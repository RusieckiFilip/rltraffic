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

---

## Round 2 (2026-12-18): the seven rows, the appendix, short captions, the new bottom panel of Fig. networks

**Brief:** "PAPER MODULE 4, ROUND 2" (decisions of 2026-12-17). **Tip before the round:** `8e4b8c2`. **Status of this
section:** the plan, committed before any code (commit e). Everything round 1 required stays in force unless the
round-2 brief changes it; sections 0–9 above are unchanged and still hold where this section is silent.

### R2.1 A — the leader separation of the 7 rows (plan 6.2, accepted unchanged)

- **Driver:** a new module `manuscript/objects/m4_separation.py`. It imports `offline.final_statistic` (the record
  store `RecordStore(docs/data)`, `_difference`, `evaluate_quantity`, `ReplicateIndices`, `PRIMARY_SEED`,
  `CHECK_SEED`, `N_REPLICATES`, `READING_SIDE_OF_ZERO`, `declared_quantities`), exactly as `p8_1`'s own builder does.
  It never calls the committed CLI's `compute`, writes nothing under `docs/`, runs no subprocess and reads no git
  history. Nothing under `offline/` changes.
- **Order inside the driver:** first it evaluates the three committed quantities `p5.row1.hz1x1.fixedtime.creation`,
  `p4.row12.dt_minus_bc_m.creation`, `p5.row23.hz4x4.mappo1000.creation` at both seeds and requires the result to
  equal the record's `final` and `check_seed_intervals` under `==` (it raises otherwise); only then does it evaluate
  the 7 new differences.
- **The 7 differences** (left − right, creation definition, `READING_SIDE_OF_ZERO`, part 5), with the arms of
  plan 6.2: single random IQL − %BC; single MaxPressure IQL − %BC; single MAPPO 500 %BC − IQL; single MAPPO 1,000
  %BC − IQL; Grid random DT − per-intersection %BC; Grid fixed-time DT − IQL; Grid MaxPressure DT − BC. The seed
  groups are those `offline.final_statistic.seed_group` gives (every arm here is its own group `p9_1:<key>`). A
  difference of two methods has no policy arm, so it resamples seeds and flows only (the brief's A.2).
- **Rule:** separated only when both final intervals (mean, IQM) exclude zero; bold follows the primary seed. The
  check seed's reading is stored beside; if it differs on any row, the file records it, the report names it and
  nothing is chosen.
- **Output:** `manuscript/generated/data/leader_separation_exploratory.json` (format
  `m4-leader-separation-exploratory/1.0`): the label "exploratory, added after the results, changing no registered
  verdict"; the method (plan, tag, module, seeds, replicates, draws, interval rule); the input files with sha256
  (`RecordStore.inputs()`); the three reproductions; per row the methods, the arms as record keys (source, key,
  clock, field, group, files), the point and the mean's and IQM's intervals at both seeds, and the separation at
  both seeds. `leader_separation.json` then gives all 13 rows (6 from `p8_1`, 7 from this file) and no "pending".
  Grid 4×4's three rows keep the registered rule's interval (`register_check.json`), labelled as holding the five
  trained models fixed.
- **Tab. results:** bold follows the rule in all 13 rows; the "?" marks, their note and the `draft_mark` key go.

### R2.2 B — appendix table of the differences from the policy

`appendix_tab_policy_differences` (`tables/…tex`, `data/…json`, label `tab:policy-differences`): for each method
cell of Tab. results the difference from the policy in per cent of the policy's average travel time: the mean with
its 95 % final interval (`final.pct`) and, beside it, the IQM with its interval (`final.iqm_pct`), straight from
part 1 of `p8_1` (`p1.*` quantities), no computation, format `s1` (the register's one decimal for percentages).
Hangzhou 4×4 in both definitions: 13 × 4 + 4 × 4 = 68 quantities, 408 printed numbers. Layout: one block per network
(Hangzhou twice), two lines per dataset (mean, IQM), columns DT, BC, %BC, IQL. Tab. results' caption refers to it
by `\ref{tab:policy-differences}`.

### R2.3 C — the third allowed reduction: the plain mean of an arm's rows

- **One rule in code** (`Elements.arm_mean` in `m4_data.py`): the mean (`math.fsum` / n) of one field over the rows
  an arm holds — a `p9_1_*` `records[<key>]` list, a `p7_3a`/`p7_3b`/`p7_3d` `cells` list filtered by subject and
  arm, or a `p9_2_sumo_anchors.json` `by_draw` map with the anchor's name. `sources.json` records the rule as
  `arm_mean` with file, pointer, selection, field and n, so the tests resolve it from the raw rows.
- **Self-check before any number is shown** (`data/appendix_self_check.json`; a failure raises and stops): the same
  rule on the scheduled-departure field must give what the records hold, within 1e-9 s:
  - part-1 arms (arm keys read from `p8_1`'s own `arms` entries): the policy's arm against `working.controller_level`,
    the method's arm against `working.controller_level + final.point`;
  - SUMO arms of the transfer appendix: DT − fixed-time plan (registered cycle) against `final.point` of
    `p4.row9.best_tier.dt_minus_fixedtime.sumo` and `p4.row10.grid4x4.dt_minus_fixedtime.sumo`; the registered
    MaxPressure anchor and the DT trained in SUMO (`p7_3b`), which `p8_1` does not hold, against the stored
    `paired_att.e_sumo.*.mean_difference` of the record the register names (rows 9, 10, 30); the per-lane pair against
    `p9_2_sumo_anchors.json` `pairs.mp1to1_ftkcf.*.paired_att.e_sumo.*.mean_difference`. An arm with nothing to be
    checked against stops the run.
- **Where it is used:** the 39 entry-definition cells of the single intersection and Grid 4×4 (`att_ours`, with
  `never_entered` in brackets); the two behaviour policies' entry means in Tab. mixed dataset; the vehicles that never
  entered per episode in the transfer appendix (per subject and anchor, `n_never_entered`). Round 1's stored values
  stay where they were (H.3). Class 1 where the register states the number (row 9: 395.2, 0.67, 97.0), else class 3.
  Every remaining gap is listed in `data/appendix_gaps.json` and reported.

### R2.4 D — short captions

- **Shape:** the placeholder first, then the technical part (≤ 50 words for the seven main captions, by D.9's count:
  the text a reader sees, LaTeX commands removed, split on spaces, the placeholder excluded). "DRAFT." goes.
- **Two full lines:** `\textit{[Conclusion sentence: written by the paper master with the author.]}\dotfill\mbox{}`
  `\newline\mbox{}\dotfill\mbox{}\newline` — the first line is filled to the margin, the second is a full dotted line,
  and the technical part starts on the third; the measurement therefore holds two full lines at the caption's width.
- **Content:** what is shown and units; how to read bold, †, ‡ where shown; n as "5 seeds × 100 unseen perturbed
  traffic flows"; intervals named only "95 % final interval" or "registered rule: five trained models fixed"; no
  "also over the"; no notes for us (black-and-white printing, "not in the table", sources, how chosen). A DRAFT note
  stays only where it explains a mark still shown ("gap" in the appendix).
- **Abbreviations** once, in Fig. overview's caption: "DT: Decision Transformer; BC: behaviour cloning; %BC: BC on
  the best tenth of episodes; IQL: implicit Q-learning; MAPPO: multi-agent proximal policy optimisation." The
  skeleton's Terms spell out only "Decision Transformer" ("Decision Transformer" and "DT" are one name); %BC follows
  M14 ("the best tenth of episodes"); BC, IQL and MAPPO take their standard expansions (reported as a difference).
- **Per object:** Tab. results keeps "Where two methods are bold, five seeds cannot separate them, so neither won
  clearly." word for word and cites B's table; Fig. context gives the trend and K = 20 minus K = 1 with 95 % final
  intervals and K = 20 minus K = 2 +0.25 [+0.03, +0.47] s (registered rule: five trained models fixed), the H4 test
  and the IQM reading going to the text of 4.3a; Tab. spatial attention keeps +40.02 [+16.21, +64.47] s (95 % final
  interval) and the spread 30.66 s against 0.12 s; Fig. networks loses the registered sentence (kept in the data,
  not shown), keeps the facts briefly with Wei et al. (2019) and says what the bottom panel shows; Tab. transfer
  gets one footnote line under the table, "Fine-tuned on 100 SUMO episodes (Grid 4×4): ρ 0.956 [0.949, 0.963];
  trained from scratch with the same recipe: ρ 0.448 [0.410, 0.485].", its numbers from the records (k = 100 and
  "100 SUMO episodes" from `p7_3c_grid4x4.json` `arms`). Each caption's word count is written to
  `data/captions.json` for the report.
- Appendix captions follow the same rules (the 50-word limit is tested on the main captions only).

### R2.5 E — Fig. networks, bottom panel of mockup r26

- **Figure layer** (`m4_figures.py`): r26's `draw_intersection` with its helpers (`_lane_point`, `_intersection`,
  `_lanes_by_side`, `_selected_moves`, `_paint_arrow`, `_phase_path`, `selected_movements`, `_draw_body`, the
  constants `LANE`, `CORNER`, `KERB`, `PAINT`, `MARK`, `HALF_SPAN` 5.4, `DRAW_IN` 1.45) and `draw_networks_r26`'s
  layout become `draw_networks`; `_draw_single` goes. Every check of the code stays; `draw_networks` keeps its two
  checks (counted greens, Hangzhou 4×4's counted intersections). The painted arrows are transcribed exactly.
- **Data layer** (`m4_data.py`, no matplotlib): r26's `facts()` with its own `_signalised`/`_side_of`
  re-implementation; the pick rule's constant `TRANSITION_MAX_S = 5`; per file the incoming lanes per approach (2, 3;
  equal on every approach and at all 16 Hangzhou intersections, else it raises), movements (8, 12), right-turn links
  (0, 4), pickable phases (8, 8; the same straight and left movements in the same order), and for Hangzhou 4×4 every
  right-turn link open in every pickable phase (true). New elements: the decision interval "10"
  (`p4_6_declaration.json` `env_settings.delta_time`), "seven" (pickable − 1, as a word), the labels' 2, 8, 3, 12 and
  the title's 8. Texts: "The single intersection" / "2 lanes in per side, 8 movements"; "Each Hangzhou 4×4
  intersection" / "3 lanes in per side, 12 movements"; "The signal picks one of 8 phases"; "Every 10 s the signal
  picks one phase (blue); the data show" + line break + "what followed that choice, not what the other seven would
  do."; "Hangzhou 4×4: a right turn, from its own lane, is permitted in every phase." Round 1's neutral line goes.
- **Mockup:** r26 saved verbatim to `/home/filip/m4-review/round2/src/r26_networks.py` (sha256 checked against
  `be00bb18…9380`); a copy with only its two paths changed is run from a new temporary directory with venv-m4 against
  a `git archive` of `8e4b8c2` in `…/round2/r26/m4wt` and a copy of `8e4b8c2`'s `manuscript/generated` in
  `…/round2/r26/m4gen`; the image goes to `…/round2/mockups/networks_r26.png`; the repository's PNG is compared pixel
  for pixel and every differing pixel is reported.

### R2.6 F — Tab. status

Columns: label, registered hypothesis or test, "single intersection", "Grid 4×4". H3's three clauses get one cell
per network; every other row (H1's two clauses, H2, H4, DataLight's hypothesis, the budget test) spans both status
columns (`\multicolumn{2}`), as the register gives one status there. Every text cell begins with `\raggedright`
(rows end in `\tabularnewline`); `\hyphenpenalty=10000` and `\exhyphenpenalty=10000` are set in the float, so nothing
is hyphenated and no package is added. H1's first clause reads "registered and not computed" (the register's words,
quoted in `inputs/status_table.json`). Style of Tab. results.

### R2.7 G — the ‡ in Tab. results

The ‡ legend loses its equal-exposure clause; the ‡ stands at the caption's sentence on the 4×4 methods
(per-intersection %BC, IQL without target dropout, equal exposure); the caption's sentence that explains bold carries
‡; no cell carries it for that reason (the random rows and Hangzhou 4×4 keep their own ‡).

### R2.8 The check

`check_numbers.py`: a second allowed reversal, Fig. context's K = 20 minus K = 2 (elements built as −1 × the record's
K = 2 minus K = 20, ends swapped); `numbers_check.json` gains a `reversals` record listing exactly two kinds (K = 20
minus K = 1, anchored, class 1; K = 20 minus K = 2, class 3 marked reversed); any other reversal, any disagreement →
exit non-zero. New elements (B, C, E) go to class 1 where an anchor in `inputs/register_anchors.json` quotes the
register (every B percentage the register states, row 9's never-entered numbers), else class 3 with record and
pointer (`arm_mean` elements name their file and pointer).

### R2.9 The interpreters (a difference from round 1, forced by the tools)

`offline.final_statistic` imports `offline.offline_baselines`, which imports torch; venv-m4 has matplotlib and no
torch, and the project interpreter has torch and no matplotlib; nothing may be installed. The one command therefore
runs in two invocations of `make_objects.py`: `--data-only` with the project interpreter (all text outputs, the
driver included), then `--figures-only` (new) with venv-m4, which draws the figures, previews and measurement from
the data the first step wrote, after checking that every file named in `sources.json` still has its sha256. The
default mode (data and figures in one process) stays for an environment that has both. The driver is imported only
inside `build_all`, so the figure layer never imports torch.

### R2.10 Files

Changed (all added by this branch since `8fd7bb1`): `manuscript/objects/{make_objects,m4_data,m4_appendix,
m4_figures,check_numbers}.py`, `manuscript/inputs/{register_anchors,status_table}.json`, `manuscript/README.md`,
`manuscript/generated/**`, `tests/test_m4_objects.py`, `tests/test_m4_generated.py`, this plan, the packet. New:
`manuscript/objects/m4_separation.py`, `tests/test_m4_round2.py`, `generated/data/leader_separation_exploratory.json`,
`generated/{tables,data}/appendix_tab_policy_differences.*`, `generated/data/{appendix_self_check,captions}.json`,
the new previews. Outside: `/home/filip/m4-review/round2/{src,r26,mockups,side_by_side}` and new temporary
directories only.

### R2.11 Tests (changed first, new written first; all run red before the code)

Changed round-1 tests: `test_m4_objects.py::test_leader_runner_up_and_separation_follow_the_rule` (no pending row;
the 7 rows read from the exploratory file), `::test_bold_set_is_leader_plus_runner_up_where_not_separated_and_never_the_policy`
(no `draft_mark`, no "?"), `::test_fig_networks_facts_counted_from_the_scenario_files` (the registered sentence stays
in the data and leaves the caption), `test_m4_generated.py::test_numbers_check_names_the_register_and_covers_everything_without_disagreement`
(exactly the two kinds of reversal); the helpers `_fmt` (words up to nine) and `_resolve` (rules `arm_mean`,
`roadnet_panel`) gain the new rules. No round-1 test pinned the neutral line or Tab. status's columns; new tests do.

New, in `tests/test_m4_round2.py` (no skip, no `importorskip`, no xfail; nothing from `output/`, `paper/`, matplotlib,
TeX, CityFlow, the corpus or git history): A — the three reproductions to the last digit; the second route (raw
`records` rows, the documented index rule, vectorised means and IQMs, `np.sort` percentiles; agreement within
1e-9 s on every point and interval end, both seeds); the exploratory file's label, arms, inputs with sha256 and both
seeds; no "?" anywhere in Tab. results. B — 68 quantities at `s1` against `final.pct`/`final.iqm_pct`; the label
reference. C — every self-check recomputed from the raw rows; every `arm_mean` element resolves. D — placeholder
first and ≤ 50 words in each main caption; abbreviations spelt out only in Fig. overview's caption; no "also over
the" and no interval-method description; no record key or file name in reader-visible strings; the transfer
footnote line. E — the panel's texts and elements; the counts against an independent count of the two roadnet
files; the pick constant equals `envs/phase_control.py`'s `TRANSITION_PHASE_MAX_DURATION` (read by loading that one
file with `importlib`, which imports numpy only — never the `envs` package, whose `__init__` imports CityFlow).
F — columns, spans, `\raggedright`, no hyphenation, H1. G — ‡ placement.

### R2.12 Order and commits

(e) this section; (f) the changed and new tests, run red (output kept for the packet), then the driver and the
layers, inputs, README, the tests green; the r26 mockup render and the pixel comparison happen before (f) so the
transcription can be checked; (g) `manuscript/generated/` written by the command (both invocations) from a clean
tree, compared with a fresh clone's output; (h) the packet's round-2 section. Subjects begin "M4 round 2"; files
staged by name; no trailer; `git -c gc.auto=0 -c maintenance.auto=false commit`. Gates at every commit: the English
gate (`LC_ALL=C.UTF-8`), the frozen-files guard, `scripts/check_test_hygiene.sh` on changed test files,
`python -m offline.evidence_inventory check` ("0 problems"). Tip checks as the brief lists; nothing pushed, tagged or
merged.

## Round 3 (2026-12-18): the conclusion sentences and the last caption fixes

**Brief:** "PAPER MODULE 4, ROUND 3" (the author's sentences and the decisions of 2026-12-18). **Tip before the
round:** `f016293`. **Status of this section:** the plan, committed before any code (commit i). Everything rounds 1
and 2 required stays in force unless the round-3 brief changes it; the sections above still hold where this one is
silent. The state checks passed: HEAD = origin/task/m4-figures-tables = `f016293`, origin/main = `8fd7bb1`, the tree
clean, `core.hooksPath` = `/home/filip/rltraffic/githooks`; CI of `f016293` (run 50276961055) succeeded on all three
jobs; the tools are present (TMLR style at `7bf90efe`). The packet has no section named "Files read"; every file of
`paper/` whose sha256 the branch records (`LOGIC_M2_v2.26.md`, `LOGIC_M3_v3.17.md`, `rysunki_kod_2026-12-17.md`,
`hz4x4_osm_compact.txt`) still has it.

### R3.1 A — the seven sentences

- **Input:** new `manuscript/inputs/conclusions.json` (`m4-conclusions/1.0`, English only). Per object: the sentence
  as accepted (`accepted`), the same sentence with a slot `{name}` for each counted number (`with_slots`), and per
  slot its element and its rule; at the top the date of acceptance, 2026-12-18. It transcribes no file of `paper/`
  (the brief is its source), so `check_numbers.py` does not treat it as a transcription (it skips it by name) and the
  round-1 test of the transcriptions learns that the folder holds one non-transcription.
- **Rendering (data layer):** each of the seven main captions is `sentence + " " + technical part`, in one paragraph
  (the technical part runs on after the sentence; no line break, no emphasis). The slots are filled with the
  elements' shown strings; the result must equal `accepted` character for character, else the build stops (the
  sentence cannot stand; nothing is rephrased). The sentence's LaTeX is `tex()` of it (× → `$\times$`); its reader
  text must give the accepted sentence back, else the build stops. No ‡ in a sentence.
- **Slots (A.3):** Fig. networks "16" = `fig_networks.hz4x4.signalised` and "8" = `fig_networks.panel.single.picks`
  (existing elements). New elements in a new object `conclusions`:
  `conclusions.tab_results.dt_alone_bold` (2; rule `count_dt_alone_bold`: the rows of Tab. results whose bold set is
  the DT alone, counted from the table the same build makes; record `p8_1_final_statistic.json`, the rows counted
  listed in the element); `conclusions.tab_results.rows` (13; the existing rule `count_datasets_one_policy` on p8_1's
  part 1, checked equal to the table's row count); `conclusions.tab_spatial_attention.other_rows` ("two"; rule
  `count_quantities`: the datasets p8_1 holds `p3.dt_spatial.grid4x4.*.creation` for, minus one, checked equal to the
  table's rows minus one); `conclusions.tab_status.registered_hypotheses` ("four"; rule
  `count_registered_hypotheses`: the rows of `inputs/status_table.json` whose hypothesis cell starts "H<digit>:").
- **Checks (A.4)**, code in the data layer, each raising on failure and each written with the values it read to the
  new `generated/data/conclusions.json`: Fig. networks — in `roadnet_4X4.json` and `grid4x4_roadnet_red.json` the 16
  signalised intersections take four x and four y values, one step per axis (800 × 600 m, 300 × 300 m); all three
  roadnet files have 8 pickable phases by round 2's rule (`TRANSITION_MAX_S`). Tab. results — the DT alone is bold in
  exactly two rows (Grid 4×4 random, Hangzhou 4×4 fixed-time); over the ten non-random datasets the most negative
  `final.pct.point` of the DT's part-1 quantity on the scheduled-departure definition, at `s1`, equals the anchor
  `macro:DTGridMappoPct`'s number in `register_anchors.json` (row 31, −1.6). Fig. context — H4's status word in
  `status_table.json` is "Refuted". Tab. spatial attention — `paper_sentences.TRIVIAL.chosen` true and
  `NON-TRIVIAL.chosen` false in `p5_2_spatial_footprint.json`; on fixed-time and MaxPressure the table's DT and DT
  with spatial attention differ by less than 1 s (element values). Tab. status — H1's first clause reads "registered
  and not computed"; H2 reads "Withdrawn (A25(a)), not tested"; at least one H3 clause reads "confirmed" and at least
  one does not; H4 reads "Refuted"; no clause of H1, H2 or H4 reads "confirmed". Tab. transfer — every interval of
  the transferred DT minus the fixed-time plan lies below zero under both pairs on both networks, and on the single
  intersection every interval of the transferred DT minus the MaxPressure controller lies below zero under both pairs.
- **Words (A.6):** `data/captions.json` keeps round 2's `text` and `words` for the technical part (now counted after
  the sentence) and adds `opening` ("sentence" or "placeholder"), `sentence`, `sentence_words` and `reader_text` (the
  whole caption as a reader sees it). `reader_text()` maps `---` to "—" before `--` to "–".
- **Lines (A.5):** the measurement document sets each main object on its pages from a marked copy made in the
  temporary folder: `\pdfsavepos` marks at the sentence's start, the sentence's end and the caption's end write their
  vertical positions to the log at shipout; lines = (difference / `\small`'s baselineskip) + 1. `heights.json` gains
  per main object `sentence_lines`, `technical_lines` (counting the line the sentence ends on) and `caption_lines`;
  more than two sentence lines stops the build. The heights are still measured on the unmarked objects.
- **Appendix (A.7):** the appendix captions keep the placeholder.

### R3.2 B — caption fixes

1. Tab. results: the † legend is "${}^\dagger$: faster than Policy, 95\,\% final interval excluding zero
   (Tab.~\ref{tab:policy-differences})" (95 from `design.interval_level`); 56 words. The limit is 56 for Tab. results
   and 50 for every other caption (`captions_doc` stops above it; `limit_tab_results` added to `captions.json`).
2. Tab. transfer: "Transfer to SUMO: DT minus each reference controller (s) and the normalised score ρ (0: fixed-time
   plan, 1: MaxPressure), per pair of reference controllers." The 0 and the 1 are not typed: two new design elements
   (`design.rho_fixedtime`, `design.rho_maxpressure`, rule `quote`) read them from `PREREGISTRATION.md` §3.4,
   "fixed-time = 0, MaxPressure = 1". 49 words.
3. Fig. networks: "… vehicles in one recorded hour …" (`design.episode_hour_words` takes the format `w recorded hour`);
   "Bottom: the single intersection and one Hangzhou 4×4 intersection at one scale, the 8 phases, and in blue every
   movement the picked phase permits." with the title's element for 8. 49 words.
4. Fig. overview: the technical part's first sentence goes; `design.behaviour_kinds_word` is then printed nowhere and
   is marked unprinted with the reason; "%BC: BC on the best tenth of episodes by return". 24 words.
5. Tab. spatial attention: "spread over seeds (SD): 30.66 s with, 0.12 s without spatial attention". 49 words.
6. Tab. status: "---: not run on this network." after "H3 per network." (reader text "—: …"). 37 words.
7. Appendix: the captions showing intervals or means are policy differences, mixed dataset, results entry and
   transfer entry (each already carries n), and IQL targets and demand shift (n would give 44 + 8 = 52 and 48 + 8 = 56
   words: left as they are, reported). The cost table shows medians and parameters (no n). Tab. mixed dataset shows
   no † (no upper end below zero), so its † legend goes; the code keeps the legend only when a cell carries †.
8. Unchanged: "equal exposure", the differences table's caption, "Where two methods are bold, five seeds cannot
   separate them, so neither won clearly."

### R3.3 C — Fig. networks' note in two lines

`fig_networks.json` `text` replaces `note_right` with `note_right_1` "Hangzhou 4×4: a right turn, from its own lane,"
and `note_right_2` "is permitted in every phase." (joined by one space: round 2's note). The figure layer draws them
as two lines centred on the icon row's centre (the figure's centre), the first where round 2's line stood, the second
one line pitch below; nothing else moves. The gap is measured in the figure layer before saving, at 300 dpi: the
note's text extents against every artist drawn in the Hangzhou 4×4 axes (patches and lines, each clipped to the axes
and padded by half its line width, so the gap is never overstated); the smallest gap in inches and in pixels of the
300-dpi PNG, with the gap to the single intersection's drawing and to the icon row, is written to `heights.json`
(`fig_networks_note`); a gap of zero or less stops the build. The measurement also records each figure's natural
height (`natural_height_in`), which gives the figure's new height.

### R3.4 D — Tab. status

H4 and the budget test stand in the "single intersection" column with "---" in "Grid 4×4" (both `\raggedright`);
`tab_status.json` rows gain `scope` ("both networks", "per network" for H3, "single intersection" for H4 and the
budget test). H1's two clauses, H2 and DataLight's hypothesis keep `\multicolumn{2}`. The budget row's cell keeps
round 2's words.

### R3.5 The check

New printed elements and their classes: `conclusions.tab_results.rows` (13) → class 1 by a new anchor in
`register_anchors.json` (row 5, "On all 13 tiers collected by one controller"); `conclusions.tab_results.dt_alone_bold`
(2), `conclusions.tab_spatial_attention.other_rows` (two), `conclusions.tab_status.registered_hypotheses` (four) →
class 3 (object `conclusions`, why "a count for a conclusion sentence by the rule conclusions.json names"), with
record and rule; `design.rho_fixedtime`, `design.rho_maxpressure` → class 3 (design numbers). The 16 and the 8 are
round 2's elements, already class 3 (the register states 16 intersections only for Grid 4×4, rows 17 and 25, and no
count of phases). `design.behaviour_kinds_word` leaves the check (unprinted). Expected: 1,105 entries, 318 agree, 0
disagree, 787 not stated; still exactly two reversals. For the packet (R4.3): Tab. spatial attention's spread is the
SD (ddof 1) of `cells/<cell>/att_engine/per_seed_means` in `p5_2_statements.json` (30.66, 0.12 s; means 190.68,
150.66 s), the register's row 16 and A22(d) the same of `att_ours` (30.36, 0.104 s; means 197.41, 157.85 s); both
recorded with their pointers.

### R3.6 Files

Changed (all added by this branch since `8fd7bb1`): `manuscript/objects/{m4_data,make_objects,m4_appendix,m4_figures,
check_numbers}.py`, `manuscript/measure/main.tex`, `manuscript/inputs/register_anchors.json` (one anchor),
`manuscript/README.md`, `manuscript/generated/**`, `tests/test_m4_round2.py`, `tests/test_m4_generated.py`, this plan,
the packet. New: `manuscript/inputs/conclusions.json`, `manuscript/generated/data/conclusions.json`,
`tests/test_m4_round3.py`. Outside: `/home/filip/m4-review/round3/side_by_side/` and new temporary directories.

### R3.7 Tests (changed first, new written first; all run red before the code)

Changed: `test_m4_round2.py` — the helpers `_plain` (`---` → "—") and `_technical` (strips the opening: the sentence
for a main caption, the placeholder for an appendix caption) and the constant `ABBREVIATIONS` ("by return");
`test_every_caption_starts_with_the_two_line_placeholder` (main captions open with their sentence, appendix captions
with the placeholder; renamed accordingly); `test_main_captions_have_at_most_50_words_after_the_placeholder` (56 for
Tab. results, counted after the sentence; renamed); `test_tab_spatial_attention_caption_keeps_the_contrast_and_the_seed_spread`
(the new spread string); `test_fig_networks_panel_texts_word_for_word_from_their_elements` (the note in two strings);
`test_tab_status_two_status_columns_spans_raggedright_and_h1` (H4 and the budget test: two cells, the second
"---"). `test_m4_generated.py` — the helper `_resolve` (the rules `count_dt_alone_bold`, `count_quantities`,
`count_registered_hypotheses`) and `test_transcriptions_name_their_source_hash_and_version_line` (`conclusions.json`
is in the folder and is no transcription).

New, `tests/test_m4_round3.py` (no skip, no `importorskip`, no xfail; nothing from `output/`, `paper/`, matplotlib,
TeX, CityFlow, the corpus or git history), 12 tests: A — each main caption's reader text in `captions.json` starts
with its sentence word for word (the test holds the seven sentences as accepted); the slots are filled from their
elements, the four new counts recomputed by a second route; every A.4 check recomputed from the records, and the
generated record of the checks all true; `conclusions.json` carries the date, the sentences and each slot's rule; the
appendix captions keep the placeholder. B — each new string word for word; at most 56 words in Tab. results and 50 in
every other caption (with the brief's counts 56, 49, 49, 49, 37); Fig. overview's technical part without "is
compared with". C — the note's two strings. D — H4 and the budget test with "---" under Grid 4×4, H1, H2 and
DataLight's hypothesis spanning. The check — the new elements in their classes. The measurement — sentence lines at
most two and the note's gap above zero in `heights.json`. Expected CI at the tip: 5,118 collected, 4,607 passed, 511
skipped (N = 12).

### R3.8 Order and commits

(i) this section; (j) the changed and new tests, run red (output kept for the packet), then `conclusions.json`, the
anchor, the data, appendix, figure, measurement and check layers, the README, the tests green; (k)
`manuscript/generated/` written by the command (`--data-only` with the project interpreter, then `--figures-only
--measure` with venv-m4), `check_numbers.py`, compared byte for byte with a fresh clone's output; the side-by-side
images; (l) the packet's round-3 section. Subjects begin "M4 round 3"; files staged by name; no trailer;
`git -c gc.auto=0 -c maintenance.auto=false commit`. Gates at every commit as in round 2. Nothing is deleted, nothing
is reset, amended or rebased; a fix is a new commit on top. Nothing pushed, tagged or merged.

## Round 4 (2026-12-18): the fixes after gate R4

**Brief:** "PAPER MODULE 4, ROUND 4: THE FIXES AFTER GATE R4" (gate R4 closed on 2026-12-18 with all three tests
passed; the author accepted four fixes the same day). **Tip before the round:** `d584363`. **Status of this
section:** the plan, committed before any code (commit m). Everything rounds 1–3 required stays in force unless the
round-4 brief changes it; the sections above still hold where this one is silent.

**State checks** (all passed):
- HEAD = origin/task/m4-figures-tables = `d584363`, origin/main = `8fd7bb1`, the tree clean, `core.hooksPath` =
  `/home/filip/rltraffic/githooks`.
- CI of `d584363` (run 50316835217) succeeded on all three jobs.
- The tools are present, with the TMLR style at `7bf90efe`.
- The four `paper/` files whose sha256 the branch records still have it.

Two notes:
- `paper/REVIEWS.md`, where the brief says gate R4's minor remarks are, is not in `RLTRAFFIC_PAPER_DIR` on this
  machine. The brief does not ask for it to be read, and gives what each fix needs, so the packet records gate R4's
  verdict from the brief.
- The first `git fetch` started an automatic gc, which failed at its reflog step on another worktree's read-only lock
  (as after round 1's commit c), before any repack or prune. Every later git command that could start one runs with
  `-c gc.auto=0 -c maintenance.auto=false`.

### R4.1 A — Tab. results' sentence

- **Input.** In `manuscript/inputs/conclusions.json`, Tab. results' `accepted` becomes the brief's sentence word for
  word, and its `with_slots` becomes the same sentence with `{dt_alone}` and `{rows}`. The slots, their elements and
  rules, and the two A.4 checks stay.
- **The change record.** A new key `changes` in that object holds one entry:
  - the date, 2026-12-18, and `accepted_by` the author;
  - the sentence before and after;
  - the two word changes, each with when and why, in the brief's words: "barely" → "hardly", after round 3's stop,
    because the DT was slower than its policy on one non-random dataset and equal on three; "the simpler methods" →
    "the fastest simpler method", after gate R4's remark 1, because the bold rule separates the leader from the
    runner-up only.

  The file's `what` gains one sentence on the change.
- **No code change.** The data layer already fills the slots and stops unless the result is the accepted sentence.
- **For the packet only** (read once, no code, no new statistic): `p8_1` part 1 gives the DT minus its policy, by the
  scheduled-departure definition, on the ten non-random datasets. It is slower on Hangzhou 4×4's MaxPressure dataset
  (+4.54 s [+3.81, +5.26]) and 0.00 % on the three fixed-time datasets (two exactly 0 s, one +0.007 s), as the reason
  says.
- **Size.** 25 words; at most two lines (the measurement still stops above two).

### R4.2 B — Tab. status: H3's second clause on Grid 4×4

- **The cell** becomes `\raggedright not computed; reported in Tab.~\ref{tab:transfer}`, read "not computed; reported
  in Tab. N". The status word stays "not computed", as `status_words` transcribes it. The pointer is a new field of
  that one status entry in `tab_status.json`: `pointer` with the words "reported in" and the label `tab:transfer`. A
  constant names that one cell.
- **The check (B.2),** in the data layer, stops the build on failure. H3's register status cell (in
  `status_table.json`'s `rows`, the row whose hypothesis cell opens "H3:") must contain "not computed on the grid" and
  "reported as the inequality it is". The check is recorded with what it read in `tab_status.json` (`checks`).
- Nothing else in the table changes.

### R4.3 C — Fig. context: the weights and the axis

- **Weights.** Five new elements, `fig_context.weight.k1`, `.k2`, `.k5`, `.k10` and `.k20` (rule `terms`, format
  `i`, row 8).
  - Each is the `coefficient` of the arm of `p4.row8.trend.creation` in `p8_1` whose key names that K
    (`mappo1000_k<K>_b64`).
  - They are read in the order of the figure's K: p5_3c's levels 1, 2, 5, 10, 20. The arms' K must be exactly those
    levels.
- **Round 1's weight elements go.** Its five unprinted weight elements, `fig_context.weight.0` to `.4`, read p5_3c's
  `confirmatory.family.contrast`. The figure now prints p8_1's coefficients, and the check below replaces the round-1
  check that used them, so p5_3c's contrast is no longer read.
- **The check (C.1),** in the data layer, stops the build on failure. It is recorded in `fig_context.json` (`checks`)
  with the values it read:
  1. the coefficients in K order are the centred ranks of the five K, rank − (n + 1)/2 = −2, −1, 0, 1, 2 (A26(d)'s
     rank contrast, as p8_1's note names it);
  2. the sum of each coefficient times the figure's K average (`fig_context.mean_k<K>`, the mean of the 100 per-draw
     means) equals `final.point` of `p4.row8.trend.creation` within 1e-9 s.
- **Strings.**
  - `text.row_trend` stays "Trend over K = 1, 2, 5, 10, 20".
  - New `text.row_trend_weights`: "weights −2, −1, 0, 1, 2" (U+2212; the elements' shown strings).
  - `text.axis` becomes "difference in average travel time (s)".
  - `left` and `right` (the direction labels) stay.
- **Figure layer.**
  - The trend label is drawn as two lines: one text with a line break, in the label's font (7.4 pt, the same ink),
    left-aligned and centred on the row as before.
  - Each band's height is round 3's 0.24 in plus the measured difference between the two-line and the one-line label
    (a probe at 300 dpi), so the label keeps round 3's padding. Both bands take that height.
  - The figure grows by twice the growth. What stands above the trend band keeps its distance from the top, and what
    stands below the K = 20 minus K = 1 band keeps its distance from the bottom. The gap between the bands stays
    0.04 in.
  - The layout goes to `heights.json` (`fig_context_bands`), and the measurement's natural height gives the figure's
    new height.

### R4.4 D — Fig. networks: "Xueyuan Rd"

- **Placement.** `fig_networks.json` gains `street_labels`: per label its key, text and placement as the figure layer
  reads it:
  - x: "map left edge", "its street" or "map right edge";
  - y: "its street" or "map top edge";
  - `ha` and `va`.

  Round 3's placements stay. A row street's label stands at the map's left edge, just above its street. A column
  street's stands at the top edge, just right of its street. "Xueyuan Rd" alone takes x "map right edge" with `ha`
  "right", and carries its reason (gate R4, remark 6).
- **Offsets.** The figure layer places every label from its entry with round 3's offsets: 0.04 km in from a map edge,
  0.05 km right of or 0.08 km above its street. So "Xueyuan Rd" stands as far inside the frame's right side as the
  other labels stand inside theirs.
- **The check (D.2),** in the figure layer, at 300 dpi after a full draw (so that the map's equal aspect is applied):
  - Each label's drawn box (its text and white box) is measured against the frame's inner edge: the map axes' box less
    half the spine width. The record holds the four gaps, and the smallest with its side, in inches and in px of the
    300-dpi PNG.
  - Any label other than "Xueyuan Rd" with a gap of zero or less stops the build (the brief: stop and report).
  - "Xueyuan Rd" must have a gap above zero and at least the largest smallest gap of the other column labels (to
    within 1e-6 in).

  The result is recorded in `heights.json` (`fig_networks_street_labels`).
- **Nothing else changes.** The natural height must stay 5.199 in. The PNG is compared pixel for pixel with round
  3's, and only the label's old and new place may differ.

### R4.5 The check

- **The five weights → class 3,** "from a record the Evidence column names: row 8: p8_1_final_statistic.json", each
  with its pointer `docs/data/p8_1_final_statistic.json#/quantities/<i>/arms/<j>/coefficient`.
- **Where the register states them.** Not in row 8. Its prose states them twice:
  - in "The final statistic: what it is computed for": "coefficients −2, −1, 0, 1, 2 on K's ranks, as registered";
  - in its module-2 AI-assistance record.

  Both agree with p8_1. The check anchors only to numbered rows, as in round 3 (the brief: it "works as in round 3"),
  so they are class 3. The packet reports this, as round 3 reported the 16 (its open question 4).
- **Expected:** 1,110 entries, 318 agree, 0 disagree, 792 not stated, still exactly two reversals. No change to
  `check_numbers.py`.

### R4.6 Files

- **Changed** (all added by this branch since `8fd7bb1`): `manuscript/inputs/conclusions.json`,
  `manuscript/objects/{m4_data,m4_figures}.py`, `manuscript/README.md`, `manuscript/generated/**`,
  `tests/test_m4_round3.py`, this plan and the packet.
- **New:** `tests/test_m4_round4.py`.
- **Outside the repository:** `/home/filip/m4-review/round4/side_by_side/` and new temporary directories.

### R4.7 Tests (changed first, new written first; all run red before the code)

**Changed.** In `test_m4_round3.py`, `SENTENCES["tab_results"]` becomes the new sentence, and the module docstring
says so. Three tests read it and must turn red until the input and the generated files change:
- `test_main_captions_open_with_their_accepted_sentence_word_for_word`;
- `test_sentence_slots_are_filled_from_their_elements_by_the_a3_rules`;
- `test_conclusions_json_carries_the_date_the_sentences_and_each_slot_rule`.

No test in `tests/test_m4_*.py` pins H3's second clause on Grid 4×4, the trend label or the axis label word for word
(searched), so nothing else changes. The new tests pin them.

**New:** `tests/test_m4_round4.py`, 11 tests (no skip, no `importorskip`, no xfail; nothing from `output/`, `paper/`,
matplotlib, TeX, CityFlow, the corpus or git history):
- A:
  1. the reader text of Tab. results' caption, in `captions.json` and in the TeX, starts with the new sentence word
     for word, and the old words are gone;
  2. `conclusions.json` records the change, its date and both reasons, and the slots and the two A.4 checks stay.
- B:
  3. the new cell word for word, the single-intersection cell unchanged, and the label `tab:transfer` being Tab.
     transfer's;
  4. B.2's check from `status_table.json` by a second route, and the recorded check.
- C:
  5. the weights as elements, resolved from p8_1's arms in K order, shown "−2" … "2", and the weights line;
  6. C.1's check by a second route (raw p8_1, `np.mean` of p5_3c's per-draw means), and the recorded check;
  7. the axis label, the trend label and the direction labels;
  8. both bands equal in `heights.json`, the two-line label fitting the band, the figure's height recorded.
- D:
  9. "Xueyuan Rd" alone is moved in `fig_networks.json`'s `street_labels`, and the others keep round 3's placement;
  10. every label's smallest gap in `heights.json` is above zero, "Xueyuan Rd"'s is at least the other column labels',
      and the natural height is 5.199 in.
- The check:
  11. the five weights in class 3 with their record and pointer, and still two reversals and no disagreement.

**Expected CI at the tip** (an expectation): 5,129 collected, 4,618 passed, 511 skipped (N = 11), ceiling "511 (0 to
spare)".

### R4.8 Order and commits

- (m) this section;
- (n) the changed and new tests, run red (the output kept for the packet); then `conclusions.json`, the data, figure
  and measurement layers and the README; the objects regenerated in the worktree; the tests green;
- (o) `manuscript/generated/` written by the command (`--data-only` with the project interpreter, then
  `--figures-only --measure` with venv-m4) and `check_numbers.py`, compared byte for byte with a fresh clone's output;
  the side-by-side images;
- (p) the packet's round-4 section: gate R4's verdict, and remarks 1, 2, 3 and 6 fixed.

As in round 3:
- Subjects begin "M4 round 4"; files are staged by name; no trailer; each commit uses
  `git -c gc.auto=0 -c maintenance.auto=false commit`; the gates run at every commit.
- Nothing is deleted, nothing is reset, amended or rebased; a fix is a new commit on top.
- Nothing is pushed, tagged or merged.

### R4.9 The revised brief (2026-12-19): two fixes on top of p

The author re-sent the round-4 brief after the stop at p (`1e92d74`). A diff against the copy saved at the start of the
round shows two differences; every other line is word for word the same:
1. A.3: the reason for "hardly" is now "because the DT was **clearly** slower than its policy on one non-random dataset
   and equal on three".
2. MEASUREMENT gains a rule: run pdflatex twice for the measurement document and for the previews, so that references
   between objects in the same document resolve (Tab. status's pointer to Tab. transfer shows its number). A reference
   to an object outside the document stays "??". This answers the packet's round-4 open question 2.

Both go in as fix commits on top of p (the brief: "Fix commits, if any, come after these"; history only grows). The
first checks were run again: HEAD = `1e92d74`, `origin/task/m4-figures-tables` = `d584363`, `origin/main` = `8fd7bb1`,
the tree clean, the hook path set, the paper files unchanged, d584363's CI still the latest run.

**A.3.** In `inputs/conclusions.json`, the `because` of the first word change takes the brief's new wording; nothing
else in the input changes. The sentence, its slots and its checks are untouched. For the packet only (no code, no
statistic): in p8_1 part 1 the one slower dataset, Hangzhou 4×4's MaxPressure dataset (+4.540 s [+3.810, +5.262]), has
an interval excluding zero; the single intersection's MaxPressure dataset (+0.684 s [−2.075, +3.368]) does not.

**Two passes.**
- `_pdflatex` runs pdflatex `LATEX_PASSES = 2` times on every document it compiles: the measurement document and each
  preview.
- **In `main.tex`** each label is defined once: the measuring boxes discard `\label`, and the counters are reset
  before the marked copies that the pages set. So the second pass resolves a reference to any of the seven objects.
- **What the measurement records.** After the second pass, `measure` reads `main.aux`. It records in `heights.json`
  `latex_passes` and `references`: every `\ref` in the seven main objects, with what it shows in `main.pdf`. That is
  the label's number when an object of the document defines it, otherwise "??". Expected:
  - Tab. status → `tab:transfer`: "4" (the tables in `main.tex`'s order: Tab. status 1, Tab. results 2, Tab. spatial
    attention 3, Tab. transfer 4);
  - Tab. results → `tab:policy-differences`: "??" (an appendix table, outside the document).
- **The previews.** Each holds one object, so its references point outside it and stay "??". Its second pass reads
  only its own `.aux`. Their PNGs are expected to be unchanged.
- **Heights** are expected to be unchanged: the reference stands on the cell's second line.

**Tests** (red first):
- Changed: in `test_m4_round4.py`, the constant `WORDS` takes the new reason. Its test is red until the input changes.
- New (N = 12 for the round): `heights.json` records two passes and the references. Each reference is found again in
  the committed LaTeX of the seven objects. Its expected number comes from the order in which `main.tex` sets the
  marked copies, read as text (a second route; no TeX runs in CI). Red until the measurement writes the record.

**Expected CI at the tip:** 5,130 collected, 4,619 passed, 511 skipped (N = 12), ceiling "511 (0 to spare)".

**Side by side:** the four images stand if the previews are unchanged. One new image, `tab_status_measured.png`, shows
Tab. status as `main.pdf` sets it, with round 3 on the left and round 4 on the right.

**Commits:** (q) this section; (r) the changed and new tests, run red, then the input, the figure layer and the README;
(s) `manuscript/generated/` written by the command, compared with a fresh clone's output; (t) the packet's addendum.
The gates and the tip checks are as for m–p.

## Round 5 (2026-12-19): the fonts pinned by file, the review's tests M1 and M2, and the corrections

**Brief:** "PAPER MODULE 4: ROUND 5 AND THE MERGE STEP, IN ONE SESSION" (the decisions of 2026-12-19, variant A, which
the author accepted). **Tip before the round:** `5b0cc55`. **Status of this section:** the plan, committed before any
code (commit u). Everything rounds 1–4 required stays in force unless the round-5 brief changes it. The sections above
stay as written and still hold where this one is silent; R5.7 corrects R2.9's reason without changing R2.9.

**Why.** The merge step of 2026-12-19 stopped at `/review`. At `5b0cc55` the contract-reviewer gave VERDICT: FAIL with
one blocking finding (its findings file: `/home/filip/m4-review/merge/FINDINGS.md`, items 25–25d): Fig. networks'
typeface came from the order of matplotlib's font list, not from the code.
- `_latin_modern()` added the three `lmroman10` files and asked for the family "Latin Modern Roman". All eight Latin
  Modern design sizes (5, 6, 7, 8, 9, 10, 12, 17) carry that name, and matplotlib takes the first entry that matches,
  in a list whose order follows the hash seed when the cache is built.
- The committed figure embeds `LMRoman6-Regular` and `LMRoman5-Bold`. Its bytes, and those of its preview and of the
  measurement, reproduce only with the font cache created on 2026-12-17 at 18:34:44 in the session's scratchpad,
  which every build of rounds 1–4 used.

**State checks** (all passed):
- HEAD = origin/task/m4-figures-tables = `5b0cc55` and origin/main = `8fd7bb1`, after a fetch with gc and
  maintenance off.
- The tree is clean, and `core.hooksPath` = `/home/filip/rltraffic/githooks`.
- The whole suite collects 5,130 tests (collection only).

### R5.1 A.1 — the two files

- **The old cache still exists:** `/tmp/claude-1000/s/045177993155/scratchpad/mplcfg/fontlist-v3.11.0.json`, read
  only. It has 108,322 bytes, sha256 `1e52167e…a919` and 259 entries, and was last modified on 2026-12-17 at
  18:34:44. Its first entry of the family "Latin Modern Roman" at weight 400 (index 79) and at weight 700 (index 81)
  are the two faces the committed figure embeds:
  - regular: `/usr/share/texmf/fonts/opentype/public/lm/lmroman6-regular.otf`, sha256 `501396c4…6696`, PostScript
    name `LMRoman6-Regular`;
  - bold: `/usr/share/texmf/fonts/opentype/public/lm/lmroman5-bold.otf`, sha256 `6326fb95…66a1`, PostScript name
    `LMRoman5-Bold`.

  The full sums go into `fonts.json`.
- **One copy of each.** A search of the root file system finds each file once, and `fc-list` lists the same two
  paths. So A.1's case of two copies that differ does not arise.
- **The committed PDFs at `5b0cc55`**, read with `pdffonts` and from the `/BaseFont` names in their bytes, subset
  prefixes removed:
  - Fig. overview and Fig. context embed `LiberationSans` and `LiberationSans-Bold`;
  - Fig. networks embeds `LMRoman6-Regular` and `LMRoman5-Bold`.

### R5.2 A.2–A.3 — `fonts.json` and the figure layer

- **New `manuscript/inputs/fonts.json`** (`m4-fonts/1.0`), read by the figure layer only. It holds:
  - the family Fig. networks asks for, "Latin Modern Roman";
  - the two pinned files, each with its absolute path, sha256, PostScript name and role (regular, bold) in Fig.
    networks;
  - per figure, the exact set of faces its PDF embeds at `5b0cc55`.

  It transcribes no file of `paper/`. `sources.json` does not record it, and no text-layer output changes.
- **The figure layer** (`m4_figures.py`):
  1. Before Fig. networks is drawn, each pinned file must exist and have its sha256 and its PostScript name. A missing
     file or a different sum stops the build.
  2. `_latin_modern()` removes every entry of matplotlib's font list whose family name is "Latin Modern Roman",
     whatever cache it came from, and adds only the two pinned files. It then requires that the family resolves to
     the pinned regular file at weight 400 and to the pinned bold file at weight 700, and stops otherwise. The
     `lmroman10` files are no longer added, and `LM_DIR` goes: the paths come from `fonts.json`.
  3. `_save()`, after writing a figure's PDF, reads the faces the PDF embeds: the `/BaseFont` names in its bytes, with
     the subset prefix removed. If the set differs from that figure's set in `fonts.json`, the build stops. This also
     catches Liberation Sans silently replaced by DejaVu Sans in Fig. overview or Fig. context.

  Nothing else changes: no size, position, colour, text or file name, and no generated file.
- **`check_numbers.py`:** `fonts.json` joins `NOT_A_TRANSCRIPTION`, beside `conclusions.json`. Without that, the check
  would stop on the file's missing source block. Its output does not change, because the files it skips are not
  listed.

### R5.3 A.4 — the check, red

In a `git archive` copy, in a new temporary directory, of the round's staged tree:
- `_latin_modern()` and `LM_DIR` are put back as they were at `5b0cc55` (the family-name selection);
- the one command runs with a new empty `MPLCONFIGDIR`.

The build must stop at Fig. networks with the check's message, which is kept for the packet.

### R5.4 A.5 — reproduction, the round's acceptance

The one command runs seven times, each into a new directory given as an absolute `--out`: `--data-only` with the
project's interpreter, then `--figures-only --measure` with venv-m4 and `TMLR_STYLE_DIR=/home/filip/tmlr-style-file`.
After each, `check_numbers.py --generated <that directory>` writes `numbers_check.json`, so all 63 files `5b0cc55` has
under `manuscript/generated` are compared.
- **Run 1** is in the worktree's normal environment: no `MPLCONFIGDIR` and no `PYTHONHASHSEED`. In this session's
  sandbox, matplotlib then builds its font list afresh in a temporary directory, as its warning says.
- **Runs 2–7** are in a fresh clone of v, with `MPLCONFIGDIR` a new empty directory and `PYTHONHASHSEED` set to 1, 2,
  3, 4, 5 and 6.

In all seven runs, each of the 63 files must equal `5b0cc55`'s byte for byte, and each figure PDF must embed exactly
its faces from `fonts.json`.
- **If any byte differs,** the round stops. The old and the new images go side by side in
  `/home/filip/m4-review/round5/side_by_side/`, both PDFs' faces are listed, and nothing of the generated layer is
  committed.
- **If nothing differs,** no generated file changes in this round, and there is no generated commit.

### R5.5 B — the tests (changed first, new written first; each run red first)

**Changed:** `test_m4_generated.py::test_transcriptions_name_their_source_hash_and_version_line`. The set of JSON files
in `inputs/` gains `fonts.json`, which, like `conclusions.json`, transcribes no file and has no source block. Red until
`fonts.json` exists.

**New:** `tests/test_m4_round5.py`, 3 tests (no skip, no `importorskip`, no xfail; nothing from `output/`, `paper/`,
matplotlib, TeX, CityFlow, the corpus or git history):
1. **Fonts.** Each committed figure PDF embeds exactly the faces `fonts.json` lists for it, read from the PDF's
   bytes. `fonts.json` names the two pinned files, each with an absolute path, a sha256 of 64 hex digits, a PostScript
   name and a role, and Fig. networks' faces are their PostScript names.
   - Red first on the reviewer's swap: in a `git archive` copy, the committed `fig_networks.pdf` is replaced by one
     drawn in another face. That file is the first review's run A output (`LMRoman5-Regular`, `LMRoman6-Bold`).
2. **M1.** In `generated/tables/tab_results.tex`, every cell stands under the right header. The test parses the header
   row. For each of the 13 rows and each column, the cell's number (both numbers on Hangzhou 4×4), its bold and its
   dagger are those `generated/data/tab_results.json` gives for the method the header names, matched by name and not
   by position.
   - Red first on the reviewer's mutant M1, in a copy only: `results_tex` writes the cells in the order DT, BC, IQL,
     %BC under the unchanged header, and the one command runs.
3. **M2.** `generated/numbers_check.json` agrees with `generated/sources.json`. The ids are the same (the printed
   elements). For each id, the object, the rows, the shown string and the value are the same. Where the entry names
   them (every entry without a register anchor), the record and the pointer are the same, rebuilt from `sources.json`
   by the test's own route.
   - Red first on the reviewer's mutant M2, in a copy only: `Elements.terms` redirects one element's pointer
     (`tab_transfer.grid4x4_transferred.fixedtime.registered.point`, `/quantities/113/final/point` →
     `/quantities/113/final/ci95/0`), the one command runs, and `numbers_check.json` stays as committed.

A red run on a mutant comes after A.2 has created `fonts.json`, which the brief allows. It runs in a copy made with
`git archive` of the staged tree.

**Expected CI at the round's tip** (an expectation): N = 3, so 5,133 collected, 4,622 passed, 511 skipped, ceiling
"511 (0 to spare)".

### R5.6 C — the corrections

- **`manuscript/README.md`:**
  - matplotlib 3.11.0 is already pinned, by the optional viz extra in `pyproject.toml` and in `requirements-frozen.txt`
    (since `7aee68f`), and module 4 changes neither file. The figures are drawn with it from venv-m4. The project's
    `.venv` has it too, so the two invocations are a choice.
  - The figures, previews and measurement reproduce byte for byte only with the pinned font files (`fonts.json`: paths
    and sha256) and with Liberation Sans installed, and the build stops otherwise. Before round 5 they reproduced only
    with one old font cache.
  - Every other sentence on these two points is corrected: the interpreters' paragraph, the determinism paragraph, the
    layout table's `inputs/` row, the number check's note on what is no transcription, and the tests' paragraph.
- **This plan:** R5.7 below.
- **The packet:** a round-5 section in commit w, with the first review, the old font cache, the decisions of
  2026-12-19, the round's work and checks, and the AI-assistance record.

### R5.7 A correction of R2.9's reason

R2.9 calls the two invocations "a difference from round 1, forced by the tools", because "the project interpreter has
torch and no matplotlib". That premise is false.
- The project's `.venv` (`/home/filip/rltraffic/.venv`) has matplotlib 3.11.0. Checked on 2026-12-19: `import
  matplotlib` gives 3.11.0, and its `dist-info` is dated 2026-07-09.
- The repository already pins it: the optional viz extra in `pyproject.toml` and `requirements-frozen.txt`, since
  `7aee68f` (2026-08-17).

The tools therefore did not force the two invocations. They stay as built, by choice: `--data-only` with the
project's interpreter, which it needs for torch, and `--figures-only` with venv-m4. R2.9's description of the two
invocations stays true; only its reason was wrong. R2.9 stays as written.

### R5.8 Files

- **Changed** (all added by this branch since `8fd7bb1`): `manuscript/objects/m4_figures.py`,
  `manuscript/objects/check_numbers.py`, `manuscript/README.md`, `tests/test_m4_generated.py`, this plan and the
  packet.
- **New:** `manuscript/inputs/fonts.json`, `tests/test_m4_round5.py`.
- **Unchanged:** every file under `manuscript/generated/`.
- **Outside the repository:** `/home/filip/m4-review/round5/` (the second review's findings file, and side-by-side
  images only if a byte differs) and new temporary directories.

### R5.9 Order and commits

- (u) this section;
- (v) the changed and new tests, run red; then `fonts.json`, the figure layer, `check_numbers.py`'s skip and the
  README; a rebuild into a new directory, compared with `5b0cc55`'s files; the tests green; A.4's red check and the
  mutants' red runs, in `git archive` copies;
- A.5's seven runs, from a fresh clone of v;
- (w) the packet's round-5 section.

As in round 4:
- Subjects begin "M4 round 5"; files are staged by name; no trailer; each commit uses
  `git -c gc.auto=0 -c maintenance.auto=false commit`; the gates run at every commit.
- Nothing is deleted, nothing is reset, amended or rebased; a fix is a new commit on top, and only for a failure of
  this round's own checks.

Then the brief's merge part: the checks at w, a second `/review` at w (the contract-reviewer, its findings file
`/home/filip/m4-review/round5/FINDINGS.md`), and the merge record, commit x, only if that review passes. Nothing is
pushed, tagged or merged.

## Round 6 (2026-12-19): documentation only, after the second `/review`

**Rulings:** "RULINGS ON THE STOP AT w (2026-12-19)", from the experiments master, accepted by the author and the paper
master. All rules of the round-5 brief stay in force; the rulings change only what they name. **Tip before the round:**
`68a848e` (w), which the author pushed. **Status of this section:** the plan of commit y, committed with it. The
rulings make round 6 one docs commit with no code change, so this section was written with y, after the proof (R6.3)
ran. The sections above stay as written; R6.2 corrects R5.7 without changing it.

**Why.** At w the second `/review` gave VERDICT: PASS-WITH-NOTES, with no blocking finding (its findings file:
`/home/filip/m4-review/round5/FINDINGS.md`). The session recommended "fix first", because two of its non-blocking
findings, both confirmed by the session, showed round 5's corrections to be wrong or incomplete:
- finding 2: round 5's "a choice, not a need" (the README, R5.7) does not hold for the bytes. Drawn with the project's
  `.venv`, `fig_overview.pdf`, `fig_context.pdf` and `measure/main.pdf` differ from the committed files;
- finding 1: the README's figure command stops on the author's machine, whose default matplotlib font cache predates
  Liberation Sans.

Finding 3 adds that the README's conditions for byte identity are necessary, not sufficient. The rulings: fix these
three now, in documentation only, in one commit y on w and before the merge record x. There is no third `/review`, and
x records this.

**State checks** (all passed): after the fetch with gc and maintenance off, HEAD = origin/task/m4-figures-tables =
`68a848e` and origin/main = `8fd7bb1`; the tracked tree is clean; `core.hooksPath` = `/home/filip/rltraffic/githooks`.

### R6.1 What y changes

- **New `manuscript/figure_environment.txt`** (ruling 2a), read by no code. It records the figure environment on the
  author's machine as read on 2026-12-19:
  - the Python version, and every package of `/home/filip/venv-m4` with its version, read with `importlib.metadata`
    (nothing installed);
  - the pdfTeX and poppler versions;
  - pointers to `generated/measure/heights.json` (the TMLR commit and the `.sty`'s sha256) and to `inputs/fonts.json`
    (the Latin Modern files);
  - the date.

  It also records, as read only, the Liberation Sans package and the two files matplotlib resolves, with their sha256.
- **`manuscript/README.md`:**
  - **Ruling 2b.** The sentence "The project's `.venv` has matplotlib 3.11.0 too, so the two invocations are a choice,
    not a need; round 5 corrected the reason round 2 gave." gives way to the facts:
    - the `.venv` also has matplotlib 3.11.0;
    - drawn there, two figure PDFs and `main.pdf` come out with other bytes, while the faces, the PNGs, the previews and
      `heights.json` stay the same;
    - the environments differ in fontTools (4.63.0, 4.69.1) and in other packages;
    - so the figure step runs in venv-m4, whose package set `figure_environment.txt` records.
  - **Ruling 3.** The documented figure command sets `MPLCONFIGDIR` to a new empty directory. The README says why (a
    stale cache: the author's of 2026-06-24, with `fonts-liberation` installed on 2026-12-17) and how to read the stop.
    It also says that a stopped build leaves its files in `--out`, whose default is `manuscript/generated`, so that a
    check builds into a new directory. The documented commands therefore write into a new folder (`--out "$OUT"`,
    `--generated "$OUT"`) and end with a `diff -r` against `manuscript/generated`. The code and its stop message stay
    as they are.
  - **Ruling 4.** The README lists the five conditions for byte identity on the author's machine. On another machine
    the build still checks the faces and no number depends on them, but the bytes may differ. The tests' paragraph now
    says that `heights.json` does not record the font checks (finding 7).
  - A short note on round 6, and a row for `figure_environment.txt` in the layout table.
- **This plan:** this section. **The packet:** a round-6 section.

No code, test or generated file changes.

### R6.2 A correction of R5.7

R5.7 concluded that the tools did not force the two invocations, which "stay as built, by choice"; R5.6 and the README
said "a choice". That holds for the interpreters, not for the bytes.
- The project's `.venv` imports matplotlib 3.11.0. Drawn there, the figures embed the same faces, and the PNGs, the
  previews and `heights.json` come out the same.
- But `fig_overview.pdf`, `fig_context.pdf` and `measure/main.pdf` come out with other bytes. The two environments
  differ in fontTools (4.63.0 in the `.venv`, as `requirements-frozen.txt` pins it; 4.69.1 in venv-m4), which
  matplotlib uses to subset the PDFs' Type 42 fonts. They also differ in Pillow, contourpy, kiwisolver, pyparsing,
  packaging and python-dateutil.

So the figure step needs venv-m4 for byte identity, and `manuscript/figure_environment.txt` records its package set.
The data step still runs with the project's interpreter, which it needs for torch. R5.7 stays as written; where it says
"by choice", this section holds.

### R6.3 The proof

No code changes, so A.5's seven runs are not repeated (ruling 6). Two checks run, each into a new directory:
1. **The README's new command block, exactly as written, once.**
   - The block is taken from the edited README by a script, not retyped, and run with `bash` from the root of a fresh
     clone of w, which carries the same code as y.
   - A clone has no `.venv`, so the clone's `.venv` is a link to the project's `/home/filip/rltraffic/.venv`.
   - `TMPDIR` points into the run's own new folder, so `mktemp -d` makes the output folder and the `MPLCONFIGDIR` there.

   Expected: 63 of 63 files identical to w's, with the faces as in `fonts.json`.
2. **The same figure command, with `MPLCONFIGDIR` pointing at a copy of the author's stale cache.** The cache is
   copied into a new directory first, and the original is never pointed at. Expected: the build stops as the README
   says. The copy and the original are compared before and after.

### R6.4 Files

- **Changed** (all added by this branch since `8fd7bb1`): `manuscript/README.md`, this plan and the packet.
- **New:** `manuscript/figure_environment.txt`.
- **Unchanged:** every code file, every test and every file under `manuscript/generated/`.
- **Outside the repository:** new temporary directories only. `~/.cache/matplotlib` is only read, to copy its cache.

### R6.5 Order and commits

- **(y):** the four files, after the proof.
  - The gates run as at every commit: the English gate, the frozen-files guard, `check_test_hygiene.sh` on the changed
    test files (there are none) and the inventory check.
  - The subject begins "M4 round 6, y (docs):". Files are staged by name, there is no trailer, and the commit uses
    `git -c gc.auto=0 -c maintenance.auto=false commit`.
- **At y:** `tests/test_m4_*.py` run twice with none skipped (in the worktree, and in a shallow clone of y with the
  variables unset). The collected count must be 5,133, and `git diff --name-status 8fd7bb1..HEAD` must list additions
  only.
- **Then the merge record x,** as the round-5 brief's steps 7–10 with the rulings' changes (ruling 8):
  - x builds on y;
  - the review file also files the first review's report verbatim;
  - both findings files are filed verbatim, with one sentence on the file name the first one quotes;
  - point (1) of the Decisions-Log row reads as ruling 2d gives it.

  Nothing is pushed, tagged or merged.
