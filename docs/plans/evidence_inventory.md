# EVIDENCE INVENTORY — the plan (step 1): the paper master's tasks 1.1 and 1.4

**Status.** Step 1 of the task: **the plan only**. No generator code, no table and no test exist on this branch, and
nothing reaches `main` before the paper master approves this plan. Every number below was produced by a read-only
command run in this session (2026-12-06); the commands are the survey scripts named in section 10.

**Branch.** `task/evidence-inventory` (worktree `/home/filip/rltraffic-inv`), base
`d5a489d526d3a528f8cfa52ebb5de22751e3a7a6`, equal to `origin/main` after `git fetch` on 2026-12-06, tracked tree clean
(`git status --porcelain --untracked-files=no` printed nothing).

**Label.** Written after every result. It registers nothing, scores nothing and recomputes nothing: every status below is
copied from a registered verdict or an amendment, with its source.

**Corrections, 2026-12-06** (the second commit on this branch; `7465012` is pushed and is not amended). The advisor's
review of `7465012` found two places whose numbers contradicted the plan's own counts. In both, the wrong numbers came
from the first draft, written before the scripted counts, and survived when those counts were spliced in nearby:

- **Section 6, the scope note:** "29 of the 94 files are cited directly … The other 65" is now **30** and **64**. 30 is
  right by three routes (`recount_fixes.py`, section 10): the starting set of the input closure (`closure_fixed.json`),
  table F's non-empty "register rows" or "H rows" cells, and the union of the files cited in tables R and H. 26 are
  cited by register rows, and 4 only by H rows.
- **Section 9, D4:** "`register_check.py`, cited by 23 rows" is now **24**, as section 6's R5 says. 21 rows cite the
  script (1–7, 9–14, 16, 20, 21, 23–26, 29) and 3 cite only its JSON (17, 18, 31). This holds by two routes: the Evidence
  column of `LOGIC_M2.md` 2.21 (sha256 checked again) and table R of this plan.

Apart from this note and the recount script's row in section 10, nothing else changed.

## 0. The inputs, pinned

| input | version | sha256 | how it was read |
|---|---|---|---|
| `PREREGISTRATION.md` | at `d5a489d`; section 12 holds A1–A27 with A22.1 and A26.1 (29 rows, newest first; A4's row opens with its supersession note) | `5381dd9c732159c0b588f3d2982d2339862e6f81924e10c05224f646d64a8518` | `git show d5a489d:PREREGISTRATION.md` |
| the claims register `paper/LOGIC_M2.md` | **version 2.21** (its version line, dated 2026-12-06); it reads the repository at `1c0b260` (from its version 2.17) | **`2aa3ef49cff1d7ee777e8ec8d1e9ca11fefa9be8a11c53b53c1f02ed7126c68c`** — equal to the brief's | only through `RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper`; nothing under `paper/` is written |
| `paper/register_check.py` (paper track, untracked) | handed over to `paper/` at register version 2.13 | `e42e93d457ef3961dbf382657030fc32a7506a1381aaee7a54c14fe9a999a2b1` (33,143 bytes) | read only, for section 6 |
| `paper/register_check.json` (paper track, untracked) | as above | `4738222a96347194cc56135807489a6155d70b2130dda01154224654b822b6c5` (54,945 bytes) | read only, for section 6 |
| `docs/data/` | the 94 tracked files at `d5a489d` | per file, in the generator's output | `git ls-tree -r d5a489d docs/data` |

"A0" in the brief is read as the tagged registration body (sections 1–11 at `v0.1-prereg`): section 12 has no row named
A0.

## 1. The table: three linked tables

The master's sentence names two kinds of row: hypotheses, and results. Provenance (task 1.4) belongs to files. So the
inventory has three tables in one JSON, linked by stable ids, and the Markdown renders each:

- **H**: one row per registered hypothesis clause, prediction, forecast, expectation and gate (section 4);
- **R**: one row per register row (31);
- **F**: one row per tracked file under `docs/data/` (94 today, apart from the inventory's own files).

An H row and an R row never restate a number. They point at F rows, and the F row carries the file, its commits, its
clean-tree evidence and its seeds.

### 1.1 Table H — columns

| column | source | when the source is missing | when two sources disagree |
|---|---|---|---|
| `id` | assigned here (section 4.2), declared in the committed declaration file (section 7) | none possible | none possible |
| `registered_in` | `PREREGISTRATION.md`, cited **by section, amendment and part** (`A24(e)`), never by line (CLAUDE.md section 2) | the row cannot exist | not applicable |
| `standing` | the registering text: confirmatory (section 2, A20(e)), exploratory (A24(f)), expectation, direction, forecast (A6), gate (section 9) | `QUESTION` (section 4.3) | the newer amendment's part, only where it says it changes the standing; otherwise `QUESTION` |
| `status` | exactly one of `confirmed`, `refuted`, `withdrawn`, `not computed`, by the rule of section 4.1 | `not computed` only where section 4.1 says so; otherwise `QUESTION` | `QUESTION`; the generator refuses to build while one is open |
| `status_source` | the amendment part, plus the artifact, the JSON pointer and the value read there (example: `p5_3c_context_sweep.json#/confirmatory/family/outcome = "iii"`) | the row is `not computed` or `QUESTION` | listed as a disagreement; none is resolved by the generator |
| `files` | the F rows holding the verdict and its numbers (declared; the test checks that each pointer exists) | empty, and said so | not applicable |
| `commits` | the union of those F rows' commits | `none recorded` | each commit kept with its F row |
| `seeds`, `held_out_draws` | section 3 | section 3 | section 3 |
| `register_status` | the register's "Status of each registered hypothesis" (H1–H4 only), by version and hypothesis | `not covered` | listed in section 4.4 |

### 1.2 Table R — columns

| column | source | when the source is missing | when two sources disagree |
|---|---|---|---|
| `row` | the register's own row id (1–31; the file's order is 1–12, 31, 13, 14, 30, 15–29), with the register's version and sha256 | the committed declaration holds the transcription; CI has no `paper/` | the gated test fails on any difference between the transcription and the file |
| `label` | the register's "Label" column, its first clause only (`registered test`, `exploratory`, `not claimed`) | `none` | the file wins; the declaration is corrected |
| `h_rows` | the register's "Registered hypothesis" column, mapped by hand to H ids (section 5.3) | `-` | listed in section 4.4 |
| `files` | the `docs/data` files the "Evidence" column names, transcribed into the declaration | `none` | the gated test re-parses the column and fails on a difference |
| `other_sources` | every source in the "Evidence" column that is not under `docs/data/`: `register_check.py` / `.json`, the paper module's own computations, the 2026-11-09 results check's tables R1–R8, `docs/returns/`, `docs/plans/`, `output/`, external documents | `none` | not applicable |
| `commits`, `seeds`, `held_out_draws` | the union over its F rows | as F | as F |
| `provenance` | derived: `in the repository` iff every file has 1.4 class P and every other source is in the repository; otherwise the list of gap codes (section 6) | not applicable | not applicable |

### 1.3 Table F — columns

| column | source | when the source is missing | when two sources disagree |
|---|---|---|---|
| `path` | `git ls-files docs/data` at the generating commit, minus the inventory's own three files | not applicable | not applicable |
| `kind`, `bytes`, `sha256` | the file | not applicable | not applicable |
| `format_version` | the file's `format_version` or `format` field | `null` | both kept |
| `writer` | the module that defines the format constant (`git grep -F` of the value over the code) | declared by hand with its source (a packet), else `unidentified` | the declaration wins only with a cited source |
| `role` | the file's own `role` field, else declared: result, declaration, audit, reference, diagnostic | declared | the file wins |
| `code_commits` | every value under a commit-like key (section 2.1), plus every 40-hex run elsewhere in the file, each with its JSON pointer and its role: write time, run time, measurement, input, or plan tag | `none recorded` | all kept with their pointers, and the row is flagged `commit_disagreement`; never collapsed into one |
| `commit_resolution` | `main` (an ancestor of `origin/main`), `elsewhere` (an object in the repository, not an ancestor), `absent` (`git cat-file -e` fails); abbreviated ids resolved with `git rev-parse --verify <id>^{commit}` | history unavailable: the committed history file (section 7) holds it | not applicable |
| `clean_tree` | a flag recorded at write time (pointer, value, and the helper's definition of "dirty"), or a writer guard (module, commit, line), or `none` | `none` | the recorded flag wins, because it is the run's own record; the row is flagged |
| `recompute_tests` | the tests that rebuild the file or its values: node id, byte for byte or value level, and the gate that skips it in CI | `none` | not applicable |
| `added_in`, `last_changed_in` | `git log --diff-filter=A` and `git log -1`, both **without** `--follow` (section 2.1(c)) | history unavailable: the committed history file | not applicable |
| `packets_reviews` | `docs/returns/*.md` and `docs/reviews/*.md` that name the path | `none` | not applicable |
| `register_rows`, `h_rows` | back-references from R and H | `-` | not applicable |
| `inputs` | the `docs/data` files this file names as its inputs (`inputs`, `source`, `*_record` fields, with their sha256 where recorded) | `none` | a recorded sha256 that differs from the input's current sha256 is flagged |
| `seeds`, `held_out_draws` | section 3 | section 3 | section 3 |
| `class_1_4` | P (proof), S (support only) or N (nothing), by the rule of section 2.2, with the gap codes of section 6 | not applicable | not applicable |

## 2. The code commit and the clean tree

### 2.1 The four routes

**(a) Fields in the file.** The survey found commits under 19 leaf key names: `code_commit`, `git_commit`,
`written_at_git_commit`, `measurement_git_commits`, `unreachable_measurement_commits`, `collected_by_git_hashes`,
`git_hash`, `chunk_code_commits`, `cell_commits`, `commit`, `commit_full`, `plan_tag_commit`, and keys named after a
role (`anchor`, `confirmatory`, `grid4x4_confirmatory`, `rest`, `p7_3c_controls`, `p7_3c_primary`,
`p7_3c_reproduce`). They mean different things, and the generator records the role:

- **Which tree.** `offline/dt_gate.runtime_provenance` (lines 626–688 at `d5a489d`) takes `git rev-parse HEAD` in the
  **process's working directory**. A run started from a run worktree or a detached head can therefore record the main
  tree's HEAD rather than the code that ran. The project met this three times: BRIEF_31 A2, review P8.4a BL-2 and
  BRIEF_47 G.5. A commit is evidence of the code only where the helper reads the code root.
- **Which "dirty".** Four definitions exist:
  - `dt_gate`'s `git_dirty` (added 2026-08-28, BRIEF_30 C2) is `git status --porcelain`, untracked files included;
  - `final_statistic`'s `code_dirty` uses `--untracked-files=no`;
  - `admission_probe` records `git_dirty` and a `code_dirty` that excludes `docs/`;
  - `transfer_curve` uses the strict form.

  A flag is read under its own writer's definition, never under a common one. This is why
  `p8_4a_admission_escalated.json` holds `git_dirty: true` with `code_dirty: false`. It is also why every P4-era file
  carries a commit but no flag: the flag did not exist yet.
- **Commits taken from somewhere else.** The P9.1 artifacts record their training code commits by rule G.2 of BRIEF_46
  ("a run's code commit is its session's"), read from `output/p9_1_runs/train_capture.txt` (`code_commit_source`).
  `p9_2_stage2_iql_t_pins.json` takes its commit from the same capture. Two such ids are stored abbreviated
  (`140149e`, `cb61ee7`); their full forms appear nowhere under `docs/data`.

**(b) A guard in the writer.** A guard counts only if all of these hold:

- it is present in `git show <recorded commit>:<module>`;
- it guards the code path that wrote the file;
- it refuses (raises or exits) rather than warns;
- it has no silent escape. An escape flag counts as silent unless the file then records `dirty: true`, as
  `--allow-dirty` does in `context_sweep`.

The survey (`survey_guards.py`) checked the 29 JSON files that record a commit and no flag:

- **25** have a writer with **no tree check of any kind** at the recorded commit: the twenty P4-era files (`p4_3_*`,
  `p4_4_*`, `p4_5_*`, `p4_6_*`, `p4_7_*`, `p4_dt_config`, `p4_gate`, `p4_heldout_thresholds`,
  `p4_secondary_training_draws`, `p4_training`), `p5_3a_rtg_probe`, `p7_0_gate`, both `p8_3_*` files and
  `p0_baselines_horizon/results.json`.
- **1** has a refusal guard: `p5_3c_train.json`, whose writer `context_sweep` at `8327128c` refuses a dirty code tree
  on the train path.
- **1** records a flag only under `output/`: `p7_3c_finetune.json`. The writer `few_shot` at `42119554` writes
  `git_dirty` into each run's `runtime` block, which the committed file does not carry.
- **1** has a guard on the cells but no recorded extraction commit: `p8_1_context_sweep_cells.json`.
  `context_sweep` at the chunk commit `9c4603ca` refuses a dirty code tree on the cell path (line 857). The extraction
  into `docs/data` was done by `final_statistic`, whose commit the file does not record. The file was added at
  `0261a90c` together with that code.
- **1** has an unidentified writer: `p9_2_stage2_iql_t_pins.json`. Its format `p9.2-iql-t-pins/1.0` is defined in no
  module at `d5a489d`.

**(c) The commit that added or last changed the file, with its packet or review.** `git log --follow` is **unreliable
here**: its similarity-based rename detection named a false add commit for 7 files (`p4_7_declaration`, `p4_7_grid`,
`p4_7_selection_diagnostics`, `p5_2_declaration_fixedtime`, `p5_2_declaration_maxpressure`, `p5_2_declaration_random`,
`p9_4_zero_shot`). The generator uses `--diff-filter=A` and `git log -1` without `--follow`.

A recorded code commit **need not be an ancestor of the add commit**. Runs execute in run worktrees on sibling branches
that merge later. Five files record a commit that is not an ancestor of the commit that last changed them:
`p5_3c_train`, `p7_3c_finetune`, `p8_4a_admission`, `p8_4a_admission_escalated`, `p9_2_stage2_iql_t_pins`.

**(d) A test that recomputes the file from committed inputs.** The reference is `tests/test_p8_1_recompute.py`:

- it rebuilds `p8_1_final_statistic.json` byte for byte from the committed records with HEAD's code, and runs in CI;
- its provenance block is copied from the committed file, not recomputed;
- its command-line guard tests skip in CI's shallow, tagless checkout.

Most other byte-for-byte rebuilds are **T-regress** tests gated on the run directories (`RLTRAFFIC_OUTPUT_ROOT`,
`T_REGRESS_READY`) or on git history. **Survey: 1 file is rebuilt in full in CI; 20 are rebuilt in
full only under a gate; 28 have value-level checks or copies only; 45 have no test that reads their values.**
Section 5.2 gives the census, and the per-file column is in section 5.4.

### 2.2 What counts as proof for 1.4, and why

Task 1.4's second half, "none was produced on uncommitted code", is a statement about **the moment the file was
written**. Only two kinds of evidence can prove it:

- evidence created at that moment, by the program itself;
- evidence that makes the moment irrelevant.

Documents written afterwards can support it but cannot prove it.

| class | evidence | why |
|---|---|---|
| **P(d)** proof | an **ungated** CI test rebuilds the file **byte for byte** from committed inputs with committed code | The moment stops mattering: whatever tree wrote the file, committed code reproduces it exactly. It proves reproducibility on HEAD's code, not on the recorded commit's. For 1.4's purpose, a number resting on committed code, that is enough. |
| **P(a)** proof | a recorded commit that resolves in the repository, **plus** a clean flag `false` written at that moment by a helper whose definition covers the code that ran, reading the code root rather than a different working directory | the program's own record, made at the moment |
| **P(a+b)** proof | a recorded commit, **plus** a refusal guard on the writing path, present at that commit and without a silent escape | at that commit the file could not have been written from a dirty tree |
| **S** support only | (c) the add commit with its packet or review | written afterwards; they cite the moment but do not record it |
| S | (b) a guard with no recorded commit | the version of the guard that ran is unknown |
| S | a commit with no flag and no guard | it names the code, not its state |
| S | a **gated** byte-for-byte rebuild (T-regress) | proof when it runs, but CI never runs it. Decision D3: does a recorded local run with its output tail make it proof? |
| S | a value-level recompute, or a reviewer's regeneration of one block (P8.4b's contrasts) | it covers values or one block, not the file |
| **N** nothing | no commit, no flag, no guard and no rebuild | — |

A flag that says `true` is never proof, whatever else exists. It is listed with its meaning (section 6, R3).

## 3. Seeds and held-out draws

**The rule.** For an H row or an R row:

- `seeds` is the number of **training seeds** of the learners whose numbers the row uses;
- `held_out_draws` is the number of evaluation draws from the held-out pool 1000–1099, written beside it.

**Sources, in order:**

1. **The file.** Two routes are taken and must agree (`survey_seeds.py` ran both):
   - the cell's declared `seeds` and `draw_ids` / `n_draws`;
   - the distinct `seed` and `draw_id` / `draw` values in its records.
2. **The experiment's plan** (`docs/plans/<task>.md`), used where the file holds only aggregates.
3. **The registration**, used only to state the registered minimum beside the count, never instead of it:
   - section 8: at least 5 seeds and at least 20 held-out draws;
   - A27: seeds 101/202/303/404/505 and draws 1000–1099.

**When the source is missing:** `not recorded`, and the row is flagged. A count is never inferred from a neighbouring
file. **When sources disagree:** the file wins over the plan, and the disagreement is listed.

**What is not a training seed.** Some values under `seed` keys are not training seeds. The survey found:

- engine seeds (P7.3a's engine seeds 1000–1004, which make `p7_3a_zero_shot.json` show 10 distinct `seed` values);
- bootstrap seeds (P8.1's 20261128, which makes `p8_1_final_statistic.json` show 6);
- flow-generation seeds.

The generator therefore classifies a seed by the pointer it sits under, declared per writer, never by its value.

**The survey's result.** Almost every result is **5 training seeds (101–505) × 100 held-out draws (1000–1099)**. The
exceptions are recorded per file in section 5.4:

- `p0_baselines*` have 3 seeds (101, 202, 303) and no held-out pool;
- `p8_4a_admission.json` has 10 draws (1000–1009);
- `p8_4b_g0_reference.json` has 3 seeds × 4 draws;
- `p9_3_engine_att_gate.json` has 1 seed × 3 draws;
- deterministic behaviour policies (fixed-time, MaxPressure) carry `seeds: []`;
- P8.3's D4RL calibration has 5 seeds and no draws;
- tuning and calibration probes use the training pool (1–5) and the probe pool (201–300).

The D4RL count includes no "draw".

## 4. Statuses

### 4.1 The rule

Each H row gets exactly one status, **copied**. Nothing is recomputed: the generator reads strings and booleans at
declared pointers.

1. **`withdrawn`** iff an amendment withdraws it (A25(a)).
2. **`not computed`** iff either:
   - no artifact under `docs/data` carries the registered verdict and no amendment states one; or
   - an amendment says the test was not run or is deferred (A24(h)).
3. **`confirmed`** iff the registered verdict is the passing branch of the registered rule: HOLDS, HELD, PASS, criterion
   (i) MET, `ci95_entirely_satisfies: true`, "matches", `held: true`, or `passed: true`.
4. **`refuted`** iff it is the failing branch: REFUTED, FAILED, H4 FAILS (A26 outcome (iii)), or `refuted: true`.
   `ci95_entirely_satisfies: false` counts only where the governing amendment reads it as a refutation (A19(a)).

**Every other value is not mapped.** VOID, NOT RESOLVED, "inconclusive at this power", "not scored", a gate branch that
did not resolve, and an expectation with no verdict by design all go to the master as a question with options (section
4.3). There is no fifth status. The generator refuses to build while a question is open, so step 2 starts after the
rulings.

**Precedence.** Where an amendment and an artifact both state a verdict, they agree today. A27(f) keeps "the
registered ρ and the H3 verdicts" as the record, so the aligned-anchor re-scorings in `p9_2_sumo_anchors.json` are
reported **beside**, never in place.

### 4.2 The draft H table

Below, "5 × 100" means 5 training seeds × 100 held-out draws. Rows marked **Qn** await a ruling.

| id | registered in | standing | draft status | source of the status | files | seeds × draws |
|---|---|---|---|---|---|---|
| H1.1 | section 1 H1, first clause; section 2: Spearman per headline scenario | confirmatory | **not computed** | No artifact carries the test. The only Spearman under `docs/data` is a different statistic: a selection diagnostic in `p4_6_grid.json` and `p4_6_selection_diagnostics.json`, ρ = −0.9967 between stream return and own-tier difficulty. See Q12 on A25(e). | none | — |
| H1.2 | section 1 H1, second clause ("stitching") | no registered test | **Q1** | register rows 5 and 31: descriptive only | p9_1_exposure_parity, p9_1_random_fresh, p9_1_iql_targets, p9_3_hz4x4 | 5 × 100 |
| H2 | section 1 H2; section 2 (2×2 interaction) | confirmatory, withdrawn | **withdrawn** | A25(a): "withdrawn from this paper's confirmatory set … retained as the specification of the test that was not run" | none | — |
| H3.1-hz1x1 | section 1 H3, clause 1; section 2, per paired scenario | confirmatory | **confirmed** | A19(a), clause 1 HOLDS; `p7_3a_zero_shot.json#/h3/clauses` (e_sumo, clause 1) `ci95_entirely_satisfies = {mappo1000: true, mix50: true}` | p7_3a_zero_shot (p9_2_sumo_anchors beside) | 5 × 100 |
| H3.1-grid | clause 1; A20(e) | confirmatory on this scenario | **confirmed** | `p7_3d_grid4x4.json#/h3/clauses` (clause 1, e_sumo) `ci95_entirely_satisfies = true`, status "CONFIRMATORY on this scenario (A20(e))"; A24 restates it | p7_3d_grid4x4 | 5 × 100 |
| H3.2-hz1x1 | clause 2, "worse than MaxPressure" | registered direction (register row 14) | **refuted** | A19(a), clause 2 REFUTED; `p7_3a_zero_shot.json#/h3/clauses` (e_sumo, clause 2) `ci95_entirely_satisfies = {false, false}` | p7_3a_zero_shot | 5 × 100 |
| H3.2-grid | clause 2 on grid4x4 | "reported as the inequality it is (A20(e)); not scored" | **Q2** | `p7_3d_grid4x4.json#/h3/clauses` (clause 2) status; A24 says the inequality holds; beside (A27(f)), `p9_2_sumo_anchors.json#/h3_summary/cityflow_grid4x4` is HELD under the registered and `mpperlink` pairs and FAILED under both `mp1to1` pairs | p7_3d_grid4x4, p9_2_sumo_anchors | 5 × 100 |
| H3.3-hz1x1 | clause 3, "closes substantially by k = 100" | declared VOID (A19(a)) | **Q3** | A19(a); `p7_3a_zero_shot.json#/h3/third_clause` "is NOT tested by this artifact"; A24(h): the hz1x1 few-shot curve is "registered, deferred and not cancelled" | p7_3a_zero_shot | — |
| H3.3-grid | clause 3; A24(d), (f) | exploratory (A24(f)) | **confirmed** | A24(d) criterion (i) MET: `p7_3c_grid4x4.json#/clause_3/verdict = "(i)"`. Note: `p7_3d_grid4x4.json#/h3/clause_3` says "void (A19)"; it was written before A24, which names P7.3c's criterion. | p7_3c_grid4x4, p7_3d_grid4x4 (p9_2_sumo_anchors beside) | 5 × 100 |
| H4 | section 1 H4; section 2; A26(d) | confirmatory | **refuted** | A26(d) outcome (iii), "H4 FAILS"; `p5_3c_context_sweep.json#/confirmatory/family/outcome = "iii"` | p5_3c_context_sweep, p5_3c_train, p8_1_context_sweep_cells | 5 × 100 |
| G-P4.2 | section 9, P4.2 gate | gate | **confirmed** | `p4_gate.json#/gate_verdict = "PASS"`; A7(i): passes under both readings of `ATT_best_online`; beside, `p8_4b_rederivation.json` V1 PASS under both definitions | p4_gate, p8_4b_rederivation | 5 × 100 |
| G-P7.0 | section 9, P7.0 gate | gate | **Q4** | `p7_0_gate.json#/branch/branch = "C"`: did not resolve (A2, A4 failed) | p7_0_gate | no learner |
| G-P4.4 | section 9, P4.4 gate; A6 decision rule | gate | **confirmed** | `p4_4_baselines.json#/comparisons/madt_vs_bc/verdict = "matches"`; beside, `p8_4b_rederivation.json` V2 `within_delta` under both definitions | p4_4_baselines, p8_4b_rederivation | 5 × 100 |
| F-A6 | A6, the forecast "BC lands within δ of the DT on the paired held-out mean" | forecast | **confirmed** | `p4_4_baselines.json#/registered_forecasts/primary_bc_within_delta_of_the_dt/held = true` | p4_4_baselines | 5 × 100 |
| E-A17d | A17(d), the direction "calibrated ≥ naive, the difference larger on mix50" | direction for an exploratory contrast | **Q5** | `p7_3a_zero_shot.json#/contrast/status = "exploratory"`; the file stores the differences and no verdict | p7_3a_zero_shot | 5 × 100 |
| E-A19b | A19(b): "ρ degrades monotonically with k" on hz1x1 | expectation, exploratory | **not computed** | A24(h): the hz1x1 few-shot curve was not run; no artifact exists | none | — |
| E-A22 | A22(d): the expectation on record is NON-TRIVIAL | expectation | **refuted** | `p5_2_spatial_footprint.json#/summary/verdict = "TRIVIAL"` against A22(d)'s expectation | p5_2_spatial_footprint | 5 checkpoints × 200 windows |
| E-A22.1 | A22.1: influence at two and three hops is expected and reported per hop, with no threshold and no verdict | expectation without a verdict | **Q6** | A22.1 | p5_2_spatial_footprint | — |
| E-A24e-total | A24(e): the total effect is non-decreasing across 0 → 5 → 20 → 100 | expectation, exploratory | **refuted** | `p7_3c_grid4x4.json#/adjacent_steps/steps` "total 0->5" `refuted = true` | p7_3c_grid4x4 | 5 × 100 |
| E-A24e-adapt | A24(e): the adaptation effect is non-decreasing across 5 → 20 → 100 | expectation with a refutation-only rule | **Q7** | "adaptation 5->20" and "adaptation 20->100": `refuted = false` | p7_3c_grid4x4 | 5 × 100 |
| G-A26c | A26(c): the reference gate (the K = 20 rows equal under `==`) | gate | **confirmed** | `p5_3c_context_sweep.json#/reference_gate/passed = true` (n_compared 500) | p5_3c_context_sweep, p4_k20_att_engine_rows | 5 × 100 |
| E-A26e-mappo1000 | A26(e): outcome (ii) expected; refuted iff T2 and T3 both reject | expectation with a refutation-only rule | **Q7** | `…#/expectations/mappo1000/verdict = "held"`, with `observed_outcome = "iii"` | p5_3c_context_sweep | 5 × 100 |
| E-A26e-mix50 | A26(e): K ∈ {1, 2} materially below K = 20 | expectation, exploratory | **refuted** | `…#/expectations/mix50/verdict = "refuted"` | p5_3c_context_sweep | 5 × 100 |
| E-A26.1a | A26.1(a): equality of the sweep's K = 20 arm with P4's checkpoints is "likely" | expectation | **confirmed** | `p5_3c_train.json#/k20_reproduction/record/subjects/*/all_equal = true` (5 of 5 seeds, both subjects) | p5_3c_train | 5 |
| P-A27d-P3a | A27(d), P3a | prediction | **confirmed** | `p9_1_random_fresh.json#/p3a/hz1x1/verdict = "HELD"` and `#/p3a/grid4x4/verdict = "HELD"` | p9_1_random_fresh | 5 × 100 |
| P-A27e-1 | A27(e), order contrast `bc_top10 < bc` (hz1x1, `mix_m1000_m500`) | prediction | **confirmed** | `p9_1_mixture.json#/predictions/orderings/contrasts/0/verdict = "HELD"` | p9_1_mixture | 5 × 100 |
| P-A27e-2 | A27(e), `bc_top10 < iql` | prediction | **Q8** | `…/contrasts/1/verdict = "NOT RESOLVED"` | p9_1_mixture | 5 × 100 |
| P-A27e-3 | A27(e), `iql < dt` | prediction | **confirmed** | `…/contrasts/2/verdict = "HELD"` | p9_1_mixture | 5 × 100 |
| P-A27e-4 | A27(e), `dt < bc` | prediction | **Q8** | `…/contrasts/3/verdict = "NOT RESOLVED"` | p9_1_mixture | 5 × 100 |
| P-A27e-5s | A27(e): every arm within 5 s of `bc_top10` | prediction | **confirmed** | `p9_1_mixture.json#/predictions/within_5_s/verdict = "HELD"` | p9_1_mixture | 5 × 100 |
| P-A27g-mappo1000 | A27(g): the 40,000-step order holds at 100,000 steps (six pairs) | prediction | **Q8** | `p9_1_budget.json#/tiers/mappo1000/concordance/att_engine/verdict = "NOT RESOLVED"` (dt–bc NOT RESOLVED; five pairs HELD) | p9_1_budget | 5 × 100 |
| P-A27g-mix50 | A27(g) on mix50, an exploratory extension | prediction | **confirmed** | `…/tiers/mix50/concordance/att_engine/verdict = "HELD"` | p9_1_budget | 5 × 100 |
| S10-collapse | section 10: "MADT collapses on grid4x4", the expected hard case | expectation without a test or threshold | **Q9** | register row 6: "an expectation without a test or threshold" | p9_1_exposure_parity, p9_1_random_fresh | 5 × 100 |

**Not rows, so that the omission is visible:**

- A8(b): a secondary with no direction (register row 22).
- A27(d) P3b: "no directional expectation".
- A27(h): demand shift, exploratory, with no prediction. The "beat it on all three files" slot is BRIEF_47 Amendment
  J's, not the registration's.
- A7(ii)'s branch name `baseline_genuinely_better`: a branch, not a prediction.
- Plan-level predictions registered in `docs/plans/` and not in `PREREGISTRATION.md`: see Q10.

**Counts of the draft:** 33 rows.

- 13 confirmed;
- 5 refuted;
- 1 withdrawn;
- 2 not computed;
- 12 awaiting a ruling, under 9 questions (Q1–Q9; Q7 covers two rows and Q8 three).

Q10–Q12 decide scope, granularity and one note.

### 4.3 Questions for the master (no status invented)

- **Q1 — H1.2, stitching.** It has no registered test and is descriptively not supported.
  - (a) not computed;
  - (b) refuted, which would read a descriptive result as a verdict under a rule nobody registered;
  - (c) no H row: kept only through register rows 5 and 31.
- **Q2 — H3.2-grid, "not scored" (A20(e)).** A24 says the inequality holds.
  - (a) not computed;
  - (b) confirmed, taking A24's sentence as the verdict;
  - (c) one row per anchor pair: the registered pair under (a) or (b), and the `mp1to1` pairs as refuted, marked
    "beside" (A27(f)).
- **Q3 — H3.3-hz1x1, VOID (A19(a), "not failed").**
  - (a) not computed (A24(h): deferred, not cancelled);
  - (b) withdrawn;
  - (c) no H row, with a note that cites A19.
- **Q4 — G-P7.0: the gate did not resolve (branch C).**
  - (a) not computed;
  - (b) refuted (criteria A2 and A4 failed);
  - (c) remove gates from H altogether, because they are decision rules rather than predictions. This also affects
    G-P4.2, G-P4.4 and G-A26c.
- **Q5 — E-A17d: a direction with no scoring rule and no verdict in the artifact.**
  - (a) not computed;
  - (b) no H row (A17(d): "never promoted to a claim whichever way it comes out").

  A sign reading would be a new computation, outside this task.
- **Q6 — E-A22.1: expected, with no verdict by design.**
  - (a) not computed;
  - (b) no H row.
- **Q7 — expectations whose rule can only refute, and that were not refuted (E-A24e-adapt, E-A26e-mappo1000).**
  - (a) confirmed;
  - (b) not computed, because no confirmation rule was registered;
  - (c) for E-A26e-mappo1000 only: refuted, because the expected outcome (ii) did not occur (the observed outcome is
    (iii)). This needs a rule that A26(e) did not write.
- **Q8 — NOT RESOLVED predictions (P-A27e-2, P-A27e-4, P-A27g-mappo1000).**
  - (a) not computed;
  - (b) refuted;
  - (c) per-pair rows with an aggregation rule that the master writes.
- **Q9 — S10-collapse: an expectation with no test or threshold.**
  - (a) not computed;
  - (b) no H row (it is an outcome row of section 10).
- **Q10 — scope.** Should H include predictions registered only in plans? These are `docs/plans/p4.4.md` section 4's
  secondary forecast, P4.5's three predictions, P4.6's and P4.7's predictions, P5.2's statements and their A27(a)
  re-scorings.
  - (a) no: the brief's scope is `PREREGISTRATION.md`, and these stay visible through table R;
  - (b) yes, with the standing "plan prediction";
  - (c) only those that A27(a) re-scored.
- **Q11 — granularity.**
  - (a) H3 per scenario (the subjects agree today), and A27(e) and A27(g) per contrast and per tier, as drafted;
  - (b) one row per (scenario, subject) for H3;
  - (c) one row per prediction, with the contrasts inside.
- **Q12 — A25(e) against H1.1.** A25(e) lists H1 among the "families that are tested", but no H1 verdict exists in any
  artifact.
  - (a) not computed, reading A25(e) as a list of the families whose specification stands;
  - (b) not computed, plus a request to the author for a correcting amendment.

  Either way the inventory says so beside the row.

### 4.4 Disagreements with the register's status table (version 2.21; none resolved here)

- **D1 — H2.** The register says "Not tested (A25, made before any H2 datum existed)". The rule gives `withdrawn`, from
  A25(a)'s own word. Both are true; the master picks the column value.
- **D2 — H3, clause 2, on the grid.** The register says "dependent on the MaxPressure variant on the grid". The record
  is A20(e) "not scored" and A24 "inequality holds" (Q2). The register's reading uses the beside re-scorings of
  `p9_2_sumo_anchors.json`, which A27(f) keeps beside.
- **D3 — H3, clause 3, on the grid.** The register says "met … against the registered MaxPressure and void against the
  lane-once one". The rule gives `confirmed` (A24(d) criterion (i) MET). The "void" half is again a beside reading
  (`h3_summary`, the `mp1to1` pairs).
- **D4 — H3 as a whole.** The register's cell is one combined sentence. A24(f) says there is no whole-H3 verdict, so the
  inventory has per-clause rows only. The substance agrees; it is listed because the cell bundles the clauses.
- **D5 — H1.** The first clause, "not computed", agrees. The second clause, "descriptively not supported", has no status
  under the rule (Q1).
- **D6 — H4.** Agrees.
- **D7 — row lists.** The register links H1 to rows 5 and 26. Row 31's own "Registered hypothesis" cell reads "H1,
  second clause, for the DT only", so the inventory would link H1.2 to rows 5 and 31 and H1.1 to row 26 as
  "descriptive only". The register's status table does not name row 31.

## 5. The survey at `d5a489d` (read only)

### 5.1 Counts, beside the advisor's

| quantity | this survey | the advisor | the difference, explained |
|---|---|---|---|
| tracked files | 94: 90 JSON (88 top level, plus `p0_baselines/results.json` and `p0_baselines_horizon/results.json`), 2 CSV, 2 Markdown | the same | none |
| JSON files with no commit | **14** | 15 | `p0_baselines_horizon/results.json` records `c41db668…` under the key **`git_hash`** (the advisor's key list has no `git_hash`). Its sibling `PROVENANCE.md` states the same commit in prose. |
| all files with no commit | **17**: the 14 JSON, `fixed_time_sweep/README.md` and both `summary.csv` | not classified | `PROVENANCE.md` records `c41db66` in prose, so it is not in this group |
| JSON with a commit and no dirty field | **29** | 28 | the same file moves here from the "no commit" group |
| files with a dirty flag `true` | **5 files, 6 flags** | 5 files, 6 flags | none; the meanings are in section 6, R3 |
| distinct commits recorded | **86**: 85 ancestors of `main` plus 1 absent | 83: 82 plus 1 absent | **+3** recorded under keys outside the advisor's list: `c41db668…` (`git_hash`), and `fdf0e2c0…` and `3bfb0073…`, the targets of tags `p9.4-plan` and `p9.4-plan-a1`, recorded under `plan.tags.*` in `p9_4_declaration.json` and `p9_4_zero_shot.json`. Those two are plan commits, not code commits. Two ids recorded only abbreviated (`140149e`, `cb61ee7`) are counted once each in both surveys if the advisor resolved them; that is what the numbers imply, since 86 − 3 = 83. A third abbreviated id, `c58afb8`, also appears in full elsewhere. |
| absent commit | `8b647a4023346f55cb4fb4ec19361b80552570ca` in `p4_3_rtg.json` (`points[].runtime.git_commit` and `written_at_git_commit` on 1 of 10 points; listed under `runtime.unreachable_measurement_commits`) | the same | none. The P4.3 review (F6) records it as amended away. |
| distinct 40-hex values under commit keys only | 82, including the absent one | — | 82 + 2 abbreviated-only + 2 plan-tag commits = 86 |

### 5.2 Clean-tree evidence by class, for the 94 files (proposed rule of section 2.2; recompute column per section 5.4)

| class | files | meaning |
|---|---|---|
| P(d) | 1 | rebuilt in full, ungated, in CI: `p8_1_final_statistic.json` (`tests/test_p8_1_recompute.py`) |
| P(a) | 36 | a resolving commit and a `false` flag written at the moment. The R7 check (section 6) has not yet run, so the class is provisional. |
| P(a+b) | 1 | `p5_3c_train.json`: a recorded commit and a refusal guard at it |
| S | 40 | support only: a commit with no clean evidence, a `true` flag, a commit or flag read from `output/`, or a gated rebuild |
| N | 16 | nothing: no commit, no flag, no guard and no rebuild |

**Recompute census** (from the test survey; a "full rebuild" is byte-for-byte, or a parsed-equality check of every key):

- 1 file has a full rebuild that runs in CI;
- 20 have a full rebuild that is **gated** and skips in CI: `p5_2_statements`, `p5_2b_iql_correction`, `p5_3c_context_sweep`, `p7_2b_calibration`, `p7_3a_zero_shot`, `p7_3b_anchor`, `p7_3c_grid4x4`, `p7_3d_grid4x4`, `p8_1_context_sweep_cells`, `p8_2_compute`, `p9_1_budget`, `p9_1_exposure_parity`, `p9_1_iql_targets`, `p9_1_mixture`, `p9_1_random_fresh`, `p9_2_demand_shift`, `p9_2_sumo_anchors`, `p9_3_hz4x4`, `p9_3_old_cells`, `p9_4_declaration`;
- 28 have value-level checks or checked copies only;
- 45 have no test that reads their values.

Separately, `tests/test_erfc_determinism.py` re-derives the 782 committed p-values of 18 files from their own z values,
in CI.

### 5.3 The register rows (table R, draft)

The gap codes are those of section 6. "Table Rn" refers to the tables of the results check of 2026-11-09 (the
paper-track document `claude/wyniki_do_paperu_2026-11-09.md`, named in the register's sources), not to table R of this
plan.

| row | label (first words) | H rows | `docs/data` files cited | other sources cited | gaps from the other sources (the files' own gaps: table F) |
|---|---|---|---|---|---|
| 1 | exploratory | - | p8_1_final_statistic, p9_1_iql_targets, p9_1_mixture, p9_1_random_fresh | register_check.py, Table R1 | R5 |
| 2 | registered test | G-P4.4, F-A6 | p4_4_baselines, p8_1_final_statistic, p8_4b_rederivation | register_check.py, Table R1 | R5 |
| 3 | registered test | - (A6's rule, not a hypothesis) | p4_4_baselines, p8_1_final_statistic, p8_4b_rederivation, p9_1_iql_targets | register_check.py, Table R1 | R5 |
| 4 | exploratory | - (P4.5 plan predictions) | p4_4_baselines, p4_5_baselines | register_check.py, Table R1 | R5 |
| 5 | exploratory | H1.2 | p8_1_final_statistic, p9_1_exposure_parity, p9_1_iql_targets, p9_1_random_fresh, p9_3_hz4x4 | register_check.py | R5 |
| 6 | exploratory | S10-collapse | p8_1_final_statistic, p9_1_exposure_parity, p9_1_random_fresh | register_check.py, Table R2, DTLight PDF (2312.07795v1) | R5 |
| 7 | exploratory | - | p9_1_exposure_parity, p9_1_iql_targets, p9_3_hz4x4 | register_check.py, Table R4 | R5 |
| 8 | registered test | H4, G-A26c, E-A26e-* | p5_3c_context_sweep, p8_1_final_statistic | none | - |
| 9 | registered test (the DT from the best tier) | H3.1-hz1x1 | p7_3a_zero_shot, p8_1_final_statistic, p9_1_iql_targets, p9_2_sumo_anchors, p9_4_cityflow, p9_4_zero_shot | register_check.py, docs/returns/P9.4.md, Table R7 | R5 |
| 10 | registered test (the author's decision of 2026-11-17, option | H3.1-grid | p7_3d_grid4x4, p8_1_final_statistic, p9_2_sumo_anchors | register_check.py, Table R7 | R5 |
| 11 | exploratory | E-A17d | p7_3a_zero_shot, p9_4_zero_shot | register_check.py, paper-module computation, docs/returns/P9.4.md | R5 |
| 12 | exploratory, added after results | - | p8_1_final_statistic, p9_1_exposure_parity, p9_1_iql_targets | register_check.py, Table R2 | R5 |
| 31 | exploratory (descriptive) | H1.2 | p8_1_final_statistic | register_check.json | R5 |
| 13 | registered test | G-P4.2 | p4_gate, p8_1_final_statistic, p8_4b_rederivation | register_check.py, Table R1 | R5 |
| 14 | exploratory | H3.2-hz1x1, H3.2-grid | p7_3a_zero_shot, p7_3d_grid4x4, p9_2_sumo_anchors, p9_4_zero_shot | register_check.py, Table R7 | R5 |
| 30 | exploratory | - (A18 anchor) | p7_3a_zero_shot, p7_3b_anchor, p9_2_sumo_anchors, p9_4_zero_shot | Table R7 | R5 |
| 15 | exploratory | H3.3-grid, E-A24e-* | p7_3c_grid4x4, p9_2_sumo_anchors | Table R7 | R5 |
| 16 | exploratory | E-A22, E-A22.1 | p5_2_spatial_footprint, p5_2_statements, p8_1_final_statistic | register_check.py, Table R2 | R5 |
| 17 | exploratory | - | p8_1_final_statistic, p9_1_exposure_parity | register_check.json, docs/returns/P5.1-gate2.md, Table R2 | R5 R6 |
| 18 | exploratory | - | p5_3b_decomposition, p5_3b_nortg, p8_1_final_statistic, p9_1_iql_targets, p9_3_hz4x4 | register_check.json, Table R3 | R5 |
| 19 | exploratory, added after results | P-A27d-P3a | p5_3b_nortg, p9_1_random_fresh | Table R5 | R5 |
| 20 | exploratory, added after results | - (A27(d) P3b: no prediction) | p8_1_final_statistic, p9_1_random_fresh | register_check.py, Table R5 | R5 |
| 21 | exploratory, added after results | - | p8_1_final_statistic, p8_3_gates, p9_1_iql_targets | register_check.py, Table R6 | R5 |
| 22 | registered test (problem 19) | P-A27g-* | p9_1_budget | none | - |
| 23 | exploratory, added after results | - | p8_1_final_statistic, p9_3_hz4x4 | register_check.py, Table R3 | R5 |
| 24 | exploratory, added after results | - (not H2) | p9_2_demand_shift | register_check.py, Table R8 | R5 |
| 25 | exploratory (descriptive) | - | p8_2_compute | register_check.py | R5 |
| 26 | exploratory (descriptive) | H1.1 (descriptive only) | none | Table R1, Table R2, register_check.py | R5 |
| 27 | exploratory | - | p5_3b_nortg, p8_1_final_statistic | none | - |
| 28 | not claimed | - | none | none | - |
| 29 | not claimed | H2 | p9_2_demand_shift | register_check.py | R5 |

### 5.4 One row per file (table F, draft)

Key to the columns:

- **Commits**: the first 8 characters, the key the commit sits under, and its resolution (`main` = an ancestor of
  `main`).
- **Clean-tree evidence**: a flag with its pointer, or the guard (section 2.1(b)), or `none`.
- **Add / last commit**: found without `--follow`.
- **Seeds / held-out draws**: the counted route of section 3.
  - Training seeds are the distinct `seed` values below 1000. Engine seeds 1000–1004 and bootstrap seeds 20261128 and
    20261129 are excluded.
  - Held-out draws are the distinct draw ids in 1000–1099. Where the file stores no ids, its declared `n_draws` is shown,
    marked `*`.
  - 0 means the file stores none.
- **1.4 class**: P, S or N, followed by the gap codes of section 6.

| # | file (under `docs/data/`) | writer (by format constant) | code commit(s): value (key) resolution | clean-tree evidence (source) | recompute test | add / last commit (no `--follow`) | packets and reviews naming it | register rows | H rows | seeds / held-out draws (counted) | 1.4 class, reasons |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `att_ladder_v11.json` | unidentified (no format field) | none | none (no commit recorded) | none found | 0c5f1b8e / 0c5f1b8e | P2.6, P4, P5.1-gate2 +2 | - | - | 0 / 0 | N R1 R4 R8 |
| 2 | `fixed_time_sweep/README.md` | hand-written README (no writer) | none | none (no commit recorded) | values gated: 1 test file(s) | b0c3ddf5 / b0c3ddf5 | P9.3-A7 | - | - | n.a. | N R1 R4 |
| 3 | `p0_baselines/results.json` | experiments harness (inferred; no format field) | none | none (no commit recorded) | none found | e0eabfcc / e0eabfcc | P0-closeout, P7.2b | - | - | 3 / 0 | N R1 R4 |
| 4 | `p0_baselines/summary.csv` | experiments harness (inferred; no format field) | none | none (no commit recorded) | none found | e0eabfcc / e0eabfcc | P0-closeout | - | - | n.a. | N R1 R4 |
| 5 | `p0_baselines_horizon/PROVENANCE.md` | rederive_anchors | `c41db668` (prose: "Git hash") main | none (no commit recorded) | none found | 7fd69a7b / ef748bbd | P8.0 | - | - | n.a. | S R4 |
| 6 | `p0_baselines_horizon/results.json` | rederive_anchors | `c41db668` (git_hash) main | none (no tree check in the writer at the recorded commit) | none found | 7fd69a7b / ef748bbd | P8.0 | - | - | 3 / 0 | S R4 |
| 7 | `p0_baselines_horizon/summary.csv` | rederive_anchors | none in the file; the directory's PROVENANCE.md records `c41db668` | none (no commit recorded) | none found | 7fd69a7b / ef748bbd | P8.0 | - | - | n.a. | S R1 R4 |
| 8 | `p4_3_p4_gate_effect_sizes.json` | rtg_calibration | `6e4526c4` (runtime.git_commit, runtime.written_at_git_commit) main; `1414daa2` (runtime.measurement_git_commits[]) main; `862706c7` (runtime.measurement_git_commits[]) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s) | 7ea97fad / 3b28d484 | P0.10, P4.3, P5.3c +2 | - | - | 0 / 0 | S R4 |
| 9 | `p4_3_probe.json` | rtg_calibration | `6e4526c4` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s); values gated: 2 test file(s) | 7ea97fad / 3b28d484 | P4.3, P7.2a, P7.2a-halfB +3 | - | - | 0 / 0 | S R4 |
| 10 | `p4_3_rtg.json` | rtg_calibration | 8 distinct (runtime.git_commit, runtime.measurement_git_commits[], runtime.unreachable_measurement_commits[], ...); ABSENT, main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s) | 01f46e69 / 3b28d484 | P4.3, P5.3a, P5.3c +3 | - | - | 5 / 100 | S R2 R4 |
| 11 | `p4_4_baselines.json` | offline_baselines | `13732f3a` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 5 test file(s); values gated: 1 test file(s) | 66fdc30f / e575ff71 | A25-A26-proposal, P4.3, P4.4 +10 | 2, 3, 4 | G-P4.4, F-A6 | 5 / 100 | S R4 |
| 12 | `p4_4_training.json` | offline_baselines | `c13aaa98` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values gated: 2 test file(s) | 66fdc30f / e575ff71 | P4.3, P4.4, P4.5 +4 | - | - | 5 / 0 | S R4 |
| 13 | `p4_5_baselines.json` | offline_baselines | `b99b096e` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 2 test file(s) | 50c7e7f1 / 50c7e7f1 | P4.3, P4.5, P8.2 +2 | 4 | - | 5 / 100 | S R4 |
| 14 | `p4_5_selection.json` | offline_baselines | `b99b096e` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s) | 50c7e7f1 / 50c7e7f1 | P4.3, P4.5, P8.2 | - | - | 5 / 0 | S R4 |
| 15 | `p4_6_declaration.json` | method_tier_grid | `0e1b6eb3` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 37822509 / e528581a | P4.6, P8.2-G1 | - | - | 0 / 0 | S R4 |
| 16 | `p4_6_grid.json` | method_tier_grid | 5 distinct (runtime.git_commit, runtime.measurement_git_commits[], runtime.written_at_git_commit); main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 5 test file(s); values gated: 2 test file(s) | 0e1b6eb3 / e528581a | A25-A26-proposal, G5_P52C_M2B_FINDINGS, P4.6 +17 | - | - | 5 / 100 | S R4 |
| 17 | `p4_6_selection_diagnostics.json` | method_tier_grid | `0e1b6eb3` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 37822509 / e528581a | P4.6 | - | - | 0 / 0 | S R4 |
| 18 | `p4_6_training.json` | method_tier_grid | `0d3ccce7` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | values gated: 2 test file(s) | 0d3ccce7 / 0e1b6eb3 | A25-A26-proposal, P4.6, P8.2 +1 | - | - | 5 / 0 | S R4 |
| 19 | `p4_7_declaration.json` | method_tier_grid | `e5362650` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 639f4678 / 639f4678 | P4.7, P7.2b, review_A_findings | - | - | 0 / 0 | S R4 |
| 20 | `p4_7_grid.json` | mixture_tiers | 7 distinct (runtime.git_commit, runtime.measurement_git_commits[], runtime.written_at_git_commit); main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 5 test file(s); values gated: 2 test file(s) | d2e911bd / 71aa3b20 | G5_P52C_M2B_FINDINGS, P4.7, P5.2c +9 | - | - | 5 / 100 | S R4 |
| 21 | `p4_7_selection_diagnostics.json` | method_tier_grid | `e5362650` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 639f4678 / 639f4678 | P4.7 | - | - | 0 / 0 | S R4 |
| 22 | `p4_7_training.json` | method_tier_grid | `cee02937` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | values gated: 1 test file(s) | 6ea3b395 / d2e911bd | P4.7, P5.3c-C2.1, P7.3a-3.5b-3.6 +3 | - | - | 5 / 0 | S R4 |
| 23 | `p4_dt_config.json` | dt_gate | `b4a2fc65` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 29b4a9aa / 29b4a9aa | A25-A26-proposal, P4, P4.3 | - | - | 0 / 0 | S R4 |
| 24 | `p4_gate.json` | dt_gate | `862706c7` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 2 test file(s); values gated: 3 test file(s) | 5fa41632 / 29b4a9aa | A25-A26-proposal, P0.10, P4 +10 | 13 | G-P4.2 | 5 / 100 | S R4 |
| 25 | `p4_heldout_thresholds.json` | dt_gate | `1414daa2` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s); values gated: 4 test file(s) | b4a2fc65 / b4a2fc65 | P4, P4.6, P4.7 +3 | - | - | 5 / 100 | S R4 |
| 26 | `p4_k20_att_engine_rows.json` | context_sweep | `3f8d0490` (campaign_provenance.git_commit) main; `c5077213` (extraction.code_commit) main | TRUE source.campaign_provenance.code_dirty, inherited from P8.4b's campaign; extraction clean at c5077213 | values/copies in CI: 1 test file(s); values gated: 2 test file(s) | 1d1f67f3 / 1d1f67f3 | A25-A26-proposal, P5.3c, P5.3c-C1C2 +2 | - | G-A26c | 5 / 100 | S R3 |
| 27 | `p4_secondary_training_draws.json` | dt_gate | `862706c7` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 53514b6f / 29b4a9aa | P4 | - | - | 5 / 0 | S R4 |
| 28 | `p4_training.json` | dt_gate | `b4a2fc65` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values gated: 1 test file(s) | 5fa41632 / 5fa41632 | A25-A26-proposal, P4, P4.3 +7 | - | - | 5 / 0 | S R4 |
| 29 | `p5_1_declaration.json` | spatial_mixing | none | none (no commit recorded) | none found | 097f55df / 097f55df | P5.1, P8.1, P8.2-C1C3 +1 | - | - | 0 / 0 | N R1 R4 |
| 30 | `p5_1_grid.json` | spatial_mixing | none | none (no commit recorded) | values gated: 1 test file(s) | 4921da94 / d354ace5 | G5_P52C_M1A_FINDINGS, G5_P52C_M2A_FINDINGS, P5.1 +8 | - | - | 0 / 0 | N R1 R4 |
| 31 | `p5_2_declaration.json` | tier_sweep | none | none (no commit recorded) | none found | b021c403 / b021c403 | P5.2, T4-artifact-consistency | - | - | 1 / 0 | N R1 R4 |
| 32 | `p5_2_declaration_fixedtime.json` | tier_sweep | none | none (no commit recorded) | none found | 55e775db / 55e775db | P5.2 | - | - | 0 / 0 | N R1 R4 |
| 33 | `p5_2_declaration_mappo1000.json` | tier_sweep | none | none (no commit recorded) | none found | 911796e3 / 911796e3 | P5.2 | - | - | 0 / 0 | N R1 R4 |
| 34 | `p5_2_declaration_maxpressure.json` | tier_sweep | none | none (no commit recorded) | none found | 55e775db / 55e775db | P5.2 | - | - | 0 / 0 | N R1 R4 |
| 35 | `p5_2_declaration_random.json` | tier_sweep | none | none (no commit recorded) | none found | 55e775db / 55e775db | P5.2, P8.2 | - | - | 0 / 0 | N R1 R4 |
| 36 | `p5_2_spatial_footprint.json` | spatial_footprint | `886df0f7` (runtime.git_commit, runtime.written_at_git_commit) main | flag False @runtime.git_dirty | none found | 2eec4094 / 2eec4094 | P5.4, README-2026-10-05 | 16 | E-A22, E-A22.1 | 5 / 0 | P(a)  |
| 37 | `p5_2_statements.json` | tier_statements | `1d6519eb` (git.commit) main | flag False @git.dirty | full rebuild, gated: test_tier_statements [output]; values/copies in CI: 1 test file(s); values gated: 1 test file(s) | 9fa93e91 / 5f67361a | G5_P52C_M1A_FINDINGS, G5_P52C_M1B_FINDINGS, G5_P52C_M2A_FINDINGS +33 | 16 | - | 1 / 100* | P(a)  |
| 38 | `p5_2b_iql_correction.json` | iql_correction | `4e849fa4` (git.commit) main; `9460800a` (hyperparameters_of_the_originals.git_commit) main | flag False @git.dirty | full rebuild, gated: test_iql_correction [other]; values/copies in CI: 1 test file(s) | 9ccd9377 / 9ccd9377 | G5_P52C_M1A_FINDINGS, G5_P52C_M2A_FINDINGS, G5_P52C_M2B_FINDINGS +8 | - | - | 5 / 100* | P(a)  |
| 39 | `p5_3a_rtg_probe.json` | rtg_ablation | `c433eda3` (runtime.git_commit, runtime.measurement_git_commits[]) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 2 test file(s) | b3c0f91d / b41ef76d | G5_P52C_M2B_FINDINGS, P5.2c, P5.3a +1 | - | - | 5 / 1 | S R4 |
| 40 | `p5_3b_decomposition.json` | nortg_decomposition / nortg_campaign | `570f4605` (runtime.git_commit, runtime.measurement_git_commits[]) main | flag False @runtime.git_dirty, tree.allow_dirty_used, ... | none found | 34ddd98b / 34ddd98b | P5.3b-fix, P5.3b-fix-preflight, P8.2-G1 | 18 | - | 5 / 100 | P(a)  |
| 41 | `p5_3b_nortg.json` | nortg_decomposition / nortg_campaign | 4 distinct (runtime.git_commit, runtime.measurement_git_commits[], runtime.written_at_git_commit, ...); main | flag False @runtime.git_dirty, tree.allow_dirty_used, ... | values/copies in CI: 2 test file(s) | 6beab47b / d0abfaf4 | A25-A26-proposal, G5_P52C_M2B_FINDINGS, P5.2c_C6c +9 | 18, 19, 27 | - | 5 / 100 | P(a)  |
| 42 | `p5_3c_context_sweep.json` | context_sweep | `9c4603ca` (provenance.chunk_code_commits[], report_code.code_commit) main | flag False @report_code.code_dirty | full rebuild, gated: test_p5_3c_artifact [output]; values/copies in CI: 4 test file(s) | 80a70cb3 / 80a70cb3 | G5_P52C_M2B_FINDINGS, P5.2c_C6c, P5.3c +6 | 8 | H4, G-A26c, E-A26e-mappo1000, E-A26e-mix50 | 5 / 100* | P(a)  |
| 43 | `p5_3c_train.json` | context_sweep | `1f446f23` (mappo1000_k10_b64_seed101.code_commit, mappo1000_k10_b64_seed202.code_commit) main; `8327128c` (record.code_commit) main | context_sweep@8327128c refuses a dirty code tree (train path) | values gated: 1 test file(s) | c55693ac / c55693ac | P5.3c, P5.3c-C1C2, P5.3c-C3 +4 | - | H4, E-A26.1a | 5 / 0 | P(a+b)  |
| 44 | `p7_0_gate.json` | transfer_gate (inferred; format "1.0") | `35ec8d7c` (runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s); values gated: 1 test file(s) | 9f389c2c / a2d023ce | P0.10, P7.0, P7.1 +2 | - | G-P7.0 | 0 / 0 | S R4 |
| 45 | `p7_1_canonical_order.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 4f37c4f2 / 7efafa7d | P7.1 | - | - | 0 / 0 | N R1 R4 |
| 46 | `p7_1_conversion_audit.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 4f37c4f2 / 7efafa7d | P7.1 | - | - | 0 / 0 | N R1 R4 |
| 47 | `p7_1_metric_freeze.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 7cebd4f4 / 7cebd4f4 | P7.1, P7.1-halfA, P7.1-preflight-part1.partial +2 | - | - | 0 / 0 | N R1 R4 |
| 48 | `p7_1_paired_scenarios.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 4f37c4f2 / 7efafa7d | P7.1 | - | - | 0 / 0 | N R1 R4 |
| 49 | `p7_2b_calibration.json` | transfer_calibration | `ded56a0e` (canary.git_commit, git_commit) main; `f31973eb` (probe_chunks_canary.git_commit) main | flag False @canary.git_dirty, git_dirty | full rebuild, gated: test_t_regress_artifacts [output]; values gated: 2 test file(s) | b63d56bf / b63d56bf | A23-proposal, P7.2b, P7.2b-e1.3-e1.4 +6 | - | - | 0 / 0 | P(a)  |
| 50 | `p7_3a_zero_shot.json` | transfer_curve | `8bf7eae7` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_t_regress_artifacts [history]; values/copies in CI: 5 test file(s); values gated: 2 test file(s) | fd98dbd6 / fd98dbd6 | A23-proposal, P7.3a-3.5b-3.6, P7.3b +12 | 9, 11, 14, 30 | H3.1-hz1x1, H3.2-hz1x1, H3.3-hz1x1, E-A17d | 5 / 100 | P(a)  |
| 51 | `p7_3a_zero_shot_stage1.json` | transfer_curve | `8bf7eae7` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | none found | 5142cd45 / 5142cd45 | P7.3a-3.5b-3.6, P7.3d-preflight-2 | - | - | 5 / 100 | P(a)  |
| 52 | `p7_3b_anchor.json` | transfer_curve | `f13358eb` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_t_regress_artifacts [other]; values/copies in CI: 1 test file(s) | 86812e7a / 86812e7a | A23-proposal, P7.3b, P7.3d +6 | 30 | - | 5 / 100 | P(a)  |
| 53 | `p7_3b_anchor_training.json` | anchor_training | `b35216ca` (runtime.git_commit, runtime.written_at_git_commit) main | flag False @runtime.git_dirty | none found | b8e6cb0c / b8e6cb0c | P7.3b, P8.2, P8.2-G1 | - | - | 5 / 0 | P(a)  |
| 54 | `p7_3c_finetune.json` | few_shot | `42119554` (build_k100.git_commit, ft_k100_b1000_seed101.git_commit) main | few_shot@42119554 records git_dirty into the run's runtime block, which the committed file does not carry (output/ only) | values gated: 1 test file(s) | c6169005 / c6169005 | P7.3c, P7.3c-G8, P8.2 +2 | - | - | 5 / 0 | S R6 |
| 55 | `p7_3c_grid4x4.json` | transfer_curve | `bddcb2c3` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_p7_3c_regress [other]; values/copies in CI: 1 test file(s) | 574ab412 / 574ab412 | P7.3c, P8.2, P9.1 +1 | 15 | H3.3-grid, E-A24e-total, E-A24e-adapt | 5 / 100 | P(a)  |
| 56 | `p7_3d_calibration.json` | transfer_calibration | `01bb0c58` (git_commit) main | flag False @git_dirty | none found | 0db9d089 / 0db9d089 | A24-proposal, P7.3c, P7.3c-G1 +4 | - | - | 0 / 100* | P(a)  |
| 57 | `p7_3d_cap_e.json` | materialise_draws | `73bf6378` (git_commit) main | flag False @git_dirty | none found | d465ec3e / d465ec3e | P7.3d | - | - | 0 / 100 | P(a)  |
| 58 | `p7_3d_grid4x4.json` | transfer_curve | `10d8fe81` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_p7_3c_regress [other]; values/copies in CI: 4 test file(s); values gated: 1 test file(s) | 4b0c4f08 / 4b0c4f08 | A24-proposal, P7.3c, P7.3c-G1 +7 | 10, 14 | H3.1-grid, H3.2-grid, H3.3-grid | 5 / 100 | P(a)  |
| 59 | `p7_3d_reference_cells.json` | transfer_curve | `747cb252` (git_commit) main | flag False @git_dirty | values gated: 1 test file(s) | 9c4a9799 / 9c4a9799 | A23-proposal, P7.3d, P7.3d-preflight-2 | - | - | 0 / 3 | P(a)  |
| 60 | `p8_1_context_sweep_cells.json` | final_statistic | `9c4603ca` (source.chunk_code_commits[]) main | context_sweep@9c4603ca refuses a dirty code tree on the cell path (L857); extraction commit not recorded | full rebuild, gated: test_p8_1_row8_cells [output]; values/copies in CI: 1 test file(s) | 0261a90c / 0261a90c | P8.1 | - | H4 | 5 / 100 | S  |
| 61 | `p8_1_final_statistic.json` | final_statistic | `0f7e2f94` (provenance.plan_tag_commit) main; `c39bef09` (provenance.code_commit) main | flag False @provenance.code_dirty | full rebuild in CI: test_p8_1_recompute; values/copies in CI: 2 test file(s) | b620dfec / b620dfec | P8.1 | 1, 2, 3, 5, 6, 8, 9, 10, 12, 31, 13, 16, 17, 18, 20, 21, 23, 27 | - | 5 / 100* | P(d)  |
| 62 | `p8_2_compute.json` | compute_table | `1e26bb7c` (git.commit) main | flag False @git.dirty | full rebuild, gated: test_compute_table [other]; values/copies in CI: 1 test file(s) | e637e810 / 3ee4819b | P5.2b, P5.2b-G1, P8.2 +5 | 25 | - | 5 / 0 | P(a)  |
| 63 | `p8_3_d4rl_calibration.json` | calibration.d4rl_adapter | `48596415` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 6d7b9e9a / 6d7b9e9a | P8.3, P9.1-campaign-ready, P9.1-preflight | - | - | 5 / 0 | S R4 |
| 64 | `p8_3_gates.json` | calibration.d4rl_adapter | `a03cb7a4` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 0c260120 / 0c260120 | P8.3 | 21 | - | 0 / 0 | S R4 |
| 65 | `p8_4a_admission.json` | admission_probe | `53e995da` (runtime.git_commit, runtime.written_at_git_commit) main; `cf569af4` (code_provenance.git_commit) main | flag False @code_provenance.code_dirty, code_provenance.git_dirty | values gated: 1 test file(s) | 8ea047b4 / 5389cf40 | P7.3d, P8.4a | - | - | 5 / 10 | P(a)  |
| 66 | `p8_4a_admission_escalated.json` | admission_probe | `53e995da` (runtime.git_commit, runtime.written_at_git_commit) main; `cf569af4` (code_provenance.git_commit) main | TRUE git_dirty but code_dirty false (docs-only, by the helper's own definition) | values gated: 1 test file(s) | 7808c565 / 5389cf40 | P8.4a | - | - | 5 / 100 | S R3 |
| 67 | `p8_4b_g0_reference.json` | engine_att_reference | `e4ba53cb` (code_provenance.git_commit, runtime.git_commit) main | flag False @code_provenance.code_dirty, code_provenance.git_dirty | none found | 6885707f / 3e444292 | P7.3d, P8.4b | - | - | 3 / 4 | P(a)  |
| 68 | `p8_4b_rederivation.json` | att_rederivation | `3f8d0490` (code_provenance.git_commit, runtime.git_commit) main | TRUE code_dirty+git_dirty at 3f8d0490; producer unrecorded (DEFERRED 65 MJ-3; review P8.4b) | none found | 5986f4b0 / 2873c11c | A25-A26-proposal, G5_P52C_M1A_FINDINGS, G5_P52C_M2A_FINDINGS +10 | 2, 3, 13 | G-P4.2, G-P4.4 | 0 / 0 | S R3 |
| 69 | `p8_4b_rederivation_preflight.json` | att_rederivation | none | none (no commit recorded) | none found | 7cd47d27 / 3cc9b377 | P8.2-G1, P8.4b, P8.4b-campaign-handover | - | - | 5 / 100* | N R1 R4 |
| 70 | `p9_1_budget.json` | corrective_report | 4 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:hz1x1:bc_100k@mappo1000.code_commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, g4_diff_stat.txt +9 | 22 | P-A27g-mappo1000, P-A27g-mix50 | 5 / 100 | S R6 |
| 71 | `p9_1_exposure_parity.json` | corrective_report | 4 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:grid4x4:bc_m@fixedtime.code_commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, P9.3 +9 | 5, 6, 7, 12, 17 | H1.2, S10-collapse | 5 / 100 | S R6 |
| 72 | `p9_1_iql_targets.json` | corrective_report | 4 distinct (d4rl_session.code_commit, evaluation_code_commit.code_commit, git.commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, P9.1-campaign-ready +12 | 1, 3, 5, 7, 9, 12, 18, 21 | H1.2 | 5 / 100 | S R6 |
| 73 | `p9_1_mixture.json` | corrective_report | 5 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:hz1x1:bc@mix_m1000_m500.code_commit, ...); main | flag False @git.dirty, runtime.git_dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, g4_diff_stat.txt +7 | 1 | P-A27e-1, P-A27e-2, P-A27e-3, P-A27e-4, P-A27e-5s | 5 / 100 | S R6 |
| 74 | `p9_1_random_fresh.json` | corrective_report | 4 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:grid4x4:bc_m@random_fresh.code_commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, P9.3 +9 | 1, 5, 6, 19, 20 | H1.2, S10-collapse, P-A27d-P3a | 5 / 100 | S R6 |
| 75 | `p9_2_demand_shift.json` | demand_shift | `dafa3ebc` (cells[].git_commit, git_commit) main; `bdf07ac5` (record.git_commit) main | TRUE audit.record.git_dirty is a COPY of the audit's flag; its 18,600 cells record clean | full rebuild, gated: test_demand_shift_evaluate [output] | b5352270 / 9364a1fc | P9.1, P9.2, P9.2-code +1 | 24, 29 | - | 5 / 100 | S R3 |
| 76 | `p9_2_demand_shift_audit.json` | demand_shift | `bdf07ac5` (git_commit) main | TRUE git_dirty at bdf07ac5, strict definition (untracked files count); cause not found | none found | cd8031fa / cd8031fa | P9.2, P9.2-code, P9.2-preflight | - | - | 0 / 0 | S R3 |
| 77 | `p9_2_stage2_iql_t_pins.json` | unidentified (format p9.2-iql-t-pins/1.0 defined in no module) | `c58afb88` (campaign.commit, campaign.commit_full) main | none found | none found | 4396389f / 4396389f | P9.2, P9.2-preflight | - | - | 0 / 0 | S R4 R6 R8 |
| 78 | `p9_2_sumo_anchors.json` | sumo_anchor_rescore | `03b722cf` (git_commit, inputs.cell_commits[]) main | flag False @git_dirty, replica_gate.git_dirty | full rebuild, gated: test_sumo_anchor_report [other] | 1e7d77c0 / 1e7d77c0 | P8.1, P9.2, P9.2-code +4 | 9, 10, 14, 30, 15 | H3.1-hz1x1, H3.1-grid, H3.2-hz1x1, H3.2-grid, H3.3-hz1x1, H3.3-grid | 5 / 2 | P(a)  |
| 79 | `p9_3_corpus_verify.json` | hz4x4_ladder / hz4x4_report | `5918dadc` (collected_by_git_hashes[], runs[].git_hash) main; `d96ba6b9` (git.commit) main | flag False @git.dirty | none found | a4cddb42 / a4cddb42 | P9.3, P9.3-B | - | - | 0 / 0 | P(a)  |
| 80 | `p9_3_corpus_verify_fixedtime.json` | hz4x4_ladder / hz4x4_report | `0426a736` (collected_by_git_hashes[], runs[].git_hash) main; `e3ccce1b` (git.commit) main | flag False @git.dirty | none found | 30ab2f26 / 30ab2f26 | P9.3, P9.3-B, P9.3-E | - | - | 0 / 0 | P(a)  |
| 81 | `p9_3_corpus_verify_random_fresh.json` | hz4x4_ladder / hz4x4_report | `7b6b59a8` (collected_by_git_hashes[], runs[].git_hash) main; `c5bf6e3b` (git.commit) main | flag False @git.dirty | none found | f79ff16c / f79ff16c | P9.3, P9.3-E, P9.3-G3b | - | - | 0 / 0 | P(a)  |
| 82 | `p9_3_d5_definition_check.json` | hz4x4_ladder / hz4x4_report | `d7dd8c8a` (git.commit) main | flag False @git.dirty | none found | 06d2adf5 / 06d2adf5 | P9.3, P9.3-A7 | - | - | 0 / 0 | P(a)  |
| 83 | `p9_3_declaration.json` | hz4x4_ladder / hz4x4_report | `887a65de` (git.commit) main | flag False @git.dirty | none found | 86750403 / 86750403 | P9.3, P9.3-G3b | - | - | 0 / 0 | P(a)  |
| 84 | `p9_3_engine_att_gate.json` | hz4x4_ladder / hz4x4_report | `f79ff16c` (git.commit) main | flag False @git.dirty | none found | 887a65de / 887a65de | P9.3, P9.3-G3b | - | - | 1 / 3 | P(a)  |
| 85 | `p9_3_fixed_time_ruling.json` | hz4x4_ladder / hz4x4_report | `db026647` (git.commit) main | flag False @git.dirty | values/copies in CI: 1 test file(s) | 0426a736 / 0426a736 | P9.3, P9.3-B | - | - | 0 / 0 | P(a)  |
| 86 | `p9_3_fixed_time_sweep.json` | hz4x4_ladder / hz4x4_report | `307e5cb7` (git.commit) main | flag False @git.dirty | values gated: 1 test file(s) | 6a336564 / 6a336564 | P9.3, P9.3-A7, P9.3-B +2 | - | - | 0 / 0 | P(a)  |
| 87 | `p9_3_hz4x4.json` | hz4x4_ladder / hz4x4_report | `4dcbedc2` (git.commit, training_records_git.commit) main; `d3d399cb` (git.commit) main | flag False @git.dirty, training_records_git.dirty | full rebuild, gated: test_hz4x4_report [output+history]; values/copies in CI: 1 test file(s); values gated: 1 test file(s) | 97abd394 / 97abd394 | P8.1, P9.3, P9.3-G3b | 5, 7, 18, 23 | H1.2 | 5 / 100 | P(a)  |
| 88 | `p9_3_old_cells.json` | hz4x4_ladder / hz4x4_report | `d3d399cb` (git.commit) main | flag False @git.dirty | full rebuild, gated: test_hz4x4_report [history] | 97abd394 / 97abd394 | P9.3 | - | - | 5 / 100 | P(a)  |
| 89 | `p9_3_preflight.json` | hz4x4_ladder / hz4x4_report | `d2f27c54` (git.commit) main | flag False @git.dirty | none found | d79cb0b0 / d79cb0b0 | P9.3, P9.3-code, P9.3-preflight | - | - | 5 / 0 | P(a)  |
| 90 | `p9_3_teachers.json` | hz4x4_ladder / hz4x4_report | `87b0406c` (git.commit) main | flag False @git.dirty | none found | 91a3af36 / 91a3af36 | P9.3, P9.3-G3-runs, P9.3-preflight | - | - | 0 / 0 | P(a)  |
| 91 | `p9_4_cityflow.json` | p9_4_report / p9_4_mix50_fresh | `b5ef6571` (git_commit) main; `f2e1a5f6` (code_commit.code_commit) main | flag False @git_dirty | none found | 2a3a4497 / 2a3a4497 | P9.4 | 9 | - | 5 / 100 | P(a)  |
| 92 | `p9_4_declaration.json` | p9_4_report / p9_4_mix50_fresh | `2872dbd3` (git.commit) main; `3bfb0073` (p9.4-plan-a1) main; `fdf0e2c0` (p9.4-plan) main | flag False @git.dirty | full rebuild, gated: test_p9_4_training_review [corpus]; values gated: 1 test file(s) | 512c1015 / 512c1015 | P9.4, review_A_findings, review_B_findings | - | - | 0 / 0 | P(a)  |
| 93 | `p9_4_training.json` | p9_4_report / p9_4_mix50_fresh | `f2e1a5f6` (code.code_commit, code_commit.code_commit) main; `b5ef6571` (git_commit) main | flag False @code.code_dirty, git_dirty, ... | none found | 2a3a4497 / 2a3a4497 | P9.4 | - | - | 5 / 0 | P(a)  |
| 94 | `p9_4_zero_shot.json` | p9_4_report / p9_4_mix50_fresh | 4 distinct (cells[].git_commit, cityflow.code_commit, git_commit, ...); main | flag False @cells[].git_dirty, git_dirty | values/copies in CI: 2 test file(s) | 2a3a4497 / 2a3a4497 | P8.1, P9.4 | 9, 11, 14, 30 | - | 5 / 100 | P(a)  |

## 6. Files and numbers whose provenance cannot be established from the repository

Every item below gives its reason code, the files or numbers it covers, and the options. **Options only; no decision is
taken here.** The options are the brief's three:

- **(a)** commit the file or its inputs under `docs/data`;
- **(b)** an archive with a DOI. The standing ruling of 2026-08-16 keeps the GitHub–Zenodo release integration **off**
  until the P2.3 licence audit is done (`PROJECT_PLAN` P2.3), because that integration would archive the whole tagged
  tree, including 188.9 MB of `scenarios/` under MIT. The 2026-08-16 deposit (DOI `10.5281/zenodo.21968773`) is
  `PREREGISTRATION.md` alone. The dataset release with a DOI is P10.0. So (b) is not available until P2.3 and P10.0 are
  done.
- **(c)** narrow or drop the number.

**R1 — no commit recorded (17 files).**

- `att_ladder_v11.json`
- `p0_baselines/results.json`, `p0_baselines/summary.csv`
- `p0_baselines_horizon/summary.csv`
- `fixed_time_sweep/README.md`
- `p5_1_declaration.json`, `p5_1_grid.json`
- `p5_2_declaration.json` and its four tier variants (`_fixedtime`, `_mappo1000`, `_maxpressure`, `_random`)
- `p7_1_canonical_order.json`, `p7_1_conversion_audit.json`, `p7_1_metric_freeze.json`, `p7_1_paired_scenarios.json`
- `p8_4b_rederivation_preflight.json`

None of these is cited directly by a register row or an H row. 8 are in the input closure of cited files, so 1.4
reaches them: `att_ladder_v11`, `fixed_time_sweep/README.md`, `p5_1_declaration`, `p5_1_grid`, `p5_2_declaration_fixedtime`, `p5_2_declaration_mappo1000`, `p5_2_declaration_maxpressure`, `p5_2_declaration_random`. The other 9 are outside it.
`p0_baselines_horizon/summary.csv` has its commit in the directory's `PROVENANCE.md`. Options:

- (a) record the producing commit from its packet, as support only;
- (a') re-run the writer on committed code and add a byte-for-byte test;
- (c) state that no paper number rests on the file.

**R2 — a commit not in the repository.** `p4_3_rtg.json`, 1 measurement point of 10 (`8b647a40…`). Options:

- (a) keep the file and mark that point unverifiable;
- (a') re-measure the point on committed code;
- (c) drop the point.

The file is cited by no register row.

**R3 — a dirty tree recorded (5 files, 6 flags).** Read each flag under its own writer's definition:

- `p8_4b_rederivation.json`: `code_dirty` and `git_dirty` are true at `3f8d0490` (the first version recorded `b1cb0886`,
  also dirty). DEFERRED 65 MJ-3 says it was "produced by an unrecorded ad-hoc invocation". The P8.4b review regenerated
  the contrasts block byte for byte, but could not verify that the 38,500 cells were rolled by the code on `main`. Cited
  by register rows 2, 3 and 13 and by G-P4.2 and G-P4.4, beside the registered verdicts. Options:
  - (a) commit the campaign's inputs and a byte-for-byte rebuild of the file from the cells;
  - (a') re-run the campaign on committed code;
  - (c) cite only the regenerated contrasts block;
  - (c') drop the beside readings from rows 2, 3 and 13.
- `p4_k20_att_engine_rows.json`: `source.campaign_provenance.code_dirty` is true, inherited from P8.4b's campaign. The
  extraction is clean at `c5077213…`, but the cells record no commit. It is the reference of A26(c)'s gate (G-A26c).
  Options: as for `p8_4b_rederivation.json`.
- `p8_4a_admission_escalated.json`: `git_dirty` is true while `code_dirty` is false. By the writer's own definition this
  is a documentation-only change. Options:
  - (c) accept it under the writer's definition, which the master rules on;
  - (a) re-run on committed code.
- `p9_2_demand_shift_audit.json`: `git_dirty` is true at `bdf07ac5` under the strict definition, which counts untracked
  files; `passed` is true. **The cause was not found in this survey.** Options:
  - (a) re-run the audit on a clean tree;
  - (c) read the flag as untracked-only, which needs evidence that has not been found.
- `p9_2_demand_shift.json`: `audit.record.git_dirty` is true, but it is a **copy** of the audit's flag; its 18,600 cells
  record clean. Options: follow the audit's ruling. Cited by register rows 24 and 29.

**R4 — no clean-tree evidence.** These are the 25 files whose writer had no tree check at the recorded commit (section
2.1(b)), plus `p9_2_stage2_iql_t_pins.json`. Among the files cited directly:

- `p4_gate.json` (row 13, G-P4.2);
- `p4_4_baselines.json` (rows 2–4, G-P4.4, F-A6);
- `p4_5_baselines.json` (row 4).

Options:

- (a') a byte-for-byte rebuild from committed inputs, which would be P(d);
- (a) accept the commit plus the review as support only;
- (c) narrow the row to "computed at commit X, tree state not recorded".

**R5 — numbers computed outside the repository.**

- `paper/register_check.py` and `.json` (paper track, untracked; run at `a17518f` per the register's version 2.13,
  reproducing its JSON byte for byte there). Cited by **24** register rows:
  - `register_check.py`, by 21: rows 1–7, 9–14, 16, 20, 21, 23–26, 29;
  - `register_check.json`, by 3: rows 17, 18, 31.
- Numbers computed in the paper module itself:
  - problem 22, the signed-rank p-values 3.96 × 10⁻¹⁸ and 8.46 × 10⁻¹⁸;
  - problem 24, row 11's seconds: +4.29 [+0.29, +8.29] s and +0.45 [−0.88, +1.78] s.
- The results check's tables R1–R8 (a paper-track document), cited by 22 rows.
- `paper/FACTS.md` (problem 26).

Options:

- (a) commit `register_check.py` as a module under `offline/` and its JSON under `docs/data/`, with a byte-for-byte
  test. The register would then cite repository files.
- (a') add the paper-module computations (problems 22 and 24) to that module.
- (c) cite only the `docs/data` fields named beside them in each row's Evidence column.

The external literature numbers (DTLight's Table 1 in section 10 and row 6; problems 11, 30, 31 and 32) are not
produced by this project. Q13 asks whether 1.4 covers them.

**R6 — a source that exists only under `output/`.**

- The P9.1 training code commits (all five `p9_1_*` artifacts) are read from `output/p9_1_runs/train_capture.txt`.
  `p9_2_stage2_iql_t_pins.json` reads from the same file.
- `p7_3c_finetune.json`'s clean flag sits in the run records.
- The cells behind `p8_1_context_sweep_cells.json` are in `output/p5_3c/cells`.
- P8.4b's 38,500 cells.
- Register row 17's numbers from `docs/returns/P5.1-gate2.md` (lines 140–160). The register says they are "not
  recomputed; needs the corpus".

Options:

- (a) commit the capture lines, or the run records' provenance blocks, under `docs/data` (small text);
- (b) archive the run directories with a DOI, after P2.3;
- (c) narrow the row.

**R7 — a commit read from the working directory rather than the code root.** No list is possible from the files alone.
The generator flags every file whose writer's helper reads the process's working directory and whose run, by its packet,
started from a run worktree. Options:

- (a) record the code root's commit beside it from the packet, as support;
- (c) narrow.

**R8 — writer unidentified.** `att_ladder_v11.json` and `p9_2_stage2_iql_t_pins.json`. The writer of
`p0_baselines/results.json` is only inferred (the `experiments/` harness). Options:

- (a) name the writer from the packet;
- (c) mark the file "provenance by packet only".

**Scope note.** Only **30 of the 94 files** are cited directly by a register row or an H row. The other 64 are inputs,
declarations, audits or superseded results. Task 1.4 reaches them only through the inputs of the cited files. The
generator therefore computes that input closure from each file's `inputs`, `source` and `*_record` fields, and applies
1.4 to the closure. At `d5a489d`, 30 files are cited directly: 26 by register rows, and 4 more only by H rows (`p4_k20_att_engine_rows`, `p5_3c_train`, `p7_0_gate`, `p8_1_context_sweep_cells`). Following every reference from one `docs/data` file to another, their input closure holds **63 files**. **31 files lie outside it:** `p0_baselines/results`, `p0_baselines/summary.csv`, `p0_baselines_horizon/PROVENANCE.md`, `p0_baselines_horizon/results`, `p0_baselines_horizon/summary.csv`, `p4_3_p4_gate_effect_sizes`, `p4_6_selection_diagnostics`, `p4_7_selection_diagnostics`, `p4_dt_config`, `p4_secondary_training_draws`, `p5_2_declaration`, `p7_1_canonical_order`, `p7_1_conversion_audit`, `p7_1_metric_freeze`, `p7_1_paired_scenarios`, `p7_3a_zero_shot_stage1`, `p7_3d_cap_e`, `p8_4a_admission`, `p8_4b_rederivation_preflight`, `p9_2_demand_shift_audit`, `p9_2_stage2_iql_t_pins`, `p9_3_corpus_verify`, `p9_3_corpus_verify_fixedtime`, `p9_3_corpus_verify_random_fresh`, `p9_3_d5_definition_check`, `p9_3_fixed_time_ruling`, `p9_3_fixed_time_sweep`, `p9_3_old_cells`, `p9_3_preflight`, `p9_3_teachers`, `p9_4_training`. For those, 1.4 is vacuous unless a ruling says otherwise. The closure was computed by a name match (`closure.json`); the generator will follow declared input fields instead.

## 7. The generator and its test (design only; nothing is written in this step)

**Files.**

| file | what it is |
|---|---|
| `offline/evidence_inventory.py` | new module, stdlib only, two commands: `history` and `build` |
| `docs/data/evidence_inventory_declaration.json` | hand-written, reviewed: H rows, R transcription, per-file declared facts |
| `docs/data/evidence_inventory_history.json` | written by `history` (full clone only) |
| `docs/data/evidence_inventory.json` | written by `build` |
| `docs/data/evidence_inventory.md` | rendered by `build` from the JSON |
| `tests/test_evidence_inventory.py` | ungated tests |
| `tests/test_evidence_inventory_gated.py` | gated tests, with reasons that match the CI categories |

The three inventory files under `docs/data` are excluded from table F by name, and a test asserts the exclusion list. No
existing test at `d5a489d` enumerates `docs/data` as a whole: a search for `glob`, `rglob`, `iterdir` and `ls-files`
over the tests found none. To be re-checked at step 2. Decision D6 offers `docs/inventory/` instead.

**Inputs.**

- **The declaration**, hand-written and reviewed. It holds:
  - every H row (`id`, `registered_in`, `standing`, `status`, the status source as artifact + JSON pointer + expected
    value, `files`);
  - the register transcription (the version, the sha256, and per row: `label`, `h_rows`, `files`, `other_sources`);
  - the per-file declared facts that cannot be read from a file:
    - the writer, where no format constant names it;
    - the guard facts (module, commit, line);
    - the meaning of every `true` flag, with its source document;
    - each file's seed pointers.
- **The history file**, written by `history` in a **full clone**: for each F file, its add and last commits, the
  resolution of every recorded commit (abbreviated ids resolved), and the guard checks at the recorded commits (does
  `git show <commit>:<module>` contain the declared guard line?).
- **The files themselves**: `docs/data/**`, read through `git ls-files -z docs/data`. That works in CI's shallow clone,
  because it needs the index, not history.
- **`PREREGISTRATION.md`**: its sha256 only. Statuses are never parsed out of it.

**The output.** `docs/data/evidence_inventory.json` with:

- `format_version: "evidence-inventory/1.0"`;
- the alignment convention: rows are keyed by stable ids, never by line or order;
- the pinned inputs: the register's version and sha256, `PREREGISTRATION.md`'s sha256, the declaration's and the history
  file's sha256;
- the arrays `hypotheses`, `results` and `files`.

The Markdown file is rendered from the JSON alone. The JSON records **no commit of its own and no time**, so the same
inputs give the same bytes on any commit.

**Determinism.**

- `json.dumps(..., sort_keys=True, indent=1, ensure_ascii=False)` plus a final newline; UTF-8; LF.
- Rows are sorted by id.
- No float is computed (only integers and copied strings).
- No `dict` order is relied on.
- No environment variable is read by `build`.

**What runs in CI** (ungated, so it adds no skip):

1. `build` regenerates the JSON and the Markdown and compares them **byte for byte** with the committed files.
2. Every H row's status source resolves: the pointer exists in the named artifact and holds the declared value. This is
   a copy check, not a recomputation, and it catches an artifact that drifts.
3. Every H `status` is one of the four values. There is no `QUESTION` in a committed declaration.
4. Every F file's sha256 matches.
5. A re-scan of every F file finds exactly the commits listed for it. Every 40-hex run anywhere in a file must be listed
   or allow-listed as "not a commit", with a reason.
6. The F set equals `git ls-files docs/data` minus the exclusions.
7. Every R row's files are F rows, and every F row is in the input closure of some R or H row or is listed as "cited by
   none".
8. Positive controls: one mutation per check (a flipped status, a dropped commit, an altered sha256, an extra 40-hex
   run, an unlisted file). Each mutation must make its check fail.

**What is gated** (each skip states its category, as `ci_baseline.json` counts them):

| gated test | needs | category | skips added |
|---|---|---|---|
| `history` reproduces `evidence_inventory_history.json` byte for byte | full history (CI's checkout is shallow, without tags) | `shallow_checkout` | +1 |
| every declared guard line is present at its recorded commit | full history | `shallow_checkout` | +1 |
| the register transcription equals `LOGIC_M2.md` at the pinned sha256; every "Evidence" citation maps to an F row or a listed other source | `RLTRAFFIC_PAPER_DIR` | `paper_register` | +1 |
| the facts read from `output/` (the P9.1 capture lines, the few-shot `runtime.git_dirty` flags) hold | `RLTRAFFIC_OUTPUT_ROOT` | `campaign_output` | +1 |

**The skip ceiling.** It goes from 501 to **505**:

- `shallow_checkout` 7 → 9;
- `paper_register` 3 → 4;
- `campaign_output` 127 → 128.

As every ceiling move in this project has been, it is raised in `.github/ci/ci_baseline.json` only after a CI run has
**observed** it. `.github/` is not touched in step 1.

**When the register's version changes.** References stay valid because the register refers to the inventory by stable
ids:

- an F row by its path;
- an H row by its id (`H3.2-grid`);
- an R row by the register's own row id (the register keeps its ids stable: 31 rows, out of order).

Neither side cites a line. The inventory pins the register version and sha256 it was checked against. When the paper
track publishes a new version:

- the gated `paper_register` test fails, and its message says which rows changed;
- a new declaration revision with the new version and sha256 is committed;
- the older inventory stays readable at its commit.

The register cites the inventory as "`docs/data/evidence_inventory.json` (format `evidence-inventory/1.0`, sha256 …), row
`<id>`". In the CI build, the register's sha256 is read from the declaration, so CI never needs `paper/`.

## 8. A PROJECT_PLAN section 6 item, and a tag (proposals only; neither is created)

**Section 6 item: yes.** CLAUDE.md section 6 makes a ticked box in the merge commit part of every task's Definition of
Done. The manual drift check (`PROJECT_PLAN` section 6) matches a packet to a box by the packet's base name. Proposal:

- an item under "Phase P10 — Paper & release", labelled `**EVIDENCE_INVENTORY**` (tasks 1.1 and 1.4 of the paper
  plan), so that `docs/returns/EVIDENCE_INVENTORY.md` matches it;
- ticked in the merge commit of step 2.

The drift check is not automated (DEFERRED 26). Run at `d5a489d`, it reports 26 packets without a ticked box (P5.2b …
P7.3a among them), so adding the box changes nothing in CI.

**A tag before the generator: yes, after the rulings, not now.** The precedents (`p8.1-plan`, `p8.1-plan-a1`,
`p9.4-plan`, `p9.4-plan-a1`) are annotated tags, created by the author, whose message carries the plan's sha256 and
states what did not yet exist.

Here a tag cannot show blindness, because the survey already shows which files lack provenance. It can still fix the
rules:

- the status mapping;
- the proof/support split;
- the gap codes;
- the generator's checks.

Proposal: no tag on this draft, which has open questions. One tag, `evidence-inventory-plan`, at the plan revision that
records the master's rulings, before any generator code exists. The message carries the plan's sha256.

## 9. Decisions for the author and the master

- **D1 (master): the questions Q1–Q12 (section 4.3).** Q1–Q9 decide the status of 12 rows. Q10–Q12 decide scope,
  granularity and one note. Until each is ruled, its row cannot take a status, and step 2 cannot build.
- **D2 (master): the disagreements D1–D7 with the register (section 4.4).** For each, either the inventory's value
  stands and the paper track revises its cell, or the register's wording is kept beside the inventory's status. None
  is resolved here.
- **D3 (master): proof or support.**
  - A gated byte-for-byte rebuild (T-regress) whose last local run is recorded in a packet with its output tail: is it
    proof (P) or support (S)?
  - Is P(d) on HEAD's code (as `test_p8_1_recompute.py` does) enough for 1.4, or must the rebuild run at the recorded
    commit?
- **D4 (author, then master): section 6's items, one by one.** For each R1–R8 item, choose (a), (b) or (c). (b) stays
  closed until P2.3 and P10.0. The heaviest items:
  - R5: `register_check.py` and its JSON, cited by 24 rows (21 cite the script, 3 only its JSON: section 6, R5);
  - R3: `p8_4b_rederivation.json`, behind rows 2, 3 and 13;
  - R6: the P9.1 commits read from `output/`.
- **D5 (master): Q13.** Do the external literature numbers (DTLight's, and problems 11, 30, 31 and 32) fall under 1.4?
  - (a) no, they are citations;
  - (b) yes, each needs its source pinned (a DOI and the page).
- **D6 (author): where the outputs live.**
  - (a) `docs/data/`, as the brief suggests: three new files there, excluded from table F by name;
  - (b) `docs/inventory/`, so that `docs/data` keeps only experiment artifacts.
- **D7 (author): the skip ceiling.** +4 (501 → 505) in the three named categories, raised only after a CI run observes
  it, under the author's written authorisation (`.github/` is outside this task).
- **D8 (author): the section 6 item and the tag (section 8).**
- **D9 (author): the dirty audit.** Investigate `p9_2_demand_shift_audit.json`'s `git_dirty: true` at `bdf07ac5`
  (cause not found) before its R3 option is chosen.

## 10. The survey scripts (scratchpad, not committed)

All are in `/tmp/claude-1000/s/495875670845/scratchpad/`. All are read only, and all ran on 2026-12-06: at `d5a489d`,
except `recount_fixes.py`, which ran at `7465012` for the corrections in the header.

| script | output | what it does |
|---|---|---|
| `survey_register.py` | `register_rows.json`, `register_misc.json` | parses the register's 31 rows and sections |
| `survey_data.py` | `data_fields.json` | every key, commit field, dirty field and provenance field of the 94 files |
| `survey_commits.py`, `digest_commits.py` | `commit_resolution.json`, `commits_digest*.txt` | resolves every recorded commit (`git cat-file`, `merge-base --is-ancestor`) |
| inline | `file_commits.json` | commit → pointers, per file |
| `survey_history.py` | `file_history.json` | add and last commits (with and without `--follow`), packets, reviews, tests |
| `survey_tests.py` | `tests_map.json` | the tests naming each file |
| `survey_amendments.py` | `amendments.json` | section 12 indexed by amendment and part |
| `survey_guards.py` | (stdout) | the writer's tree checks at each recorded commit |
| `survey_seeds.py` | `seeds.json` | seeds and held-out draws by both routes |
| `build_tables.py` | `table_files.md`, `table_register.md`, `counts.json` | renders sections 5.3 and 5.4 |
| inline | `closure.json`, `closure_fixed.json` | the input closure of the cited files (`closure_fixed.json` after the citation rule was corrected) |
| inline | `recompute_map.json` | parses the test survey's report (below) into one entry per file |
| `recount_fixes.py` | (stdout) | the corrections above: the files cited directly (three routes) and the register rows citing `register_check` (two routes), read from `7465012`'s plan and from `LOGIC_M2.md` |

A test survey by a read-only subagent (its report kept with the session's tool results, not in the repository) mapped every test that reads a `docs/data` file, and recorded whether it rebuilds
the file byte for byte or checks values, and its gate. Its result is folded into section 5.4's recompute column.
