# EVIDENCE INVENTORY — the plan (step 1): the paper master's tasks 1.1, 1.3, 1.4 and 1.5, and the gate of module 1

**Status.** Step 1 of the task: **the plan only**. No generator code, no table and no test exist on this branch, and
nothing reaches `main` before the paper master approves this plan. Every number below was produced by a read-only
command run in this session (2026-12-06, and 2026-12-07 for the addendum); the commands are the survey scripts named in
section 10.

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

Apart from this note and the recount script's row in section 10, the corrections commit changed nothing.

**Addendum of 2026-12-06** (the third commit on this branch; the first two are not amended). The paper master added three
tasks of the paper plan that go through the same files, and the author's decision on DEFERRED 41. Where each item is:

| addendum item | where in this plan | question, decision |
|---|---|---|
| 1. Task 1.3, fair baselines | section 11 (new); section 7, check 10 | Q14, D10 |
| 2. Task 1.5, the cut list | section 12 (new); section 7, check 10 | Q15, D11 |
| 3. R1.2, completeness | section 13.1 (new); section 7, check 8, with its controls in check 11 | Q16, D12 |
| 3. R1.1, reproduction | table F's last column (section 5.4); section 13.2 (new); section 7, check 9 | Q17, D13 |
| 4. DEFERRED 41, the thread pin | section 14 (new) | D14 |
| found while running the gates: the English gate's locale | section 14 | D15 |

- **Numbering.** The new sections follow section 10, so sections 0–10 keep the numbers the master has read. The new
  questions and decisions are numbered in the order of their sections.
- **What changed in place.** Sections 7–10 gained the addendum's parts. In sections 0–6, only section 5.4 changed: table
  F has a new last column, and the key has a new entry for it.
- **What did not change.** No status, count or option of the first two commits changed.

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
- **Regenerable today (R1.1)**, added by the addendum: the class of section 13.2, then the command or test. It comes
  from two read-only subagent surveys (section 10), spot-checked. Five cells were settled by runs into the scratchpad
  on 2026-12-07, and are marked "(run 2026-12-07)".

| # | file (under `docs/data/`) | writer (by format constant) | code commit(s): value (key) resolution | clean-tree evidence (source) | recompute test | add / last commit (no `--follow`) | packets and reviews naming it | register rows | H rows | seeds / held-out draws (counted) | 1.4 class, reasons | regenerable today from committed records, without training (R1.1, section 13) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `att_ladder_v11.json` | unidentified (no format field) | none | none (no commit recorded) | none found | 0c5f1b8e / 0c5f1b8e | P2.6, P4, P5.1-gate2 +2 | - | - | 0 / 0 | N R1 R4 R8 | N-corpus: `att_ladder --json-out ...` reads the corpus episodes (not committed) |
| 2 | `fixed_time_sweep/README.md` | hand-written README (no writer) | none | none (no commit recorded) | values gated: 1 test file(s) | b0c3ddf5 / b0c3ddf5 | P9.3-A7 | - | - | n.a. | N R1 R4 | N-hand: hand-written; no packet names its author |
| 3 | `p0_baselines/results.json` | experiments harness (inferred; no format field) | none | none (no commit recorded) | none found | e0eabfcc / e0eabfcc | P0-closeout, P7.2b | - | - | 3 / 0 | N R1 R4 | N-train: `experiments/run.py experiments/configs/p0_baselines.json` trains MAPPO (CityFlow); copied by hand |
| 4 | `p0_baselines/summary.csv` | experiments harness (inferred; no format field) | none | none (no commit recorded) | none found | e0eabfcc / e0eabfcc | P0-closeout | - | - | n.a. | N R1 R4 | N-train: the same run; a pure function of the committed `results.json` exists (`experiments/report.py`), no command |
| 5 | `p0_baselines_horizon/PROVENANCE.md` | rederive_anchors | `c41db668` (prose: "Git hash") main | none (no commit recorded) | none found | 7fd69a7b / ef748bbd | P8.0 | - | - | n.a. | S R4 | N-train: `rederive_anchors` trains MAPPO; `_provenance_md` could build it from `results.json`, no command; embeds a time |
| 6 | `p0_baselines_horizon/results.json` | rederive_anchors | `c41db668` (git_hash) main | none (no tree check in the writer at the recorded commit) | none found | 7fd69a7b / ef748bbd | P8.0 | - | - | 3 / 0 | S R4 | N-train: `rederive_anchors` trains MAPPO (CityFlow); embeds `generated_utc` and `git_hash` |
| 7 | `p0_baselines_horizon/summary.csv` | rederive_anchors | none in the file; the directory's PROVENANCE.md records `c41db668` | none (no commit recorded) | none found | 7fd69a7b / ef748bbd | P8.0 | - | - | n.a. | S R1 R4 | N-train: `rederive_anchors`; `_summary_csv` could build it from `results.json`, no command |
| 8 | `p4_3_p4_gate_effect_sizes.json` | rtg_calibration | `6e4526c4` (runtime.git_commit, runtime.written_at_git_commit) main; `1414daa2` (runtime.measurement_git_commits[]) main; `862706c7` (runtime.measurement_git_commits[]) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s) | 7ea97fad / 3b28d484 | P0.10, P4.3, P5.3c +2 | - | - | 0 / 0 | S R4 | N-prov: `rtg_calibration --manifest X effect-sizes` from committed `p4_gate`, thresholds; values equal; `runtime` and the input paths differ (run 2026-12-07) |
| 9 | `p4_3_probe.json` | rtg_calibration | `6e4526c4` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s); values gated: 2 test file(s) | 7ea97fad / 3b28d484 | P4.3, P7.2a, P7.2a-halfB +3 | - | - | 0 / 0 | S R4 | N-ckpt: `rtg_calibration probe` needs `output/p4_dt/` checkpoints, the corpus manifest, draws; CityFlow |
| 10 | `p4_3_rtg.json` | rtg_calibration | 8 distinct (runtime.git_commit, runtime.measurement_git_commits[], runtime.unreachable_measurement_commits[], ...); ABSENT, main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s) | 01f46e69 / 3b28d484 | P4.3, P5.3a, P5.3c +3 | - | - | 5 / 100 | S R2 R4 | N-output: `rtg_calibration report` reads `output/p4_3/eval_*.json` |
| 11 | `p4_4_baselines.json` | offline_baselines | `13732f3a` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 5 test file(s); values gated: 1 test file(s) | 66fdc30f / e575ff71 | A25-A26-proposal, P4.3, P4.4 +10 | 2, 3, 4 | G-P4.4, F-A6 | 5 / 100 | S R4 | N-output: `offline_baselines report` reads `output/p4_4/` gate and evaluation files |
| 12 | `p4_4_training.json` | offline_baselines | `c13aaa98` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values gated: 2 test file(s) | 66fdc30f / e575ff71 | P4.3, P4.4, P4.5 +4 | - | - | 5 / 0 | S R4 | N-train: `offline_baselines train`, then `compose` |
| 13 | `p4_5_baselines.json` | offline_baselines | `b99b096e` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 2 test file(s) | 50c7e7f1 / 50c7e7f1 | P4.3, P4.5, P8.2 +2 | 4 | - | 5 / 100 | S R4 | N-output: `offline_baselines report-selection` reads `output/p4_4/` files |
| 14 | `p4_5_selection.json` | offline_baselines | `b99b096e` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s) | 50c7e7f1 / 50c7e7f1 | P4.3, P4.5, P8.2 | - | - | 5 / 0 | S R4 | N-train: `offline_baselines train --selection-arm ...` |
| 15 | `p4_6_declaration.json` | method_tier_grid | `0e1b6eb3` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 37822509 / e528581a | P4.6, P8.2-G1 | - | - | 0 / 0 | S R4 | N-corpus: `method_tier_grid declare` reads the corpus |
| 16 | `p4_6_grid.json` | method_tier_grid | 5 distinct (runtime.git_commit, runtime.measurement_git_commits[], runtime.written_at_git_commit); main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 5 test file(s); values gated: 2 test file(s) | 0e1b6eb3 / e528581a | A25-A26-proposal, G5_P52C_M2B_FINDINGS, P4.6 +17 | - | - | 5 / 100 | S R4 | N-output: `method_tier_grid report` reads `output/p4_6/` gate and evaluation files |
| 17 | `p4_6_selection_diagnostics.json` | method_tier_grid | `0e1b6eb3` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 37822509 / e528581a | P4.6 | - | - | 0 / 0 | S R4 | N-corpus: `method_tier_grid diagnostics` reads the corpus |
| 18 | `p4_6_training.json` | method_tier_grid | `0d3ccce7` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | values gated: 2 test file(s) | 0d3ccce7 / 0e1b6eb3 | A25-A26-proposal, P4.6, P8.2 +1 | - | - | 5 / 0 | S R4 | N-train: `method_tier_grid train --tier T` |
| 19 | `p4_7_declaration.json` | method_tier_grid | `e5362650` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 639f4678 / 639f4678 | P4.7, P7.2b, review_A_findings | - | - | 0 / 0 | S R4 | N-corpus: `method_tier_grid --artifact-prefix p4_7 declare` (arguments inferred; no packet records them) |
| 20 | `p4_7_grid.json` | mixture_tiers | 7 distinct (runtime.git_commit, runtime.measurement_git_commits[], runtime.written_at_git_commit); main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 5 test file(s); values gated: 2 test file(s) | d2e911bd / 71aa3b20 | G5_P52C_M2B_FINDINGS, P4.7, P5.2c +9 | - | - | 5 / 100 | S R4 | N-output: `mixture_tiers report` reads `output/p4_7/` files |
| 21 | `p4_7_selection_diagnostics.json` | method_tier_grid | `e5362650` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 639f4678 / 639f4678 | P4.7 | - | - | 0 / 0 | S R4 | N-corpus: `method_tier_grid --artifact-prefix p4_7 diagnostics` |
| 22 | `p4_7_training.json` | method_tier_grid | `cee02937` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | values gated: 1 test file(s) | 6ea3b395 / d2e911bd | P4.7, P5.3c-C2.1, P7.3a-3.5b-3.6 +3 | - | - | 5 / 0 | S R4 | N-train: `method_tier_grid --artifact-prefix p4_7 train --tier mixNN` |
| 23 | `p4_dt_config.json` | dt_gate | `b4a2fc65` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 29b4a9aa / 29b4a9aa | A25-A26-proposal, P4, P4.3 | - | - | 0 / 0 | S R4 | N-train: `dt_gate train` (the config is read back from the trained checkpoint) |
| 24 | `p4_gate.json` | dt_gate | `862706c7` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 2 test file(s); values gated: 3 test file(s) | 5fa41632 / 29b4a9aa | A25-A26-proposal, P0.10, P4 +10 | 13 | G-P4.2 | 5 / 100 | S R4 | N-ckpt: `dt_gate evaluate` needs `output/p4_dt/` checkpoints, the manifest, draws; CityFlow |
| 25 | `p4_heldout_thresholds.json` | dt_gate | `1414daa2` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s); values gated: 4 test file(s) | b4a2fc65 / b4a2fc65 | P4, P4.6, P4.7 +3 | - | - | 5 / 100 | S R4 | N-ckpt: `dt_gate baselines` needs MAPPO checkpoints; MaxPressure and MAPPO on CityFlow |
| 26 | `p4_k20_att_engine_rows.json` | context_sweep | `3f8d0490` (campaign_provenance.git_commit) main; `c5077213` (extraction.code_commit) main | TRUE source.campaign_provenance.code_dirty, inherited from P8.4b's campaign; extraction clean at c5077213 | values/copies in CI: 1 test file(s); values gated: 2 test file(s) | 1d1f67f3 / 1d1f67f3 | A25-A26-proposal, P5.3c, P5.3c-C1C2 +2 | - | G-A26c | 5 / 100 | S R3 | N-output: `context_sweep extract-reference-rows` reads `output/p8_4b_rederivation/` cells |
| 27 | `p4_secondary_training_draws.json` | dt_gate | `862706c7` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 53514b6f / 29b4a9aa | P4 | - | - | 5 / 0 | S R4 | N-ckpt: `dt_gate evaluate --draws training` needs `output/p4_dt/` checkpoints; CityFlow |
| 28 | `p4_training.json` | dt_gate | `b4a2fc65` (runtime.git_commit) main | none (no tree check in the writer at the recorded commit) | values gated: 1 test file(s) | 5fa41632 / 5fa41632 | A25-A26-proposal, P4, P4.3 +7 | - | - | 5 / 0 | S R4 | N-train: `dt_gate train` |
| 29 | `p5_1_declaration.json` | spatial_mixing | none | none (no commit recorded) | none found | 097f55df / 097f55df | P5.1, P8.1, P8.2-C1C3 +1 | - | - | 0 / 0 | N R1 R4 | N-corpus: `spatial_mixing declare` reads the corpus |
| 30 | `p5_1_grid.json` | spatial_mixing | none | none (no commit recorded) | values gated: 1 test file(s) | 4921da94 / d354ace5 | G5_P52C_M1A_FINDINGS, G5_P52C_M2A_FINDINGS, P5.1 +8 | - | - | 0 / 0 | N R1 R4 | N-output: `spatial_mixing report` reads `output/p5_1/eval_*.json` |
| 31 | `p5_2_declaration.json` | tier_sweep | none | none (no commit recorded) | none found | b021c403 / b021c403 | P5.2, T4-artifact-consistency | - | - | 1 / 0 | N R1 R4 | Y-cmd: `python -m offline.tier_sweep --out-dir DIR declare-campaign`, code constants only; byte-identical (run 2026-12-07); no test |
| 32 | `p5_2_declaration_fixedtime.json` | tier_sweep | none | none (no commit recorded) | none found | 55e775db / 55e775db | P5.2 | - | - | 0 / 0 | N R1 R4 | N-corpus: `tier_sweep --tier fixedtime declare` reads the corpus |
| 33 | `p5_2_declaration_mappo1000.json` | tier_sweep | none | none (no commit recorded) | none found | 911796e3 / 911796e3 | P5.2 | - | - | 0 / 0 | N R1 R4 | N-corpus: `tier_sweep --tier mappo1000 declare` reads the corpus |
| 34 | `p5_2_declaration_maxpressure.json` | tier_sweep | none | none (no commit recorded) | none found | 55e775db / 55e775db | P5.2 | - | - | 0 / 0 | N R1 R4 | N-corpus: `tier_sweep --tier maxpressure declare` reads the corpus |
| 35 | `p5_2_declaration_random.json` | tier_sweep | none | none (no commit recorded) | none found | 55e775db / 55e775db | P5.2, P8.2 | - | - | 0 / 0 | N R1 R4 | N-corpus: `tier_sweep --tier random declare` reads the corpus |
| 36 | `p5_2_spatial_footprint.json` | spatial_footprint | `886df0f7` (runtime.git_commit, runtime.written_at_git_commit) main | flag False @runtime.git_dirty | none found | 2eec4094 / 2eec4094 | P5.4, README-2026-10-05 | 16 | E-A22, E-A22.1 | 5 / 0 | P(a)  | N-ckpt: `spatial_footprint` needs `output/p5_2/` checkpoints and cells, the corpus; no simulator |
| 37 | `p5_2_statements.json` | tier_statements | `1d6519eb` (git.commit) main | flag False @git.dirty | full rebuild, gated: test_tier_statements [output]; values/copies in CI: 1 test file(s); values gated: 1 test file(s) | 9fa93e91 / 5f67361a | G5_P52C_M1A_FINDINGS, G5_P52C_M1B_FINDINGS, G5_P52C_M2A_FINDINGS +33 | 16 | - | 1 / 100* | P(a)  | N-output: `tier_statements build` reads `output/`; its byte test (`test_tier_statements`) is gated on `output/` |
| 38 | `p5_2b_iql_correction.json` | iql_correction | `4e849fa4` (git.commit) main; `9460800a` (hyperparameters_of_the_originals.git_commit) main | flag False @git.dirty | full rebuild, gated: test_iql_correction [other]; values/copies in CI: 1 test file(s) | 9ccd9377 / 9ccd9377 | G5_P52C_M1A_FINDINGS, G5_P52C_M2A_FINDINGS, G5_P52C_M2B_FINDINGS +8 | - | - | 5 / 100* | P(a)  | N-output: `iql_correction report` reads `output/` and the corpus; its byte test is gated on both |
| 39 | `p5_3a_rtg_probe.json` | rtg_ablation | `c433eda3` (runtime.git_commit, runtime.measurement_git_commits[]) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 2 test file(s) | b3c0f91d / b41ef76d | G5_P52C_M2B_FINDINGS, P5.2c, P5.3a +1 | - | - | 5 / 1 | S R4 | N-output: `rtg_ablation report` reads `output/p5_3a/` |
| 40 | `p5_3b_decomposition.json` | nortg_decomposition / nortg_campaign | `570f4605` (runtime.git_commit, runtime.measurement_git_commits[]) main | flag False @runtime.git_dirty, tree.allow_dirty_used, ... | none found | 34ddd98b / 34ddd98b | P5.3b-fix, P5.3b-fix-preflight, P8.2-G1 | 18 | - | 5 / 100 | P(a)  | N-output: `nortg_decomposition report` reads `output/p5_3b_decomp/` chunks |
| 41 | `p5_3b_nortg.json` | nortg_decomposition / nortg_campaign | 4 distinct (runtime.git_commit, runtime.measurement_git_commits[], runtime.written_at_git_commit, ...); main | flag False @runtime.git_dirty, tree.allow_dirty_used, ... | values/copies in CI: 2 test file(s) | 6beab47b / d0abfaf4 | A25-A26-proposal, G5_P52C_M2B_FINDINGS, P5.2c_C6c +9 | 18, 19, 27 | - | 5 / 100 | P(a)  | N-output: `nortg_campaign report` reads `output/p5_3b/` files |
| 42 | `p5_3c_context_sweep.json` | context_sweep | `9c4603ca` (provenance.chunk_code_commits[], report_code.code_commit) main | flag False @report_code.code_dirty | full rebuild, gated: test_p5_3c_artifact [output]; values/copies in CI: 4 test file(s) | 80a70cb3 / 80a70cb3 | G5_P52C_M2B_FINDINGS, P5.2c_C6c, P5.3c +6 | 8 | H4, G-A26c, E-A26e-mappo1000, E-A26e-mix50 | 5 / 100* | P(a)  | N-output: `context_sweep report` reads `output/p5_3c/cells`, the corpus, draws; its byte test is gated on `output/` |
| 43 | `p5_3c_train.json` | context_sweep | `1f446f23` (mappo1000_k10_b64_seed101.code_commit, mappo1000_k10_b64_seed202.code_commit) main; `8327128c` (record.code_commit) main | context_sweep@8327128c refuses a dirty code tree (train path) | values gated: 1 test file(s) | c55693ac / c55693ac | P5.3c, P5.3c-C1C2, P5.3c-C3 +4 | - | H4, E-A26.1a | 5 / 0 | P(a+b)  | N-output: `context_sweep record` reads the training records under `output/p5_3c_training`, and the corpus |
| 44 | `p7_0_gate.json` | transfer_gate (inferred; format "1.0") | `35ec8d7c` (runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s); values gated: 1 test file(s) | 9f389c2c / a2d023ce | P0.10, P7.0, P7.1 +2 | - | G-P7.0 | 0 / 0 | S R4 | N-output: `transfer_gate --skip-collect` reads `output/p7_0` (SUMO and CityFlow episodes); embeds its commit |
| 45 | `p7_1_canonical_order.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 4f37c4f2 / 7efafa7d | P7.1 | - | - | 0 / 0 | N R1 R4 | Y-cmd: `python -m offline.backend_alignment --repo-root . --out-dir DIR tables`; byte-identical (run 2026-12-07); no test |
| 46 | `p7_1_conversion_audit.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 4f37c4f2 / 7efafa7d | P7.1 | - | - | 0 / 0 | N R1 R4 | N-local: the same `tables` command needs the gitignored RESCO candidates (`--candidates-root`); without them the grid4x4 pair drops (run 2026-12-07) |
| 47 | `p7_1_metric_freeze.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 7cebd4f4 / 7cebd4f4 | P7.1, P7.1-halfA, P7.1-preflight-part1.partial +2 | - | - | 0 / 0 | N R1 R4 | N-output: `sumo_att_reference report` reads `output/p7_1/freeze_*.json` (SUMO and CityFlow runs) |
| 48 | `p7_1_paired_scenarios.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 4f37c4f2 / 7efafa7d | P7.1 | - | - | 0 / 0 | N R1 R4 | Y-cmd: `backend_alignment tables`, as for the canonical order; byte-identical (run 2026-12-07) in a tree without the gitignored `scenarios/draws`; no test |
| 49 | `p7_2b_calibration.json` | transfer_calibration | `ded56a0e` (canary.git_commit, git_commit) main; `f31973eb` (probe_chunks_canary.git_commit) main | flag False @canary.git_dirty, git_dirty | full rebuild, gated: test_t_regress_artifacts [output]; values gated: 2 test file(s) | b63d56bf / b63d56bf | A23-proposal, P7.2b, P7.2b-e1.3-e1.4 +6 | - | - | 0 / 0 | P(a)  | N-output: `transfer_calibration report`; its byte test is gated on `output/p7_2b` and copies the provenance |
| 50 | `p7_3a_zero_shot.json` | transfer_curve | `8bf7eae7` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_t_regress_artifacts [history]; values/copies in CI: 5 test file(s); values gated: 2 test file(s) | fd98dbd6 / fd98dbd6 | A23-proposal, P7.3a-3.5b-3.6, P7.3b +12 | 9, 11, 14, 30 | H3.1-hz1x1, H3.2-hz1x1, H3.3-hz1x1, E-A17d | 5 / 100 | P(a)  | N-output: `transfer_curve report`; its byte test is gated on `output/p7_3a` (SUMO cells, checkpoints, draws) |
| 51 | `p7_3a_zero_shot_stage1.json` | transfer_curve | `8bf7eae7` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | none found | 5142cd45 / 5142cd45 | P7.3a-3.5b-3.6, P7.3d-preflight-2 | - | - | 5 / 100 | P(a)  | N-output: `transfer_curve report --stage confirmatory` reads `output/p7_3a` chunks; no test |
| 52 | `p7_3b_anchor.json` | transfer_curve | `f13358eb` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_t_regress_artifacts [other]; values/copies in CI: 1 test file(s) | 86812e7a / 86812e7a | A23-proposal, P7.3b, P7.3d +6 | 30 | - | 5 / 100 | P(a)  | N-output: `transfer_curve report --stage anchor`; its byte test is gated on `output/` and substitutes the provenance |
| 53 | `p7_3b_anchor_training.json` | anchor_training | `b35216ca` (runtime.git_commit, runtime.written_at_git_commit) main | flag False @runtime.git_dirty | none found | b8e6cb0c / b8e6cb0c | P7.3b, P8.2, P8.2-G1 | - | - | 5 / 0 | P(a)  | N-train: `anchor_training` trains five seeds on SUMO corpora |
| 54 | `p7_3c_finetune.json` | few_shot | `42119554` (build_k100.git_commit, ft_k100_b1000_seed101.git_commit) main | few_shot@42119554 records git_dirty into the run's runtime block, which the committed file does not carry (output/ only) | values gated: 1 test file(s) | c6169005 / c6169005 | P7.3c, P7.3c-G8, P8.2 +2 | - | - | 5 / 0 | S R6 | N-train: `few_shot record` reads 30 fine-tune checkpoints and run records; the committed file is a copy |
| 55 | `p7_3c_grid4x4.json` | transfer_curve | `bddcb2c3` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_p7_3c_regress [other]; values/copies in CI: 1 test file(s) | 574ab412 / 574ab412 | P7.3c, P8.2, P9.1 +1 | 15 | H3.3-grid, E-A24e-total, E-A24e-adapt | 5 / 100 | P(a)  | N-output: `transfer_curve report --stage p7_3c`; its byte test is gated on `output/p7_3c/cells` |
| 56 | `p7_3d_calibration.json` | transfer_calibration | `01bb0c58` (git_commit) main | flag False @git_dirty | none found | 0db9d089 / 0db9d089 | A24-proposal, P7.3c, P7.3c-G1 +4 | - | - | 0 / 100* | P(a)  | N-output: no command (a library function only); `output/p7_3d/calibration` chunks and `output/p5_2` checkpoints |
| 57 | `p7_3d_cap_e.json` | materialise_draws | `73bf6378` (git_commit) main | flag False @git_dirty | none found | d465ec3e / d465ec3e | P7.3d | - | - | 0 / 100 | P(a)  | N-local: `materialise_draws --report-cap-e` needs the gitignored `scenarios/draws` and the RESCO clone; no simulator |
| 58 | `p7_3d_grid4x4.json` | transfer_curve | `10d8fe81` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_p7_3c_regress [other]; values/copies in CI: 4 test file(s); values gated: 1 test file(s) | 4b0c4f08 / 4b0c4f08 | A24-proposal, P7.3c, P7.3c-G1 +7 | 10, 14 | H3.1-grid, H3.2-grid, H3.3-grid | 5 / 100 | P(a)  | N-output: `transfer_curve report --stage grid4x4_confirmatory`; its byte test is gated on `output/` |
| 59 | `p7_3d_reference_cells.json` | transfer_curve | `747cb252` (git_commit) main | flag False @git_dirty | values gated: 1 test file(s) | 9c4a9799 / 9c4a9799 | A23-proposal, P7.3d, P7.3d-preflight-2 | - | - | 0 / 3 | P(a)  | N-sim: no command (a library function after the reference-cell rolls); SUMO and CityFlow episodes; wall-clock seconds |
| 60 | `p8_1_context_sweep_cells.json` | final_statistic | `9c4603ca` (source.chunk_code_commits[]) main | context_sweep@9c4603ca refuses a dirty code tree on the cell path (L857); extraction commit not recorded | full rebuild, gated: test_p8_1_row8_cells [output]; values/copies in CI: 1 test file(s) | 0261a90c / 0261a90c | P8.1 | - | H4 | 5 / 100 | S  | N-output: `final_statistic row8-cells` reads `output/p5_3c/cells`; its byte test is gated on `output/` |
| 61 | `p8_1_final_statistic.json` | final_statistic | `0f7e2f94` (provenance.plan_tag_commit) main; `c39bef09` (provenance.code_commit) main | flag False @provenance.code_dirty | full rebuild in CI: test_p8_1_recompute; values/copies in CI: 2 test file(s) | b620dfec / b620dfec | P8.1 | 1, 2, 3, 5, 6, 8, 9, 10, 12, 31, 13, 16, 17, 18, 20, 21, 23, 27 | - | 5 / 100* | P(d)  | Y-CI: `test_p8_1_recompute` rebuilds it from committed `docs/data` with the provenance copied; no recorded CI run has executed it yet |
| 62 | `p8_2_compute.json` | compute_table | `1e26bb7c` (git.commit) main | flag False @git.dirty | full rebuild, gated: test_compute_table [other]; values/copies in CI: 1 test file(s) | e637e810 / 3ee4819b | P5.2b, P5.2b-G1, P8.2 +5 | 25 | - | 5 / 0 | P(a)  | N-output: `compute_table build` reads a latency run, checkpoints, the corpus; its byte test is gated on `output/` |
| 63 | `p8_3_d4rl_calibration.json` | calibration.d4rl_adapter | `48596415` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 6d7b9e9a / 6d7b9e9a | P8.3, P9.1-campaign-ready, P9.1-preflight | - | - | 5 / 0 | S R4 | N-train: `calibration.d4rl_run train` trains BC, BC-top10 and IQL on the D4RL hdf5 (not committed) |
| 64 | `p8_3_gates.json` | calibration.d4rl_adapter | `a03cb7a4` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 0c260120 / 0c260120 | P8.3 | 21 | - | 0 / 0 | S R4 | N-corpus: `calibration.d4rl_run gates` reads the D4RL hdf5 (not committed); MuJoCo steps, no training |
| 65 | `p8_4a_admission.json` | admission_probe | `53e995da` (runtime.git_commit, runtime.written_at_git_commit) main; `cf569af4` (code_provenance.git_commit) main | flag False @code_provenance.code_dirty, code_provenance.git_dirty | values gated: 1 test file(s) | 8ea047b4 / 5389cf40 | P7.3d, P8.4a | - | - | 5 / 10 | P(a)  | N-output: `admission_probe report` reads `output/p8_4a` cells |
| 66 | `p8_4a_admission_escalated.json` | admission_probe | `53e995da` (runtime.git_commit, runtime.written_at_git_commit) main; `cf569af4` (code_provenance.git_commit) main | TRUE git_dirty but code_dirty false (docs-only, by the helper's own definition) | values gated: 1 test file(s) | 7808c565 / 5389cf40 | P8.4a | - | - | 5 / 100 | S R3 | N-output: `admission_probe report --escalated` reads `output/p8_4a` cells |
| 67 | `p8_4b_g0_reference.json` | engine_att_reference | `e4ba53cb` (code_provenance.git_commit, runtime.git_commit) main | flag False @code_provenance.code_dirty, code_provenance.git_dirty | none found | 6885707f / 3e444292 | P7.3d, P8.4b | - | - | 3 / 4 | P(a)  | N-output: `engine_att_reference report` reads `output/p8_4b_g0` episodes |
| 68 | `p8_4b_rederivation.json` | att_rederivation | `3f8d0490` (code_provenance.git_commit, runtime.git_commit) main | TRUE code_dirty+git_dirty at 3f8d0490; producer unrecorded (DEFERRED 65 MJ-3; review P8.4b) | none found | 5986f4b0 / 2873c11c | A25-A26-proposal, G5_P52C_M1A_FINDINGS, G5_P52C_M2A_FINDINGS +10 | 2, 3, 13 | G-P4.2, G-P4.4 | 0 / 0 | S R3 | N-output: no command (a library function only; the CLI has `preflight`, `run`, `status`); 38,500 cells in `output/` |
| 69 | `p8_4b_rederivation_preflight.json` | att_rederivation | none | none (no commit recorded) | none found | 7cd47d27 / 3cc9b377 | P8.2-G1, P8.4b, P8.4b-campaign-handover | - | - | 5 / 100* | N R1 R4 | N-output: `att_rederivation preflight` reads `output/`, checkpoints, the corpus; wall-clock seconds |
| 70 | `p9_1_budget.json` | corrective_report | 4 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:hz1x1:bc_100k@mappo1000.code_commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, g4_diff_stat.txt +9 | 22 | P-A27g-mappo1000, P-A27g-mix50 | 5 / 100 | S R6 | N-output: `corrective_report report` reads `output/p9_1_runs`, the corpus, draws; its byte test is gated on `output/` |
| 71 | `p9_1_exposure_parity.json` | corrective_report | 4 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:grid4x4:bc_m@fixedtime.code_commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, P9.3 +9 | 5, 6, 7, 12, 17 | H1.2, S10-collapse | 5 / 100 | S R6 | N-output: `corrective_report report`, as for the budget; byte test gated on `output/` |
| 72 | `p9_1_iql_targets.json` | corrective_report | 4 distinct (d4rl_session.code_commit, evaluation_code_commit.code_commit, git.commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, P9.1-campaign-ready +12 | 1, 3, 5, 7, 9, 12, 18, 21 | H1.2 | 5 / 100 | S R6 | N-output: `corrective_report report`, as for the budget; byte test gated on `output/` |
| 73 | `p9_1_mixture.json` | corrective_report | 5 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:hz1x1:bc@mix_m1000_m500.code_commit, ...); main | flag False @git.dirty, runtime.git_dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, g4_diff_stat.txt +7 | 1 | P-A27e-1, P-A27e-2, P-A27e-3, P-A27e-4, P-A27e-5s | 5 / 100 | S R6 | N-output: `corrective_report report`, as for the budget; byte test gated on `output/` |
| 74 | `p9_1_random_fresh.json` | corrective_report | 4 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:grid4x4:bc_m@random_fresh.code_commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s) | c0daeb76 / c0daeb76 | P8.1, P9.1, P9.3 +9 | 1, 5, 6, 19, 20 | H1.2, S10-collapse, P-A27d-P3a | 5 / 100 | S R6 | N-output: `corrective_report report`, as for the budget; byte test gated on `output/` |
| 75 | `p9_2_demand_shift.json` | demand_shift | `dafa3ebc` (cells[].git_commit, git_commit) main; `bdf07ac5` (record.git_commit) main | TRUE audit.record.git_dirty is a COPY of the audit's flag; its 18,600 cells record clean | full rebuild, gated: test_demand_shift_evaluate [output] | b5352270 / 9364a1fc | P9.1, P9.2, P9.2-code +1 | 24, 29 | - | 5 / 100 | S R3 | N-output: `demand_shift report` reads `output/p9_2/demand_shift`; its byte test is gated on `output/` |
| 76 | `p9_2_demand_shift_audit.json` | demand_shift | `bdf07ac5` (git_commit) main | TRUE git_dirty at bdf07ac5, strict definition (untracked files count); cause not found | none found | cd8031fa / cd8031fa | P9.2, P9.2-code, P9.2-preflight | - | - | 0 / 0 | S R3 | N-local: `demand_shift audit` reads the gitignored `scenarios/draws`; no simulator |
| 77 | `p9_2_stage2_iql_t_pins.json` | unidentified (format p9.2-iql-t-pins/1.0 defined in no module) | `c58afb88` (campaign.commit, campaign.commit_full) main | none found | none found | 4396389f / 4396389f | P9.2, P9.2-preflight | - | - | 0 / 0 | S R4 R6 R8 | N-output: written by an uncommitted scratch script from `output/p9_1_runs`; no module defines its format |
| 78 | `p9_2_sumo_anchors.json` | sumo_anchor_rescore | `03b722cf` (git_commit, inputs.cell_commits[]) main | flag False @git_dirty, replica_gate.git_dirty | full rebuild, gated: test_sumo_anchor_report [other] | 1e7d77c0 / 1e7d77c0 | P8.1, P9.2, P9.2-code +4 | 9, 10, 14, 30, 15 | H3.1-hz1x1, H3.1-grid, H3.2-hz1x1, H3.2-grid, H3.3-hz1x1, H3.3-grid | 5 / 2 | P(a)  | N-output: `sumo_anchor_rescore report`; its byte test is gated on `output/p9_2/anchors` |
| 79 | `p9_3_corpus_verify.json` | hz4x4_ladder / hz4x4_report | `5918dadc` (collected_by_git_hashes[], runs[].git_hash) main; `d96ba6b9` (git.commit) main | flag False @git.dirty | none found | a4cddb42 / a4cddb42 | P9.3, P9.3-B | - | - | 0 / 0 | P(a)  | N-corpus: `hz4x4_ladder collect verify` reads the corpus, draws, teacher checkpoints; no training |
| 80 | `p9_3_corpus_verify_fixedtime.json` | hz4x4_ladder / hz4x4_report | `0426a736` (collected_by_git_hashes[], runs[].git_hash) main; `e3ccce1b` (git.commit) main | flag False @git.dirty | none found | 30ab2f26 / 30ab2f26 | P9.3, P9.3-B, P9.3-E | - | - | 0 / 0 | P(a)  | N-corpus: `hz4x4_ladder collect verify --tiers fixedtime`; as above |
| 81 | `p9_3_corpus_verify_random_fresh.json` | hz4x4_ladder / hz4x4_report | `7b6b59a8` (collected_by_git_hashes[], runs[].git_hash) main; `c5bf6e3b` (git.commit) main | flag False @git.dirty | none found | f79ff16c / f79ff16c | P9.3, P9.3-E, P9.3-G3b | - | - | 0 / 0 | P(a)  | N-corpus: `hz4x4_ladder collect verify --tiers random_fresh`; as above |
| 82 | `p9_3_d5_definition_check.json` | hz4x4_ladder / hz4x4_report | `d7dd8c8a` (git.commit) main | flag False @git.dirty | none found | 06d2adf5 / 06d2adf5 | P9.3, P9.3-A7 | - | - | 0 / 0 | P(a)  | N-sim: `hz4x4_ladder d5-check` runs CityFlow fixed-time episodes on draws; wall-clock seconds |
| 83 | `p9_3_declaration.json` | hz4x4_ladder / hz4x4_report | `887a65de` (git.commit) main | flag False @git.dirty | none found | 86750403 / 86750403 | P9.3, P9.3-G3b | - | - | 0 / 0 | P(a)  | N-corpus: `hz4x4_ladder declare` reads the corpus; no training |
| 84 | `p9_3_engine_att_gate.json` | hz4x4_ladder / hz4x4_report | `f79ff16c` (git.commit) main | flag False @git.dirty | none found | 887a65de / 887a65de | P9.3, P9.3-G3b | - | - | 1 / 3 | P(a)  | N-output: `hz4x4_ladder gate` reads `output/p9_3/gate_work`, checkpoints |
| 85 | `p9_3_fixed_time_ruling.json` | hz4x4_ladder / hz4x4_report | `db026647` (git.commit) main | flag False @git.dirty | values/copies in CI: 1 test file(s) | 0426a736 / 0426a736 | P9.3, P9.3-B | - | - | 0 / 0 | P(a)  | N-hand: `hz4x4_ladder record-ruling --k 2` records the author's ruling; `BRIEF_48` has changed since |
| 86 | `p9_3_fixed_time_sweep.json` | hz4x4_ladder / hz4x4_report | `307e5cb7` (git.commit) main | flag False @git.dirty | values gated: 1 test file(s) | 6a336564 / 6a336564 | P9.3, P9.3-A7, P9.3-B +2 | - | - | 0 / 0 | P(a)  | N-sim: `hz4x4_ladder k-sweep` runs CityFlow fixed-time episodes on draws; wall-clock seconds |
| 87 | `p9_3_hz4x4.json` | hz4x4_ladder / hz4x4_report | `4dcbedc2` (git.commit, training_records_git.commit) main; `d3d399cb` (git.commit) main | flag False @git.dirty, training_records_git.dirty | full rebuild, gated: test_hz4x4_report [output+history]; values/copies in CI: 1 test file(s); values gated: 1 test file(s) | 97abd394 / 97abd394 | P8.1, P9.3, P9.3-G3b | 5, 7, 18, 23 | H1.2 | 5 / 100 | P(a)  | N-output: `hz4x4_report report`; its test, gated on `output/` and history, compares parsed JSON, not bytes |
| 88 | `p9_3_old_cells.json` | hz4x4_ladder / hz4x4_report | `d3d399cb` (git.commit) main | flag False @git.dirty | full rebuild, gated: test_hz4x4_report [history] | 97abd394 / 97abd394 | P9.3 | - | - | 5 / 100 | P(a)  | N-output: `hz4x4_report old-cells`; value comparison only, gated on `output/` |
| 89 | `p9_3_preflight.json` | hz4x4_ladder / hz4x4_report | `d2f27c54` (git.commit) main | flag False @git.dirty | none found | d79cb0b0 / d79cb0b0 | P9.3, P9.3-code, P9.3-preflight | - | - | 5 / 0 | P(a)  | N-train: `hz4x4_ladder preflight` runs MAPPO training episodes for timing; wall-clock timings |
| 90 | `p9_3_teachers.json` | hz4x4_ladder / hz4x4_report | `87b0406c` (git.commit) main | flag False @git.dirty | none found | 91a3af36 / 91a3af36 | P9.3, P9.3-G3-runs, P9.3-preflight | - | - | 0 / 0 | P(a)  | N-output: `hz4x4_ladder teachers` reads `output/p9_3_runs/.../results.json` |
| 91 | `p9_4_cityflow.json` | p9_4_report / p9_4_mix50_fresh | `b5ef6571` (git_commit) main; `f2e1a5f6` (code_commit.code_commit) main | flag False @git_dirty | none found | 2a3a4497 / 2a3a4497 | P9.4 | 9 | - | 5 / 100 | P(a)  | N-output: `p9_4_mix50_fresh report` reads the `output/p9_4` CityFlow records; no rebuild test |
| 92 | `p9_4_declaration.json` | p9_4_report / p9_4_mix50_fresh | `2872dbd3` (git.commit) main; `3bfb0073` (p9.4-plan-a1) main; `fdf0e2c0` (p9.4-plan) main | flag False @git.dirty | full rebuild, gated: test_p9_4_training_review [corpus]; values gated: 1 test file(s) | 512c1015 / 512c1015 | P9.4, review_A_findings, review_B_findings | - | - | 0 / 0 | P(a)  | N-corpus: `p9_4_mix50_fresh declare` reads the corpus; a copy; its test, gated on the corpus, compares parsed JSON |
| 93 | `p9_4_training.json` | p9_4_report / p9_4_mix50_fresh | `f2e1a5f6` (code.code_commit, code_commit.code_commit) main; `b5ef6571` (git_commit) main | flag False @code.code_dirty, git_dirty, ... | none found | 2a3a4497 / 2a3a4497 | P9.4 | - | - | 5 / 0 | P(a)  | N-output: `p9_4_mix50_fresh report` reads the `output/p9_4` training records |
| 94 | `p9_4_zero_shot.json` | p9_4_report / p9_4_mix50_fresh | 4 distinct (cells[].git_commit, cityflow.code_commit, git_commit, ...); main | flag False @cells[].git_dirty, git_dirty | values/copies in CI: 2 test file(s) | 2a3a4497 / 2a3a4497 | P8.1, P9.4 | 9, 11, 14, 30 | - | 5 / 100 | P(a)  | N-output: `p9_4_mix50_fresh report` reads 1,000 SUMO cells in `output/p9_4` |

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
    value, `files`, and for `not computed` a `reason` that names its source);
  - the register transcription (the version, the sha256, and per row: `label`, `h_rows`, `files`, `other_sources`);
  - the per-file declared facts that cannot be read from a file:
    - the writer, where no format constant names it;
    - the guard facts (module, commit, line);
    - the meaning of every `true` flag, with its source document;
    - each file's seed pointers;
    - each file's regeneration class and its command or test (R1.1, section 13).
  - the baselines table of task 1.3 (section 11) and the cut list of task 1.5 (section 12), as the master rules on them.
- **The history file**, written by `history` in a **full clone**: for each F file, its add and last commits, the
  resolution of every recorded commit (abbreviated ids resolved), and the guard checks at the recorded commits (does
  `git show <commit>:<module>` contain the declared guard line?).
- **The files themselves**: `docs/data/**`, read through `git ls-files -z docs/data`. That works in CI's shallow clone,
  because it needs the index, not history.
- **`PREREGISTRATION.md`**: its sha256, and the ids of the registered hypotheses (H1–H4) for check 8. Statuses are never
  parsed out of it.

**The output.** `docs/data/evidence_inventory.json` with:

- `format_version: "evidence-inventory/1.0"`;
- the alignment convention: rows are keyed by stable ids, never by line or order;
- the pinned inputs: the register's version and sha256, `PREREGISTRATION.md`'s sha256, the declaration's and the history
  file's sha256;
- the arrays `hypotheses`, `results` and `files`, and, for tasks 1.3 and 1.5, `baselines` and `cuts`.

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
8. **R1.2, completeness** (the gate of module 1, section 13). It checks exactly the gate's sentence: every registered
   hypothesis has a results file, or the status `not computed` with a reason.
   - The registered hypotheses are read from `PREREGISTRATION.md`: their ids only (H1–H4), never a status. Each must
     have at least one H row, so a hypothesis left out of the declaration fails the test. How its rows are split, by
     clause and by scenario, follows the ruling on Q11.
   - A hypothesis row passes if either:
     - its `files` list is not empty, and every file in it is tracked under `docs/data`
       (`git ls-files --error-unmatch`, which needs the index only); or
     - its status is `not computed`, and its `reason` is not empty and names its source: an amendment and part, a
       document and section, or, where no artifact carries the verdict, rule 2 of section 4.1.
   - Anything else fails. That includes `withdrawn` with no file, which is H2 today (Q16).
9. **R1.1, the regeneration column** (section 13). Every F row declares its regeneration class and its command or test
   (table F's last column). For a row that names a test, the test node exists under `tests/`. For a row that names a
   command, the module's argument parser defines that subcommand, read from its source and not run. This checks that
   the column names real commands. It runs none of them: option (a) of section 13 would.
10. **Tasks 1.3 and 1.5** (sections 11 and 12). The declaration also holds the baselines table and the cut list.
    - Every baseline configuration file is tracked.
    - Every recorded source names a document that exists, and a section heading present in it.
    - Every cut item's source anchor exists. It is one of:
      - an amendment and part in `PREREGISTRATION.md` section 12;
      - a section of its body, or a section heading of `docs/PROJECT_PLAN.md`;
      - a DEFERRED row number;
      - another tracked document: a packet, a brief or `A27_DEVIATIONS`.
    - Every quotation in the two tables is a substring of its cited document, read from the index. The test therefore
      fails if a quotation is mistyped, or if a later edit of the document removes it; the declaration is then revised.
      This is the check `quote_checks.py` ran by hand for sections 11 and 12 (section 10).

    The commits of the configuration files go into the history file, so the existing gated test covers them, and no skip
    is added.
11. Positive controls: one mutation per check, and each mutation must make its check fail:
    - a flipped status, a dropped commit, an altered sha256, an extra 40-hex run, an unlisted file;
    - for check 8: a confirmed row with its files removed, a `not computed` row with an empty reason, and a registration
      text with an added id H5;
    - for check 9: a test node that does not exist;
    - for check 10: a configuration path that is not tracked, an amendment part that does not exist, and a quotation
      with one character changed.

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

- an item under "Phase P10 — Paper & release", labelled `**EVIDENCE_INVENTORY**` (tasks 1.1, 1.3, 1.4 and 1.5 of the
  paper plan, the gate of module 1, and the DEFERRED 41 fix), so that `docs/returns/EVIDENCE_INVENTORY.md` matches it;
- ticked in the merge commit of step 2.

One item, not four: the addendum makes this one task with one packet. If the master wants 1.3 and 1.5 ticked on their
own, they get their own items, and the packet names each.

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

Added by the addendum, in the order of its sections:

- **D10 (author, then master): Q14, task 1.3 (section 11.3).** For each method or parameter whose source is not
  recorded, one of the options:
  - (a) record a literature source, after the citation check;
  - (b) register a bounded tuning budget and run it;
  - (c) record "untuned" as the decision, with its document;
  - (d) narrow the comparison.

  Section 11.2's four disagreements are listed for the paper track, and none is resolved here:
  - whether the DT was tuned;
  - fixed-time against sections 6.2 and 6.3 of the registration;
  - the k that fixed-time runs at;
  - IQL's authorised sweep, which was refused.
- **D11 (author, then master): Q15, task 1.5 (section 12.4).** For each item whose reason is not recorded, and for the
  two with neither a run record nor a cut record (rows 8 and 9), one of the options:
  - (a) record a reason now, dated;
  - (b) run the item before submission;
  - (c) for CQL, section 7's "optional" is the record;
  - (d) keep the row as "reason not recorded".
- **D12 (master): Q16, H2 under R1.2 (section 13.1).**
  - (a) the check accepts `withdrawn` with its reason, as it accepts `not computed`;
  - (b) H2 becomes `not computed`, with A25(a) as its reason;
  - (c) H2's row names `p9_2_demand_shift.json`, which says of itself that it is not H2.
- **D13 (master, then author): R1.1 (section 13.2).**
  - Q17: which files are "the summary result files".
  - Which of options (a)–(e), alone or combined, step 2 builds:
    - (a) needs no new data;
    - (b) changes writers;
    - (c) commits records;
    - (d) stays closed until P2.3 and P10.0;
    - (e) narrows the list, through Q17.
- **D14 (author): DEFERRED 41 (section 14).**
  - `setdefault`, which keeps an explicit value, or overwrite, so that no run can be unpinned.
  - Whether the step-2 brief allows editing DEFERRED 41's row in the fix commit.
- **D15 (author): the English gate's locale (section 14).** Neither `ci.yml` nor `check_english.sh` sets one.
  - (a) `ci.yml` sets `LC_ALL=C.UTF-8` for the guard steps (`.github/`, the author's authorisation);
  - (b) a patch to `check_english.sh` under `docs/patches/` sets the guard's own locale. It is a frozen-exception file,
    and the human applies the patch.
  - (c) no change. `ci_gate.py` already refuses a run with zero findings against a non-zero baseline, as it did under
    `LC_ALL=C`, and local runs set the locale by the interim rule.

  Option (c) protects only the whole-tree run through `ci_gate.py`. A run on named files has no baseline behind it.
  Under `LC_ALL=C` the guard passed a scratch file holding a line of Polish (exit 0, its only output the `grep` error);
  under `LC_ALL=C.UTF-8` it blocked the same file (exit 1). Option (a) leaves runs outside CI to the interim rule.
  Option (b) would set the locale inside the guard, so every run of it gets it, runs on named files included.

## 10. The survey scripts (scratchpad, not committed)

All are in `/tmp/claude-1000/s/495875670845/scratchpad/`. All are read only, and all ran on 2026-12-06: at `d5a489d`,
except `recount_fixes.py`, which ran at `7465012` for the corrections in the header. The addendum's work ran on
2026-12-07 at `140884d`, whose code is `d5a489d`'s (both later commits touch only this plan and the packet).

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
| four subagent surveys, 2026-12-07 | reports kept with the session's tool results | read only: the fair baselines (section 11), the cut list (section 12), and the R1.1 regeneration of files 1–43 and 44–94 (table F's last column, section 13.2); each spot-checked |
| inline | `regen_1_43.json`, `regen_44_94.json`, `regen_map.json` | table F's R1.1 cells, from the two regeneration surveys, with the agent's N-train split by its own notes into N-corpus, N-ckpt and N-train |
| `add_regen_column.py` | the plan | appends table F's R1.1 column; refuses unless removing it gives back the original table byte for byte |
| inline runs into `regen_check*/` | (scratch files) | `tier_sweep declare-campaign`, `backend_alignment tables` and `rtg_calibration effect-sizes`, with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, written to the scratchpad only, then compared with `cmp` (section 13.2) |
| inline | `gates/english_lc_*.out` | the English gate under `LC_ALL=C` and `LC_ALL=C.UTF-8` (section 14) |
| `gates_addendum.sh` | `gates/transcript_add_*.txt` | the addendum's gates as `ci.yml` runs them, under `LC_ALL=C.UTF-8`, and the whole-tree English gate again under `LC_ALL=C` (the packet carries its output) |
| inline | `locale_probe/` | the English guard on a two-line scratch file, one line of it Polish, under both locales (D15) |
| `quote_checks.py` | `quote_checks.out` | sections 11 and 12, read from `git show d5a489d:<path>`. It checks 95 of the two surveys' quotes at their cited lines (66 from the cut list, 29 from the baselines), and searches every quotation in the two sections in the tracked text files, the plan and the packet excluded. It also checks 39 facts (headings, constants, files), the configuration files' add and last commits, and the claims of absence. Its eight "NOT FOUND" lines are four quotations whose code spans the search strips (each is found by the line or fact checks), the master's wording of task 1.3, two phrases of this plan, and one search term |
| inline | (stdout) | the cologne3 mentions in `docs/data`, read key by key; `p7_3d_grid4x4.json#/arms/not_evaluated`; A25(c), read for section 12.3 |

A test survey by a read-only subagent (its report kept with the session's tool results, not in the repository) mapped every test that reads a `docs/data` file, and recorded whether it rebuilds
the file byte for byte or checks values, and its gate. Its result is folded into section 5.4's recompute column.

## 11. Task 1.3: fair baselines

Done when the configuration of every learner and every controller comes from the literature or from a recorded tuning
budget, and its configuration file is in the repository. Each row below gives the configuration, its commits at
`d5a489d` (added / last changed, found without `--follow`), the recorded source of its values, and the document and
section that record it.

The rows come from a read-only subagent survey of 2026-12-07 (section 10), checked here in three ways:

- **Quotes.** 29 of its quotes were found exactly at the cited lines at `d5a489d`, and every quotation from a source in
  this section was found in a tracked file (`quote_checks.py`, section 10).
- **Values and commits.** The configuration values, and each file's add and last commits, were read again at `d5a489d`.
- **Absences.** Its claims of absence were re-run. No file in the tree names Varaiya, Yu et al., arXiv 2103.01955, the
  PPO paper (1707.06347), CleanRL or Stable-Baselines.

### 11.1 One row per method

| method | configuration (file :: names and values) | added / last changed | recorded source of the values | document and section |
|---|---|---|---|---|
| DT | `offline/dt_gate.py` :: `BATCH_SIZE` 64, `LEARNING_RATE` 1e-4, `WEIGHT_DECAY` 1e-4, `WARMUP_STEPS` 1,000, `GRAD_CLIP` 0.25, `CONTEXT_LENGTH` 20, `DECLARED_GRADIENT_STEPS` 20,000 (raised once to `DECLARED_RAISE_TO` 40,000); `agent/DTAgent.py` :: `DTConfig` (`n_layer` 3, `n_head` 1, `d_model` 128, `dropout` 0.1); the record `docs/data/p4_dt_config.json` | `dt_gate.py` 290bb41 (2026-08-07) / d114850 (2026-09-16); `DTAgent.py` 290bb41 / 12f31e1 (2026-08-25); `p4_dt_config.json` 29b4a9a (2026-08-08), unchanged since | the architecture keys: the literature, key by key ("published DT (Chen et al. 2021) Gym configuration"). Untuned: "nothing is swept". The step count is a declared departure. The optimisation keys have **no per-key source** | `docs/plans/p4.md` section 3.1 (its Key / Value / Source table) and 3.2; `docs/returns/P4.4.md` section 4.3 |
| BC | `offline/offline_baselines.py` :: `DECLARED_GRADIENT_STEPS` 40,000, `BC_BATCH_WINDOWS` 64, the optimisation constants imported from `dt_gate`; `agent/OfflineBaselines.py` :: `TrunkConfig`; on grid4x4, `offline/a27_arms.py` and `offline/spatial_mixing.py` :: `JOINT_BATCH_SIZE` 64 | `offline_baselines.py` 933eb54 (2026-08-11) / e74d057 (2026-10-15); `OfflineBaselines.py` 933eb54 / 738884b (2026-08-11) | untuned; every value is the DT's ("the DT's values, unchanged") | `docs/plans/p4.4.md` section 3.1; `docs/returns/P4.4.md` section 4.3 |
| %BC, global (`bc_top10`) | as BC, plus `offline_baselines.py` :: `TOP_RETURN_FRACTION` 0.10; the record `docs/data/p4_4_training.json` (`fraction` 0.1 and its `cut_return`) | as BC; `p4_4_training.json` 66fdc30 / e575ff7 (2026-08-12) | the fraction is registered ("top-10% return filter"), with no literature or tuning source recorded; the rest is BC's | `PREREGISTRATION.md` section 7; `docs/returns/P4.4.md` section 4.3 |
| %BC, per intersection (`bc_top10_perix`) | `offline/tier_sweep.py` :: `per_intersection_top_streams(..., fraction=0.10)` (a literal equal to `TOP_RETURN_FRACTION`, not an import), trained by BC's `train_bc` | `tier_sweep.py` a94b450 (2026-08-19) / cb61ee7 (2026-10-27) | untuned: section 7's 10 % rule applied within each intersection, declared as "a NEW ARM, declared and reported beside the global filter" | BRIEF_27, Amendment C of 2026-08-18; `PROJECT_PLAN` section 1b |
| IQL, registered (`iql`) | `offline/offline_baselines.py` :: `IQL_TAU` 0.7, `IQL_BETA` 3.0, `IQL_GAMMA` 0.99, `IQL_POLYAK` 0.005, `IQL_WEIGHT_CLIP` 100.0, `IQL_BATCH_TRANSITIONS` 1,280, `iql_reward_scale`, target dropout `"active"`; trunk and optimisation as BC | as BC | τ, β, γ, Polyak, the clip and the reward normalisation come from the literature ("published IQL, D4RL"). Untuned by a declared decision: "IQL ships with the published values above, unswept". The optimiser, trunk, batch and single Q are declared departures from published IQL | `docs/plans/p4.4.md` sections 3.4 and 3.5; `docs/plans/p8.3.md` section 1b |
| IQL without target dropout (`iql_t`) | as IQL, with target dropout `"off"`: `offline/a27_arms.py` :: `ArmRecipe(..., "iql_t", ..., "off", ...)`; the record `docs/data/p9_1_iql_targets.json` | the flag: e74d057 (2026-10-15); `p9_1_iql_targets.json` c0daeb7 (2026-11-06) | as IQL. Only the flag differs, registered as the correction of an implementation defect; the rest "unchanged" | A27(c) |
| MAPPO | `experiments/configs/p2_1_mappo_nominal_{060,200,500,1000}.json` :: `params` (lr 3e-4, rollout 1,024, minibatch 128, hidden 128) and `train_episodes`; `experiments/configs/p9_3_mappo_nominal_1000_hz4x4.json`; `experiments/registry.py` :: `_PPO_DEFAULTS`; `agent/MAPPOAgent.py`'s defaults | `_060`, `_200`, `_500` 0e52ff2 (2026-08-06); `_1000` 572fe87 (2026-08-06); hz4x4 31db1c7 (2026-10-15); `registry.py` 13721f2 (2026-07-03); `MAPPOAgent.py` 13721f2 / 452488a (2026-08-07) | the platform's own defaults, untuned ("is satisfied by not tuning at all"), copied from the P0 anchors' configuration. The episode budget is registered (A3). **No literature source is recorded** | `docs/briefs/RUNSPEC_01_p2.1_mappo.md` sections 4 and 8; A3; BRIEF_48 ("No MAPPO hyper-parameter search") |
| MaxPressure | `algorithms/max_pressure.py` :: `MaxPressureAgent`, `_phase_pressure`; no parameters | 13721f2 (2026-07-03), unchanged since | parameter-free: "reported as untuned because there is nothing to tune". **No literature reference is recorded.** The registered anchor sums pressure per link, which is not 1:1 on grid4x4 (DEFERRED 118, A27(f)); a 1:1 control exists (`offline/policies/max_pressure_1to1.py`) | `PROJECT_PLAN` section 8, the Decisions Log row of 2026-08-08 |
| fixed-time | `offline/policies/fixed_time.py` :: `FixedTimeController(k, plan)`; `offline/recollect_v11.py` :: `TUNED_FIXED_TIME_K` (hz1x1 6, grid4x4 1, cologne3 3); hz4x4: `docs/data/p9_3_fixed_time_ruling.json` (`chosen_k` 2) | `fixed_time.py` 9f41b97 (2026-08-05); `recollect_v11.py` a5d6526 (2026-08-07); the ruling 0426a73 (2026-10-16) | a recorded tuning budget, for the cycle multiplier k only: "Only `k` is tuned.", on `att_horizon`, "Never on the held-out pool 1000–1099." hz4x4's k was set by the author's ruling after its sweep. The green splits are untuned | `docs/data/fixed_time_sweep/README.md`, "Protocol"; `docs/plans/p9.3.md` section 4.3; BRIEF_48, Amendment C; DEFERRED 15 |

### 11.2 Disagreements between sources (none resolved here)

- **Was the DT tuned?**
  - `p4_dt_config.json` says "tuned on hangzhou_1x1 #1 only and applied unchanged to every later scenario".
  - `docs/plans/p4.md` says "Nothing here was chosen by looking at a result, and nothing is swept."
  - `docs/returns/P4.4.md` section 4.3 says "None of the three was tuned. All three are reported as untuned", and adds
    that the DT was not tuned either.
- **Fixed-time against section 6 of the registration.**
  - Section 6.2 says "Hyperparameters are tuned on the validation scenario only, then frozen", but k is tuned per
    scenario. The ruling is "fixed-time gets the tuning budget D5 requires" (Decisions Log).
  - Section 6.3 says "Baselines receive the same tuning budget as our method". Fixed-time had a sweep; every learner,
    the DT included, had none.
- **The k that fixed-time runs at.**
  - The SUMO fixed-time anchor ran at `--fixed-time-k 4` (A27(f)).
  - A27(h)'s demand shift uses k = 6, "NOT re-tuned".
  - `offline/collect.py`'s default is 4.
- **IQL's authorised sweep.** BRIEF_11 section 8.3(b) authorised "A bounded sweep over **τ and β only**, ≤6 configs". P4.4
  refused it analytically, and later tasks inherited the refusal.

### 11.3 Sources not recorded, with options only

| method or parameter | what is missing |
|---|---|
| MAPPO, and IPPO, which shares its defaults | a literature reference or a tuning budget, for lr 3e-4, γ 0.99, λ 0.95, clip 0.2, entropy 0.01, value 0.5, 4 epochs, minibatch 128, rollout 1,024, hidden 128, grad-norm 0.5 |
| MaxPressure | a literature reference for the algorithm (it has no parameters) |
| the DT's optimisation keys | a per-key source for lr 1e-4, weight decay 1e-4, warm-up 1,000, clip 0.25 and batch 64 (the architecture keys have one) |
| BC and both %BC arms | their values are the DT's, so they inherit the gap above |
| the 10 % fraction (both %BC arms) | a citation: section 7 registers it without one |
| %BC per intersection | an external source: it is a contrast the project defined (BRIEF_27) |
| fixed-time's green splits | a source: they are untuned, a declared limitation (DEFERRED 15) |
| the shared environment settings (`delta_time` 10, acyclic phases) | a source: A17 lists them as `transfer_gate.COLLECT_SETTINGS`. Only `PREREGISTRATION.md` was searched for this row |

**Q14: what is done for each row?** Options:

- **(a) Record a literature source.** Where the values match a published configuration, cite it, once the citation
  check (the `citation-verifier` agent) has compared the published values with the repository's. These are candidates
  to check, not claims:
  - MAPPO's values against the MAPPO paper's;
  - the DT's optimisation keys against the published DT Gym configuration, which `docs/plans/p4.md` already cites for
    the architecture;
  - the 10 % fraction against the "10%BC" comparator column of the IQL paper, which `calibration/d4rl_adapter.py`
    already cites;
  - MaxPressure against its original paper.
- **(b) Register a bounded tuning budget and run it** before any new result, as BRIEF_11 section 8.3(b) once authorised
  for IQL. This means compute and a registration amendment.
- **(c) Record "untuned" as the decision, with its document.** Several documents already say so:
  - `docs/returns/P4.4.md` section 4.3, for BC, %BC, IQL and the DT;
  - RUNSPEC_01 section 8, for MAPPO;
  - the Decisions Log, for MaxPressure.

  1.3's "from the literature or from a recorded tuning budget" would then read "…, or untuned by a recorded decision",
  and the paper would say which methods are untuned and why.
- **(d) Narrow the comparison.** Drop or caveat a method whose configuration has none of these.

## 12. Task 1.5: the cut list

Done when every unfinished experiment is either finished or recorded as cut. Below is every registered or planned item
that was not carried out, or was cut, withdrawn, narrowed, replaced or deferred. It comes from a read-only subagent
survey of 2026-12-07 (section 10), which read:

- `PREREGISTRATION.md` (the body and section 12);
- `docs/PROJECT_PLAN.md` (section 10's cuts, section 6, section 8 and the Decisions Log);
- `docs/notes/DEFERRED.md` and `docs/notes/A27_DEVIATIONS.md`;
- the briefs, plans and packets.

How it was checked and how it is written:

- **The quotes.** 66 of the survey's quotes were found exactly at the cited lines at `d5a489d`, and every quotation from a
  source in this section was found in a tracked file (`quote_checks.py`, section 10).
- **The claims of absence.** Each was re-run. It found one slip: six `docs/data` files mention cologne3, not five. None
  of them holds an offline learner trained or evaluated on cologne3.
- **Sources.** Each item appears once, with every source that records it. `PREREGISTRATION.md` is cited by section, and
  by amendment and part. `PROJECT_PLAN` is cited by section and task, and DEFERRED by row.
- **Reasons.** The recorded reason is quoted. Where none is recorded, the row says so.
- **Limitations.** The one-sentence limitation for each item is the paper track's to write, and none is written here.

States: *withdrawn*, *cut*, *narrowed*, *replaced*, *deferred* (not cancelled), *declined*, *not run*, and *not found*
(no run record and no cut record).

### 12.1 Registered items (`PREREGISTRATION.md`, the body and its amendments)

| # | item | source | recorded reason | state | `docs/data` file |
|---|---|---|---|---|---|
| 1 | H2: C2's registered 2×2 shift test, with its mechanism ablations (P6.1–P6.3) | section 2 (H2); section 4 (C2); A25(a); `PROJECT_PLAN` section 10, the cut order of 2026-08-14, cut 1; the author's ruling of 2026-09-28 (Decisions Log) | "C2's 2×2 is weeks of new tooling and training" (A25(a)); "C2's 2×2 (P6.1–P6.3) and P7.4 are OUT OF THIS PAPER" (2026-09-28) | withdrawn from the confirmatory set; P6 cut | none (`p9_2_demand_shift.json` says it is not H2) |
| 2 | the domain-randomised MAPPO arm, and its draw-cycling trainer | section 4 (C2); section 7; A25(a); DEFERRED 5 | "the domain-randomised MAPPO arm and the 2×2 campaign (P6.1–P6.3) were not built" (A25(a)); "Serves C2's 2×2, which is October." (DEFERRED 5) | not run | none |
| 3 | P7.4, the interface control | section 10; A25(b); `PROJECT_PLAN` section 6, P7.4; the ruling of 2026-09-28 | section 10's second trigger "is UNDECIDED, because only P7.4 could decide it" (A25(b)) | not run | none |
| 4 | the IPPO and DQN online baselines, which section 7 registers as "non-negotiable" | section 7; `PROJECT_PLAN` section 6, P5.2; BRIEF_27; DEFERRED 6, 7 and 8 | on grid4x4: "IPPO and DQN have never been trained on" (BRIEF_27); DEFERRED 6: "Nice-to-have for September"; 7 and 8: "Journal version"; elsewhere **not recorded** | not run; struck from P5.2 | none |
| 5 | CQL, which section 7 registers as optional | section 7 | **not recorded**; `docs/plans/p4.4.md` lists it out of scope ("spatial mixing (P5.1) · CQL") | not run | none |
| 6 | the ε-noised MAPPO and DQN(CNN) source policies | section 4 (C1) | **not recorded** | not run (the corpus tiers are random, fixed-time, MaxPressure and MAPPO 60, 200, 500 and 1000) | none |
| 7 | a "converged" MAPPO checkpoint | section 4 (C1); A3; DEFERRED 14 | "the criterion failed at B=1000 and the label buys nothing C1 needs" (DEFERRED 14) | declined (2026-08-06) | none |
| 8 | the C1 learners on cologne3, a headline scenario of section 4 | section 4 | no run record and no cut record. P5.2 left it out (row 35); P7.0 set it aside under DEFERRED 23 (`p7_0_gate.json#/deferred_23`) | not found | none. Six files mention cologne3; the only results on it are the source policies' ATT ladder (`att_ladder_v11.json`: random, fixed-time, MaxPressure and the four MAPPO tiers) |
| 9 | H1's confirmatory test: Spearman ρ per headline scenario | section 2 (H1); A25(e) lists H1 among "the families that are tested (H1, H3, H4)" | no run record and no cut record | not found (table H: H1.1 `not computed`; Q12) | none (`spearman` occurs only in the P4.6 selection diagnostics) |
| 10 | the PressLight-reward robustness appendix | section 3.3 | **not recorded** | not run | none |
| 11 | the reward safety latch (P2.3), "registered as a reversal rule" | section 3.3; `PROJECT_PLAN` section 6, P2.3 (unticked) | **not recorded** | not run | none |
| 12 | a CO₂ proxy "where the backend supplies one" | section 3.2 | **not recorded** | not found: "co2" and "emission" appear nowhere in `docs/data` or `offline/` | none |
| 13 | section 3.1's co-reported counts, and its > 5 % validity condition | section 3.1; A4; A5 | "Contract C8 makes that impossible for any cell involving a MAPPO checkpoint" (A4); "A4 mistook a control outcome for a population size" (A5) | replaced by `vehicle_count` (A4); the condition withdrawn (A5) | none |
| 14 | the licence audit before the public release claim, and P2.3's dataset-stats notebook | section 11.7; `PROJECT_PLAN` section 6, P2.3 (unticked) and P10.0 | **not recorded**; the GitHub–Zenodo release integration "stays OFF until it is done" (P2.3) | not run | none |
| 15 | P2.4, the corpus linter, beyond DEFERRED 59 and 60 | section 5; `PROJECT_PLAN` section 10, the re-cut of 2026-08-30, cut 1 | "The rest is infrastructure, not a result." | cut | none |
| 16 | the exposure control on hz1x1, and the matched-exposure `bc_top10` there | A27(b); DEFERRED 115 | "it is not re-run here, and the paper states it" (A27(b)); "Not run in A27 (scope; the author's ruling matched the grid only)." (DEFERRED 115) | not run | none |
| 17 | the mixture pair `mappo1000 + mappo200`, and the R2 overlap mixture | A27(e); DEFERRED 46 | "repeats Q1's tautology at every proportion" (A27(e)) | replaced by the tier `mix_m1000_m500` | `p9_1_mixture.json` |
| 18 | changing `departLane` | A27(f); DEFERRED 116 | "it is not changed, and it is named as a limitation" (A27(f)); "changing it would be a configuration change under A15 and is refused for this round" (DEFERRED 116) | not run | none |
| 19 | `iql_t` at 100,000 steps, a fifth arm | A27(g) | "(a fifth arm would be a new design, not A8(b)'s)" | not run (A8(b)'s four arms ran) | `p9_1_budget.json` |
| 20 | for the demand shift: a probe arm, and a fixed-time re-tune | A27(h) | "no probe arm"; "NOT re-tuned — stated" | narrowed | `p9_2_demand_shift.json` |
| 21 | the spatial DT on hz4x4 | A27(i) | "(already out)": the reason is **not recorded** | cut | none (`p9_3_hz4x4.json` has no spatial arm) |
| 22 | the k = 200 anchor on grid4x4 | A24(g)(i) | "Clause 3 does not need it, because its gap is to MaxPressure" | narrowed: it "stays hz1x1-only" | `p7_3b_anchor.json` (hz1x1) |
| 23 | on grid4x4: the `naive` arm, the `random` anchor, `b_max` and Rule A | A24(g)(ii); A21; A20(b) | "the two dropped arms answer other questions that hz1x1 already answered" (A24(g)(ii)) | narrowed | `p7_3d_grid4x4.json#/arms/not_evaluated` lists the four (`naive`, `random`, `b_max_k100`, `a_q1.0`), each with its amendment and part |
| 24 | on grid4x4: a second subject, and the spatial DT | A24(g)(iii); A20(a) | "The one-subject decision is forced by the disk, not by taste" (A24(g)(iii)) | narrowed; not run | none |
| 25 | the hz1x1 few-shot curve: A18(d) with its secondary B, and A19(b)'s expectation | A24(h); `PROJECT_PLAN` section 6, P7.3c, and section 8; `A27_DEVIATIONS` R4 | "it stays registered, deferred and not cancelled, and the paper says whether it ran" (A24(h)); "four days to show that fine-tuning on a weaker teacher hurts is the least valuable item on the list" (P7.3c) | deferred, not cancelled (the author, 2026-09-18) | none for hz1x1 (`p7_3c_*` are grid4x4) |
| 26 | H3's clause 3 on hz1x1 | A19(a) | "That gap does not exist, so clause 3 is not tested and cannot fail" | not run, VOID (table H: H3.3-hz1x1, Q3) | none |
| 27 | a SUMO online anchor | A18(b); `PROJECT_PLAN` section 6, P11.8 | "That is 2–3 days of design before the first episode" (A18(b)) | deferred to P11 | none |
| 28 | cologne1 and cologne3 as C3 targets, with their parity files (4 of the 6 registered pairs survive) | section 4 (C3); A15(f); DEFERRED 74 and 75(c) | "topology-level alignment is design work and the author's call" (A15(f)) | narrowed; DEFERRED 74 open | `p7_1_paired_scenarios.json` |
| 29 | hangzhou_4x4 gudang as a C3 target | A15(g) | "and no parity file" | not a target ("audited, NOT a target") | `p7_1_conversion_audit.json` |
| 30 | natively authored pairs, and the converter-gap measurement | A14; `PROJECT_PLAN` section 6, P11.5 | "No pair in this repository is natively authored in both backends" (A14); "without a natively authored pair the converter gap cannot be separated from the engine gap" (P11.5) | withdrawn (its premise); narrowed into CAP | `p7_1_conversion_audit.json`, `p7_3d_cap_e.json` |
| 31 | A11's gate criterion (3) | A12 | "UNSATISFIABLE BY CONSTRUCTION and is REPLACED, before any gate number exists" | replaced | none |
| 32 | Rule L's comparator source read | A11; `PROJECT_PLAN` section 10 lists it as "NEVER CUT" | **not recorded**; "the comparator source read of Rule L has not begun" (A11) | not run | none |
| 33 | P4.5's ten `delta_verdict` re-derivations | A11(d)(2); DEFERRED 66 | "SAFE TO DEFER BECAUSE THE ANSWER IS ALREADY KNOWN" | deferred | none |

### 12.2 Planned, not registered (`PROJECT_PLAN`, DEFERRED and other documents)

| # | item | source | recorded reason | state | `docs/data` file |
|---|---|---|---|---|---|
| 34 | P8.1's breadth: the general harness work | `PROJECT_PLAN` section 10, the re-cut of 2026-08-30, cut 2 | "cut no. 2 dropped the general harness work" | narrowed | `p8_1_final_statistic.json` |
| 35 | P5.2 on hz4x4 and on cologne3 | `PROJECT_PLAN` section 6, P5.2; BRIEF_27 | "`hangzhou_4x4` was STRUCK on measurement (no corpus exists)" (P5.2); "on cologne3 the graph IS the identity, so `dt_spatial` and `dt_nomix` are THE SAME" (BRIEF_27) | narrowed (hz4x4 later ran in P9.3) | `p5_2_*` (grid4x4); `p9_3_hz4x4.json` |
| 36 | the Rule R gate on cologne3 | `PROJECT_PLAN` section 6, P8.4b; BRIEF_32 | "only 11 draws are materialised and it is absent from" (BRIEF_32) | not run: it "remains ungated" | none |
| 37 | P11.1–P11.4, P11.6 and P11.7, the stretch items | `PROJECT_PLAN` section 6, P11 | "Revisit only once P10.2 is submitted." | deferred | none |
| 38 | the MAPPO horizon re-evaluation on draws 1000–1099 | DEFERRED 3 | "Needs the P8.0 horizon reader wired to `_load_agent`." | open; due "Before the online MAPPO baseline is *reported*" | none |
| 39 | the cologne3 peak-vehicle re-measurement | DEFERRED 12 | "figure is contradicted by a reproducible measurement" | open | none |
| 40 | Webster-style green splits | DEFERRED 15 | "Declared limitation; only cycle length is tuned." | not run | none |
| 41 | a DT architecture sweep | DEFERRED 52 | "Scope if run: `n_head ∈ {1,4,8}` × `n_layer ∈ {3,6}` on one tier" | open | none |
| 42 | P5.3b's leftovers, MJ-5's seed-level CI among them | DEFERRED 73 | "do them with P10's draft, not before" | deferred | none |
| 43 | the state-coverage table rebuild | DEFERRED, "Superseded tables to rebuild" | "`fixedtime` diversity was measured on `k=4`, now `k=6/1/3`." | deferred; no rebuild record found | none |
| 44 | P8.3's absolute normalised score, and the quantisation ceiling | `docs/returns/P8.3.md` | "holds R-D while narrowing the claim to relative comparisons"; "My Gate C design was invalid" | not run | `p8_3_*` |
| 45 | P4.5's size-matched 20-stream arm | `docs/returns/P4.5.md` | only "is not in this task's fence": a reason is **not recorded** | not run | none |
| 46 | P7.3b's `random` arm re-roll | `docs/returns/P7.3b.md` | "re-rolled; ρ's denominator is fixed-time and MaxPressure" | not run | `p7_3b_anchor.json` |

### 12.3 Cuts that did not fire, and cuts reversed

None of these is a gap, but each explains a record that names a cut.

- **A27(a)'s cut order (4 → 7 → 6)** was not applied: "No point is cut; A27(a)'s cut order (4 → 7 → 6) is not
  applied." (`A27_DEVIATIONS`).
- **The cut order of 2026-08-14** (`PROJECT_PLAN` section 10):
  - Cut 3 (P7.0) did not fire: "CUT 3 of the 2026-08-14 sequencing ruling does NOT fire" (section 6), and P7.0 ran.
  - For cut 2 (P5.2's breadth) there is no record that it fired, and none that it did not. P5.2's four tier
    declarations exist.
- **The re-cut of 2026-08-30, cut 3 (P5.3c)** was cut and then run, under A25(c) and A26 (`p5_3c_context_sweep.json`).
  The order became "a priority order rather than a countdown".
- **Point 8 (hz4x4)** was dropped at the hard stop and then restored: "point 8 (hz4x4) is NOT dropped"
  (`A27_DEVIATIONS` D7, D8). P9.3 ran and merged (`p9_3_hz4x4.json`).

### 12.4 Items whose reason is not recorded (Q15)

Rows 4 (outside grid4x4), 5, 6, 10, 11, 12, 14, 21, 32 and 45 have no recorded reason. Rows 8 and 9 have no run record
and no cut record. Cut 2 of 2026-08-14 has no record either way.

**Q15: what is done with them?** Options:

- (a) the author records a reason now, dated, and the item is recorded as cut;
- (b) the item is run before submission;
- (c) for row 5 (CQL), section 7's "optional" is the record: nothing was owed, and the row says so;
- (d) the row stays in the list as "reason not recorded".

Rows 4 and 9 concern a registered baseline and a registered hypothesis, and table H already marks H1.1 as `not
computed` (Q12).

## 13. The gate of module 1: R1.2 (completeness) and R1.1 (reproduction)

### 13.1 R1.2, completeness

The gate says: "every registered hypothesis has a results file, or the status 'not computed' with a reason." The
inventory's test checks exactly that sentence: section 7, check 8, with its positive controls in check 11.

On today's draft table H (section 4.2), the check would give:

| H row | draft status | results files | R1.2 |
|---|---|---|---|
| H1.1 | not computed | none | passes: its reason is rule 2 of section 4.1, no artifact carries the test (Q12 asks about A25(e)) |
| H1.2 | Q1 | four files | passes once Q1 is ruled, through its files |
| H2 | withdrawn | none | **fails as the sentence is worded: Q16** |
| H3.1, H3.2, H3.3 (hz1x1 and grid) | confirmed, refuted, Q2, Q3 | every row has a file | passes once Q2 and Q3 are ruled |
| H4 | refuted | three files | passes |

**Q16: H2 under R1.2.** H2 has no results file, and its registered fate is `withdrawn`: A25(a) withdraws it "from this
paper's confirmatory set" and keeps it "as the specification of the test that was not run". The only file that the
register cites beside H2 (row 29) is `p9_2_demand_shift.json`, and that file says of itself: "It is NOT H2 — H2 is a
registered 2×2 with shift-augmented training that stays not tested under A25(a)". Options:

- (a) the check's second branch accepts `withdrawn` with its reason as it accepts `not computed`. A withdrawn hypothesis
  was, by its own amendment, not run.
- (b) H2's status becomes `not computed`, with A25(a) as its reason. This changes the value that section 4.1's rule copies
  from A25(a), so it is listed only for completeness.
- (c) H2's row names `p9_2_demand_shift.json` as its results file. The file itself says it is not H2.

### 13.2 R1.1, reproduction

The gate says: "a reviewer in a fresh clone runs one command that regenerates the summary result files from committed
records, without training, and `git diff --exit-code` is then clean."

**The column.** Table F's last column (section 5.4) gives, for each of the 94 files, whether it can be regenerated today
from committed records without training, and by which command or test. The classes and their counts:

| class | meaning | files |
|---|---|---|
| Y-CI | an ungated test rebuilds it byte for byte from committed files | 1 |
| Y-cmd | a command rebuilds it byte for byte from committed files; no test runs the command | 3 |
| N-prov | committed inputs, no simulator, no training; the values reproduce, but the writer's write-time provenance (commit, machine, dirty flag) changes the bytes | 1 |
| N-hand | written by hand, or a recorded ruling | 2 |
| N-local | needs gitignored inputs outside `output/` (`scenarios/draws`, the RESCO grid4x4 clone) | 3 |
| N-output | needs records under `output/` | 45 |
| N-sim | needs simulator runs, without training | 3 |
| N-corpus | needs a corpus that is not committed (`datasets_v11`, or the D4RL file); no training | 16 |
| N-ckpt | needs checkpoints that are not committed, four of them with a CityFlow run; no training | 5 |
| N-train | needs training | 15 |

**What it shows** (read only; the runs below wrote only to the scratchpad):

- **Four files regenerate byte for byte today:**
  - `p8_1_final_statistic.json`, by `tests/test_p8_1_recompute.py`. The test is ungated, so CI runs it. It copies the
    committed file's `provenance` block before it compares. The repository records no CI run that has executed it yet:
    the last recorded green run, 46256749850, ran at `10702e8`, and `932ffb5` added the test after it.
  - `p5_2_declaration.json`, by `python -m offline.tier_sweep --out-dir DIR declare-campaign`.
  - `p7_1_canonical_order.json` and `p7_1_paired_scenarios.json`, by
    `python -m offline.backend_alignment --repo-root . --out-dir DIR tables`.

  Each of the three commands was run into the scratchpad on 2026-12-07. Each output was byte-identical to the committed
  file.
- **One more reproduces its values only.** `p4_3_p4_gate_effect_sizes.json`, regenerated from the committed
  `p4_gate.json` and thresholds, differed only in its `runtime` block, and in the two input paths (`source.path`,
  `source.thresholds_path`), which the scratch run changed. Both inputs' sha256 were equal.
- **Of the 30 files cited directly, only `p8_1_final_statistic.json` regenerates.** 26 need records under `output/`, 2
  need checkpoints and 1 needs the corpus. The three command-regenerable files lie outside the input closure.
- **Almost every writer embeds its own HEAD or wall-clock times** (a git commit, a git block or a runtime block). A
  plain re-run at a later commit cannot give the committed bytes even with every input present. The byte tests that
  exist reach equality by copying or substituting the recorded provenance.
- **One trap.** With its default `--out-dir docs/data`, `backend_alignment tables` also rewrites
  `p7_1_conversion_audit.json`. In a fresh clone that file loses its grid4x4 pair, because the RESCO candidates are
  gitignored, so `git diff --exit-code` fails on it (run of 2026-12-07).

**How one command could cover the rest: options only.**

- **(a) A command over what regenerates today.** A command (for example `python -m offline.reproduce`) runs the four
  regenerators in a fixed order and writes into `docs/data`; the reviewer then runs `git diff --exit-code docs/data`.
  The command must keep `p7_1_conversion_audit.json` out of the rewrite. For `p8_1_final_statistic.json` it must do
  what the test does, because `final_statistic compute` cannot rewrite the file: it requires the plan tag and a clean
  tree, writes HEAD into the provenance, and refuses to overwrite different bytes. The command covers 4 of 94 files, and
  1 of the 30 cited. It prints every other file with its class, as not regenerable from committed records.
- **(b) Provenance apart from the result.** The command re-injects each file's recorded provenance, as the byte tests
  do, or the writers move provenance into a sidecar file. A re-run at a later commit can then be byte-identical. This
  brings the N-prov file in at once, and every other file whose inputs are committed. It changes writers: code.
- **(c) Commit the missing records.** Commit the `output/` records that the N-output files are computed from, under
  `docs/data` or a new directory. (a) can then cover the N-output files whose writers have a command. Three have none:
  `p7_3d_calibration`, `p8_4b_rederivation`, `p9_2_stage2_iql_t_pins`. The sizes are not measured here; the P8.4b
  campaign alone holds 38,500 cells.
- **(d) An archive with a DOI.** Archive those records, and the corpora and checkpoints that the N-corpus and N-ckpt
  files need, and let the command fetch them and check their sha256. This stays closed by the standing ruling of
  2026-08-16 until the P2.3 licence audit (`PROJECT_PLAN` P2.3 and P10.0).
- **(e) Narrow the gate's file list.** Name "the summary result files" (Q17), and state for each file outside the
  command's reach why, by its class, as the inventory already does.

These combine: (a) is possible today, and (b) and (c) or (d) widen it. A fresh clone has full history, so the command
could also run the history checks that CI's shallow checkout skips.

**Q17: which files are "the summary result files"?**

- (a) the 30 cited directly by the register or an H row;
- (b) the 63 files of their input closure;
- (c) every `docs/data` file except the declarations, rulings and READMEs;
- (d) a list the paper track names.

## 14. DEFERRED 41: the thread pin goes into step 2 (the author's decision of 2026-12-06)

**What the row names.** DEFERRED 41 records a whole-suite deadlock that happens without the pin. The fix is named in two
of its columns:

- "Why parked": "a `conftest.py` pin changes every test run's threading and is a decision about test infrastructure, not
  about a result".
- "Cost to resume": "~1 h + a decision on `conftest.py`".

Its "Needed by" column names the trigger, not the fix: "Whoever next has a reason to touch test infrastructure". Step 2
is that, because it adds test files (section 7). The author's decision of 2026-12-06 puts the fix into step 2, as its
own commit on this branch, with a test.

**Where it goes.** A new file, `tests/conftest.py`. None exists at `d5a489d`: the only `conftest.py` in the repository
is the vendored `CityFlow/extern/pybind11/tests/conftest.py`, outside `testpaths = ["tests"]` (`pyproject.toml`).

- Its first statements, before any other import, set the two variables of the interim rule:
  `os.environ.setdefault("OMP_NUM_THREADS", "1")` and `os.environ.setdefault("MKL_NUM_THREADS", "1")`. Its docstring
  cites DEFERRED 41.
- pytest imports a directory's `conftest.py` before the test modules under it. The pin is therefore in place before a
  test module first imports numpy or torch.
- `setdefault` keeps a value set explicitly in the environment. CI sets both to 1 already (`ci.yml`), so CI is unchanged.
  Decision D14 offers overwriting instead.

Two facts were checked in this session, read only, with pinned values:

- the installed pytest (9.1.1) has `--noconftest`;
- torch honours the variable: `OMP_NUM_THREADS=1` and `=2` give `torch.get_num_threads()` 1 and 2, and setting it with
  `os.environ.setdefault` before `import torch` gives 1. The machine has 16 cores (`nproc`).

**How it is tested.** A new file, `tests/test_thread_pin.py`, ungated, so it adds no skip:

1. `test_the_suite_process_is_pinned`: both variables equal "1", and `torch.get_num_threads() == 1`. In CI the job's
   environment sets both already, so this test alone cannot tell the pin from CI. The next one can.
2. `test_conftest_pins_a_run_started_without_the_pin`: starts a child `sys.executable -m pytest -q -p no:cacheprovider`
   on test 1's node, with both variables removed from the child's environment. The child must pass.
3. The positive control: the same child run with `--noconftest` must fail. Without the conftest nothing sets the
   variables, so test 1 fails in the child. This shows that the pin, not the parent's environment, makes test 2 pass.

At step 2 the packet also records:

- a mutation run: deleting the two `setdefault` lines must make test 2 fail;
- one whole-suite run with both variables unset in the shell, so that the conftest is the only pin. Its counts must
  equal those of the run as CI makes it. DEFERRED 41 says the pin "moves no outcome, only liveness".

**The commit.** It is the first commit of step 2, before the generator's commits, so that every later step-2 run is
pinned by the suite itself. It adds `tests/conftest.py` and `tests/test_thread_pin.py`. The fix is recorded in DEFERRED
41's row in the same commit, if the step-2 brief allows that edit: `docs/notes/DEFERRED.md` is outside step 1 (D14). The
new tests must pass the hygiene guard, run as CI runs it.

**Until then the interim rule stands.** Every run sets `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Every run of the
English gate also sets `LC_ALL=C.UTF-8`. The master found on 2026-12-06 that under the C locale the guard reports no
finding and the gate refuses. This session reproduced it: under `LC_ALL=C`, 0 findings and `ci_gate.py` exit 1; under
`LC_ALL=C.UTF-8`, 4 findings against a baseline of 4, exit 0. Neither `ci.yml` nor the guard sets a locale.

The cause is in the guard's own output under `LC_ALL=C`. The guard matches Polish letters with `grep -P` and explicit
code points (`\x{0104}` and others, `scripts/check_english.sh`). Outside a UTF-8 locale, `grep -P` refuses every code
point above 255. All 1,277 lines of that run's output are the same error: "character code point value in \x{} or
\o{} is too large". So every search failed, and the guard found nothing. Its own exit status does not show this: under
`LC_ALL=C` the guard exits 0. Only `ci_gate.py`'s refusal of zero findings catches it, and only on the whole tree (D15).
