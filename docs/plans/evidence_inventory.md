# EVIDENCE INVENTORY — the plan (step 1): the paper master's tasks 1.1, 1.3, 1.4 and 1.5, and the gate of module 1

**Status.** Step 1 of the task: **the plan only**. No generator code, no table and no test exist on this branch, and
nothing reaches `main` before the paper master approves this plan. The paper master read the plan at `3285c43` and
accepted it with the rulings of 2026-12-08, which this revision writes in (below). Every number below was produced by a
read-only command run in this session (2026-12-06; 2026-12-07 for the addendum; 2026-12-08 for the rulings); the
commands are the survey scripts named in section 10.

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

**Rulings of 2026-12-08** (the fourth commit on this branch; the first three are not amended). The paper master read the
whole plan at `3285c43` on GitHub and accepts it with the rulings below. The author's own decisions (F, G, I, and R1.1
in H) come with them. No number, claim or label of the paper changes.

- **How they are written.** Each ruling is written into every section it touches, marked with its letter, its part where
  it has parts, and the date, for example "(A5, 2026-12-08)". Where a ruling contradicts what the plan said, the ruling
  wins: the old text is replaced, and the packet lists every such place. The questions and their options stay, as the
  record of what was asked.
- **Where each ruling is:**

| ruling | what it rules | where in this plan |
|---|---|---|
| A | the statuses: a fifth status, `inconclusive`, and Q1–Q12 (D1) | sections 1.1, 4.1–4.3, 5.3, 5.4, 7 (checks 3, 8 and 11), 9 and 13.1 |
| B | the seven disagreements with the register (D2) | sections 1.1, 4.4, 7 (the register's version) and 9 |
| C | proof or support: P(d) is enough, and a new class, P(g) (D3) | sections 1.2, 1.3, 2.1(d), 2.2, 5.2, 5.4, 9 and 13.2 |
| D | the provenance gaps R1–R8 (D4) | sections 1.2, 2.1(a) and (b), 5.3, 6, 7, 9 and 13.2 |
| E | Q13, the numbers from the literature (D5) | sections 1.2, 5.3, 6 and 9 |
| F | task 1.3, the baselines: Q14 (D10), the author's decision | sections 0, 7 (check 10), 9 and 11 |
| G | task 1.5, the cut list: Q15 (D11), the author's decision | sections 4.2 (H1.1), 7 (check 10), 9 and 12 |
| H | the gate of module 1: R1.2, Q16 (D12); R1.1, Q17 (D13), the author's | sections 4.2 (H2), 5.4, 7 (the files, checks 3, 8, 9 and 11), 9 and 13 |
| I | the author's decisions D6–D9, D14 and D15 | sections 1.3, 6 (R3), 7, 8, 9 and 14 |

- **Corrections made with the rulings.** A quotation check over the whole plan, run for this commit
  (`quote_checks_rulings.py`, section 10), found twelve places where a quotation, or a statement about its source, did
  not match the source. Eleven come from the first commit, and one, in section 13.1, from the addendum's. Each is
  corrected where it stands, and the packet lists them. No status, count or option depends on any of them.
- **The order from here** (the master's):
  1. this commit, then the report;
  2. the author tags `evidence-inventory-plan` on this commit (I, D8);
  3. step 2: first the thread-pin commit (DEFERRED 41, section 14), then the generator, the test, the R1.1 command and
     `register_check` in the repository.

  The rulings also give step 2 five smaller pieces of work: the read-only report on the P8.4b cells (D, R3), the cause
  of the demand-shift audit's flag (I, D9), the P9.1 capture lines (D, R6), the `PROJECT_PLAN` section 6 item (I, D8)
  and the English guard's patch (I, D15).

## 0. The inputs, pinned

| input | version | sha256 | how it was read |
|---|---|---|---|
| `PREREGISTRATION.md` | at `d5a489d`; section 12 holds A1–A27 with A22.1 and A26.1 (29 rows, newest first; A4's row opens with its supersession note) | `5381dd9c732159c0b588f3d2982d2339862e6f81924e10c05224f646d64a8518` | `git show d5a489d:PREREGISTRATION.md` |
| the claims register `paper/LOGIC_M2.md` | **version 2.21** (its version line, dated 2026-12-06); it reads the repository at `1c0b260` (from its version 2.17) | **`2aa3ef49cff1d7ee777e8ec8d1e9ca11fefa9be8a11c53b53c1f02ed7126c68c`** — equal to the brief's, and again on 2026-12-08 | only through `RLTRAFFIC_PAPER_DIR=/home/filip/rltraffic/paper`; nothing under `paper/` is written |
| `paper/register_check.py` (paper track, untracked) | handed over to `paper/` at register version 2.13 | `e42e93d457ef3961dbf382657030fc32a7506a1381aaee7a54c14fe9a999a2b1` (33,143 bytes) | read only, for section 6 |
| `paper/register_check.json` (paper track, untracked) | as above | `4738222a96347194cc56135807489a6155d70b2130dda01154224654b822b6c5` (54,945 bytes) | read only, for section 6 |
| `paper/FACTS.md` (paper track), whose F102 ruling F cites | — | — | **not present.** On 2026-12-08 `RLTRAFFIC_PAPER_DIR` holds only `LOGIC_M2.md`, `register_check.py` and `register_check.json` (the last two with the sha256 above). F102 is therefore cited as the master's citation (F, section 11) |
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
| `status` | exactly one of `confirmed`, `refuted`, `inconclusive`, `withdrawn`, `not computed`, the five of the paper plan's task 1.1 (A1, 2026-12-08), by the rule of section 4.1 | `not computed` only where section 4.1 says so; otherwise `QUESTION` | `QUESTION`; the generator refuses to build while one is open. After ruling A, none is open |
| `status_source` | the amendment part, plus the artifact, the JSON pointer and the value read there (example: `p5_3c_context_sweep.json#/confirmatory/family/outcome = "iii"`) | the row is `not computed` or `QUESTION` | listed as a disagreement; none is resolved by the generator |
| `reason` | required for `inconclusive` (A1: "Every such row carries its reason"), for `not computed` and for `withdrawn` (H, R1.2): the registered verdict, rule or amendment that gives the status, with its source | the row fails check 3 (section 7) | not applicable |
| `note` | text that a ruling keeps at the row (A3 at H3.2-grid, A7 at E-A26e-mappo1000), copied with its source | empty | not applicable |
| `files` | the F rows holding the verdict and its numbers (declared; the test checks that each pointer exists) | empty, and said so | not applicable |
| `commits` | the union of those F rows' commits | `none recorded` | each commit kept with its F row |
| `seeds`, `held_out_draws` | section 3 | section 3 | section 3 |
| `register_status` | the register's "Status of each registered hypothesis" (H1–H4 only), by version and hypothesis | `not covered` | listed in section 4.4. The inventory's value stands; the paper track corrects the register's status table (B, 2026-12-08) |

### 1.2 Table R — columns

| column | source | when the source is missing | when two sources disagree |
|---|---|---|---|
| `row` | the register's own row id (1–31; the file's order is 1–12, 31, 13, 14, 30, 15–29), with the register's version and sha256 | the committed declaration holds the transcription; CI has no `paper/` | the gated test fails on any difference between the transcription and the file |
| `label` | the register's "Label" column, its first clause only (`registered test`, `exploratory`, `not claimed`) | `none` | the file wins; the declaration is corrected |
| `h_rows` | the register's "Registered hypothesis" column, mapped by hand to H ids (section 5.3) | `-` | listed in section 4.4 |
| `files` | the `docs/data` files the "Evidence" column names, transcribed into the declaration | `none` | the gated test re-parses the column and fails on a difference |
| `other_sources` | every source in the "Evidence" column that is not under `docs/data/`: `register_check.py` / `.json`, the paper module's own computations, the 2026-11-09 results check's tables R1–R8, `docs/returns/`, `docs/plans/`, `output/`, external documents. After step 2, `register_check` is in the repository (D, R5, 2026-12-08) | `none` | not applicable |
| `commits`, `seeds`, `held_out_draws` | the union over its F rows | as F | as F |
| `provenance` | derived: `in the repository` iff every file has a 1.4 class P (P(d), P(g), P(a) or P(a+b); C, 2026-12-08) and every other source is in the repository; otherwise the list of gap codes (section 6). Numbers from the literature are outside 1.4 (E, 2026-12-08) | not applicable | not applicable |

### 1.3 Table F — columns

| column | source | when the source is missing | when two sources disagree |
|---|---|---|---|
| `path` | `git ls-files docs/data` at the generating commit. The inventory's own files are under `docs/inventory/` (I, D6, 2026-12-08), so none is excluded | not applicable | not applicable |
| `kind`, `bytes`, `sha256` | the file | not applicable | not applicable |
| `format_version` | the file's `format_version` or `format` field | `null` | both kept |
| `writer` | the module that defines the format constant (`git grep -F` of the value over the code) | declared by hand with its source (a packet), else `unidentified` | the declaration wins only with a cited source |
| `role` | the file's own `role` field, else declared: result, declaration, audit, reference, diagnostic | declared | the file wins |
| `code_commits` | every value under a commit-like key (section 2.1), plus every 40-hex run elsewhere in the file, each with its JSON pointer and its role: write time, run time, measurement, input, or plan tag | `none recorded` | all kept with their pointers, and the row is flagged `commit_disagreement`; never collapsed into one |
| `commit_resolution` | `main` (an ancestor of `origin/main`), `elsewhere` (an object in the repository, not an ancestor), `absent` (`git cat-file -e` fails); abbreviated ids resolved with `git rev-parse --verify <id>^{commit}` | history unavailable: the committed history file (section 7) holds it | not applicable |
| `clean_tree` | a flag recorded at write time (pointer, value, and the helper's definition of "dirty"), or a writer guard (module, commit, line), or `none` | `none` | the recorded flag wins, because it is the run's own record; the row is flagged |
| `recompute_tests` | the tests that rebuild the file or its values: node id, byte for byte or value level, and the gate that skips it in CI. A gated byte-for-byte rebuild also carries its class under ruling C: P(g) with the packet that records its run, or S with the element that is missing (C, 2026-12-08) | `none` | not applicable |
| `added_in`, `last_changed_in` | `git log --diff-filter=A` and `git log -1`, both **without** `--follow` (section 2.1(c)) | history unavailable: the committed history file | not applicable |
| `packets_reviews` | `docs/returns/*.md` and `docs/reviews/*.md` that name the path | `none` | not applicable |
| `register_rows`, `h_rows` | back-references from R and H | `-` | not applicable |
| `inputs` | the `docs/data` files this file names as its inputs (`inputs`, `source`, `*_record` fields, with their sha256 where recorded) | `none` | a recorded sha256 that differs from the input's current sha256 is flagged |
| `seeds`, `held_out_draws` | section 3 | section 3 | section 3 |
| `class_1_4` | P (proof: P(d), P(g), P(a) or P(a+b)), S (support only) or N (nothing), by the rule of section 2.2 as ruled (C, 2026-12-08), with the gap codes of section 6 | not applicable | not applicable |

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
  `p8_4a_admission_escalated.json` holds `git_dirty: true` with `code_dirty: false`; ruled (D, R3, 2026-12-08): (c),
  as its writer defines the flag. It is also why every P4-era file carries a commit but no flag: the flag did not
  exist yet. Ruled (D, R4, 2026-12-08): the inventory says so, and takes the commit plus the review as support.
- **Commits taken from somewhere else.** The P9.1 artifacts record their training code commits by rule G.2 of BRIEF_46
  ("a P9.1 run's code commit is its session's", in their `code_commit_rule`), read from
  `output/p9_1_runs/train_capture.txt` (`code_commit_source`). `p9_2_stage2_iql_t_pins.json` takes its commit from the
  same capture. Two such ids are stored abbreviated (`140149e`, `cb61ee7`); their full forms appear nowhere under
  `docs/data`. Ruled (D, R6, 2026-12-08): the capture lines and the records' provenance blocks go into `docs/inventory/`
  in step 2.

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
  `0261a90c` together with that code. The same campaign's reference gate, G-A26c, reproduced the 500 K = 20 rows of
  `p4_k20_att_engine_rows.json` under `==` behind this guard (D, R3, 2026-12-08; section 6).
- **1** has an unidentified writer: `p9_2_stage2_iql_t_pins.json`. Its format `p9.2-iql-t-pins/1.0` is defined in no
  module at `d5a489d`. Ruled (D, R8, 2026-12-08): (a), the writer is named from the packet.

**(c) The commit that added or last changed the file, with its packet or review.** `git log --follow` is **unreliable
here**: its similarity-based rename detection named a false add commit for 7 files (`p4_7_declaration`, `p4_7_grid`,
`p4_7_selection_diagnostics`, `p5_2_declaration_fixedtime`, `p5_2_declaration_maxpressure`, `p5_2_declaration_random`,
`p9_4_zero_shot`). The generator uses `--diff-filter=A` and `git log -1` without `--follow`.

A recorded code commit **need not be an ancestor of the add commit**. Runs execute in run worktrees on sibling branches
that merge later. Five files record a commit that is not an ancestor of the commit that last changed them:
`p5_3c_train`, `p7_3c_finetune`, `p8_4a_admission`, `p8_4a_admission_escalated`, `p9_2_stage2_iql_t_pins`.

**(d) A test that recomputes the file from committed inputs.** The reference is `tests/test_p8_1_recompute.py`:

- it rebuilds `p8_1_final_statistic.json` byte for byte from the committed records with HEAD's code, and runs in CI. CI
  runs #599 (46488944336, at `1c0b260`) and #600 (47681144243, at `d5a489d`) ran it, and are cited as support for P(d)
  (C, 2026-12-08);
- its provenance block is copied from the committed file, not recomputed;
- its command-line guard tests skip in CI's shallow, tagless checkout.

Most other byte-for-byte rebuilds are **T-regress** tests gated on the run directories (`RLTRAFFIC_OUTPUT_ROOT`,
`T_REGRESS_READY`) or on git history. **Survey: 1 file is rebuilt in full in CI; 20 are rebuilt in
full only under a gate; 28 have value-level checks or copies only; 45 have no test that reads their values.**
Section 5.2 gives the census, and the per-file column is in section 5.4. Under ruling C (2026-12-08), 7 of the 20 gated
rebuilds have a recorded run that makes them proof, P(g), and 13 do not (section 5.2).

### 2.2 What counts as proof for 1.4, and why

Task 1.4's second half, "none was produced on uncommitted code", is a statement about **the moment the file was
written**. Only two kinds of evidence can prove it:

- evidence created at that moment, by the program itself;
- evidence that makes the moment irrelevant.

Documents written afterwards can support it but cannot prove it. A gated rebuild is of the second kind; a packet that
records its run then makes it proof, because the packet records the run, not the moment (P(g); C, 2026-12-08).

| class | evidence | why |
|---|---|---|
| **P(d)** proof | an **ungated** CI test rebuilds the file **byte for byte** from committed inputs with committed code | The moment stops mattering: whatever tree wrote the file, committed code reproduces it exactly. It proves reproducibility on HEAD's code, not on the recorded commit's. **Ruled (C, 2026-12-08): P(d) on HEAD's code is enough for 1.4.** CI runs #599 (46488944336, at `1c0b260`) and #600 (47681144243, at `d5a489d`), which ran P8.1's recompute test, are cited as support. |
| **P(g)** proof (C, 2026-12-08) | a **gated** byte-for-byte rebuild, when a committed packet records its run with all five of: the test's node, the commit, the date, the thread pinning and the result line | the moment stops mattering, as for P(d). CI does not repeat the run, so the packet's record stands in for it. Counted apart from P(d) |
| **P(a)** proof | a recorded commit that resolves in the repository, **plus** a clean flag `false` written at that moment by a helper whose definition covers the code that ran, reading the code root rather than a different working directory | the program's own record, made at the moment |
| **P(a+b)** proof | a recorded commit, **plus** a refusal guard on the writing path, present at that commit and without a silent escape | at that commit the file could not have been written from a dirty tree |
| **S** support only | (c) the add commit with its packet or review | written afterwards; they cite the moment but do not record it |
| S | (b) a guard with no recorded commit | the version of the guard that ran is unknown |
| S | a commit with no flag and no guard | it names the code, not its state |
| S | a **gated** byte-for-byte rebuild (T-regress) whose recorded run lacks one of P(g)'s five elements | "otherwise it is S" (C, 2026-12-08) |
| S | a value-level recompute, or a reviewer's regeneration of one block (P8.4b's contrasts) | it covers values or one block, not the file |
| **N** nothing | no commit, no flag, no guard and no rebuild | — |

A flag that says `true` is never proof, whatever else exists. It is listed with its meaning (section 6, R3).

**How ruling C's five elements are read.** This is the plan's reading, for the master to correct; section 5.2 applies
it.

- *The node*: named as passed in that run, by a verbose line or by the packet's text about that run.
- *The commit*: the commit the run was at. It must hold the file's current bytes: the file's blob there equals
  `d5a489d`'s.
- *The date*: the run's own, or the date of the packet section that records it.
- *The thread pinning*: `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` in the run's command or header, or the words "one
  thread" in the run's own record.
- *The result line*: pytest's last line for that run.

**A file with several kinds of evidence** takes the strongest, in the order P(d), P(g), P(a) or P(a+b), S, N. A gap that
held a file at S (R3 or R6, section 6) still holds it there until its ruled action lands in step 2; the generator
then derives the class again. Both rules are this plan's, proposed under ruling C.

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
   - an amendment says the test was not run or is deferred (A24(h)); or
   - the registration gives the clause no test (A2, 2026-12-08: H1.2), reports it unscored (A3, 2026-12-08: A20(e)'s
     clause 2 on the grid), or declares it VOID (A4, 2026-12-08: A19(a)).
3. **`confirmed`** iff the registered verdict is the passing branch of the registered rule: HOLDS, HELD, PASS, criterion
   (i) MET, `ci95_entirely_satisfies: true`, "matches", `held: true`, or `passed: true`.
4. **`refuted`** iff it is the failing branch: REFUTED, FAILED, H4 FAILS (A26 outcome (iii)), or `refuted: true`.
   `ci95_entirely_satisfies: false` counts only where the governing amendment reads it as a refutation (A19(a)).

5. **`inconclusive`** (A1, 2026-12-08) iff the registered verdict is NOT RESOLVED (P5.2c's rule under A27(a): the
   interval spans zero) or "inconclusive at this power"; or a gate returns an unclear result; or a registered rule can
   only refute, and did not refute. Every such row carries its reason. The paper plan's task 1.1 now lists five
   statuses: confirmed, refuted, inconclusive, withdrawn, not computed.

**The values the draft left unmapped are ruled** (A, 2026-12-08), each in its row of section 4.2:

- NOT RESOLVED: `inconclusive` (A8);
- a gate branch that did not resolve: `inconclusive` (A5);
- a registered rule that can only refute, and did not refute: `inconclusive` (A7);
- VOID: `not computed` (A4);
- A20(e)'s clause 2 on the grid, which the artifact records as not scored: `not computed` (A3);
- an expectation or a direction that the registration gave no verdict: no row, listed under "Not rows" (A6).

"inconclusive at this power" is the verdict of no H row today. A value outside these is still a `QUESTION`, and the
generator still refuses to build while one is open.

**Precedence.** Where an amendment and an artifact both state a verdict, they agree today. A27(f) keeps "the
registered ρ and the H3 verdicts" as the record, so the aligned-anchor re-scorings in `p9_2_sumo_anchors.json` are
reported **beside**, never in place.

### 4.2 The H table (ruled: A, 2026-12-08)

Below, "5 × 100" means 5 training seeds × 100 held-out draws. The rows that awaited a ruling (Q1–Q9) carry it, marked
with its part of ruling A; three left the table for the list "Not rows" below (A6).

| id | registered in | standing | status | source of the status, the reason, and any note | files | seeds × draws |
|---|---|---|---|---|---|---|
| H1.1 | section 1 H1, first clause; section 2: Spearman per headline scenario | confirmatory | **not computed** | **Reason:** no artifact carries the test (rule 2). The only Spearman under `docs/data` is a different statistic: a selection diagnostic in `p4_6_grid.json` and `p4_6_selection_diagnostics.json`, ρ = −0.9967 between stream return and own-tier difficulty. A25(e) lists H1 among "the families that are tested"; it is read as the list of the families whose specification stands, with no new amendment (Q12 (a); A9, 2026-12-08). The cut list records the test as cut, with the author's reason recorded after the fact (section 12.1, row 9; G, 2026-12-08). | none | — |
| H1.2 | section 1 H1, second clause ("stitching") | no registered test | **not computed** (A2, 2026-12-08) | **Reason:** no registered test (A2). Described in register rows 5 and 31, descriptively only. | p9_1_exposure_parity, p9_1_random_fresh, p9_1_iql_targets, p9_3_hz4x4 (descriptive) | 5 × 100 |
| H2 | section 1 H2; section 2 (2×2 interaction) | confirmatory, withdrawn | **withdrawn** | **Reason:** A25(a): "H2 is WITHDRAWN FROM THIS PAPER'S CONFIRMATORY SET, with the reason below, and its rows are RETAINED AS THE SPECIFICATION of the test that was not run". R1.2 accepts the row through this reason (H, 2026-12-08). | none | — |
| H3.1-hz1x1 | section 1 H3, clause 1; section 2, per paired scenario | confirmatory | **confirmed** | A19(a), clause 1 HOLDS; `p7_3a_zero_shot.json#/h3/clauses` (e_sumo, clause 1) `ci95_entirely_satisfies = {mappo1000: true, mix50: true}` | p7_3a_zero_shot (p9_2_sumo_anchors beside) | 5 × 100 |
| H3.1-grid | clause 1; A20(e) | confirmatory on this scenario | **confirmed** | `p7_3d_grid4x4.json#/h3/clauses` (clause 1, e_sumo) `ci95_entirely_satisfies = true`, status "CONFIRMATORY on this scenario (A20(e); H3's test row is per paired scenario)"; A24 restates it | p7_3d_grid4x4 | 5 × 100 |
| H3.2-hz1x1 | clause 2, "worse than MaxPressure" | registered direction (register row 14) | **refuted** | A19(a), clause 2 REFUTED; `p7_3a_zero_shot.json#/h3/clauses` (e_sumo, clause 2) `ci95_entirely_satisfies = {false, false}` | p7_3a_zero_shot | 5 × 100 |
| H3.2-grid | clause 2 on grid4x4 | "reported as the inequality it is (A20(e)); not scored" | **not computed** (A3, 2026-12-08) | **Reason:** A20(e): "clause 2 is reported as the inequality it is"; the artifact records it as not scored (`p7_3d_grid4x4.json#/h3/clauses`, clause 2, status). **Note at the row (A3):** A24 says the inequality holds; beside it (A27(f)), `p9_2_sumo_anchors.json#/h3_summary/cityflow_grid4x4` is HELD under the registered and `mpperlink` pairs and FAILED under both `mp1to1` pairs. | p7_3d_grid4x4, p9_2_sumo_anchors | 5 × 100 |
| H3.3-hz1x1 | clause 3, "closes substantially by k = 100" | declared VOID (A19(a)) | **not computed** (A4, 2026-12-08) | **Reason:** VOID (A19(a)), deferred and not cancelled: by A24(h) the hz1x1 few-shot curve is "registered, deferred and not cancelled". `p7_3a_zero_shot.json#/h3/third_clause` "is NOT tested by this artifact". | p7_3a_zero_shot | — |
| H3.3-grid | clause 3; A24(d), (f) | exploratory (A24(f)) | **confirmed** | A24(d) criterion (i) MET: `p7_3c_grid4x4.json#/clause_3/verdict = "(i)"`. Note: `p7_3d_grid4x4.json#/h3/clause_3` says "void (A19)"; it was written before A24, which names P7.3c's criterion. | p7_3c_grid4x4, p7_3d_grid4x4 (p9_2_sumo_anchors beside) | 5 × 100 |
| H4 | section 1 H4; section 2; A26(d) | confirmatory | **refuted** | A26(d) outcome (iii), "H4 FAILS"; `p5_3c_context_sweep.json#/confirmatory/family/outcome = "iii"` | p5_3c_context_sweep, p5_3c_train, p8_1_context_sweep_cells | 5 × 100 |
| G-P4.2 | section 9, P4.2 gate | gate | **confirmed** | `p4_gate.json#/gate_verdict = "PASS"`; A7(i): passes under both readings of `ATT_best_online`; beside, `p8_4b_rederivation.json` V1 PASS under both definitions | p4_gate, p8_4b_rederivation | 5 × 100 |
| G-P7.0 | section 9, P7.0 gate | gate (it stays, A5) | **inconclusive** (A5, 2026-12-08) | **Reason:** the gate returned branch C, "unclear": `p7_0_gate.json#/branch/branch = "C"`, with criteria A2 and A4 not met (`#/branch/failed_a_criteria`). | p7_0_gate | no learner |
| G-P4.4 | section 9, P4.4 gate; A6 decision rule | gate | **confirmed** | `p4_4_baselines.json#/comparisons/madt_vs_bc/verdict = "matches"`; beside, `p8_4b_rederivation.json` V2 `within_delta` under both definitions | p4_4_baselines, p8_4b_rederivation | 5 × 100 |
| F-A6 | A6, the forecast "BC lands within δ of the DT on the paired held-out mean" | forecast | **confirmed** | `p4_4_baselines.json#/registered_forecasts/primary_bc_within_delta_of_the_dt/held = true` | p4_4_baselines | 5 × 100 |
| E-A19b | A19(b): "ρ DEGRADES MONOTONICALLY with k" on hz1x1 | expectation, exploratory | **not computed** | **Reason:** A24(h): the hz1x1 few-shot curve was not run; no artifact exists. | none | — |
| E-A22 | A22(d): the expectation on record is NON-TRIVIAL | expectation | **refuted** | `p5_2_spatial_footprint.json#/summary/verdict = "TRIVIAL"` against A22(d)'s expectation | p5_2_spatial_footprint | 5 checkpoints × 200 windows |
| E-A24e-total | A24(e): the total effect is non-decreasing across 0 → 5 → 20 → 100 | expectation, exploratory | **refuted** | `p7_3c_grid4x4.json#/adjacent_steps/steps` "total 0->5" `refuted = true` | p7_3c_grid4x4 | 5 × 100 |
| E-A24e-adapt | A24(e): the adaptation effect is non-decreasing across 5 → 20 → 100 | expectation with a refutation-only rule | **inconclusive** (A7, 2026-12-08) | **Reason:** the registered rule can only refute, and it did not refute: "adaptation 5->20" and "adaptation 20->100" have `refuted = false` (`p7_3c_grid4x4.json#/adjacent_steps/steps`). | p7_3c_grid4x4 | 5 × 100 |
| G-A26c | A26(c): the reference gate (the K = 20 rows equal under `==`) | gate | **confirmed** | `p5_3c_context_sweep.json#/reference_gate/passed = true` (n_compared 500) | p5_3c_context_sweep, p4_k20_att_engine_rows | 5 × 100 |
| E-A26e-mappo1000 | A26(e): outcome (ii) expected; refuted iff T2 and T3 both reject | expectation with a refutation-only rule | **inconclusive** (A7, 2026-12-08) | **Reason:** the registered rule can only refute, and it did not refute: `p5_3c_context_sweep.json#/expectations/mappo1000/verdict = "held"`. **Note at the row (A7):** the observed outcome is (iii) (`observed_outcome = "iii"`); (ii) was expected. | p5_3c_context_sweep | 5 × 100 |
| E-A26e-mix50 | A26(e): K ∈ {1, 2} materially below K = 20 | expectation, exploratory | **refuted** | `…#/expectations/mix50/verdict = "refuted"` | p5_3c_context_sweep | 5 × 100 |
| E-A26.1a | A26.1(a): equality of the sweep's K = 20 arm with P4's checkpoints is "likely" | expectation | **confirmed** | `p5_3c_train.json#/k20_reproduction/record/subjects/*/all_equal = true` (5 of 5 seeds, both subjects) | p5_3c_train | 5 |
| P-A27d-P3a | A27(d), P3a | prediction | **confirmed** | `p9_1_random_fresh.json#/p3a/hz1x1/verdict = "HELD"` and `#/p3a/grid4x4/verdict = "HELD"` | p9_1_random_fresh | 5 × 100 |
| P-A27e-1 | A27(e), order contrast `bc_top10 < bc` (hz1x1, `mix_m1000_m500`) | prediction | **confirmed** | `p9_1_mixture.json#/predictions/orderings/contrasts/0/verdict = "HELD"` | p9_1_mixture | 5 × 100 |
| P-A27e-2 | A27(e), `bc_top10 < iql` | prediction | **inconclusive** (A8, 2026-12-08) | **Reason:** NOT RESOLVED, P5.2c's rule under A27(a): the interval spans zero. `p9_1_mixture.json#/predictions/orderings/contrasts/1/verdict = "NOT RESOLVED"`. | p9_1_mixture | 5 × 100 |
| P-A27e-3 | A27(e), `iql < dt` | prediction | **confirmed** | `…/contrasts/2/verdict = "HELD"` | p9_1_mixture | 5 × 100 |
| P-A27e-4 | A27(e), `dt < bc` | prediction | **inconclusive** (A8, 2026-12-08) | **Reason:** NOT RESOLVED, P5.2c's rule under A27(a): the interval spans zero. `p9_1_mixture.json#/predictions/orderings/contrasts/3/verdict = "NOT RESOLVED"`. | p9_1_mixture | 5 × 100 |
| P-A27e-5s | A27(e): every arm within 5 s of `bc_top10` | prediction | **confirmed** | `p9_1_mixture.json#/predictions/within_5_s/verdict = "HELD"` | p9_1_mixture | 5 × 100 |
| P-A27g-mappo1000 | A27(g): the 40,000-step order holds at 100,000 steps (six pairs) | prediction | **inconclusive** (A8, 2026-12-08) | **Reason:** NOT RESOLVED, P5.2c's rule under A27(a): the interval spans zero. `p9_1_budget.json#/tiers/mappo1000/concordance/att_engine/verdict = "NOT RESOLVED"` (dt–bc NOT RESOLVED; five pairs HELD). | p9_1_budget | 5 × 100 |
| P-A27g-mix50 | A27(g) on mix50, an exploratory extension | prediction | **confirmed** | `…/tiers/mix50/concordance/att_engine/verdict = "HELD"` | p9_1_budget | 5 × 100 |

**Not rows, so that the omission is visible:**

- A8(b): a secondary with no direction (register row 22).
- A27(d) P3b: "no directional expectation".
- A27(h): demand shift, exploratory, with no prediction. Its registered sentence has a slot with two alternatives,
  "[beat it on all three files / fall behind it on (file)]". BRIEF_47 Amendment J fixed the reading "beat it on all
  three files", under the rule of `A27_DEVIATIONS` R6. A slot is not a prediction.
- A7(ii)'s branch name `baseline_genuinely_better`: a branch, not a prediction.
- Plan-level predictions registered in `docs/plans/` and not in `PREREGISTRATION.md` (Q10 (a); A9, 2026-12-08). They
  stay visible through table R.
- **Three rows of the draft, moved here by ruling A6 (2026-12-08)** because the registration gave them no verdict:
  - **E-A17d**: A17(d)'s direction, "calibrated ≥ naive, and the difference larger on `mix50` than on `mappo1000`",
    for a contrast that A17(d) says "does not promote the contrast". `p7_3a_zero_shot.json#/contrast/status =
    "exploratory"`; the file stores the differences and no verdict. Register row 11.
  - **E-A22.1**: A22.1, "Influence at two and three hops is EXPECTED of a correct model and is REPORTED,
    descriptively, per hop", with "no threshold, no verdict". `p5_2_spatial_footprint.json`. Register row 16.
  - **S10-collapse**: section 10's outcome row "MADT collapses on grid4x4", registered as the expected hard case: an
    expectation without a test or a threshold (register row 6). `p9_1_exposure_parity.json`,
    `p9_1_random_fresh.json`.

**Counts after ruling A (2026-12-08):** 30 rows: the draft's 33, less the three that moved to "Not rows" (A6).

- 13 confirmed;
- 5 refuted;
- 6 inconclusive: G-P7.0 (A5); E-A24e-adapt and E-A26e-mappo1000 (A7); P-A27e-2, P-A27e-4 and P-A27g-mappo1000 (A8);
- 1 withdrawn: H2;
- 5 not computed: H1.1 and E-A19b, as drafted; H1.2 (A2); H3.2-grid (A3); H3.3-hz1x1 (A4).

The master's count is the same: 30 rows, 13, 5, 6, 1 and 5. `count_h.py` (section 10) counts this table from its own
text. Q10–Q12 are ruled (a) (A9): the scope, the granularity and the note on A25(e) stay as drafted.

### 4.3 Questions for the master (all ruled: A, 2026-12-08)

No status was invented here: the fifth status, `inconclusive`, is the master's (A1). Each question keeps its options,
as the record of what was asked, and ends with its ruling.

- **Q1 — H1.2, stitching.** It has no registered test and is descriptively not supported.
  - (a) not computed;
  - (b) refuted, which would read a descriptive result as a verdict under a rule nobody registered;
  - (c) no H row: kept only through register rows 5 and 31.

  **Ruled (A2, 2026-12-08): (a).** Not computed; reason: no registered test; described in register rows 5 and 31.
- **Q2 — H3.2-grid, not scored.** A20(e) says "clause 2 is reported as the inequality it is", and the artifact
  records it as not scored. A24 says the inequality holds.
  - (a) not computed;
  - (b) confirmed, taking A24's sentence as the verdict;
  - (c) one row per anchor pair: the registered pair under (a) or (b), and the `mp1to1` pairs as refuted, marked
    "beside" (A27(f)).

  **Ruled (A3, 2026-12-08): (a).** Not computed; reason: A20(e), not scored. A24's sentence and the readings beside it
  (A27(f), the anchor pairs) stand as a note at the row.
- **Q3 — H3.3-hz1x1, VOID (A19(a), "not failed").**
  - (a) not computed (A24(h): deferred, not cancelled);
  - (b) withdrawn;
  - (c) no H row, with a note that cites A19.

  **Ruled (A4, 2026-12-08): (a).** Not computed; reason: VOID (A19(a)), deferred and not cancelled (A24(h)).
- **Q4 — G-P7.0: the gate did not resolve (branch C).**
  - (a) not computed;
  - (b) refuted (criteria A2 and A4 failed);
  - (c) remove gates from H altogether, because they are decision rules rather than predictions. This also affects
    G-P4.2, G-P4.4 and G-A26c.

  **Ruled (A5, 2026-12-08): none of the three.** `inconclusive`, the fifth status (A1): branch C, "unclear"; A2 and
  A4 not met. Gates stay in table H with the standing "gate", so (c) is not taken.
- **Q5 — E-A17d: a direction with no scoring rule and no verdict in the artifact.**
  - (a) not computed;
  - (b) no H row. A17(d) "does not promote the contrast", and the artifact says the contrast "is never promoted to a
    claim" (`p7_3a_zero_shot.json#/what_this_does_not_say`).

  A sign reading would be a new computation, outside this task.

  **Ruled (A6, 2026-12-08): (b).** No H row. It is listed under "Not rows" with its source, because the registration
  gave it no verdict.
- **Q6 — E-A22.1: expected, with no verdict by design.**
  - (a) not computed;
  - (b) no H row.

  **Ruled (A6, 2026-12-08): (b).** No H row; listed under "Not rows".
- **Q7 — expectations whose rule can only refute, and that were not refuted (E-A24e-adapt, E-A26e-mappo1000).**
  - (a) confirmed;
  - (b) not computed, because no confirmation rule was registered;
  - (c) for E-A26e-mappo1000 only: refuted, because the expected outcome (ii) did not occur (the observed outcome is
    (iii)). This needs a rule that A26(e) did not write.

  **Ruled (A7, 2026-12-08): none of the three.** Both rows are `inconclusive` (A1: a registered rule that can only
  refute, and did not refute). At E-A26e-mappo1000, a note: observed outcome (iii), expected (ii).
- **Q8 — NOT RESOLVED predictions (P-A27e-2, P-A27e-4, P-A27g-mappo1000).**
  - (a) not computed;
  - (b) refuted;
  - (c) per-pair rows with an aggregation rule that the master writes.

  **Ruled (A8, 2026-12-08): none of the three.** The three rows are `inconclusive` (A1: NOT RESOLVED, P5.2c's rule
  under A27(a), the interval spans zero).
- **Q9 — S10-collapse: an expectation with no test or threshold.**
  - (a) not computed;
  - (b) no H row (it is an outcome row of section 10).

  **Ruled (A6, 2026-12-08): (b).** No H row; listed under "Not rows".
- **Q10 — scope.** Should H include predictions registered only in plans? These are `docs/plans/p4.4.md` section 4's
  secondary forecast, P4.5's three predictions, P4.6's and P4.7's predictions, P5.2's statements and their A27(a)
  re-scorings.
  - (a) no: the brief's scope is `PREREGISTRATION.md`, and these stay visible through table R;
  - (b) yes, with the standing "plan prediction";
  - (c) only those that A27(a) re-scored.

  **Ruled (A9, 2026-12-08): (a).**
- **Q11 — granularity.**
  - (a) H3 per scenario (the subjects agree today), and A27(e) and A27(g) per contrast and per tier, as drafted;
  - (b) one row per (scenario, subject) for H3;
  - (c) one row per prediction, with the contrasts inside.

  **Ruled (A9, 2026-12-08): (a).**
- **Q12 — A25(e) against H1.1.** A25(e) lists H1 among the "families that are tested", but no H1 verdict exists in any
  artifact.
  - (a) not computed, reading A25(e) as a list of the families whose specification stands;
  - (b) not computed, plus a request to the author for a correcting amendment.

  Either way the inventory says so beside the row.

  **Ruled (A9, 2026-12-08): (a)**, with no new amendment of the registration.

### 4.4 Disagreements with the register's status table (version 2.21; ruled: B, 2026-12-08)

**Ruled (B, 2026-12-08).** The inventory's values stand. The paper track will correct the register's status table,
not its claim rows: H1 together with row 31; H2 "withdrawn (A25(a)), not tested"; H3 with the registered record
first and the readings beside it labelled A27(f). The inventory changes nothing in the register. The seven, as
found, each with what ruling B makes of it:

- **D1 — H2.** The register says "Not tested (A25, made before any H2 datum existed)". The rule gives `withdrawn`, from
  A25(a)'s own word. Both are true. **(B)** The inventory's `withdrawn` stands, and the register's table will
  read "withdrawn (A25(a)), not tested".
- **D2 — H3, clause 2, on the grid.** The register says "dependent on the MaxPressure variant on the grid". The record
  is A20(e) ("clause 2 is reported as the inequality it is"; the artifact: not scored) and A24 ("inequality holds"),
  and the row is `not computed` (A3). The register's reading uses the beside re-scorings of `p9_2_sumo_anchors.json`,
  which A27(f) keeps beside. **(B)** The registered record first; the readings beside it labelled A27(f).
- **D3 — H3, clause 3, on the grid.** The register says "met … against the registered MaxPressure and void against the
  lane-once one". The rule gives `confirmed` (A24(d) criterion (i) MET). The "void" half is again a beside reading
  (`h3_summary`, the `mp1to1` pairs). **(B)** As D2.
- **D4 — H3 as a whole.** The register's cell is one combined sentence. A24(f) says there is no whole-H3 verdict, so the
  inventory has per-clause rows only. The substance agrees; it is listed because the cell bundles the clauses. **(B)**
  As D2: the clauses as registered come first.
- **D5 — H1.** The first clause, "not computed", agrees. The second clause, "descriptively it is not supported (row 5)"
  in the register, is now `not computed` (A2): no registered test. **(B)** H1 together with row 31.
- **D6 — H4.** Agrees.
- **D7 — row lists.** The register links H1 to rows 5 and 26. Row 31's own "Registered hypothesis" cell reads "H1,
  second clause, for the DT only", so the inventory would link H1.2 to rows 5 and 31 and H1.1 to row 26 as "descriptive
  only". The register's status table does not name row 31. **(B)** The register's table will name H1 together with row
  31.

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

### 5.2 Clean-tree evidence by class, for the 94 files (section 2.2's rule, ruled: C, 2026-12-08)

| class | files | meaning |
|---|---|---|
| P(d) | 1 | rebuilt in full, ungated, in CI: `p8_1_final_statistic.json` (`tests/test_p8_1_recompute.py`). Enough for 1.4, with CI runs #599 and #600 as support (C, 2026-12-08) |
| P(g) | 1 | (C, 2026-12-08) a gated rebuild whose recorded run meets ruling C, in a file that no gap holds at S: `p9_2_sumo_anchors.json` |
| P(a) | 35 | a resolving commit and a `false` flag written at the moment. The R7 check (section 6) has not yet run, so the class is provisional. |
| P(a+b) | 1 | `p5_3c_train.json`: a recorded commit and a refusal guard at it |
| S | 40 | support only: a commit with no clean evidence, a `true` flag, a commit or flag read from `output/`, or a gated rebuild whose recorded run lacks one of ruling C's five elements. Six of the 40 have a P(g) rebuild and are held at S by a gap: the five `p9_1_*` files (R6) and `p9_2_demand_shift.json` (R3, which follows D9) |
| N | 16 | nothing: no commit, no flag, no guard and no rebuild |

**Ruling C's reclassification of the 20 gated rebuilds** (C, 2026-12-08). Read only, on 2026-12-08: `pg_survey.py`
found every committed file under `docs/returns/` that names each test, and the records were then read in full (section
10). For each gated rebuild, the table gives the recorded run that comes closest to ruling C's five elements, read as
section 2.2 says.

| file(s) under `docs/data/` | test (under `tests/`) | the closest recorded run | the missing element | rebuild | file class: before → after |
|---|---|---|---|---|---|
| `p5_2_statements` | `test_tier_statements.py::test_t_regress_the_committed_artifact_regenerates_byte_for_byte_from_output` | `docs/returns/P5.2c_evidence/g2_named_tests.txt` (at `9fa93e9`) and `g5fix_check_guard_regress.txt` (at `5f67361`), both dated 2026-10-14: the node PASSED by name, with a result line | the pinning: none in `P5.2c.md` or its evidence | S | P(a) → P(a) |
| `p5_2b_iql_correction` | `test_iql_correction.py::test_t_regress_the_committed_correction_artifact_regenerates_byte_for_byte_from_output` | `docs/returns/P5.2b_evidence/c9/whole_suite_g1_environment.txt`: the whole suite at `30b3b65` (the blob equal), started 2026-10-07, "OMP/MKL 1", the output root set, "1 failed, 3314 passed, 56 skipped, 33 warnings in 1342.37s"; the node is in neither its failures nor its skips | the node: no line names it (B1) | S | P(a) → P(a) |
| `p5_3c_context_sweep` | `test_p5_3c_artifact.py::test_the_committed_artifact_regenerates_byte_for_byte_from_the_campaigns_chunks` | `docs/returns/P5.3c.md` section 7: red first, then "2 passed in 4.43s" with both data gates open, and again at `73a00d8` | the pinning: none in the packet | S | P(a) → P(a) |
| `p7_2b_calibration`, `p7_3a_zero_shot`, `p7_3b_anchor` | `test_t_regress_artifacts.py`, one node each | `docs/returns/P7.3d.md` ("3 passed in 5.75s", the nodes PASSED by name) and `docs/returns/P7.3c.md` section 20.3 ("7 passed in 19.95s"); the run files they name are not committed | the pinning: none in either packet | S | P(a) → P(a) |
| `p7_3c_grid4x4`, `p7_3d_grid4x4` | `test_p7_3c_regress.py`: one node, and two | `docs/returns/P7.3c.md` section 20.3, taken with "the two paths still uncommitted" | the pinning: none recorded | S | P(a) → P(a) |
| `p8_1_context_sweep_cells` | `test_p8_1_row8_cells.py::test_the_committed_file_rebuilds_byte_for_byte_from_the_raw_chunks` | none: no committed file names the test | all five | S | S → S |
| `p8_2_compute` | `test_compute_table.py::test_t_regress_the_committed_artifact_regenerates_byte_identically` | the current bytes are `3ee4819`'s (P5.2b, C9f), so P8.2's green run (at `e637e81`, on the earlier bytes) does not count; P5.2b's pinned whole suite at `30b3b65`, as above | the node: no line names it (B1) | S | P(a) → P(a) |
| `p9_1_budget`, `p9_1_exposure_parity`, `p9_1_iql_targets`, `p9_1_mixture`, `p9_1_random_fresh` | `test_corrective_report_load.py::test_t_regress_every_artifact_rebuilds_byte_for_byte_from_the_run_directories[<file>]` | `docs/returns/P9.1.md` (dated 2026-11-06) and `docs/returns/P9.1_evidence/g4_t_regress.txt`: at `c0daeb7` (the blobs equal), "CPU only, one thread, one pytest process", the five nodes PASSED by name, "25 passed in 36.80s" | none, reading "one thread" as the pinning (B3) | **P(g)** | S R6 → S R6: the gap holds them until step 2 commits the capture lines (D, R6) |
| `p9_2_demand_shift` | `test_demand_shift_evaluate.py::test_t_regress_the_committed_artifact_regenerates_byte_identically` | `docs/returns/P9.2.md` P3.6, in part 3 (dated 2026-10-30): at `9364a1f` (the blob equal), `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` in the command, "225 passed, 9 warnings in 248.30s (0:04:08)", and "no skip, so both artifacts' T-regress tests ran and passed"; P2.2 names the node | none | **P(g)** | S R3 → S R3: the file follows the audit's outcome (D, R3; I, D9) |
| `p9_2_sumo_anchors` | `test_sumo_anchor_report.py::test_t_regress_the_committed_artifact_regenerates_byte_identically` | `docs/returns/P9.2.md`, Amendment C (dated 2026-10-27): at `7f0cb0c` (the blob equal), "at 7f0cb0c, one thread", the node PASSED by name, "2 passed in 5.27s". The packet's section 4 run at `1963f95` does not count: the artifact was not yet committed there | none, reading "one thread" as the pinning (B3) | **P(g)** | P(a) → **P(g)** |
| `p9_3_hz4x4`, `p9_3_old_cells` | `test_hz4x4_report.py`, one node each | `docs/returns/P9.3.md`, the tests at `b6b02d4` (the blobs equal; the packet is dated 2026-11-09): "the T-regress, RLTRAFFIC_OUTPUT_ROOT=/home/filip/rltraffic/output", "2 passed in 9.11s" | the pinning: that run's record states none; the block's pinning belongs to the whole-suite run before it (B2) | S | P(a) → P(a) |
| `p9_4_declaration` | `test_p9_4_training_review.py::test_on_the_corpus_build_declaration_reproduces_the_committed_declaration` | none: no committed file names the test | all five | S | P(a) → P(a) |

**The counts.** Of the 20 gated rebuilds, 7 are P(g) and 13 are S. One file changes class: `p9_2_sumo_anchors.json`,
from P(a) to P(g). Every class after ruling C: **P(d) 1, P(g) 1, P(a) 35, P(a+b) 1, S 40, N 16**, 94 files
(`count_classes.py`, section 10, counts table F).

**Three readings decide the margins.** Each is the plan's, for the master to correct:

- **B1.** A pinned whole-suite run whose `-rfs` lists show a node neither failed nor skipped is not counted as naming
  the node (P5.2b's run at `30b3b65`). If it counts, `p5_2b_iql_correction` and `p8_2_compute` become P(g): P(g) 3, P(a)
  33.
- **B2.** A run whose pinning is stated only for the run before it in the same block is not counted (P9.3's run at
  `b6b02d4`). If it counts, `p9_3_hz4x4` and `p9_3_old_cells` become P(g): P(g) 3, P(a) 33.
- **B3.** "one thread" in the run's own record is counted as the pinning. Six of the seven P(g) rebuilds rest on it. If
  it does not count, only `p9_2_demand_shift`'s rebuild is P(g), and the classes return to P(g) 0, P(a) 36.

**Recompute census** (from the test survey; a "full rebuild" is byte-for-byte, or a parsed-equality check of every key):

- 1 file has a full rebuild that runs in CI;
- 20 have a full rebuild that is **gated** and skips in CI: `p5_2_statements`, `p5_2b_iql_correction`, `p5_3c_context_sweep`, `p7_2b_calibration`, `p7_3a_zero_shot`, `p7_3b_anchor`, `p7_3c_grid4x4`, `p7_3d_grid4x4`, `p8_1_context_sweep_cells`, `p8_2_compute`, `p9_1_budget`, `p9_1_exposure_parity`, `p9_1_iql_targets`, `p9_1_mixture`, `p9_1_random_fresh`, `p9_2_demand_shift`, `p9_2_sumo_anchors`, `p9_3_hz4x4`, `p9_3_old_cells`, `p9_4_declaration`. Under ruling C, 7 of these are P(g) and 13 are S (above);
- 28 have value-level checks or checked copies only;
- 45 have no test that reads their values.

Separately, `tests/test_erfc_determinism.py` re-derives the 782 committed p-values of 18 files from their own z values,
in CI.

### 5.3 The register rows (table R, draft)

The gap codes are those of section 6. "Table Rn" refers to the tables of the results check of 2026-11-09 (the
paper-track document `claude/wyniki_do_paperu_2026-11-09.md`, named in the register's sources), not to table R of this
plan. The paper track replaces those references with citations from the repository (D, R5 (c), 2026-12-08).

| row | label (first words) | H rows | `docs/data` files cited | other sources cited | gaps from the other sources (the files' own gaps: table F) |
|---|---|---|---|---|---|
| 1 | exploratory | - | p8_1_final_statistic, p9_1_iql_targets, p9_1_mixture, p9_1_random_fresh | register_check.py, Table R1 | R5 |
| 2 | registered test | G-P4.4, F-A6 | p4_4_baselines, p8_1_final_statistic, p8_4b_rederivation | register_check.py, Table R1 | R5 |
| 3 | registered test | - (A6's rule, not a hypothesis) | p4_4_baselines, p8_1_final_statistic, p8_4b_rederivation, p9_1_iql_targets | register_check.py, Table R1 | R5 |
| 4 | exploratory | - (P4.5 plan predictions) | p4_4_baselines, p4_5_baselines | register_check.py, Table R1 | R5 |
| 5 | exploratory | H1.2 | p8_1_final_statistic, p9_1_exposure_parity, p9_1_iql_targets, p9_1_random_fresh, p9_3_hz4x4 | register_check.py | R5 |
| 6 | exploratory | - (S10-collapse is a Not row, A6) | p8_1_final_statistic, p9_1_exposure_parity, p9_1_random_fresh | register_check.py, Table R2, DTLight PDF (2312.07795v1) | R5 |
| 7 | exploratory | - | p9_1_exposure_parity, p9_1_iql_targets, p9_3_hz4x4 | register_check.py, Table R4 | R5 |
| 8 | registered test | H4, G-A26c, E-A26e-* | p5_3c_context_sweep, p8_1_final_statistic | none | - |
| 9 | registered test (the DT from the best tier) | H3.1-hz1x1 | p7_3a_zero_shot, p8_1_final_statistic, p9_1_iql_targets, p9_2_sumo_anchors, p9_4_cityflow, p9_4_zero_shot | register_check.py, docs/returns/P9.4.md, Table R7 | R5 |
| 10 | registered test (the author's decision of 2026-11-17, option | H3.1-grid | p7_3d_grid4x4, p8_1_final_statistic, p9_2_sumo_anchors | register_check.py, Table R7 | R5 |
| 11 | exploratory | - (E-A17d is a Not row, A6) | p7_3a_zero_shot, p9_4_zero_shot | register_check.py, paper-module computation, docs/returns/P9.4.md | R5 |
| 12 | exploratory, added after results | - | p8_1_final_statistic, p9_1_exposure_parity, p9_1_iql_targets | register_check.py, Table R2 | R5 |
| 31 | exploratory (descriptive) | H1.2 | p8_1_final_statistic | register_check.json | R5 |
| 13 | registered test | G-P4.2 | p4_gate, p8_1_final_statistic, p8_4b_rederivation | register_check.py, Table R1 | R5 |
| 14 | exploratory | H3.2-hz1x1, H3.2-grid | p7_3a_zero_shot, p7_3d_grid4x4, p9_2_sumo_anchors, p9_4_zero_shot | register_check.py, Table R7 | R5 |
| 30 | exploratory | - (A18 anchor) | p7_3a_zero_shot, p7_3b_anchor, p9_2_sumo_anchors, p9_4_zero_shot | Table R7 | R5 |
| 15 | exploratory | H3.3-grid, E-A24e-* | p7_3c_grid4x4, p9_2_sumo_anchors | Table R7 | R5 |
| 16 | exploratory | E-A22 (E-A22.1 is a Not row, A6) | p5_2_spatial_footprint, p5_2_statements, p8_1_final_statistic | register_check.py, Table R2 | R5 |
| 17 | exploratory | - | p8_1_final_statistic, p9_1_exposure_parity | register_check.json, docs/returns/P5.1-gate2.md, Table R2 | R5 R6 (R6 ruled (c): its numbers come from the packet; D, 2026-12-08) |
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

**Rulings that touch table R (2026-12-08):**

- **A6.** Rows 6, 11 and 16 lose S10-collapse, E-A17d and E-A22.1 as H rows; the three are listed as "Not rows"
  (section 4.2).
- **D, R3.** Rows 2, 3 and 13 cite only the reproduced contrast block of `p8_4b_rederivation.json`, with a note about
  the tree in the supplement (c), until step 2's read-only report on the P8.4b cells (section 6, R3).
- **D, R5.** The rows citing `register_check` (24) will cite the module in the repository after step 2: the paper track
  and the Module 2 chat make that change, and the master consents. The references to the results check's tables R1–R8
  and to `FACTS.md`: (c), the paper track replaces them with citations from the repository.
- **D, R6.** Row 17: (c), with a note that its numbers come from the packet (`docs/returns/P5.1-gate2.md`).
- **E.** The numbers from the literature (DTLight's, in row 6) are outside 1.4; the paper track pins their sources.
- **B.** The inventory changes nothing in the register.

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
- **1.4 class**: P(d), P(g), P(a), P(a+b), S or N (section 2.2, as ruled: C, 2026-12-08), followed by the gap codes
  of section 6. "rebuild P(g)" marks a file whose gated rebuild meets ruling C while a gap holds the file at S
  (section 5.2). The recompute column gives each gated rebuild's class under ruling C.
- **H rows**: E-A17d, E-A22.1 and S10-collapse are no longer H rows (A6, 2026-12-08), so no cell names them.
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
| 31 | `p5_2_declaration.json` | tier_sweep | none | none (no commit recorded) | none found | b021c403 / b021c403 | P5.2, T4-artifact-consistency | - | - | 1 / 0 | N R1 R4 | Y-cmd: `python -m offline.tier_sweep --out-dir DIR declare-campaign`, code constants only; byte-identical (run 2026-12-07); no test. In step 2's R1.1 command (H, 2026-12-08) |
| 32 | `p5_2_declaration_fixedtime.json` | tier_sweep | none | none (no commit recorded) | none found | 55e775db / 55e775db | P5.2 | - | - | 0 / 0 | N R1 R4 | N-corpus: `tier_sweep --tier fixedtime declare` reads the corpus |
| 33 | `p5_2_declaration_mappo1000.json` | tier_sweep | none | none (no commit recorded) | none found | 911796e3 / 911796e3 | P5.2 | - | - | 0 / 0 | N R1 R4 | N-corpus: `tier_sweep --tier mappo1000 declare` reads the corpus |
| 34 | `p5_2_declaration_maxpressure.json` | tier_sweep | none | none (no commit recorded) | none found | 55e775db / 55e775db | P5.2 | - | - | 0 / 0 | N R1 R4 | N-corpus: `tier_sweep --tier maxpressure declare` reads the corpus |
| 35 | `p5_2_declaration_random.json` | tier_sweep | none | none (no commit recorded) | none found | 55e775db / 55e775db | P5.2, P8.2 | - | - | 0 / 0 | N R1 R4 | N-corpus: `tier_sweep --tier random declare` reads the corpus |
| 36 | `p5_2_spatial_footprint.json` | spatial_footprint | `886df0f7` (runtime.git_commit, runtime.written_at_git_commit) main | flag False @runtime.git_dirty | none found | 2eec4094 / 2eec4094 | P5.4, README-2026-10-05 | 16 | E-A22 | 5 / 0 | P(a)  | N-ckpt: `spatial_footprint` needs `output/p5_2/` checkpoints and cells, the corpus; no simulator |
| 37 | `p5_2_statements.json` | tier_statements | `1d6519eb` (git.commit) main | flag False @git.dirty | full rebuild, gated: test_tier_statements [output]; values/copies in CI: 1 test file(s); values gated: 1 test file(s); C: S (no pinning recorded) | 9fa93e91 / 5f67361a | G5_P52C_M1A_FINDINGS, G5_P52C_M1B_FINDINGS, G5_P52C_M2A_FINDINGS +33 | 16 | - | 1 / 100* | P(a)  | N-output: `tier_statements build` reads `output/`; its byte test (`test_tier_statements`) is gated on `output/` |
| 38 | `p5_2b_iql_correction.json` | iql_correction | `4e849fa4` (git.commit) main; `9460800a` (hyperparameters_of_the_originals.git_commit) main | flag False @git.dirty | full rebuild, gated: test_iql_correction [other]; values/copies in CI: 1 test file(s); C: S (no line names the node, B1) | 9ccd9377 / 9ccd9377 | G5_P52C_M1A_FINDINGS, G5_P52C_M2A_FINDINGS, G5_P52C_M2B_FINDINGS +8 | - | - | 5 / 100* | P(a)  | N-output: `iql_correction report` reads `output/` and the corpus; its byte test is gated on both |
| 39 | `p5_3a_rtg_probe.json` | rtg_ablation | `c433eda3` (runtime.git_commit, runtime.measurement_git_commits[]) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 2 test file(s) | b3c0f91d / b41ef76d | G5_P52C_M2B_FINDINGS, P5.2c, P5.3a +1 | - | - | 5 / 1 | S R4 | N-output: `rtg_ablation report` reads `output/p5_3a/` |
| 40 | `p5_3b_decomposition.json` | nortg_decomposition / nortg_campaign | `570f4605` (runtime.git_commit, runtime.measurement_git_commits[]) main | flag False @runtime.git_dirty, tree.allow_dirty_used, ... | none found | 34ddd98b / 34ddd98b | P5.3b-fix, P5.3b-fix-preflight, P8.2-G1 | 18 | - | 5 / 100 | P(a)  | N-output: `nortg_decomposition report` reads `output/p5_3b_decomp/` chunks |
| 41 | `p5_3b_nortg.json` | nortg_decomposition / nortg_campaign | 4 distinct (runtime.git_commit, runtime.measurement_git_commits[], runtime.written_at_git_commit, ...); main | flag False @runtime.git_dirty, tree.allow_dirty_used, ... | values/copies in CI: 2 test file(s) | 6beab47b / d0abfaf4 | A25-A26-proposal, G5_P52C_M2B_FINDINGS, P5.2c_C6c +9 | 18, 19, 27 | - | 5 / 100 | P(a)  | N-output: `nortg_campaign report` reads `output/p5_3b/` files |
| 42 | `p5_3c_context_sweep.json` | context_sweep | `9c4603ca` (provenance.chunk_code_commits[], report_code.code_commit) main | flag False @report_code.code_dirty | full rebuild, gated: test_p5_3c_artifact [output]; values/copies in CI: 4 test file(s); C: S (no pinning recorded) | 80a70cb3 / 80a70cb3 | G5_P52C_M2B_FINDINGS, P5.2c_C6c, P5.3c +6 | 8 | H4, G-A26c, E-A26e-mappo1000, E-A26e-mix50 | 5 / 100* | P(a)  | N-output: `context_sweep report` reads `output/p5_3c/cells`, the corpus, draws; its byte test is gated on `output/` |
| 43 | `p5_3c_train.json` | context_sweep | `1f446f23` (mappo1000_k10_b64_seed101.code_commit, mappo1000_k10_b64_seed202.code_commit) main; `8327128c` (record.code_commit) main | context_sweep@8327128c refuses a dirty code tree (train path) | values gated: 1 test file(s) | c55693ac / c55693ac | P5.3c, P5.3c-C1C2, P5.3c-C3 +4 | - | H4, E-A26.1a | 5 / 0 | P(a+b)  | N-output: `context_sweep record` reads the training records under `output/p5_3c_training`, and the corpus |
| 44 | `p7_0_gate.json` | transfer_gate (inferred; format "1.0") | `35ec8d7c` (runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | values/copies in CI: 1 test file(s); values gated: 1 test file(s) | 9f389c2c / a2d023ce | P0.10, P7.0, P7.1 +2 | - | G-P7.0 | 0 / 0 | S R4 | N-output: `transfer_gate --skip-collect` reads `output/p7_0` (SUMO and CityFlow episodes); embeds its commit |
| 45 | `p7_1_canonical_order.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 4f37c4f2 / 7efafa7d | P7.1 | - | - | 0 / 0 | N R1 R4 | Y-cmd: `python -m offline.backend_alignment --repo-root . --out-dir DIR tables`; byte-identical (run 2026-12-07); no test. In step 2's R1.1 command (H, 2026-12-08) |
| 46 | `p7_1_conversion_audit.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 4f37c4f2 / 7efafa7d | P7.1 | - | - | 0 / 0 | N R1 R4 | N-local: the same `tables` command needs the gitignored RESCO candidates (`--candidates-root`); without them the grid4x4 pair drops (run 2026-12-07). Step 2's R1.1 command does not rewrite it (H, 2026-12-08) |
| 47 | `p7_1_metric_freeze.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 7cebd4f4 / 7cebd4f4 | P7.1, P7.1-halfA, P7.1-preflight-part1.partial +2 | - | - | 0 / 0 | N R1 R4 | N-output: `sumo_att_reference report` reads `output/p7_1/freeze_*.json` (SUMO and CityFlow runs) |
| 48 | `p7_1_paired_scenarios.json` | backend_alignment / conversion_audit / sumo_att_reference | none | none (no commit recorded) | none found | 4f37c4f2 / 7efafa7d | P7.1 | - | - | 0 / 0 | N R1 R4 | Y-cmd: `backend_alignment tables`, as for the canonical order; byte-identical (run 2026-12-07) in a tree without the gitignored `scenarios/draws`; no test. In step 2's R1.1 command (H, 2026-12-08) |
| 49 | `p7_2b_calibration.json` | transfer_calibration | `ded56a0e` (canary.git_commit, git_commit) main; `f31973eb` (probe_chunks_canary.git_commit) main | flag False @canary.git_dirty, git_dirty | full rebuild, gated: test_t_regress_artifacts [output]; values gated: 2 test file(s); C: S (no pinning recorded) | b63d56bf / b63d56bf | A23-proposal, P7.2b, P7.2b-e1.3-e1.4 +6 | - | - | 0 / 0 | P(a)  | N-output: `transfer_calibration report`; its byte test is gated on `output/p7_2b` and copies the provenance |
| 50 | `p7_3a_zero_shot.json` | transfer_curve | `8bf7eae7` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_t_regress_artifacts [history]; values/copies in CI: 5 test file(s); values gated: 2 test file(s); C: S (no pinning recorded) | fd98dbd6 / fd98dbd6 | A23-proposal, P7.3a-3.5b-3.6, P7.3b +12 | 9, 11, 14, 30 | H3.1-hz1x1, H3.2-hz1x1, H3.3-hz1x1 | 5 / 100 | P(a)  | N-output: `transfer_curve report`; its byte test is gated on `output/p7_3a` (SUMO cells, checkpoints, draws) |
| 51 | `p7_3a_zero_shot_stage1.json` | transfer_curve | `8bf7eae7` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | none found | 5142cd45 / 5142cd45 | P7.3a-3.5b-3.6, P7.3d-preflight-2 | - | - | 5 / 100 | P(a)  | N-output: `transfer_curve report --stage confirmatory` reads `output/p7_3a` chunks; no test |
| 52 | `p7_3b_anchor.json` | transfer_curve | `f13358eb` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_t_regress_artifacts [other]; values/copies in CI: 1 test file(s); C: S (no pinning recorded) | 86812e7a / 86812e7a | A23-proposal, P7.3b, P7.3d +6 | 30 | - | 5 / 100 | P(a)  | N-output: `transfer_curve report --stage anchor`; its byte test is gated on `output/` and substitutes the provenance |
| 53 | `p7_3b_anchor_training.json` | anchor_training | `b35216ca` (runtime.git_commit, runtime.written_at_git_commit) main | flag False @runtime.git_dirty | none found | b8e6cb0c / b8e6cb0c | P7.3b, P8.2, P8.2-G1 | - | - | 5 / 0 | P(a)  | N-train: `anchor_training` trains five seeds on SUMO corpora |
| 54 | `p7_3c_finetune.json` | few_shot | `42119554` (build_k100.git_commit, ft_k100_b1000_seed101.git_commit) main | few_shot@42119554 records git_dirty into the run's runtime block, which the committed file does not carry (output/ only) | values gated: 1 test file(s) | c6169005 / c6169005 | P7.3c, P7.3c-G8, P8.2 +2 | - | - | 5 / 0 | S R6 | N-train: `few_shot record` reads 30 fine-tune checkpoints and run records; the committed file is a copy |
| 55 | `p7_3c_grid4x4.json` | transfer_curve | `bddcb2c3` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_p7_3c_regress [other]; values/copies in CI: 1 test file(s); C: S (no pinning recorded) | 574ab412 / 574ab412 | P7.3c, P8.2, P9.1 +1 | 15 | H3.3-grid, E-A24e-total, E-A24e-adapt | 5 / 100 | P(a)  | N-output: `transfer_curve report --stage p7_3c`; its byte test is gated on `output/p7_3c/cells` |
| 56 | `p7_3d_calibration.json` | transfer_calibration | `01bb0c58` (git_commit) main | flag False @git_dirty | none found | 0db9d089 / 0db9d089 | A24-proposal, P7.3c, P7.3c-G1 +4 | - | - | 0 / 100* | P(a)  | N-output: no command (a library function only); `output/p7_3d/calibration` chunks and `output/p5_2` checkpoints |
| 57 | `p7_3d_cap_e.json` | materialise_draws | `73bf6378` (git_commit) main | flag False @git_dirty | none found | d465ec3e / d465ec3e | P7.3d | - | - | 0 / 100 | P(a)  | N-local: `materialise_draws --report-cap-e` needs the gitignored `scenarios/draws` and the RESCO clone; no simulator |
| 58 | `p7_3d_grid4x4.json` | transfer_curve | `10d8fe81` (canary.git_commit, cells[].git_commit) main | flag False @canary.git_dirty, cells[].git_dirty, ... | full rebuild, gated: test_p7_3c_regress [other]; values/copies in CI: 4 test file(s); values gated: 1 test file(s); C: S (no pinning recorded) | 4b0c4f08 / 4b0c4f08 | A24-proposal, P7.3c, P7.3c-G1 +7 | 10, 14 | H3.1-grid, H3.2-grid, H3.3-grid | 5 / 100 | P(a)  | N-output: `transfer_curve report --stage grid4x4_confirmatory`; its byte test is gated on `output/` |
| 59 | `p7_3d_reference_cells.json` | transfer_curve | `747cb252` (git_commit) main | flag False @git_dirty | values gated: 1 test file(s) | 9c4a9799 / 9c4a9799 | A23-proposal, P7.3d, P7.3d-preflight-2 | - | - | 0 / 3 | P(a)  | N-sim: no command (a library function after the reference-cell rolls); SUMO and CityFlow episodes; wall-clock seconds |
| 60 | `p8_1_context_sweep_cells.json` | final_statistic | `9c4603ca` (source.chunk_code_commits[]) main | context_sweep@9c4603ca refuses a dirty code tree on the cell path (L857); extraction commit not recorded | full rebuild, gated: test_p8_1_row8_cells [output]; values/copies in CI: 1 test file(s); C: S (no packet names the test) | 0261a90c / 0261a90c | P8.1 | - | H4 | 5 / 100 | S  | N-output: `final_statistic row8-cells` reads `output/p5_3c/cells`; its byte test is gated on `output/` |
| 61 | `p8_1_final_statistic.json` | final_statistic | `0f7e2f94` (provenance.plan_tag_commit) main; `c39bef09` (provenance.code_commit) main | flag False @provenance.code_dirty | full rebuild in CI: test_p8_1_recompute; values/copies in CI: 2 test file(s) | b620dfec / b620dfec | P8.1 | 1, 2, 3, 5, 6, 8, 9, 10, 12, 31, 13, 16, 17, 18, 20, 21, 23, 27 | - | 5 / 100* | P(d)  | Y-CI: `test_p8_1_recompute` rebuilds it from committed `docs/data` with the provenance copied; CI runs #599 and #600 ran it (C, 2026-12-08). A summary result file, in step 2's R1.1 command (H, 2026-12-08) |
| 62 | `p8_2_compute.json` | compute_table | `1e26bb7c` (git.commit) main | flag False @git.dirty | full rebuild, gated: test_compute_table [other]; values/copies in CI: 1 test file(s); C: S (no line names the node, B1) | e637e810 / 3ee4819b | P5.2b, P5.2b-G1, P8.2 +5 | 25 | - | 5 / 0 | P(a)  | N-output: `compute_table build` reads a latency run, checkpoints, the corpus; its byte test is gated on `output/` |
| 63 | `p8_3_d4rl_calibration.json` | calibration.d4rl_adapter | `48596415` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 6d7b9e9a / 6d7b9e9a | P8.3, P9.1-campaign-ready, P9.1-preflight | - | - | 5 / 0 | S R4 | N-train: `calibration.d4rl_run train` trains BC, BC-top10 and IQL on the D4RL hdf5 (not committed) |
| 64 | `p8_3_gates.json` | calibration.d4rl_adapter | `a03cb7a4` (runtime.git_commit, runtime.written_at_git_commit) main | none (no tree check in the writer at the recorded commit) | none found | 0c260120 / 0c260120 | P8.3 | 21 | - | 0 / 0 | S R4 | N-corpus: `calibration.d4rl_run gates` reads the D4RL hdf5 (not committed); MuJoCo steps, no training |
| 65 | `p8_4a_admission.json` | admission_probe | `53e995da` (runtime.git_commit, runtime.written_at_git_commit) main; `cf569af4` (code_provenance.git_commit) main | flag False @code_provenance.code_dirty, code_provenance.git_dirty | values gated: 1 test file(s) | 8ea047b4 / 5389cf40 | P7.3d, P8.4a | - | - | 5 / 10 | P(a)  | N-output: `admission_probe report` reads `output/p8_4a` cells |
| 66 | `p8_4a_admission_escalated.json` | admission_probe | `53e995da` (runtime.git_commit, runtime.written_at_git_commit) main; `cf569af4` (code_provenance.git_commit) main | TRUE git_dirty but code_dirty false (docs-only, by the helper's own definition) | values gated: 1 test file(s) | 7808c565 / 5389cf40 | P8.4a | - | - | 5 / 100 | S R3 | N-output: `admission_probe report --escalated` reads `output/p8_4a` cells |
| 67 | `p8_4b_g0_reference.json` | engine_att_reference | `e4ba53cb` (code_provenance.git_commit, runtime.git_commit) main | flag False @code_provenance.code_dirty, code_provenance.git_dirty | none found | 6885707f / 3e444292 | P7.3d, P8.4b | - | - | 3 / 4 | P(a)  | N-output: `engine_att_reference report` reads `output/p8_4b_g0` episodes |
| 68 | `p8_4b_rederivation.json` | att_rederivation | `3f8d0490` (code_provenance.git_commit, runtime.git_commit) main | TRUE code_dirty+git_dirty at 3f8d0490; producer unrecorded (DEFERRED 65 MJ-3; review P8.4b) | none found | 5986f4b0 / 2873c11c | A25-A26-proposal, G5_P52C_M1A_FINDINGS, G5_P52C_M2A_FINDINGS +10 | 2, 3, 13 | G-P4.2, G-P4.4 | 0 / 0 | S R3 | N-output: no command (a library function only; the CLI has `preflight`, `run`, `status`); 38,500 cells in `output/` |
| 69 | `p8_4b_rederivation_preflight.json` | att_rederivation | none | none (no commit recorded) | none found | 7cd47d27 / 3cc9b377 | P8.2-G1, P8.4b, P8.4b-campaign-handover | - | - | 5 / 100* | N R1 R4 | N-output: `att_rederivation preflight` reads `output/`, checkpoints, the corpus; wall-clock seconds |
| 70 | `p9_1_budget.json` | corrective_report | 4 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:hz1x1:bc_100k@mappo1000.code_commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s); C: P(g) (section 5.2) | c0daeb76 / c0daeb76 | P8.1, P9.1, g4_diff_stat.txt +9 | 22 | P-A27g-mappo1000, P-A27g-mix50 | 5 / 100 | S R6; rebuild P(g) | N-output: `corrective_report report` reads `output/p9_1_runs`, the corpus, draws; its byte test is gated on `output/` |
| 71 | `p9_1_exposure_parity.json` | corrective_report | 4 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:grid4x4:bc_m@fixedtime.code_commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s); C: P(g) (section 5.2) | c0daeb76 / c0daeb76 | P8.1, P9.1, P9.3 +9 | 5, 6, 7, 12, 17 | H1.2 | 5 / 100 | S R6; rebuild P(g) | N-output: `corrective_report report`, as for the budget; byte test gated on `output/` |
| 72 | `p9_1_iql_targets.json` | corrective_report | 4 distinct (d4rl_session.code_commit, evaluation_code_commit.code_commit, git.commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s); C: P(g) (section 5.2) | c0daeb76 / c0daeb76 | P8.1, P9.1, P9.1-campaign-ready +12 | 1, 3, 5, 7, 9, 12, 18, 21 | H1.2 | 5 / 100 | S R6; rebuild P(g) | N-output: `corrective_report report`, as for the budget; byte test gated on `output/` |
| 73 | `p9_1_mixture.json` | corrective_report | 5 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:hz1x1:bc@mix_m1000_m500.code_commit, ...); main | flag False @git.dirty, runtime.git_dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s); C: P(g) (section 5.2) | c0daeb76 / c0daeb76 | P8.1, P9.1, g4_diff_stat.txt +7 | 1 | P-A27e-1, P-A27e-2, P-A27e-3, P-A27e-4, P-A27e-5s | 5 / 100 | S R6; rebuild P(g) | N-output: `corrective_report report`, as for the budget; byte test gated on `output/` |
| 74 | `p9_1_random_fresh.json` | corrective_report | 4 distinct (evaluation_code_commit.code_commit, git.commit, p9_1:grid4x4:bc_m@random_fresh.code_commit, ...); main | flag False @git.dirty | full rebuild, gated: test_corrective_report_load [output]; values/copies in CI: 1 test file(s); C: P(g) (section 5.2) | c0daeb76 / c0daeb76 | P8.1, P9.1, P9.3 +9 | 1, 5, 6, 19, 20 | H1.2, P-A27d-P3a | 5 / 100 | S R6; rebuild P(g) | N-output: `corrective_report report`, as for the budget; byte test gated on `output/` |
| 75 | `p9_2_demand_shift.json` | demand_shift | `dafa3ebc` (cells[].git_commit, git_commit) main; `bdf07ac5` (record.git_commit) main | TRUE audit.record.git_dirty is a COPY of the audit's flag; its 18,600 cells record clean | full rebuild, gated: test_demand_shift_evaluate [output]; C: P(g) (section 5.2) | b5352270 / 9364a1fc | P9.1, P9.2, P9.2-code +1 | 24, 29 | - | 5 / 100 | S R3; rebuild P(g) | N-output: `demand_shift report` reads `output/p9_2/demand_shift`; its byte test is gated on `output/` |
| 76 | `p9_2_demand_shift_audit.json` | demand_shift | `bdf07ac5` (git_commit) main | TRUE git_dirty at bdf07ac5, strict definition (untracked files count); cause not found | none found | cd8031fa / cd8031fa | P9.2, P9.2-code, P9.2-preflight | - | - | 0 / 0 | S R3 | N-local: `demand_shift audit` reads the gitignored `scenarios/draws`; no simulator |
| 77 | `p9_2_stage2_iql_t_pins.json` | unidentified (format p9.2-iql-t-pins/1.0 defined in no module) | `c58afb88` (campaign.commit, campaign.commit_full) main | none found | none found | 4396389f / 4396389f | P9.2, P9.2-preflight | - | - | 0 / 0 | S R4 R6 R8 | N-output: written by an uncommitted scratch script from `output/p9_1_runs`; no module defines its format |
| 78 | `p9_2_sumo_anchors.json` | sumo_anchor_rescore | `03b722cf` (git_commit, inputs.cell_commits[]) main | flag False @git_dirty, replica_gate.git_dirty | full rebuild, gated: test_sumo_anchor_report [other]; C: P(g) (section 5.2) | 1e7d77c0 / 1e7d77c0 | P8.1, P9.2, P9.2-code +4 | 9, 10, 14, 30, 15 | H3.1-hz1x1, H3.1-grid, H3.2-hz1x1, H3.2-grid, H3.3-hz1x1, H3.3-grid | 5 / 2 | P(g) | N-output: `sumo_anchor_rescore report`; its byte test is gated on `output/p9_2/anchors` |
| 79 | `p9_3_corpus_verify.json` | hz4x4_ladder / hz4x4_report | `5918dadc` (collected_by_git_hashes[], runs[].git_hash) main; `d96ba6b9` (git.commit) main | flag False @git.dirty | none found | a4cddb42 / a4cddb42 | P9.3, P9.3-B | - | - | 0 / 0 | P(a)  | N-corpus: `hz4x4_ladder collect verify` reads the corpus, draws, teacher checkpoints; no training |
| 80 | `p9_3_corpus_verify_fixedtime.json` | hz4x4_ladder / hz4x4_report | `0426a736` (collected_by_git_hashes[], runs[].git_hash) main; `e3ccce1b` (git.commit) main | flag False @git.dirty | none found | 30ab2f26 / 30ab2f26 | P9.3, P9.3-B, P9.3-E | - | - | 0 / 0 | P(a)  | N-corpus: `hz4x4_ladder collect verify --tiers fixedtime`; as above |
| 81 | `p9_3_corpus_verify_random_fresh.json` | hz4x4_ladder / hz4x4_report | `7b6b59a8` (collected_by_git_hashes[], runs[].git_hash) main; `c5bf6e3b` (git.commit) main | flag False @git.dirty | none found | f79ff16c / f79ff16c | P9.3, P9.3-E, P9.3-G3b | - | - | 0 / 0 | P(a)  | N-corpus: `hz4x4_ladder collect verify --tiers random_fresh`; as above |
| 82 | `p9_3_d5_definition_check.json` | hz4x4_ladder / hz4x4_report | `d7dd8c8a` (git.commit) main | flag False @git.dirty | none found | 06d2adf5 / 06d2adf5 | P9.3, P9.3-A7 | - | - | 0 / 0 | P(a)  | N-sim: `hz4x4_ladder d5-check` runs CityFlow fixed-time episodes on draws; wall-clock seconds |
| 83 | `p9_3_declaration.json` | hz4x4_ladder / hz4x4_report | `887a65de` (git.commit) main | flag False @git.dirty | none found | 86750403 / 86750403 | P9.3, P9.3-G3b | - | - | 0 / 0 | P(a)  | N-corpus: `hz4x4_ladder declare` reads the corpus; no training |
| 84 | `p9_3_engine_att_gate.json` | hz4x4_ladder / hz4x4_report | `f79ff16c` (git.commit) main | flag False @git.dirty | none found | 887a65de / 887a65de | P9.3, P9.3-G3b | - | - | 1 / 3 | P(a)  | N-output: `hz4x4_ladder gate` reads `output/p9_3/gate_work`, checkpoints |
| 85 | `p9_3_fixed_time_ruling.json` | hz4x4_ladder / hz4x4_report | `db026647` (git.commit) main | flag False @git.dirty | values/copies in CI: 1 test file(s) | 0426a736 / 0426a736 | P9.3, P9.3-B | - | - | 0 / 0 | P(a)  | N-hand: `hz4x4_ladder record-ruling --k 2` records the author's ruling; `BRIEF_48` has changed since |
| 86 | `p9_3_fixed_time_sweep.json` | hz4x4_ladder / hz4x4_report | `307e5cb7` (git.commit) main | flag False @git.dirty | values gated: 1 test file(s) | 6a336564 / 6a336564 | P9.3, P9.3-A7, P9.3-B +2 | - | - | 0 / 0 | P(a)  | N-sim: `hz4x4_ladder k-sweep` runs CityFlow fixed-time episodes on draws; wall-clock seconds |
| 87 | `p9_3_hz4x4.json` | hz4x4_ladder / hz4x4_report | `4dcbedc2` (git.commit, training_records_git.commit) main; `d3d399cb` (git.commit) main | flag False @git.dirty, training_records_git.dirty | full rebuild, gated: test_hz4x4_report [output+history]; values/copies in CI: 1 test file(s); values gated: 1 test file(s); C: S (no pinning recorded for that run, B2) | 97abd394 / 97abd394 | P8.1, P9.3, P9.3-G3b | 5, 7, 18, 23 | H1.2 | 5 / 100 | P(a)  | N-output: `hz4x4_report report`; its test, gated on `output/` and history, compares parsed JSON, not bytes |
| 88 | `p9_3_old_cells.json` | hz4x4_ladder / hz4x4_report | `d3d399cb` (git.commit) main | flag False @git.dirty | full rebuild, gated: test_hz4x4_report [history]; C: S (no pinning recorded for that run, B2) | 97abd394 / 97abd394 | P9.3 | - | - | 5 / 100 | P(a)  | N-output: `hz4x4_report old-cells`; value comparison only, gated on `output/` |
| 89 | `p9_3_preflight.json` | hz4x4_ladder / hz4x4_report | `d2f27c54` (git.commit) main | flag False @git.dirty | none found | d79cb0b0 / d79cb0b0 | P9.3, P9.3-code, P9.3-preflight | - | - | 5 / 0 | P(a)  | N-train: `hz4x4_ladder preflight` runs MAPPO training episodes for timing; wall-clock timings |
| 90 | `p9_3_teachers.json` | hz4x4_ladder / hz4x4_report | `87b0406c` (git.commit) main | flag False @git.dirty | none found | 91a3af36 / 91a3af36 | P9.3, P9.3-G3-runs, P9.3-preflight | - | - | 0 / 0 | P(a)  | N-output: `hz4x4_ladder teachers` reads `output/p9_3_runs/.../results.json` |
| 91 | `p9_4_cityflow.json` | p9_4_report / p9_4_mix50_fresh | `b5ef6571` (git_commit) main; `f2e1a5f6` (code_commit.code_commit) main | flag False @git_dirty | none found | 2a3a4497 / 2a3a4497 | P9.4 | 9 | - | 5 / 100 | P(a)  | N-output: `p9_4_mix50_fresh report` reads the `output/p9_4` CityFlow records; no rebuild test |
| 92 | `p9_4_declaration.json` | p9_4_report / p9_4_mix50_fresh | `2872dbd3` (git.commit) main; `3bfb0073` (p9.4-plan-a1) main; `fdf0e2c0` (p9.4-plan) main | flag False @git.dirty | full rebuild, gated: test_p9_4_training_review [corpus]; values gated: 1 test file(s); C: S (no packet names the test) | 512c1015 / 512c1015 | P9.4, review_A_findings, review_B_findings | - | - | 0 / 0 | P(a)  | N-corpus: `p9_4_mix50_fresh declare` reads the corpus; a copy; its test, gated on the corpus, compares parsed JSON |
| 93 | `p9_4_training.json` | p9_4_report / p9_4_mix50_fresh | `f2e1a5f6` (code.code_commit, code_commit.code_commit) main; `b5ef6571` (git_commit) main | flag False @code.code_dirty, git_dirty, ... | none found | 2a3a4497 / 2a3a4497 | P9.4 | - | - | 5 / 0 | P(a)  | N-output: `p9_4_mix50_fresh report` reads the `output/p9_4` training records |
| 94 | `p9_4_zero_shot.json` | p9_4_report / p9_4_mix50_fresh | 4 distinct (cells[].git_commit, cityflow.code_commit, git_commit, ...); main | flag False @cells[].git_dirty, git_dirty | values/copies in CI: 2 test file(s) | 2a3a4497 / 2a3a4497 | P8.1, P9.4 | 9, 11, 14, 30 | - | 5 / 100 | P(a)  | N-output: `p9_4_mix50_fresh report` reads 1,000 SUMO cells in `output/p9_4` |

## 6. Files and numbers whose provenance cannot be established from the repository

Every item below gives its reason code, the files or numbers it covers, the options, and the master's ruling of
2026-12-08 (D; for Q13, E). The options stay, as the record of what was asked. They are the brief's three:

- **(a)** commit the file or its inputs under `docs/data`;
- **(b)** an archive with a DOI. The standing ruling of 2026-08-16 keeps the GitHub–Zenodo release integration **off**
  until the P2.3 licence audit is done (`PROJECT_PLAN` P2.3), because that integration would archive the whole tagged
  tree, including 188.9 MB of `scenarios/` under MIT. The 2026-08-16 deposit (DOI `10.5281/zenodo.21968773`) is
  `PREREGISTRATION.md` alone. The dataset release with a DOI is P10.0. So (b) is not available until P2.3 and P10.0 are
  done. **Ruled (D, 2026-12-08):** an archive with a DOI comes only in the paper plan's module 12, after P2.3 and
  P10.0.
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

**Ruled (D, R1, 2026-12-08): (a).** The commit from the packet, as support; nothing is recomputed.

**R2 — a commit not in the repository.** `p4_3_rtg.json`, 1 measurement point of 10 (`8b647a40…`). Options:

- (a) keep the file and mark that point unverifiable;
- (a') re-measure the point on committed code;
- (c) drop the point.

The file is cited by no register row.

**Ruled (D, R2, 2026-12-08): (a).** The point is marked as not checkable.

**R3 — a dirty tree recorded (5 files, 6 flags).** Read each flag under its own writer's definition:

- `p8_4b_rederivation.json`: `code_dirty` and `git_dirty` are true at `3f8d0490` (the first version recorded `b1cb0886`,
  also dirty). DEFERRED 65 MJ-3 says it was "produced by an unrecorded ad-hoc invocation". The P8.4b review regenerated
  the contrasts block byte for byte, but could not verify that the 38,500 cells were rolled by the code on `main`. Cited
  by register rows 2, 3 and 13 and by G-P4.2 and G-P4.4, beside the registered verdicts. Options:
  - (a) commit the campaign's inputs and a byte-for-byte rebuild of the file from the cells;
  - (a') re-run the campaign on committed code;
  - (c) cite only the regenerated contrasts block;
  - (c') drop the beside readings from rows 2, 3 and 13.
  - **Ruled (D, R3, 2026-12-08):** step 2 first reports, read only, which numbers of the paper rest on the P8.4b
    campaign's cells, and whether the cells have a recorded check that they reproduce the committed `att_ours`
    under `==`. Until then rows 2, 3 and 13 cite only the reproduced contrast block, with a note about the tree in
    the supplement (c).
- `p4_k20_att_engine_rows.json`: `source.campaign_provenance.code_dirty` is true, inherited from P8.4b's campaign. The
  extraction is clean at `c5077213…`, but the cells record no commit. It is the reference of A26(c)'s gate (G-A26c).
  Options: as for `p8_4b_rederivation.json`.
  - **Ruled (D, R3, 2026-12-08):** record that gate G-A26c reproduced its 500 K = 20 rows under `==` in a run with
    the clean-tree guard, so its values do not depend on uncommitted code. The record:
    - P5.3c's evaluation campaign at `9c4603ca` printed "reference_gate PASSED: 500/500 ref_mappo1000_k20 chunks ==
      p4_k20_att_engine_rows.json on att_engine and att_ours" (`docs/returns/P5.3c.md`, the G5 capture), and
      `p5_3c_context_sweep.json#/reference_gate` holds `passed: true` and `n_compared: 500`;
    - `context_sweep` at `9c4603ca` refuses a dirty code tree on the cell path (section 2.1(b));
    - the P5.3c review re-derived the comparison independently: "0 differing" on `att_engine` or `att_ours`
      (`docs/reviews/P5.3c.md`, section 4, (a)).

    The file's own `code_dirty: true` stays recorded beside this.
- `p8_4a_admission_escalated.json`: `git_dirty` is true while `code_dirty` is false. By the writer's own definition this
  is a documentation-only change. Options:
  - (c) accept it under the writer's definition, which the master rules on;
  - (a) re-run on committed code.
  - **Ruled (D, R3, 2026-12-08): (c)**, as its writer defines the flag.
- `p9_2_demand_shift_audit.json`: `git_dirty` is true at `bdf07ac5` under the strict definition, which counts untracked
  files; `passed` is true. **The cause was not found in this survey.** Options:
  - (a) re-run the audit on a clean tree;
  - (c) read the flag as untracked-only, which needs evidence that has not been found.
  - **Ruled (D, R3, and I, D9, 2026-12-08):** the cause of the flag is found in step 2, read only (D9), and
    `p9_2_demand_shift.json` follows the outcome.
- `p9_2_demand_shift.json`: `audit.record.git_dirty` is true, but it is a **copy** of the audit's flag; its 18,600 cells
  record clean. Options: follow the audit's ruling. Cited by register rows 24 and 29. **Ruled (D, R3,
  2026-12-08):** it follows the audit's outcome (D9). Its gated rebuild is P(g) (section 5.2), and the file stays S R3
  until D9 is answered.

**R4 — no clean-tree evidence.** These are the 25 files whose writer had no tree check at the recorded commit (section
2.1(b)), plus `p9_2_stage2_iql_t_pins.json`. Among the files cited directly:

- `p4_gate.json` (row 13, G-P4.2);
- `p4_4_baselines.json` (rows 2–4, G-P4.4, F-A6);
- `p4_5_baselines.json` (row 4).

Options:

- (a') a byte-for-byte rebuild from committed inputs, which would be P(d);
- (a) accept the commit plus the review as support only;
- (c) narrow the row to "computed at commit X, tree state not recorded".

**Ruled (D, R4, 2026-12-08): (a).** The commit plus the review, as support. The inventory says that the P4-era files
were written before the flag existed (section 2.1(a)).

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

- (a) commit `register_check.py` as a module under `offline/` and its JSON under `docs/data/` (ruled: under
  `docs/inventory/`; D, R5, and I, D6), with a byte-for-byte test. The register would then cite repository files.
- (a') add the paper-module computations (problems 22 and 24) to that module.
- (c) cite only the `docs/data` fields named beside them in each row's Evidence column.

**Ruled (D, R5, 2026-12-08): (a) and (a').** In step 2:

- `register_check.py` goes into the repository as a module under `offline/`, and its JSON into `docs/inventory/`,
  with an ungated byte-for-byte test. The script reads only `docs/data`.
- The numbers of the register's problems 22 and 24 are added to it.
- The master consents. The Module 2 chat hears it from the master, and will cite the module in the repository.
- The results check of 2026-11-09 (tables R1–R8) and `FACTS.md`: (c). The paper track replaces those references
  with citations from the repository.

This plan records the ruling only.

The external literature numbers (DTLight's Table 1 in section 10 and row 6; problems 11, 30, 31 and 32) are not
produced by this project. Q13 asks whether 1.4 covers them. **Ruled (E, 2026-12-08): Q13 (a).** Numbers from the
literature are outside 1.4; the paper track pins their sources.

**R6 — a source that exists only under `output/`.**

- The P9.1 training code commits (all five `p9_1_*` artifacts) are read from `output/p9_1_runs/train_capture.txt`.
  `p9_2_stage2_iql_t_pins.json` reads from the same file.
- `p7_3c_finetune.json`'s clean flag sits in the run records.
- The cells behind `p8_1_context_sweep_cells.json` are in `output/p5_3c/cells`.
- P8.4b's 38,500 cells.
- Register row 17's numbers from `docs/returns/P5.1-gate2.md` (lines 140–160). The register says they are "not
  recomputed" because "it needs the corpus".

Options:

- (a) commit the capture lines, or the run records' provenance blocks, under `docs/data` (small text);
- (b) archive the run directories with a DOI, after P2.3;
- (c) narrow the row.

**Ruled (D, R6, 2026-12-08): (a).** The P9.1 commit-capture lines and the records' provenance blocks (small text) go
into `docs/inventory/` in step 2. Row 17: (c), with a note that its numbers come from the packet.

**R7 — a commit read from the working directory rather than the code root.** No list is possible from the files alone.
The generator flags every file whose writer's helper reads the process's working directory and whose run, by its packet,
started from a run worktree. Options:

- (a) record the code root's commit beside it from the packet, as support;
- (c) narrow.

**Ruled (D, R7, 2026-12-08): (a).** The code root's commit is recorded beside it, from the packet, as support.

**R8 — writer unidentified.** `att_ladder_v11.json` and `p9_2_stage2_iql_t_pins.json`. The writer of
`p0_baselines/results.json` is only inferred (the `experiments/` harness). Options:

- (a) name the writer from the packet;
- (c) mark the file "provenance by packet only".

**Ruled (D, R8, 2026-12-08): (a).** The writer is named from the packet.

**Scope note.** Only **30 of the 94 files** are cited directly by a register row or an H row. The other 64 are inputs,
declarations, audits or superseded results. Task 1.4 reaches them only through the inputs of the cited files. The
generator therefore computes that input closure from each file's `inputs`, `source` and `*_record` fields, and applies
1.4 to the closure. At `d5a489d`, 30 files are cited directly: 26 by register rows, and 4 more only by H rows (`p4_k20_att_engine_rows`, `p5_3c_train`, `p7_0_gate`, `p8_1_context_sweep_cells`). Following every reference from one `docs/data` file to another, their input closure holds **63 files**. **31 files lie outside it:** `p0_baselines/results`, `p0_baselines/summary.csv`, `p0_baselines_horizon/PROVENANCE.md`, `p0_baselines_horizon/results`, `p0_baselines_horizon/summary.csv`, `p4_3_p4_gate_effect_sizes`, `p4_6_selection_diagnostics`, `p4_7_selection_diagnostics`, `p4_dt_config`, `p4_secondary_training_draws`, `p5_2_declaration`, `p7_1_canonical_order`, `p7_1_conversion_audit`, `p7_1_metric_freeze`, `p7_1_paired_scenarios`, `p7_3a_zero_shot_stage1`, `p7_3d_cap_e`, `p8_4a_admission`, `p8_4b_rederivation_preflight`, `p9_2_demand_shift_audit`, `p9_2_stage2_iql_t_pins`, `p9_3_corpus_verify`, `p9_3_corpus_verify_fixedtime`, `p9_3_corpus_verify_random_fresh`, `p9_3_d5_definition_check`, `p9_3_fixed_time_ruling`, `p9_3_fixed_time_sweep`, `p9_3_old_cells`, `p9_3_preflight`, `p9_3_teachers`, `p9_4_training`. For those, 1.4 is vacuous unless a ruling says otherwise. The closure was computed by a name match (`closure.json`); the generator will follow declared input fields instead.

## 7. The generator and its test (design only; nothing is written in this step)

**Files.**

| file | what it is |
|---|---|
| `offline/evidence_inventory.py` | new module, stdlib only, two commands: `history` and `build` |
| `docs/inventory/evidence_inventory_declaration.json` | hand-written, reviewed: H rows, the "Not rows", R transcription, per-file declared facts |
| `docs/inventory/evidence_inventory_history.json` | written by `history` (full clone only) |
| `docs/inventory/evidence_inventory.json` | written by `build` |
| `docs/inventory/evidence_inventory.md` | rendered by `build` from the JSON |
| `tests/test_evidence_inventory.py` | ungated tests |
| `tests/test_evidence_inventory_gated.py` | gated tests, with reasons that match the CI categories |
| `offline/register_check.py`, `docs/inventory/register_check.json` and an ungated byte-for-byte test (D, R5, 2026-12-08) | the paper track's script as a module. It reads only `docs/data`; the numbers of the register's problems 22 and 24 are added to it |
| the P9.1 capture lines and the records' provenance blocks, under `docs/inventory/` (D, R6, 2026-12-08) | small text, so that the P9.1 commits no longer exist only under `output/` |
| the R1.1 command (for example `python -m offline.reproduce`) and an ungated test (H, 2026-12-08) | section 13.2 |
| `tests/conftest.py` and `tests/test_thread_pin.py` (I, D14, 2026-12-08) | section 14; step 2's first commit |
| a patch to `scripts/check_english.sh` under `docs/patches/` (I, D15, 2026-12-08) | section 14; the author applies it |

**Where the outputs live: `docs/inventory/`** (I, D6, 2026-12-08). `docs/data` keeps only experiment artifacts, and
table F needs no exclusion list. No existing test at `d5a489d` enumerates `docs/data` as a whole: a search for `glob`,
`rglob`, `iterdir` and `ls-files` over the tests found none. To be re-checked at step 2.

**Inputs.**

- **The declaration**, hand-written and reviewed. It holds:
  - every H row (`id`, `registered_in`, `standing`, `status`, the status source as artifact + JSON pointer + expected
    value, `files`, a `reason` that names its source, required for `inconclusive`, `not computed` and `withdrawn`
    (A1 and H, 2026-12-08), and any `note` (A3, A7));
  - the "Not rows" (A6, 2026-12-08), each with its source;
  - the register transcription (the version, the sha256, and per row: `label`, `h_rows`, `files`, `other_sources`);
  - the per-file declared facts that cannot be read from a file:
    - the writer, where no format constant names it;
    - the guard facts (module, commit, line);
    - the meaning of every `true` flag, with its source document;
    - each file's seed pointers;
    - each file's regeneration class and its command or test (R1.1, section 13).
  - the baselines table of task 1.3 (section 11) and the cut list of task 1.5 (section 12), as ruled (F and G,
    2026-12-08).
- **The history file**, written by `history` in a **full clone**: for each F file, its add and last commits, the
  resolution of every recorded commit (abbreviated ids resolved), and the guard checks at the recorded commits (does
  `git show <commit>:<module>` contain the declared guard line?).
- **The files themselves**: `docs/data/**`, read through `git ls-files -z docs/data`. That works in CI's shallow clone,
  because it needs the index, not history.
- **`PREREGISTRATION.md`**: its sha256, and the ids of the registered hypotheses (H1–H4) for check 8. Statuses are never
  parsed out of it.

**The output.** `docs/inventory/evidence_inventory.json` (I, D6) with:

- `format_version: "evidence-inventory/1.0"`;
- the alignment convention: rows are keyed by stable ids, never by line or order;
- the pinned inputs: the register's version and sha256, `PREREGISTRATION.md`'s sha256, the declaration's and the history
  file's sha256;
- the arrays `hypotheses`, `not_rows` (A6), `results` and `files`, and, for tasks 1.3 and 1.5, `baselines` and `cuts`.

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
   a copy check, not a recomputation, and it catches an artifact that drifts. Every "Not row" names its source in
   the registration, by section or by amendment and part (A6).
3. Every H `status` is one of the five values (A1, 2026-12-08). There is no `QUESTION` in a committed declaration.
   Every `inconclusive`, `not computed` and `withdrawn` row has a `reason` that names its source (A1; H).
4. Every F file's sha256 matches.
5. A re-scan of every F file finds exactly the commits listed for it. Every 40-hex run anywhere in a file must be listed
   or allow-listed as "not a commit", with a reason.
6. The F set equals `git ls-files docs/data`. The inventory's own files are under `docs/inventory/` (I, D6).
7. Every R row's files are F rows, and every F row is in the input closure of some R or H row or is listed as "cited by
   none".
8. **R1.2, completeness** (the gate of module 1, section 13). It checks exactly the gate's sentence, as the paper plan
   now words it: every registered hypothesis has a results file, or the status `not computed` or `withdrawn`, with a
   reason (H, 2026-12-08).
   - The registered hypotheses are read from `PREREGISTRATION.md`: their ids only (H1–H4), never a status. Each must
     have at least one H row, so a hypothesis left out of the declaration fails the test. How its rows are split, by
     clause and by scenario, follows the ruling on Q11: (a), H3 per scenario (A9, 2026-12-08).
   - A hypothesis row passes if either:
     - its `files` list is not empty, and every file in it is tracked under `docs/data`
       (`git ls-files --error-unmatch`, which needs the index only); or
     - its status is `not computed` or `withdrawn` (H, 2026-12-08), and its `reason` is not empty and names its
       source: an amendment and part, a document and section, or, where no artifact carries the verdict, rule 2 of
       section 4.1.
   - Anything else fails. H2 passes through its status, `withdrawn`, and its reason, A25(a) (H, 2026-12-08).
9. **R1.1, the regeneration column** (section 13). Every F row declares its regeneration class and its command or test
   (table F's last column). For a row that names a test, the test node exists under `tests/`. For a row that names a
   command, the module's argument parser defines that subcommand, read from its source and not run. This checks that
   the column names real commands. It runs none of them; the R1.1 command and its test do (H, 2026-12-08;
   section 13.2).
10. **Tasks 1.3 and 1.5** (sections 11 and 12). The declaration also holds the baselines table and the cut list.
    - Every baseline configuration file is tracked.
    - Every baseline's source is one of the three that task 1.3 now names: the literature, a recorded tuning budget,
      or untuned by a recorded decision (F, 2026-12-08).
    - Every cut item has its recorded reason, or the reason recorded after the fact on 2026-12-08, marked so, or
      "nothing was owed" (row 5). Row 14 is open, not a cut. Rows 2, 4 and 32 carry the mark "deviation from the
      registration" (G, 2026-12-08).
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
    - for check 3: an `inconclusive` row with an empty reason (A1);
    - for check 8: a confirmed row with its files removed, a `not computed` row with an empty reason, and a registration
      text with an added id H5, and a `withdrawn` row with an empty reason (H);
    - for check 9: a test node that does not exist;
    - for check 10: a configuration path that is not tracked, an amendment part that does not exist, a quotation
      with one character changed, a baseline whose source is none of the three (F), and a cut item with no reason
      (G).

**What is gated** (each skip states its category, as `ci_baseline.json` counts them):

| gated test | needs | category | skips added |
|---|---|---|---|
| `history` reproduces `evidence_inventory_history.json` byte for byte | full history (CI's checkout is shallow, without tags) | `shallow_checkout` | +1 |
| every declared guard line is present at its recorded commit | full history | `shallow_checkout` | +1 |
| the register transcription equals `LOGIC_M2.md` at the pinned sha256; every "Evidence" citation maps to an F row or a listed other source | `RLTRAFFIC_PAPER_DIR` | `paper_register` | +1 |
| the facts read from `output/` (the P9.1 capture lines, the few-shot `runtime.git_dirty` flags) hold | `RLTRAFFIC_OUTPUT_ROOT` | `campaign_output` | +1 |

**The skip ceiling** (I, D7, 2026-12-08). It goes from 501 to **505**:

- `shallow_checkout` 7 → 9;
- `paper_register` 3 → 4;
- `campaign_output` 127 → 128.

As every ceiling move in this project has been, it is raised in `.github/ci/ci_baseline.json` only after a CI run has
**observed** it. `.github/` is not touched in step 1. The tests the rulings add (the `register_check` test, the R1.1
command's test and the thread-pin tests) are ungated, so the +4 stands.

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

Ruling B's corrections of the register's status table (B, 2026-12-08) will be such a version. Step 2 therefore
expects the gated `paper_register` test to fail once the paper track publishes it, and then pins the new version.

The register cites the inventory as "`docs/inventory/evidence_inventory.json` (format `evidence-inventory/1.0`, sha256
…), row `<id>`". In the CI build, the register's sha256 is read from the declaration, so CI never needs `paper/`.

## 8. A PROJECT_PLAN section 6 item, and a tag (ruled: I, D8, 2026-12-08; neither is created in this commit)

**Section 6 item: yes.** Ruled (I, D8, 2026-12-08): the item is added in step 2, and `PROJECT_PLAN.md` is not edited
in this commit. CLAUDE.md section 6 makes a ticked box in the merge commit part of every task's Definition of
Done. The manual drift check (`PROJECT_PLAN` section 6) matches a packet to a box by the packet's base name. Proposal:

- an item under "Phase P10 — Paper & release", labelled `**EVIDENCE_INVENTORY**` (tasks 1.1, 1.3, 1.4 and 1.5 of the
  paper plan, the gate of module 1, and the DEFERRED 41 fix), so that `docs/returns/EVIDENCE_INVENTORY.md` matches it;
- ticked in the merge commit of step 2.

One item, not four: the addendum makes this one task with one packet. If the master wants 1.3 and 1.5 ticked on their
own, they get their own items, and the packet names each.

The drift check is not automated (DEFERRED 26). Run at `d5a489d`, it reports 26 packets without a ticked box (P5.2b …
P7.3a among them), so adding the box changes nothing in CI.

**A tag before the generator: yes.** Ruled (I, D8, 2026-12-08): the author creates `evidence-inventory-plan` on the
commit that records the rulings, after the master's check and before any generator code. This session does not create
it. The precedents (`p8.1-plan`, `p8.1-plan-a1`, `p9.4-plan`, `p9.4-plan-a1`) are annotated tags, created by the author,
whose message carries the plan's sha256 and states what did not yet exist.

Here a tag cannot show blindness, because the survey already shows which files lack provenance. It can still fix the
rules:

- the status mapping;
- the proof/support split;
- the gap codes;
- the generator's checks.

As proposed: no tag on the drafts, which had open questions, and one tag, `evidence-inventory-plan`, on this revision.
Its message carries the plan's sha256, which the packet gives for this commit.

## 9. Decisions for the author and the master (all ruled, 2026-12-08)

Each decision keeps its question, as the record of what was asked, and ends with its ruling.

- **D1 (master): the questions Q1–Q12 (section 4.3).** Q1–Q9 decide the status of 12 rows. Q10–Q12 decide scope,
  granularity and one note. Until each is ruled, its row cannot take a status, and step 2 cannot build.
  **Ruled (A, 2026-12-08):** a fifth status, `inconclusive` (A1); Q1 (a) (A2); Q2 (a) (A3); Q3 (a) (A4); Q4
  `inconclusive` (A5); Q5, Q6 and Q9: no H row, listed under "Not rows" (A6); Q7 `inconclusive`, with a note at
  E-A26e-mappo1000 (A7); Q8 `inconclusive` (A8); Q10, Q11 and Q12 (a), with no new amendment (A9). Table H has 30
  rows (section 4.2).
- **D2 (master): the disagreements D1–D7 with the register (section 4.4).** For each, either the inventory's value
  stands and the paper track revises its cell, or the register's wording is kept beside the inventory's status. None
  is resolved here. **Ruled (B, 2026-12-08):** the inventory's values stand; the paper track corrects the register's
  status table, not its claim rows (section 4.4).
- **D3 (master): proof or support.**
  - A gated byte-for-byte rebuild (T-regress) whose last local run is recorded in a packet with its output tail: is it
    proof (P) or support (S)?
  - Is P(d) on HEAD's code (as `test_p8_1_recompute.py` does) enough for 1.4, or must the rebuild run at the recorded
    commit?

  **Ruled (C, 2026-12-08):** P(d) on HEAD's code is enough. A gated byte-for-byte rebuild is P(g), proof, if a
  committed packet records the test's node, the commit, the date, the thread pinning and the result line; otherwise
  it is S. P(g) is counted apart from P(d). CI runs #599 and #600 support P(d). Sections 2.2 and 5.2.
- **D4 (author, then master): section 6's items, one by one.** For each R1–R8 item, choose (a), (b) or (c). (b) stays
  closed until P2.3 and P10.0. The heaviest items:
  - R5: `register_check.py` and its JSON, cited by 24 rows (21 cite the script, 3 only its JSON: section 6, R5);
  - R3: `p8_4b_rederivation.json`, behind rows 2, 3 and 13;
  - R6: the P9.1 commits read from `output/`.

  **Ruled (D, 2026-12-08):** R1 (a); R2 (a); R3 per file; R4 (a); R5 (a) and (a'); R6 (a), and row 17 (c); R7 and R8
  (a). An archive with a DOI comes only in module 12, after P2.3 and P10.0 (section 6).
- **D5 (master): Q13.** Do the external literature numbers (DTLight's, and problems 11, 30, 31 and 32) fall under 1.4?
  - (a) no, they are citations;
  - (b) yes, each needs its source pinned (a DOI and the page).

  **Ruled (E, 2026-12-08): (a).** Outside 1.4; the paper track pins their sources.
- **D6 (author): where the outputs live.**
  - (a) `docs/data/`, as the brief suggests: three new files there, excluded from table F by name;
  - (b) `docs/inventory/`, so that `docs/data` keeps only experiment artifacts.

  **Ruled (I, 2026-12-08): (b),** `docs/inventory/`.
- **D7 (author): the skip ceiling.** +4 (501 → 505) in the three named categories, raised only after a CI run observes
  it, under the author's written authorisation (`.github/` is outside this task). **Ruled (I, 2026-12-08):** +4
  (501 → 505), only after a CI run observes it.
- **D8 (author): the section 6 item and the tag (section 8).** **Ruled (I, 2026-12-08):** the item, yes, added in step
  2; the tag `evidence-inventory-plan`, created by the author on this commit, after the master's check and before any
  generator code.
- **D9 (author): the dirty audit.** Investigate `p9_2_demand_shift_audit.json`'s `git_dirty: true` at `bdf07ac5`
  (cause not found) before its R3 option is chosen. **Ruled (I, 2026-12-08):** in step 2, read only.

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

  **Ruled (F, 2026-12-08; the author's decision):** the DT was not tuned. DT, BC, both %BC arms, both IQL arms, MAPPO
  and MaxPressure: (c) untuned by a recorded decision, plus (a) a literature source where the values match (the
  paper track checks); no new tuning (b). Fixed-time: the recorded budget for k. Section 11.
- **D11 (author, then master): Q15, task 1.5 (section 12.4).** For each item whose reason is not recorded, and for the
  two with neither a run record nor a cut record (rows 8 and 9), one of the options:
  - (a) record a reason now, dated;
  - (b) run the item before submission;
  - (c) for CQL, section 7's "optional" is the record;
  - (d) keep the row as "reason not recorded".

  **Ruled (G, 2026-12-08; the author's decision):** section 12.4.
- **D12 (master): Q16, H2 under R1.2 (section 13.1).**
  - (a) the check accepts `withdrawn` with its reason, as it accepts `not computed`;
  - (b) H2 becomes `not computed`, with A25(a) as its reason;
  - (c) H2's row names `p9_2_demand_shift.json`, which says of itself that it is not H2.

  **Ruled (H, 2026-12-08): (a).**
- **D13 (master, then author): R1.1 (section 13.2).**
  - Q17: which files are "the summary result files".
  - Which of options (a)–(e), alone or combined, step 2 builds:
    - (a) needs no new data;
    - (b) changes writers;
    - (c) commits records;
    - (d) stays closed until P2.3 and P10.0;
    - (e) narrows the list, through Q17.

  **Ruled (H, 2026-12-08; R1.1 is the author's):** Q17 (d): the summary result files are
  `p8_1_final_statistic.json` and `register_check`'s output, after R5. Step 2 builds (a) and (e); (b) and (c) not now;
  (d) in module 12 (section 13.2).
- **D14 (author): DEFERRED 41 (section 14).**
  - `setdefault`, which keeps an explicit value, or overwrite, so that no run can be unpinned.
  - Whether the step-2 brief allows editing DEFERRED 41's row in the fix commit.

  **Ruled (I, 2026-12-08):** `setdefault`. The fix is recorded in DEFERRED 41's row in the same commit, step 2's first.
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

  **Ruled (I, 2026-12-08): (b).** A patch to `scripts/check_english.sh` under `docs/patches/`: the guard sets
  `LC_ALL=C.UTF-8` itself, and exits with an error when `grep` reports one. The author applies the patch. It is step
  2's work.

## 10. The survey scripts (scratchpad, not committed)

All are in `/tmp/claude-1000/s/495875670845/scratchpad/`. All are read only, and all ran on 2026-12-06: at `d5a489d`,
except `recount_fixes.py`, which ran at `7465012` for the corrections in the header. The addendum's work ran on
2026-12-07 at `140884d`, and the rulings' work on 2026-12-08 at `3285c43`. The code at both is `d5a489d`'s: every commit
after `d5a489d` on this branch touches only this plan and the packet.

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
| `edit_lib.py`, `rulings_edit_1.py` to `rulings_edit_8.py`, and short inline calls of `edit_lib` | the plan | the rulings' edits (2026-12-08). Each edit names its old text, which must occur exactly once, or nothing is written. Table F's and the cut list's cells are edited by column, each old cell checked first; a comparison then showed that no other row of table F changed, not even in whitespace |
| `count_h.py` | `count_h.out` | table H by status, after ruling A (section 4.2) |
| `pg_survey.py` | `pg_survey.out` | ruling C: for each of the 20 gated rebuild nodes, every committed file under `docs/returns/` that names the test, with the pinning, result lines, commits and dates near each mention. The contexts were then read by hand, and each run's commit was checked to hold the file's bytes at `d5a489d` (the blob ids compared; section 5.2) |
| `count_classes.py` | `count_classes.out` | table F by class after ruling C, and the 20 gated rebuilds by their class (section 5.2) |
| `count_cuts.py` | `count_cuts.out` | the cut list after ruling G (section 12.4) |
| `reflow.py` | the plan | re-wraps at 120 columns the paragraphs that the rulings' edits made longer; it refuses unless each paragraph keeps its words |
| `quote_checks_rulings.py` | `quote_checks_s4_before.out`, `quote_checks_other_before.out`, `quote_checks_rulings_final.out` | every double-quoted string of the plan outside code spans, searched in the tracked text files at `d5a489d`, the decoded strings of `docs/data`'s JSON files and `LOGIC_M2.md`. It found the twelve corrections of the header |
| inline | (stdout) | the GitHub API's records of CI runs #599 and #600: event, status, conclusion, head commit, date and steps (section 13.2). Their logs could not be read from this session |
| inline | (stdout) | the listing of `RLTRAFFIC_PAPER_DIR`, and the sha256 of its three files (section 0) |

A test survey by a read-only subagent (its report kept with the session's tool results, not in the repository) mapped every test that reads a `docs/data` file, and recorded whether it rebuilds
the file byte for byte or checks values, and its gate. Its result is folded into section 5.4's recompute column.

## 11. Task 1.3: fair baselines (ruled: F, 2026-12-08; the author's decision)

Done when the configuration of every learner and every controller comes from the literature, from a recorded tuning
budget, or is untuned by a recorded decision, and its configuration file is in the repository. That is the paper
plan's task 1.3 as F words it (2026-12-08); the draft read "from the literature or from a recorded tuning budget".
Each row below gives the configuration, its commits at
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

**The source of each method's values, as ruled (F, 2026-12-08; the author's decision).** Task 1.3 now names three
sources: the literature (Q14 (a)), a recorded tuning budget, and untuned by a recorded decision (Q14 (c)). No new tuning
is done (Q14 (b)).

| method | source, as ruled | the recorded decision and its document | literature to check under (a); the paper track checks |
|---|---|---|---|
| DT | untuned (c) | "nothing is swept" (`docs/plans/p4.md` sections 3.1–3.2); `docs/returns/P4.4.md` section 4.3; the paper track's FACTS F102, cited as the master's citation (section 0) | the published DT Gym configuration, which `docs/plans/p4.md` section 3.1 cites for the architecture keys; the optimisation keys are to be compared with it |
| BC | untuned (c) | "the DT's values, unchanged" (`docs/plans/p4.4.md` section 3.1); `docs/returns/P4.4.md` section 4.3 | as the DT |
| %BC, global | untuned (c) | as BC; the 10 % fraction is registered (`PREREGISTRATION.md` section 7) | the IQL paper's "10%BC" comparator, for the fraction |
| %BC, per intersection | untuned (c) | as BC; the arm is declared in BRIEF_27, Amendment C of 2026-08-18 | as the global arm |
| IQL, registered | untuned (c), at the published values | "IQL ships with the published values above, unswept" (`docs/plans/p4.4.md` sections 3.4 and 3.5) | published IQL (D4RL), which `docs/plans/p4.4.md` cites for τ, β, γ, Polyak, the clip and the reward normalisation |
| IQL without target dropout | untuned (c) | as IQL; only the flag differs (A27(c)) | as IQL |
| MAPPO | untuned (c) | "is satisfied by not tuning at all" (`docs/briefs/RUNSPEC_01_p2.1_mappo.md` sections 4 and 8); BRIEF_48 ("No MAPPO hyper-parameter search") | the MAPPO paper's configuration |
| MaxPressure | untuned (c): it has no parameters | "reported as untuned because there is nothing to tune" (`PROJECT_PLAN` section 8, the Decisions Log row of 2026-08-08) | its original paper, for the algorithm |
| fixed-time | a recorded tuning budget, for k only | `docs/data/fixed_time_sweep/README.md`, "Protocol"; `docs/plans/p9.3.md` section 4.3; BRIEF_48, Amendment C | none needed for k. The green splits stay untuned (DEFERRED 15) |

Fixed-time's deviation from section 6.2 of the registration (k tuned on every scenario), and the k of every use (4 in
the SUMO anchor, 6 in the demand shift), go to the supplement's deviations table and to Methods. Methods also gives
BRIEF_11 section 8.3(b)'s refused IQL sweep, with its reason (section 11.2).

### 11.2 Disagreements between sources (the first resolved by F, 2026-12-08)

- **Was the DT tuned?**
  - `p4_dt_config.json` says "tuned on hangzhou_1x1 #1 only and applied unchanged to every later scenario".
  - `docs/plans/p4.md` says "Nothing here was chosen by looking at a result, and nothing is swept."
  - `docs/returns/P4.4.md` section 4.3 says "None of the three was tuned. All three are reported as untuned", and adds
    that the DT was not tuned either.
  - **Resolved (F, 2026-12-08; the author's decision): the DT was not tuned.** The file's `role` field repeats the
    registration's section 6.2 rule (tune on hangzhou_1x1 only, then freeze), and its values were taken from the
    published configuration: `docs/plans/p4.md` sections 3.1–3.2, the P4.4 packet section 4.3, and the paper track's
    FACTS F102. `FACTS.md` is not under `RLTRAFFIC_PAPER_DIR` (section 0), so F102 is cited as the master's citation.
    The file does not change.
- **Fixed-time against section 6 of the registration.**
  - Section 6.2 says "Hyperparameters are tuned on the validation scenario only, then frozen", but k is tuned per
    scenario. The ruling is "fixed-time gets the tuning budget D5 requires" (Decisions Log).
  - Section 6.3 says "Baselines receive the same tuning budget as our method". Fixed-time had a sweep; every learner,
    the DT included, had none.
  - **Ruled (F, 2026-12-08):** the deviation from section 6.2 (k tuned on every scenario) goes to the supplement's
    deviations table and to Methods. F does not name section 6.3's half; the packet lists it for the master.
- **The k that fixed-time runs at.**
  - The SUMO fixed-time anchor ran at `--fixed-time-k 4` (A27(f)).
  - A27(h)'s demand shift uses k = 6, "NOT re-tuned".
  - `offline/collect.py`'s default is 4.
  - **Ruled (F, 2026-12-08):** the k of every use (4 in the SUMO anchor, 6 in the demand shift) goes to the deviations
    table and to Methods.
- **IQL's authorised sweep.** BRIEF_11 section 8.3(b) authorised "A bounded sweep over **τ and β only**, ≤6 configs". P4.4
  refused it analytically, and later tasks inherited the refusal. **Ruled (F, 2026-12-08):** Methods gives the refused
  sweep with its reason. No new tuning (b).

### 11.3 Sources not recorded (Q14, ruled: F, 2026-12-08)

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

**Ruled (F, 2026-12-08; the author's decision): (c), plus (a) where the values match. No new tuning (b).**

- DT, BC, both %BC arms, both IQL arms, MAPPO and MaxPressure are untuned, each with its recorded decision and its
  document (section 11.1's ruled table), plus a literature source where the values match. The paper track checks the
  match.
- Fixed-time: the recorded budget for k.
- Task 1.3 is reworded as (c) proposed (section 11's opening).

Two rows of the table above are not named by F, and the packet lists them for the master: fixed-time's green splits
(untuned, a declared limitation, DEFERRED 15), and the shared environment settings, which are not a method.

## 12. Task 1.5: the cut list (ruled: G, 2026-12-08; the author's decision)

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
- **Reasons.** The recorded reason is quoted. Where none was recorded, the row now carries the reason the author
  recorded on 2026-12-08, marked **recorded after the fact** (G, 2026-12-08; its words are in section 12.4).
- **Limitations.** The one-sentence limitation for each item is the paper track's to write, and none is written here.

States: *withdrawn*, *cut*, *narrowed*, *replaced*, *deferred* (not cancelled), *declined*, *not run*, and *not found*
(no run record and no cut record). Under G (2026-12-08), a row given the author's reason is also *recorded as cut*, and
row 14 is *open*: it is not a cut. The mark **deviation from the registration** sends a row to the supplement's
deviations table, not only to the limitations (rows 2, 4 and 32).

### 12.1 Registered items (`PREREGISTRATION.md`, the body and its amendments)

| # | item | source | recorded reason | state | `docs/data` file |
|---|---|---|---|---|---|
| 1 | H2: C2's registered 2×2 shift test, with its mechanism ablations (P6.1–P6.3) | section 2 (H2); section 4 (C2); A25(a); `PROJECT_PLAN` section 10, the cut order of 2026-08-14, cut 1; the author's ruling of 2026-09-28 (Decisions Log) | "C2's 2×2 is weeks of new tooling and training" (A25(a)); "C2's 2×2 (P6.1–P6.3) and P7.4 are OUT OF THIS PAPER" (2026-09-28) | withdrawn from the confirmatory set; P6 cut | none (`p9_2_demand_shift.json` says it is not H2) |
| 2 | the domain-randomised MAPPO arm, and its draw-cycling trainer | section 4 (C2); section 7; A25(a); DEFERRED 5 | "the domain-randomised MAPPO arm and the 2×2 campaign (P6.1–P6.3) were not built" (A25(a)); "Serves C2's 2×2, which is October." (DEFERRED 5) | not run; **deviation from the registration** (G): section 7 registers it as "non-negotiable" | none |
| 3 | P7.4, the interface control | section 10; A25(b); `PROJECT_PLAN` section 6, P7.4; the ruling of 2026-09-28 | section 10's second trigger "is UNDECIDED, because only P7.4 could decide it" (A25(b)) | not run | none |
| 4 | the IPPO and DQN online baselines, which section 7 registers as "non-negotiable" | section 7; `PROJECT_PLAN` section 6, P5.2; BRIEF_27; DEFERRED 6, 7 and 8 | on grid4x4: "IPPO and DQN have never been trained on" (BRIEF_27); DEFERRED 6: "Nice-to-have for September"; 7 and 8: "Journal version"; elsewhere **recorded after the fact** (G): the author's reason of 2026-12-08 | not run; struck from P5.2; recorded as cut (G); **deviation from the registration** (G) | none |
| 5 | CQL, which section 7 registers as optional | section 7 | **nothing was owed** (G; Q15 (c)): section 7 registers it as optional; `docs/plans/p4.4.md` lists it out of scope ("spatial mixing (P5.1) · CQL") | not run; nothing owed (G) | none |
| 6 | the ε-noised MAPPO and DQN(CNN) source policies | section 4 (C1) | **recorded after the fact** (G): the author's reason of 2026-12-08 | not run (the corpus tiers are random, fixed-time, MaxPressure and MAPPO 60, 200, 500 and 1000); recorded as cut (G) | none |
| 7 | a "converged" MAPPO checkpoint | section 4 (C1); A3; DEFERRED 14 | "the criterion failed at B=1000 and the label buys nothing C1 needs" (DEFERRED 14) | declined (2026-08-06) | none |
| 8 | the C1 learners on cologne3, a headline scenario of section 4 | section 4 | no run record, and no cut record until **recorded after the fact** (G): the author's reason of 2026-12-08. P5.2 left it out (row 35); P7.0 set it aside under DEFERRED 23 (`p7_0_gate.json#/deferred_23`) | not run; recorded as cut (G) | none. Six files mention cologne3; the only results on it are the source policies' ATT ladder (`att_ladder_v11.json`: random, fixed-time, MaxPressure and the four MAPPO tiers) |
| 9 | H1's confirmatory test: Spearman ρ per headline scenario | section 2 (H1); A25(e) lists H1 among "the families that are tested (H1, H3, H4)" | no run record, and no cut record until **recorded after the fact** (G): the author's reason of 2026-12-08 | not run; recorded as cut (G) (table H: H1.1 `not computed`; Q12 (a), A9) | none (`spearman` occurs only in the P4.6 selection diagnostics) |
| 10 | the PressLight-reward robustness appendix | section 3.3 | **recorded after the fact** (G): the author's reason of 2026-12-08 | not run; recorded as cut (G) | none |
| 11 | the reward safety latch (P2.3), "registered as a reversal rule" | section 3.3; `PROJECT_PLAN` section 6, P2.3 (unticked) | **recorded after the fact** (G): the author's reason of 2026-12-08 | not run; recorded as cut (G) | none |
| 12 | a CO₂ proxy "where the backend supplies one" | section 3.2 | **recorded after the fact** (G): the author's reason of 2026-12-08 | not run ("co2" and "emission" appear nowhere in `docs/data` or `offline/`); recorded as cut (G) | none |
| 13 | section 3.1's co-reported counts, and its > 5 % validity condition | section 3.1; A4; A5 | "Contract C8 makes that impossible for any cell involving a MAPPO checkpoint" (A4); "A4 mistook a control outcome for a population size" (A5) | replaced by `vehicle_count` (A4); the condition withdrawn (A5) | none |
| 14 | the licence audit before the public release claim, and P2.3's dataset-stats notebook | section 11.7; `PROJECT_PLAN` section 6, P2.3 (unticked) and P10.0 | **not a cut** (G): the public release of the data needs it (the paper plan's module 12, P10.0); the GitHub–Zenodo release integration "stays OFF until it is done" (P2.3) | **open** (G) | none |
| 15 | P2.4, the corpus linter, beyond DEFERRED 59 and 60 | section 5; `PROJECT_PLAN` section 10, the re-cut of 2026-08-30, cut 1 | "The rest is infrastructure, not a result." | cut | none |
| 16 | the exposure control on hz1x1, and the matched-exposure `bc_top10` there | A27(b); DEFERRED 115 | "it is not re-run here, and the paper states it" (A27(b)); "Not run in A27 (scope; the author's ruling matched the grid only)." (DEFERRED 115) | not run | none |
| 17 | the mixture pair `mappo1000 + mappo200`, and the R2 overlap mixture | A27(e); DEFERRED 46 | "repeats Q1's tautology at every proportion" (A27(e)) | replaced by the tier `mix_m1000_m500` | `p9_1_mixture.json` |
| 18 | changing `departLane` | A27(f); DEFERRED 116 | "it is not changed, and it is named as a limitation" (A27(f)); "changing it would be a configuration change under A15 and is refused for this round" (DEFERRED 116) | not run | none |
| 19 | `iql_t` at 100,000 steps, a fifth arm | A27(g) | "(a fifth arm would be a new design, not A8(b)'s)" | not run (A8(b)'s four arms ran) | `p9_1_budget.json` |
| 20 | for the demand shift: a probe arm, and a fixed-time re-tune | A27(h) | "no probe arm"; "NOT re-tuned — stated" | narrowed | `p9_2_demand_shift.json` |
| 21 | the spatial DT on hz4x4 | A27(i) | "(already out)"; the reason: **recorded after the fact** (G): the author's reason of 2026-12-08 | cut | none (`p9_3_hz4x4.json` has no spatial arm) |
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
| 32 | Rule L's comparator source read | A11; `PROJECT_PLAN` section 10 lists it as "NEVER CUT" | **recorded after the fact** (G): the author's reason of 2026-12-08; "the comparator source read of Rule L has not begun" (A11) | not run; recorded as cut (G); **deviation from the registration** (G): `PROJECT_PLAN` lists it as "NEVER CUT" | none |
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
| 45 | P4.5's size-matched 20-stream arm | `docs/returns/P4.5.md` | only "is not in this task's fence"; the reason: **recorded after the fact** (G): the author's reason of 2026-12-08 | not run; recorded as cut (G) | none |
| 46 | P7.3b's `random` arm re-roll | `docs/returns/P7.3b.md` | "re-rolled; ρ's denominator is fixed-time and MaxPressure" | not run | `p7_3b_anchor.json` |

### 12.3 Cuts that did not fire, and cuts reversed

None of these is a gap, but each explains a record that names a cut.

- **A27(a)'s cut order (4 → 7 → 6)** was not applied: "No point is cut; A27(a)'s cut order (4 → 7 → 6) is not
  applied." (`A27_DEVIATIONS`).
- **The cut order of 2026-08-14** (`PROJECT_PLAN` section 10):
  - Cut 3 (P7.0) did not fire: "CUT 3 of the 2026-08-14 sequencing ruling does NOT fire" (section 6), and P7.0 ran.
  - For cut 2 (P5.2's breadth) there is no record that it fired, and none that it did not. P5.2's four tier
    declarations exist. G does not name this cut, and the packet lists it for the master.
- **The re-cut of 2026-08-30, cut 3 (P5.3c)** was cut and then run, under A25(c) and A26 (`p5_3c_context_sweep.json`).
  The order became "a priority order rather than a countdown".
- **Point 8 (hz4x4)** was dropped at the hard stop and then restored: "point 8 (hz4x4) is NOT dropped"
  (`A27_DEVIATIONS` D7, D8). P9.3 ran and merged (`p9_3_hz4x4.json`).

### 12.4 Items whose reason was not recorded (Q15, ruled: G, 2026-12-08)

As drafted: rows 4 (outside grid4x4), 5, 6, 10, 11, 12, 14, 21, 32 and 45 had no recorded reason. Rows 8 and 9 had no
run record and no cut record. Cut 2 of 2026-08-14 has no record either way.

**Q15: what is done with them?** Options:

- (a) the author records a reason now, dated, and the item is recorded as cut;
- (b) the item is run before submission;
- (c) for row 5 (CQL), section 7's "optional" is the record: nothing was owed, and the row says so;
- (d) the row stays in the list as "reason not recorded".

Rows 4 and 9 concern a registered baseline and a registered hypothesis, and table H already marks H1.1 as `not
computed` (Q12 (a); A9, 2026-12-08).

**Ruled (G, 2026-12-08; the author's decision).**

- Rows 4 (outside grid4x4), 6, 8, 9, 10, 11, 12, 21, 32 and 45 get the reason the author recorded on 2026-12-08: "Not
  run within the scope and time of the first paper; reason recorded after the fact, 2026-12-08." The inventory marks it
  as recorded after the fact. This plan reads the ruling as Q15's option (a), so each of these rows is recorded as cut.
- Row 5 (CQL): (c). Section 7 says "optional", so nothing was owed.
- Row 14 (P2.3's licence audit) is not a cut. It stays open, because the public release of the data needs it (the paper
  plan's module 12, P10.0).
- What the registration calls "non-negotiable" (row 2, the domain-randomised MAPPO; row 4, IPPO and DQN) and what
  `PROJECT_PLAN` calls "NEVER CUT" (row 32) go to the supplement's deviations table as deviations from the registration,
  not only to the limitations.
- G does not name cut 2 of 2026-08-14 (section 12.3), which has no record either way. The packet lists it for the
  master.

**The counts after G** (`count_cuts.py`, section 10):

- 46 items: 33 registered (section 12.1) and 13 planned (section 12.2).
- 45 are cuts or items not carried out; 1 (row 14) is open.
- By reason: 34 recorded at the time, 10 recorded after the fact on 2026-12-08, 1 with nothing owed (row 5) and 1 open
  (row 14).
- 3 rows go to the deviations table: 2, 4 and 32.

## 13. The gate of module 1: R1.2 (completeness) and R1.1 (reproduction)

### 13.1 R1.2, completeness

The gate said: "every registered hypothesis has a results file, or the status 'not computed' with a reason." The paper
plan's R1.2 now reads (H, 2026-12-08): a results file, or the status "not computed" or "withdrawn", with a reason. The
inventory's test checks exactly that sentence: section 7, check 8, with its positive controls in check 11.

On table H as ruled (section 4.2; A and H, 2026-12-08), the check gives:

| H row | status | results files | R1.2 |
|---|---|---|---|
| H1.1 | not computed | none | passes: its reason is rule 2 of section 4.1, no artifact carries the test (Q12 (a); A9) |
| H1.2 | not computed (A2) | four files, descriptive | passes, through its files, and through its status and reason (A2) |
| H2 | withdrawn | none | passes, through its status and its reason, A25(a) (H, 2026-12-08). As drafted, it failed the sentence as then worded (Q16) |
| H3.1, H3.2, H3.3 (hz1x1 and grid) | confirmed, refuted, not computed (A3, A4) | every row has a file | passes |
| H4 | refuted | three files | passes |

**Q16: H2 under R1.2.** H2 has no results file, and its registered fate is `withdrawn`: by A25(a), "H2 is WITHDRAWN FROM
THIS PAPER'S CONFIRMATORY SET", and its rows are "RETAINED AS THE SPECIFICATION of the test that was not run". The only
file that the register cites beside H2 (row 29) is `p9_2_demand_shift.json`, and that file says of itself: "It is NOT H2
— H2 is a registered 2×2 with shift-augmented training that stays not tested under A25(a)". Options:

- (a) the check's second branch accepts `withdrawn` with its reason as it accepts `not computed`. A withdrawn hypothesis
  was, by its own amendment, not run.
- (b) H2's status becomes `not computed`, with A25(a) as its reason. This changes the value that section 4.1's rule copies
  from A25(a), so it is listed only for completeness.
- (c) H2's row names `p9_2_demand_shift.json` as its results file. The file itself says it is not H2.

**Ruled (H, 2026-12-08): (a).** The check accepts `withdrawn` with its reason as it accepts `not computed`. The paper
plan's R1.2 now reads: a results file, or the status "not computed" or "withdrawn", with a reason.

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
    committed file's `provenance` block before it compares. CI runs #599 (46488944336, at `1c0b260`) and #600
    (47681144243, at `d5a489d`) ran it, and both are green (C, 2026-12-08). This plan read both runs' records through
    the GitHub API on 2026-12-08. Their logs could not be read from this session, so that they ran this test rests on
    the master's statement, and on the test being ungated and present at both commits. The draft said that no recorded
    CI run had executed it: no committed document names either run, and the last green run recorded in the repository,
    46256749850, ran at `10702e8`, before `932ffb5` added the test.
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

**How one command could cover the rest** (the options as drafted; ruled: H, 2026-12-08, after Q17).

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
  2026-08-16 until the P2.3 licence audit (`PROJECT_PLAN` P2.3 and P10.0). Ruled (D and H, 2026-12-08): in the paper
  plan's module 12, after P2.3 and P10.0.
- **(e) Narrow the gate's file list.** Name "the summary result files" (Q17), and state for each file outside the
  command's reach why, by its class, as the inventory already does.

These combine: (a) is possible today, and (b) and (c) or (d) widen it. A fresh clone has full history, so the command
could also run the history checks that CI's shallow checkout skips.

**Q17: which files are "the summary result files"?**

- (a) the 30 cited directly by the register or an H row;
- (b) the 63 files of their input closure;
- (c) every `docs/data` file except the declarations, rulings and READMEs;
- (d) a list the paper track names.

**Ruled (H, 2026-12-08; R1.1 is the author's decision): (d).** "The summary result files" are the files the paper takes
numbers from: `p8_1_final_statistic.json`, and `register_check`'s output after R5
(`docs/inventory/register_check.json`).

- Step 2 builds (a) and (e). One command regenerates those files from committed records, and the three that regenerate
  today (`p5_2_declaration`, `p7_1_canonical_order` and `p7_1_paired_scenarios`), without rewriting
  `p7_1_conversion_audit`. It lists every other file with its class.
- (b) and (c): not now. (d): in module 12.

The command therefore writes five files, four under `docs/data` and one under `docs/inventory`, and the reviewer's
`git diff --exit-code` covers both directories. Its test is designed to run ungated in CI (section 7).

## 14. DEFERRED 41: the thread pin goes into step 2 (the author's decision of 2026-12-06; I, 2026-12-08)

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
  **Ruled (I, D14, 2026-12-08): `setdefault`.** D14 had offered overwriting instead.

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
41's row in the same commit (I, D14, 2026-12-08). The new tests must pass the hygiene guard, run as CI runs it.

**Until then the interim rule stands.** Every run sets `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Every run of the
English gate also sets `LC_ALL=C.UTF-8`. The master found on 2026-12-06 that under the C locale the guard reports no
finding and the gate refuses. This session reproduced it: under `LC_ALL=C`, 0 findings and `ci_gate.py` exit 1; under
`LC_ALL=C.UTF-8`, 4 findings against a baseline of 4, exit 0. Neither `ci.yml` nor the guard sets a locale.

The cause is in the guard's own output under `LC_ALL=C`. The guard matches Polish letters with `grep -P` and explicit
code points (`\x{0104}` and others, `scripts/check_english.sh`). Outside a UTF-8 locale, `grep -P` refuses every code
point above 255. All 1,277 lines of that run's output are the same error: "character code point value in \x{} or
\o{} is too large". So every search failed, and the guard found nothing. Its own exit status does not show this: under
`LC_ALL=C` the guard exits 0. Only `ci_gate.py`'s refusal of zero findings catches it, and only on the whole tree (D15).

**Ruled (I, D15, 2026-12-08): (b).** A patch to `scripts/check_english.sh`, under `docs/patches/`: the guard sets
`LC_ALL=C.UTF-8` itself, and exits with an error when `grep` reports one. The author applies the patch. It is step 2's
work, done as CLAUDE.md section 1 says for that file: an entry in `docs/patches/README.md`, and `git apply --check`.

## 15. Revisions after the tag (dated; the tagged text above is not rewritten)

The plan was tagged `evidence-inventory-plan` on `a7bf4fb` (plan sha256 `85dc3531…`). Every change after the tag is
recorded here, dated, and the sections above keep their tagged text. Where a section above and this section disagree,
this section is the later ruling.

### 15.1 2026-12-08 and 2026-12-09: rulings R3 and D9, and the re-roll of the rest of the campaign

**Source.** The paper master's verdict of 2026-12-08 on step 2's A and B, with its rulings R3 and D9. Then the
master's rulings of 2026-12-09 on the session's stop report of 2026-12-08 (findings F1–F3). Both were relayed by the
author. They are quoted in full in the packet (`docs/returns/EVIDENCE_INVENTORY.md`, section "Step 2, phase 1"),
together with the correction of fact to B.1, findings F1–F3 and the survey of the directories the runner wrote. The
rulings' operative parts, quoted:

> RULING R3: (r1) with (r3) added.
> 1. Classes unchanged (r1): a file's class is about the moment of its own writing (plan section 2.2). (r2) is
> rejected: it would carry the measurement's gap into every copy's class. Instead the inventory gives every file and
> every register row the field "rests on creation-clock values of the P8.4b cells: yes or no", with the route. [...]
> 3. Register rows: ruling D's (c) for rows 2, 3 and 13 stands, and the tree note covers every row that rests on the
> cells. In C, each of the nine unresolved rows (9, 10, 14, 15, 18, 19, 22, 23, 30) gets yes or no by tracing the
> fields its numbers come from; no row is left without an answer. No route is not "no": row 28 cites no file, but its
> numbers come from rows 1–4, 12, 16 and 27 (its Evidence column), so it rests on the cells. Rows 8, 11, 24 and 29:
> no, with the reasons of your report. Trace also the dt@random rows of p5_3b_nortg.json.

> RULING D9.
> 1. p9_2_demand_shift_audit.json: reading (c), as p8_4a_admission_escalated.json. [...] The file stays S: a true
> flag is never evidence.
> 2. p9_2_demand_shift.json: its 18,600 cells record clean code and its flag is a copy of the audit's, so the R3 gap
> closes: S → P(g). Classes: P(d) 1, P(g) 2, P(a) 35, P(a+b) 1, S 39, N 16 (94 files).
> 3. An extra check, in the author's same session as (r3): the demand-shift audit re-run at bdf07ac5, in a fresh
> worktree outside the sandbox, with git status --porcelain printed before the start, compared field by field with
> the committed file. Only git_dirty and the absolute paths files/*/config may differ. If anything else differs, D9
> returns to the master and p9_2_demand_shift.json goes back to S.

> - Decision 2, no sample. The run re-rolls the rest of the campaign: every cell of
> /home/filip/rltraffic/output/p8_4b_rederivation/ except the 18,200 that P9.1 re-rolled, that is 20,300 cells (the
> 19,795 never re-rolled, G-A26c's 500, compared then on two fields only, and the preflight's 5). After it, every one of
> the 38,500 campaign cells has a re-roll on committed code, compared on every field. The sample rule (b) and its seed
> are dropped.
> - Decision 3, the R3 field, reading (i): a number read from a P9.1 re-roll gets "no", and its route records the
> equality under == with the campaign cell; a number read from the campaign cells or from files built from them (the
> grid through P5.2c's loader, p8_4b_rederivation.json) gets "yes", and after the run its route also names the
> re-roll: the run, its commit and the equality under ==. The measurement is described once: how many cells were
> re-rolled and in which run (P9.1: 18,200; this run: 20,300).
> - Decisions 4 and 5: (k1) is accepted; nothing beyond the P8.4b campaign is added. p5_2b/rederivation is out: it
> has its own commit with the driver's guard and measured another policy.
> - Unchanged: R3.1 (classes unchanged, (r2) rejected) and R3.3 (the rows); ruling D9, with the audit re-run in the
> author's same session; ruling D's (c) for rows 2, 3 and 13; the nine rows and row 28. Task 1.4 is done only after
> the run, at zero differences. If any value differs, the run finishes its list, compare prints every difference,
> nothing is changed, and the step waits for the paper master.

**The measurement's evidence, as ruled on 2026-12-09.** R3.1 asks the inventory to describe it once. The master's
text, verbatim:

> No commit was recorded; att_ours reproduced in every cell under ==. 18,705 cells were re-rolled on committed code,
> with the commit recorded at the time, and every one was equal under ==: 18,200 by P9.1 at c58afb8, on every field
> except seconds and seconds_rollout (its driver refused changes to tracked files, a HEAD that is not the commit, a
> branch and a module loaded from outside the tree; it did not check untracked files); 500 by gate G-A26c at 9c4603ca,
> on att_engine and att_ours (context_sweep refuses a dirty code tree on the cell path); 5 by P5.2b's preflight at
> a71a72cf (preflight.json records dirty: false). The other 19,795 were not re-rolled, both arms of the thesis number
> among them.

**What changes in the sections above:**
- **Classes (section 5.2).** `p9_2_demand_shift.json` moves from S to P(g) (D9.2). The counts become
  P(d) 1, P(g) 2, P(a) 35, P(a+b) 1, S 39 and N 16, for 94 files. `p9_2_demand_shift_audit.json` stays S, with reading
  (c) (D9.1). No other class changes; (r2) is rejected.
- **A new field on every file and every register row (R3.1, decision 3).** "Rests on creation-clock values of the
  P8.4b cells: yes or no", with the route. A number read from a P9.1 re-roll gets "no", and its route records the
  equality with the campaign cell under `==`. A number read from the campaign cells, or from a file built from them,
  gets "yes". After the run, its route also names the re-roll: the run, its commit and the equality under `==`.
- **The register rows (R3.3).** Ruling D's (c) stands for rows 2, 3 and 13, and the tree note covers every row that
  rests on the cells. In part C, rows 9, 10, 14, 15, 18, 19, 22, 23 and 30 each get yes or no by tracing the fields
  their numbers come from. Row 28 is yes. Rows 8, 11, 24 and 29 are no. The `dt@random` rows of `p5_3b_nortg.json`
  are traced too.
- **Task 1.4 and the gate of module 1 (sections 7 and 13).** Task 1.4 is done only after the re-roll, at zero
  differences. A difference stops the step for the paper master, and nothing is changed.
- **D9's extra check.** The audit is re-run at `bdf07ac5` in the author's session, and the new file is compared with
  the committed one field by field. Only `git_dirty` and `files/*/config` may differ.
- **The order of step 2.**
  - Phase 1, five commits: the rulings into the packet and this section; the re-roll's tests, red against a
    signature-only skeleton; the module, green; the declaration, under `docs/inventory/` only; the declaration's
    consistency test and the author's commands.
  - Then the author's run of the re-roll and the audit's re-run.
  - Then phase 2: compare, the record and the gated tests.
  - Then parts C–H of the brief of 2026-12-08, with "the sample" read as "the list" and the R3 field as decision 3
    rules.

### 15.2 2026-12-09: part C built, and where it differs from the sections above

**Source.** The brief of 2026-12-09 (phase 2), part C, with the master's additions of 2026-12-08 and the rulings R3 and
D9 applied to the re-roll's result. Part C writes `offline/evidence_inventory.py`, the declaration, the history file, the
inventory's JSON and Markdown under `docs/inventory/`, and the two test files. Where the brief and the sections above
differ, the brief is followed; where neither says, section 7 is followed. Everything below is the session's own reading,
for the master to correct.

**How the declaration was made.** Section 7 calls it hand-written and reviewed. It was assembled by a script in the
session's scratchpad (`step2/phase2/build_declaration.py`, with `extra_blocks.py` and `decl_h.py`) from this plan's own
tables at the tag (table H of section 4.2, table R of 5.3, table F of 5.4, the census of 5.2, the baselines of 11.1, the
cut list of 12.1–12.3) and from the read-only survey behind table F (made at `d5a489d`, whose `docs/data` is
byte-identical to this commit's). The rulings of 2026-12-08 and 2026-12-09 were applied on top, then the result was
reviewed. Every structured fact in it is re-checked against the repository by `tests/test_evidence_inventory.py`.

**Where it differs from the sections above.**

1. **Commit resolution (section 1.3).** "`main` (an ancestor of `origin/main`)" became "`ancestor` (an ancestor of HEAD
   when `history` ran)". CI has no `origin/main`, and a resolution against `main` would change the history file every
   time `main` moved. All 86 commits the files record are ancestors; `8b647a40…` is absent, as R2 says.
2. **Packets and reviews per file (section 1.3).** They are frozen in the declaration from the survey at `d5a489d`.
   `build` does not search `docs/returns/` or `docs/reviews/`, because a later packet that names a file would otherwise
   change the inventory's bytes. A declaration revision refreshes them.
3. **Reading (section 7, check 10).** The tracked set comes from the index; bytes come from the working tree, which in
   CI is the checkout of the commit under test. A cited document must be tracked. A quotation is matched with every run
   of white space folded to one space, because Markdown wraps a quotation across lines: the author's reason of
   2026-12-08 is wrapped in section 12.4 of this plan.
4. **Commit pointers (section 1.3).** A pointer writes `*` for every list index, so one pointer stands for every element
   of a list. Each pointer carries its role. A 40-hex run inside a longer string, or in a text file, has no pointer and
   the role `in text`.
5. **`commit_disagreement` (section 1.3)** is set when a file records more than one distinct commit in the roles run
   time and write time. 23 files carry it. All are kept with their pointers. The five `p9_1_*` files are such a case
   by design: their stages ran at `140149e`, `cb61ee7` and `c58afb8`.
6. **Inputs' digests (section 1.3).** The column records where each input's current sha256 sits in the file: 151 of the
   209 links carry it. A recorded digest that differs from the current one cannot be told by a rule from an unrelated
   digest beside the input's name (a probe found four such pairs, all checkpoint digests), so no "differs" flag is
   computed.
7. **Table R (section 5.3).**
   - Row 28's Evidence column also names "Review of 2026-10-03, §4.1, §4.5(a), §4.5(d)". Table R missed it, because its
     pattern was case-sensitive. No document of the repository holds a review of that date with those sections:
     `docs/reviews/P8.2-G1.md` is dated 2026-10-03, but its section 4 is a reviewer's findings on P8.2's latency
     harness, with no 4.1 and no 4.5 (checked on 2026-12-09). The register's list of sources names "the reviews of
     2026-10-03 and 2026-10-28". The inventory lists the review as another source, not in the repository and not
     ruled: **Q-C1 for the master.**
   - Rows 28, 29 and 30 cite other register rows: 28 cites rows 1–4, 8, 12, 16 and 27; 29 cites row 24; 30 cites
     row 9. The provenance column now inherits: a row is "in the repository" only if every row it cites is. Two rows
     of 31 are in the repository: 8 and 27. Without the inheritance, row 28, which cites no file, would read "in the
     repository" with nothing behind it.
   - Ruling R3.3 names rows 1–4, 12, 16 and 27 for row 28. Its Evidence column also names row 8, which is "no". Row
     28's answer, yes, does not change. Its route names all eight rows and says that the ruling's text omits row 8.
8. **"Section 11.7" (cut 14).** It is item 7 of the registration's section 11, a numbered list, not a heading. The anchor
   check accepts a numbered item of a section.
9. **A check beyond checks 1–10.** Every true dirty flag in a file has a declared meaning at the same pointer, and every
   declared meaning still holds (`check_flags`, with its positive controls). The six flags of R3 are the only ones.
10. **Check 9** accepts a subcommand or option when the module's source holds it as a quoted string. Most parsers write
    `add_parser("name"`, and some name their subcommands in a tuple.
11. **R7 (section 6).** A file is flagged when its writer is one of the 21 modules that call
    `offline.dt_gate.runtime_provenance`, which reads HEAD and the dirty flag in the process's working directory: 39
    files. The per-file check that section 6 describes (did the run, by its packet, start from a run worktree?) is
    **not done** in part C. Classes do not change.
12. **The R3 field's routes** name their re-roll, as decision 3 of 2026-12-09 asks: every "yes" carries the re-roll of
    2026-12-09 at `8cf7af6` (code `5db95e1`) and P9.1's at `c58afb8`, with the equality under `==`; every "no" whose
    route reads a P9.1 re-roll carries that re-roll's equality with the campaign cell.

13. **Addition 1 (ruling C)** is recorded as text in the declaration's `rulings`, and a test reads it there. The classes
    it decides are those of section 5.2 as ruled.
14. **Addition 6 (CI #599).** The regeneration entry of `p8_1_final_statistic.json` no longer says that no recorded CI
    run has executed its recompute test. It cites run #599's two `junit.xml`, by path and sha256 in the declaration's
    `ci_records`, and a gated test reads them; run #600 stays support.

**The tests.** `tests/test_evidence_inventory.py` holds 42 ungated tests: checks 1–10, each with its positive controls
(check 11), the flags and row-citation checks above, and the rulings by a second route. The four gated tests are in
`tests/test_evidence_inventory_gated.py`.

**Counts, by a second route in the test.** Classes P(d) 1, P(g) 2, P(a) 35, P(a+b) 1, S 39 and N 16 (94 files);
statuses 13 confirmed, 5 refuted, 6 inconclusive, 1 withdrawn and 5 not computed (30 H rows), with 8 Not rows; the cut
list's 46 items, 34 recorded at the time, 10 after the fact, 1 nothing owed and 1 open; 17 register rows and 11 files
rest on creation-clock values of the P8.4b cells.

**The skip count.** Part C adds four gated tests, as section 7 says: `shallow_checkout` +2, `paper_register` +1 and
`campaign_output` +1.

### 15.3 2026-12-09: part D, `register_check` in the repository (R5)

1. **The module.** `offline/register_check.py` ports the paper track's `register_check.py` (sha256
   `e42e93d457ef3961dbf382657030fc32a7506a1381aaee7a54c14fe9a999a2b1`, read through `RLTRAFFIC_PAPER_DIR`). It keeps
   that script's arithmetic and its order. The flat script became one function, `build`, and its `assert` statements
   became refusals that `python -O` cannot remove. It reads only tracked files under `docs/data`: 15 of them, each
   pinned by its sha256 in the output.
2. **The output.** `docs/inventory/register_check.json`, format `register-check/1.0`, written by
   `python -m offline.register_check` and rebuilt byte for byte by an ungated test. It holds the paper track's 37 keys
   in their order, then the two added keys, and records no commit and no time.
3. **The comparison.** Each of the 37 keys equals the paper track's `register_check.json` (sha256
   `4738222a96347194cc56135807489a6155d70b2130dda01154224654b822b6c5`) value for value, with the same key order and
   the same types. A gated test (`paper_register`) repeats the comparison wherever the paper track is present.
4. **Problems 22 and 24**, computed from `docs/data` only, reproduce to their printed digits:
   - problem 22, both p-values side by side: 3.9559116088995575e-18 over 100 draws and 8.459913539251515e-18 over 98;
   - problem 24: +0.45 [−0.88, +1.78] s for `mappo1000` and +4.29 [+0.29, +8.29] s for `mix50`.
5. **The inventory.** The three other sources part D brings in (`register_check.py`, `register_check.json` and
   "paper-module computation") are in the repository, each with the tracked files that hold it. A new ungated check,
   `check_other_sources`, holds that claim, and the `check` command runs it. Gap R5's state: (a) and (a') landed; the
   results check's tables R1–R8 and `FACTS.md` stay (c), for the paper track to replace.
6. **What moves.** Before part D, two of the 31 register rows were in the repository: 8 and 27. After it there are
   five: 8, 11, 25, 27 and 31. Rows 11, 25 and 31 had no gap but R5: row 11 cited the script and the paper module's
   computation (problem 24), row 25 the script, and row 31, the thesis number's row, the JSON. Rows 9 and 10 carry
   problem 22's p-values but also cite the results check's table R7, so they stay outside under R5 (c). Row 28 stays
   outside through rows 1–4, 12 and 16 and through the review of 2026-10-03 (Q-C1). No class moves: no file under
   `docs/data` changed.
7. **R1.1 (section 13.2).** `register_check`'s output, one of ruling H's two summary files, now exists in the
   repository. Part E's command regenerates it.
8. **The skip count.** Part D adds one gated test, in `paper_register` (+1).

### 15.4 2026-12-12: part E, the R1.1 command (section 13.2; ruling H)

1. **The command.** `python -m offline.reproduce`, run in a clone's root, rewrites five files in place from committed
   records, without training and without a simulator. After it, `git diff --exit-code` is clean. The five files:
   - `docs/data/p8_1_final_statistic.json`, by `offline.final_statistic.build_artifact` with the plan's seeds and
     replicate count, its recorded `provenance` block re-injected, as `tests/test_p8_1_recompute.py` does;
   - `docs/inventory/register_check.json`, by `offline.register_check` (part D, which therefore came first);
   - `docs/data/p5_2_declaration.json`, by `offline.tier_sweep declare-campaign`, run into a scratch directory;
   - `docs/data/p7_1_canonical_order.json` and `docs/data/p7_1_paired_scenarios.json`, by `offline.backend_alignment
     tables`, run into a scratch directory.
2. **What it never rewrites.** `docs/data/p7_1_conversion_audit.json`: the `tables` command writes it too, and in a
   fresh clone it would lose its grid4x4 pair, because the RESCO candidates are gitignored. That copy stays in the
   scratch directory and is discarded.
3. **The listing.** The command then lists the other 90 tracked files under `docs/data`, each with its regeneration
   class from the inventory. It refuses (exit 2, nothing written) when a tracked file has no class there, because the
   listing it owes would be incomplete. `--out-root DIR` writes the five files under `DIR` instead and leaves the
   tree alone; the ungated test `tests/test_reproduce.py` runs it that way and compares the bytes.
4. **The regeneration classes move** (section 13.2's table at the tag: Y-CI 1, Y-cmd 3). Y-CI means an ungated test
   rebuilds the file byte for byte from committed files; Y-cmd means a command does and no test runs it. The R1.1
   test now runs the command for `p5_2_declaration`, `p7_1_canonical_order` and `p7_1_paired_scenarios`, so they are
   Y-CI: Y-CI 4, Y-cmd 0. Each regeneration entry of the four files names the command and the test, and the
   conversion audit's entry says that the command never rewrites it. No provenance class moves.
5. **The thread pin.** The command's two subprocesses inherit the environment, with `OMP_NUM_THREADS` and
   `MKL_NUM_THREADS` set to 1 where unset (`DEFERRED` 41).
6. **As ruled (H, 2026-12-08).** Options (a) and (e) of the section's list are built: the command, and its listing of
   every file outside its reach with that file's class. Options (b) and (c) are not built now, and (d) waits for
   module 12.

### 15.5 2026-12-12: part F, R6's small text under `docs/inventory/`

1. **What R6 (a) brings in.** Ruling D, R6 (a), 2026-12-08: "the P9.1 commit-capture lines and the records'
   provenance blocks (small text) go into docs/inventory/". Section 6 lists five R6 sources. Part F copies three of
   them into `docs/inventory/r6_output_records.json`, format `r6-output-records/1.0`, written by
   `python -m offline.r6_output_records` from `output/`, which it reads only:
   - **the P9.1 commit-capture lines:** every "token consumed; stage …" line of the five capture files that the five
     `p9_1_*` artifacts and `p9_2_stage2_iql_t_pins.json` cite (14 lines). With them go each file's sha256, size and
     line count, and the 87 citations that point into them.
   - **the run records' provenance blocks:** the `provenance` block of each of `p7_3c_finetune.json`'s 30 checkpoints,
     with the checkpoint's sha256.
   - **the context-sweep cells:** the code commit and dirty flag of each of the 2,500 cells behind
     `p8_1_context_sweep_cells.json`, as a tally, with the sha256 of the sorted per-cell lines. 2,500 copied blocks
     would not be small text, and the artifact already pins each cell file by its sha256 (`chunk_sha256`).

   The other two are settled elsewhere: P8.4b's cells by the re-rolls (`p84b_measurement`), and row 17 by ruling (c).
2. **Its rules.** The record takes them from the declaration's `output_facts`, which part C's gated
   `check_output_facts` already applies to `output/`. Nothing is stated twice.
3. **The checks.**
   - Ungated, against the committed files alone:
     - every citation resolves to a recorded line, which names the stage, the run tree and the commit that its
       artifact records;
     - every checkpoint's sha256 and commit are its run's, with a clean flag;
     - the cells are the artifact's 2,500, each with a commit the artifact names and a clean flag.
   - The command itself, with its reading of `output/` replaced by the committed record: it writes the record, and
     `--check` compares the bytes.
   - Gated (`campaign_output`): the record is rebuilt from `output/` byte for byte, and each copied text is re-read by
     a second route.
   - The declaration's gap R6 names the record (`record`). A new ungated check, `check_gap_records`, which the `check`
     command runs, reports a gap whose record is not a tracked file.
4. **Gap R6 lands; the classes do not move, and that differs from section 2.2.** Section 2.2 says that a gap holds a
   file at S "until its ruled action lands in step 2; the generator then derives the class again". The master's
   addition (1) of 2026-12-08 says the same. Part F does not derive the classes again:
   - the brief of 2026-12-09 states the classes (P(d) 1, P(g) 2, P(a) 35, P(a+b) 1, S 39, N 16);
   - part C's packet said that part F would raise the question rather than move a class.

   The question for the master, with options only:
   - (i) keep the classes as the brief states them, with gap R6 recorded as landed;
   - (ii) derive them again under section 2.2:
     - the five `p9_1_*` files ("S R6; rebuild P(g)" at the tag) take P(g), which gives P(g) 7 and S 34;
     - `p7_3c_finetune.json` ("S R6") takes P(a) or stays at S, for the master: its clean flags are now in the
       repository, but in the record rather than in the file itself;
     - `p9_2_stage2_iql_t_pins.json` stays at S under R4 and R8;
     - rows 5 and 22, whose only gap is R6, join the five rows in the repository (8, 11, 25, 27 and 31), whichever
       class `p7_3c_finetune.json` takes. This was computed with the generator's own `_provenance` on a changed copy
       of the declaration.
5. **What moves.** No class and no register row. The inventory's rebuild changes only the declaration's sha256 and
   gap R6. Rows that cite the seven R6 files keep gap R6 until the master rules on item 4.
6. **The skip count.** Part F adds one gated test, in `campaign_output` (+1).
7. **After the shutdown of 2026-12-12.** The declaration builder of parts C to E was lost with `/tmp`. Part F changes
   the declaration with a new script that loads it, changes gap R6's `record` and `state`, and writes it back with the
   serialisation the builder used. Before the change, that serialisation was checked to reproduce the committed
   declaration byte for byte.

### 15.6 2026-12-12: part G, the English guard's locale (D15), as a patch

1. **The patch.** `docs/patches/check_english_locale.patch`, derived against `scripts/check_english.sh` at `9edfc33`,
   with its entry in `docs/patches/README.md`. The guard sets `LC_ALL=C.UTF-8` itself, and it keeps grep's exit status
   instead of masking it with `|| true`.
2. **"Exits with an error" is exit 2** (section 14's ruling names no code). The guard uses 0 for clean and 1 for
   findings, and `ci_gate.py guard-gate` refuses any other exit, so in CI a guard that cannot search fails the gate.
3. **Tested on a scratch copy**, as the brief asks: under `LC_ALL=C` a file with Polish text is reported, and under
   C.UTF-8 the whole tree gives 4 findings against the baseline of 4. The packet's part G gives all seven cases.
4. **The author applies it.** Until then, section 14's interim rule stands for every run of the English gate.

### 15.7 2026-12-12: part H, the `PROJECT_PLAN` section 6 item

1. **The item** is section 8's proposal: `EVIDENCE_INVENTORY` under Phase P10, unticked, one item for the whole task.
2. **The version line** names the branch: "3.53-evidence-inventory (branch `task/evidence-inventory` only; `main`
   stays at 3.53)", as P9.4's branch-only edit did (`8764eb1`). The merge commit sets `main`'s next version and ticks
   the box.
3. **One Decisions-Log row**, as each of the four edits since 3.51 added one.

### 15.8 2026-12-13: the paper master's corrections before the merge

The paper master accepted step 2 on 2026-12-13 and ruled on its open points (points 3–14). This round carries out
points 3, 4, 5, 7, 8, 10, 11 and 12, in four commits: a, `a1f124d` (the generator's per-file R7 record, with its
tests); b, `fbf8547` (the R7 records); c, `5afa76b` (part F's classes); and d (the texts, `DEFERRED` 104, the
packet and this revision). The rest is not this round's:
- point 6: the `paper_register` sentence in `ci_baseline.json` stays;
- point 9: accepted, and nothing changes;
- point 13: `docs/returns/P8.4b.md` stays unchanged;
- point 14: Dependabot waits for task 1.6;
- the `PROJECT_PLAN` box is ticked at the merge.

1. **R7, file by file (point 8).** It replaces revision 15.2's point 11, which flagged 39 files and left the per-file
   check undone; the master accepted 15.2's other thirteen readings. Section 2.2's P(a) needs a clean flag written by
   a helper "reading the code root rather than a different working directory". R7 asks, for each file whose class it
   can lower, whether the run started from a worktree other than the process's working directory.
   - **The ten** are the eight P(a) files, `p5_3c_train.json` (P(a+b)) and `p7_3c_finetune.json` (point 3). Each
     carries a record in the declaration's `r7.files`: the run, the process's working directory and the code root,
     and the lines (`path:line`) that show where the run started. A run from another worktree also records the code
     root's commit from the packet (R7 (a)) and the record made at the time. A line is cited in one of three ways:
     in the working tree (`head`); at the commit it was read at (`commit`, read by `history` into `r7_lines`); or
     under `output/` with the file's sha256 (`output`, read by the gated `campaign_output` check).
   - **The other 29** are S or N, which R7 cannot lower; each reads "not checked: class S or N".
   - **Four started from another worktree.** Each has the code root's commit and a clean flag, written at the time by
     a helper that reads the code root:
     - `p8_4a_admission`: `admission_probe.code_provenance`, at `cf569af`;
     - `p5_2b_iql_correction`: `compute_latency._git_provenance`, at `4e849fa`;
     - `p5_3c_context_sweep`: `context_sweep._code_provenance`, at `9c4603c`;
     - `p7_3c_finetune`: `few_shot._code_commit` and `_code_tree_dirty`, at `4211955`; the thirty checkpoints' records
       are in `docs/inventory/r6_output_records.json`.

     Each keeps P(a); `p7_3c_finetune` takes it.
   - **Six ran in the tree they imported from:** `p8_4b_g0_reference`, `p5_3c_train`, `p5_3b_decomposition`,
     `p7_3b_anchor_training`, `p5_3b_nortg` and `p5_2_spatial_footprint`. Each keeps its class, no longer provisional.
   - **R7 changes no class,** on the session's reading of three files whose answer rests on less than a printed
     command. Each record's basis says so in its first word:
     - `p5_2_spatial_footprint` and `p5_3b_nortg` are INFERRED. No command line or capture of the run survives. The
       packet says the file was generated from a clean tree at the recorded commit, and the run's own record gives
       the working directory's HEAD as that commit. Both commits are task-branch commits that were never `main`'s tip
       (`git rev-list --first-parent main`).
     - `p7_3b_anchor_training` is SETTLED BY RECORDS UNDER `output/`, which the review names: the launcher and the
       capture. The launcher changes into the worktree it puts on `PYTHONPATH`.

     If the master reads an INFERRED answer as not settled, that file goes to S. The merge rule (item 8) then sends
     the report to the paper master before the merge.
2. **The generator (commit a).** `r7_record_problems` holds each record against the repository. `check_r7` requires a
   record for every candidate and for no other file, and requires the history to record exactly the lines the records
   cite at commits. Both run in `check`. `r7_output_problems` runs inside the gated `check_output_facts`, so no gated
   test is added. The inventory carries each file's record, the counts and a Markdown section.
3. **Part F's classes (point 3: option (ii) of revision 15.5, item 4).** Gap R6 landed in part F, so the classes are
   derived again under section 2.2:
   - the five `p9_1_*` files ("S R6; rebuild P(g)" at the tag) take P(g), the gated rebuild their `ruling_c` names;
   - `p7_3c_finetune.json` takes P(a), on point 8's check, which it passes;
   - `p9_2_stage2_iql_t_pins.json` stays at S under R4 and R8;
   - classes: P(d) 1, P(g) 7, P(a) 36, P(a+b) 1, S 33, N 16 (94 files); before: P(d) 1, P(g) 2, P(a) 35, P(a+b) 1,
     S 39, N 16;
   - the register rows in the repository: 5, 8, 11, 22, 25, 27 and 31 (7); before: 8, 11, 25, 27 and 31. No file,
     other source or row carries R6 any more; gap R6 keeps its list of the seven files, as gap R3 kept
     `p9_2_demand_shift.json` after D9.
4. **The texts (points 4, 5 and 10; commit d).**
   - **Q-C1.** The "Review of 2026-10-03" that row 28 cites is the paper track's "reviewer 2" review, written by a
     Claude session (`claude/recenzja_reviewer2_rltraffic_2026-10-03.md` in the paper project, sections 4.x).
     - It does not come into the repository, as FACTS.md does not (R5 (c)).
     - The inventory records it as a source of the paper track outside the repository, and as an AI review, not an
       independent one.
     - Row 28 claims nothing, so nothing is blocked.
   - **The `assembled` text.** The declaration's `assembled` text now names the lost scripts (`build_declaration.py`,
     with `extra_blocks.py` and `decl_h.py`). It says that "reviewed" means checked by an AI session, the implementing
     Claude Code session, not by a person.
     - From 2026-12-13 the declaration is changed only by a committed script or by a manual edit, each with the tests
       passing.
     - Every change of this round was a manual edit.
   - **Row 28's route:** "the ruling's text of 2026-12-08, repeated on 2026-12-09, names all of them but row 8".
5. **`DEFERRED` 104 (point 7):** a fifth occurrence in the row's Item cell, where its occurrences are recorded; the
   other columns are unchanged.
6. **The packet (points 11 and 12).**
   - Every "Human verification performed" point states only what the author did himself, with the masters' checks in
     a separate sentence marked "(an AI chat)".
   - The five scratchpad files point 12 names, with their sha256, are recorded. The sandbox refused to create
     `output/ci_runs/evidence_inventory/` ("Read-only file system"), so the packet gives the author's `mkdir`, `cp` and
     `sha256sum` commands in place of the copies.
   - The lost scripts are named, and so are the other scratchpad scripts that wrote committed content.
7. **The skip count.** No gated test is added, so the ceiling stays 511, and CI's counts change only by this round's
   34 ungated tests.
8. **The merge rule (the paper master's, 2026-12-13):** the experiments master merges without another report to the
   paper master only when all of these hold: R7 changes no class; no gated test is added (the ceiling stays 511); CI is
   green at the tip; the author's own check gives five identical files and "0 problems". If R7 changes a class, the
   report goes to the paper master before the merge.

### 15.9 2026-12-13: after the merge, register row 15's resampled interval, H4's note and gate R1

The author fast-forwarded `main` from `d5a489d` to `3b4af76` on 2026-12-13. The paper master, accepting the merge, set
a follow-up on this branch, as P8.1's follow-up (`d5a489d`) worked on its own branch after its merge. Three commits:
a, `ece867a` (the key, its tests and the regenerated `register_check.json`); b, `22a8001` (H4's note and the rebuilt
inventory); and c (the packet, `PROJECT_PLAN` and this revision).

1. **Register row 15's gap closure, resampled (point 1; commit a).** `offline/register_check.py` gains a third added
   key, `register_row_15_gap_closure_resampled`, beside problems 22 and 24 (revision 15.3). It is A24's closure
   fraction on grid4x4 at k = 100, with the five seeds and the 100 draws resampled as P8.1 resamples them, through
   `offline/final_statistic.py`'s own functions: 10,000 replicates, seed 20261128 and P8.1's check seed 20261129.
   - Both arms are resampled in P8.1's seed group of the zero-shot arm, `p7_3d:mappo1000_dt_nomix_h4/b_mean_k100`,
     because each seed's fine-tuned model starts from that seed's zero-shot model.
   - G is held at clause 3's registered value in every replicate.
   - The key copies A24(d)'s registered point, interval and verdict unchanged, and is labelled exploratory, added
     after the results (2026-12-13).
   - The interval is [0.306, 0.867] with 20261128 and [0.301, 0.866] with 20261129. The primary rounds to
     [0.31, 0.87], so the brief's stop condition did not fire.
   - The paper track's 37 keys stay value for value, and the format version stays `register-check/1.0`.
2. **H4's note (point 2; commit b).** The declaration's H4 record gains a note: the artifact's key and the
   registration say "confirmatory", while the paper calls this test a "registered test" (the paper track's labels; its
   R2 gate note of 2026-12-13); `docs/data` is frozen, so the artifact keeps its key. It is a manual edit, with the
   tests passing (revision 15.8, item 4), and the `assembled` text names it among the manual edits. The inventory is
   rebuilt with the committed generator, and no class, status or R3 answer changes.
3. **Gate R1 is not closed on `main` (the paper master's correction of 2026-12-13).** `main` carries the gate's tools:
   R1.1's command (section 13.2; revision 15.4) and table H, which check 8 holds against R1.2. A reviewer passes the
   gate: a fresh session that runs R1.1 and checks R1.2. The author's check at `ced9e17` stays the record of human
   verification. `PROJECT_PLAN`'s ticked item gains one clause that says so.
4. **The skip count.** No gated test is added: the ceiling stays 511, and CI's counts change only by commit a's five
   ungated tests.
5. **The merge rule for this follow-up (the paper master's, 2026-12-13):**
   - green CI at the new tip;
   - no new gated test;
   - the author's own check at the new tip, giving five identical files and "0 problems";
   - `main` fast-forwarded by the author;
   - a report after the merge.

   Had the interval not rounded to [0.31, 0.87], the report would have gone to the paper master before the merge.

### 15.10 2026-12-14: round R1.2, table H accounts for the whole registration; `REPRODUCIBILITY.md` and `ARCHITECTURE.md`

Gate R1 was run on 2026-12-13 by two fresh sessions at `3b4af76`. R1.1 passed in both, and R1.2 failed in both,
because table H did not cover every item of the registration. The paper master set round R1.2 on this branch. It
accepted the round's brief on 2026-12-14 and answered phase 1's questions the same day; the author gave the reason
for cut 47. Four commits:
- a, `c043901`: the code changes and their tests;
- c, `77bf57b`: the declaration's new rows, the rebuilt inventory and the pins;
- d, `1bdcf05`: the two documents and their test;
- e: the packet, this revision and `PROJECT_PLAN`.

There is no b: no status needed a record from `output/`.

1. **Table H accounts for the registration** (section 4, extended; ruling A5 applied to stop rules). Table H gains 52
   rows:
   - part A, 7 rows:
     - H3 on kn-hz, qc-yn and sb-sx, not computed, cut 47;
     - H3 on cologne1 and cologne3, withdrawn through A15(f), cut 28;
     - DataLight's hypothesis, not computed, "no registered test";
     - A22(d)'s second part, refuted;
   - part B, 30 registered gates and stop rules;
   - part C, 7 items whose reason stood only on the cut list;
   - part D, 8 rows, from the sweep and the answers.

   The Not rows gain 16. A stop rule's row states the condition under which the work goes on: confirmed means it held
   and did not stop the work; refuted means it fired, and the reason says what happened then.

   The counts: H rows 82 (46 confirmed, 10 refuted, 6 inconclusive, 6 withdrawn, 14 not computed), Not rows 24, cuts
   47. No class changes, and every existing row keeps its id, status and reason. The three H3 rows on hz1x1 gain the
   pair's name in their notes.
2. **Cut 47** (section 11's cut list; ruling G's after-the-fact rule): H3 on the three hz1x1 pairs, with the author's
   reason, recorded after the fact on 2026-12-14. It has a new reason kind, "recorded after the fact (2026-12-14)".
3. **The generator** (sections 7 and 13.1).
   - Two new kinds of status source: a quotation from a tracked file, and a pointer into a tracked JSON file under
     `docs/inventory/`.
   - A `cuts` field on H rows and Not rows, checked against the cut list.
   - The Markdown shows the record each status comes from, and each row's cuts.
   - Check 8 (R1.2) now covers every H row, not only H1–H4 (Q-code). A row passes by a tracked `docs/data` file, a
     quoted tracked record or a `docs/inventory` record, or as not computed or withdrawn with a reason.

   Every existing check keeps its behaviour on the existing rows.
4. **`REPRODUCIBILITY.md` and `ARCHITECTURE.md`** (the round's part E; section 13.2's R1.1). They stand at the
   repository root, for an outside reader, each kept in step by an ungated test (`tests/test_outside_reader_docs.py`).
   The fresh session's R1.1 follows `REPRODUCIBILITY.md`.
5. **The coverage map** (Q-D7) is in the packet's section "Round R1.2 (2026-12-14)", subsection "The coverage map
   (round R1.2)".
6. **The skip count.** No gated test is added or changed. The ceiling stays 511, and CI's counts change only by the
   45 new ungated tests: expected, 5,067 collected, 4,556 passed and 511 skipped.
7. **The merge rule for this round** (the paper master's, 2026-12-13):
   - green CI at the tip;
   - no new gated test;
   - the author's own check at the tip, giving five identical files and "0 problems";
   - the report goes to the paper master before the merge, and the author fast-forwards `main` only after the
     master's answer;
   - after the merge, a fresh session runs gate R1 again.

### 15.11 2026-12-15: round R1.2b, the rows gate R1.2 found missing, and two sweeps of the registration

Gate R1 was run again on 2026-12-15 at `f645905`, by three reviewers. R1.1 passed. R1.2 failed: checks that the
registration names, and that briefs and plans define, stood nowhere in table H, and two sentences that state an
expectation stood nowhere at all. The paper master set round R1.2b on this branch. The round swept the registration
twice, read only, and stopped; the paper master answered its six questions the same day. Two commits:
- b, `9907d01`: the declaration's new rows, Not rows and notes, the rebuilt inventory and the pins;
- c: the packet, this revision and `PROJECT_PLAN`.

There is no a: `offline/evidence_inventory.py` did not need to change.

1. **Table H gains 7 rows** (section 4, as 15.10 extended it):
   - `G-A26.1b-reroll`, A26.1(b)'s fenced re-roll of fifteen reference cells: confirmed;
   - `G-A26a-raise`, P4's one pre-declared raise (A26(a)): refuted, because the plateau criterion did not hold at 20,000
     steps and the raise was taken;
   - `G-A10-T1`, the ground truth of the primary metric (A10): refuted, with ruling (a) of 2026-08-28 as its
     consequence (A11(b));
   - `SR-A23c-P9.2` and `SR-A23c-P9.4`, A23(c)'s rule on the later SUMO cells: confirmed;
   - `G-A24b-disjoint`, the few-shot corpus's disjoint draws (A24(b)): confirmed;
   - `G-A12-enterTime`, the check that A12 adopts as required: confirmed.
2. **The Not rows gain 4:** `S3.1-MOSS`, `S8-no-dropping`, `S3.4-unclipped` and `A8(a)-better-prompt`.
3. **Five existing rows gain a note:** `H1.1`, `G-S3.1-validity`, `G-A17b-probe`, `SR-A23f` and the Not row `A18(d)`.
4. **The counts:** H rows 89 (51 confirmed, 12 refuted, 6 inconclusive, 6 withdrawn, 14 not computed), Not rows 28,
   cuts 47. No class changes, and every existing row keeps its id, status and reason.
5. **The coverage map has two new parts,** in the packet's section "Round R1.2b (2026-12-15)": "References to briefs,
   plans and runspecs, round R1.2b" and "Expectations in the registration's text, round R1.2b". Two rules of the paper
   master hold for them:
   - a refusal is a gate when the registration, or a plan it names, ties it to the study's data or results; a refusal
     that only guards a code contract is not a gate;
   - a gate or stop rule from a brief or a plan is an item when the registration names the gate itself. Gates found only
     inside a named document get one entry in the map, and no rows.
6. **`LOGIC_M2.md` and `register_check`** (sections 0 and 15.3; the paper master's ruling, 2026-12-15). Four things go
   to task 1.6: `LOGIC_M2.md`'s final register version, its sum, its transcription in the declaration, and
   `register_check`'s key for register row 7. R1.1 runs again at `results-v1` in the same task. This replaces the "round
   after the gate" ruled on the same day. Until then `RLTRAFFIC_PAPER_DIR` keeps version 2.21, and the declaration keeps
   its sum.
7. **The paper master's stop rule for audits** (2026-12-15). After R1.2b and one rerun of gate R1.2, there is no further
   inventory round before task 1.6. The paper master rules on any new item from the rerun in one answer; the item enters
   the inventory in task 1.6, and module 1's gate closes on that ruling. Before 1.6, a round opens only for a finding
   that changes a claim, a number, a label or a verdict in the paper.
8. **The skip count.** No test is added, removed or newly gated. The ceiling stays 511, and CI's counts stay #616's:
   expected, 5,067 collected, 4,556 passed and 511 skipped.
9. **The merge rule for this round** (the brief's):
   - green CI at the tip;
   - no new gated test;
   - the author's own check at the tip;
   - the report goes to the paper master before the merge, and the author fast-forwards `main` only after the
     master's answer;
   - after the merge, two fresh sessions run gate R1.2 again.
