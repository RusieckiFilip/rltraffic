# RETURN PACKET — EVIDENCE_INVENTORY (the paper master's tasks 1.1, 1.3, 1.4 and 1.5, and the gate of module 1; step 1: the plan; step 2: the build)
**Date:** 2026-12-06; the addendum 2026-12-07; the rulings 2026-12-08; step 2 from 2026-12-08 · **Mode:** Claude Code · **Contracts:** v1

**Status of round R1.2b (2026-12-15): DONE, NOT PUSHED** (section "Round R1.2b (2026-12-15)" below). Gate R1 was run
again on 2026-12-15 at `f645905`: R1.1 passed and R1.2 failed. This round adds the rows that R1.2 found missing, and
sweeps the registration twice: once for its references to other documents, and once for its expectations. There are now
89 H rows (51 confirmed, 12 refuted, 6 inconclusive, 6 withdrawn, 14 not computed), 28 Not rows and 47 cuts, as the
paper master's answers of 2026-12-15 give them. No class changed. No test is added, so the ceiling stays 511. The
report goes to the paper master before the merge. The author fast-forwards `main` only after the master's answer, and
two fresh sessions then run gate R1.2 again.

**Status of round R1.2 (2026-12-14): DONE, NOT PUSHED** (section "Round R1.2 (2026-12-14)" below). Gate R1 failed
on 2026-12-13. Table H now accounts for the whole registration: 82 H rows (46 confirmed, 10 refuted, 6 inconclusive,
6 withdrawn, 14 not computed), 24 Not rows and 47 cuts, as the paper master's answers of 2026-12-14 rule them. No
class changed. `REPRODUCIBILITY.md` and `ARCHITECTURE.md` are at the repository root, each kept in step by an ungated
test. No gated test is added, so the ceiling stays 511. The report goes to the paper master before the merge. The
author fast-forwards `main` only after the master's answer, and a fresh session then runs gate R1 again.

**Status of the follow-up after the merge (2026-12-13): DONE, NOT PUSHED** (section "After the merge (2026-12-13)"
below). The author fast-forwarded `main` to `3b4af76` on 2026-12-13, and run #613 on `main` is green. Three commits add
register row 15's resampled interval to `offline/register_check.py` ([0.306, 0.867] with seed 20261128 and
[0.301, 0.866] with 20261129; A24(d)'s registered interval and verdict unchanged), H4's "registered test" note to the
declaration, and this record. No class, status or R3 answer changes, and no gated test is added, so the ceiling stays
511. Gate R1 of module 1 is not closed on `main`. This tip goes to `main` by fast-forward once CI is green here and the
author's own check here passes.

**Status of step 2 (2026-12-13): DONE, to be merged into `main` by fast-forward to this commit once CI is green
here** (section "Before the merge (2026-12-13)" below). This commit is the last before the merge, under the paper
master's merge rule of 2026-12-13. It touches only this packet and `docs/PROJECT_PLAN.md`, where it ticks the task's
box and sets the version to 3.54. CI run #611 at `ced9e17` is green on both legs: 5,017 collected, 4,506 passed, 511
skipped and 0 failed. The author's own check at `ced9e17` regenerated the five summary files byte for byte, and
`check` gave "0 problems". The paper master accepted the three flagged R7 readings on 2026-12-13, so R7 changes no
class.

**Status of the corrections of 2026-12-13: DONE, NOT PUSHED** (section "The corrections of 2026-12-13, before the
merge" below). The paper master accepted step 2 on 2026-12-13 and ruled on its open points. Commits a to d carry out
points 3, 4, 5, 7, 8, 10, 11 and 12. R7 changes no class, on the session's reading of three answers, which the section
flags. Part F's classes are derived again: P(d) 1, P(g) 7, P(a) 36, P(a+b) 1, S 33, N 16. No gated test is added, so
the ceiling stays 511. The merge waits for a green CI run at the tip and the author's own check.

**Status of step 2, phase 2 (2026-12-12): BUILT, CI GREEN** (section "Step 2, phase 2" below, to its last part,
"After the push"). Item 5, parts C–H and step 7 are committed and pushed. Run #608 at `7a012e8` observed 511 skips,
the author applied the D15 patch (`288f97d`), the ceiling commit `f3e0b0e` raised the ceiling from 501 to 511, and run
#609 at `f3e0b0e` is green on both legs. The report to the paper master follows; the task's box in `PROJECT_PLAN`
section 6 is ticked at the merge.

**Status of step 2, phase 1 (2026-12-09): IN PROGRESS** (section "Step 2, phase 1" below). The paper master
accepted A and B on 2026-12-08, with a correction of fact to B.1. On 2026-12-09 the master ruled that the rest of
the P8.4b campaign is re-rolled on committed code: 20,300 cells, run by the author. Phase 1 builds that run's module
and its declaration in five commits, then stops. Parts C–H wait for the run and for the demand-shift audit's re-run.

**Status of step 2 (2026-12-08): IN PROGRESS, stopped after B** (section "Step 2" below). The author tagged
`evidence-inventory-plan` on `a7bf4fb`. Step 2's first commit, the thread pin (`6c0e1c7`), is in. Its two read-only
reports, R3 on the P8.4b cells and D9 on the demand-shift audit's flag, change the plan's reading of files, so the
build stops before the generator and reports to the author.

**Status:** DONE for step 1, the plan only. The paper master read the plan at `3285c43` and accepted it with the
rulings of 2026-12-08, which a fourth commit writes in (section "Rulings commit" below). The task itself continues:
the author tags `evidence-inventory-plan` on that commit, after the master's check, and step 2 (the thread pin first,
then the generator, the table and the test) starts after the tag. A second commit corrects the numbers in two places
of the plan after the advisor's review of `7465012` (section "Correction commit" below). A third commit adds the paper
master's addendum of 2026-12-06 (section "Addendum commit" below). It covers tasks 1.3 and 1.5, the gate of module
1, and where the DEFERRED 41 fix goes. That fix is step 2's first commit.

**Branch + diff stat**
```
task/evidence-inventory (base d5a489d526d3a528f8cfa52ebb5de22751e3a7a6 = origin/main after git fetch, 2026-12-06)
$ git diff --cached --stat     # taken with both files staged, before the commit; HEAD was d5a489d = main
 docs/plans/evidence_inventory.md   | 885 +++++++++++++++++++++++++++++++++++++
 docs/returns/EVIDENCE_INVENTORY.md | 138 ++++++
 2 files changed, 1023 insertions(+)
```

**Files produced**
- `docs/plans/evidence_inventory.md` — the plan, covering the brief's nine parts and the 94-row survey of `docs/data/`.
  The addendum added its sections 11–14 and table F's last column.
- `docs/returns/EVIDENCE_INVENTORY.md` — this packet.

**Checks before the work (all passed, read only)**
- In `/home/filip/rltraffic-inv`, on `task/evidence-inventory`: HEAD = `d5a489d526d3a528f8cfa52ebb5de22751e3a7a6` = `origin/main`
  after a successful `git fetch`.
- `git status --porcelain --untracked-files=no` printed nothing.
- `core.hooksPath` = `/home/filip/rltraffic/githooks`.
- `sha256sum $RLTRAFFIC_PAPER_DIR/LOGIC_M2.md` = `2aa3ef49cff1d7ee777e8ec8d1e9ca11fefa9be8a11c53b53c1f02ed7126c68c`, equal to the
  brief's. Its version line says 2.21, dated 2026-12-06.

**Tests — REAL OUTPUT, not a summary you believe is true**

`pytest`: **NOT RUN.** This step delivers no code and no test, as the brief requires ("No generator code, no table and no
test yet"), so there was nothing to test. No pytest command was run in this session.

The English and hygiene gates, as CI runs them, with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` set (DEFERRED 41), on
the tree with both new files staged:

```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1          # DEFERRED 41, as ci.yml sets them
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the two files) exit=0

$ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?  # ci.yml "Guard 3 of 3", whole tree
check_test_hygiene.sh (whole tree, as CI) exit=1 (1236 s)
$ python .github/ci/ci_gate.py guard-gate --name hygiene --output hygiene.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: hygiene
findings=16 baseline=16
OK guard-gate[hygiene]: findings=16, no regression against baseline
ci_gate.py guard-gate --name hygiene exit=0
$ bash scripts/check_test_hygiene.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the two files) exit=0
```
Notes on the run:

- **The English guard's four findings** are all pre-existing and none is in the new files:
  - `.claude/agents/master-coordinator.md:175`;
  - `docs/patches/claude_guard_g1.patch:32`;
  - `docs/patches/claude_guard_hygiene.patch:4`;
  - `scripts/claude_guard.sh:47`.
- **The hygiene guard reads only `tests/**.py`.** On the two documents it is clean by construction. Its 16 whole-tree
  findings are the baseline's.
- **The interpreter.** This worktree has no `.venv`, so `ci_gate.py` ran under the main tree's
  `/home/filip/rltraffic/.venv/bin/python`. It runs under the runner's `python` in CI.
- **The English gate was run again on the final bytes of both files**, with the same result. The hygiene guard reads no
  document, so the final edits of this packet cannot change its result.

**Self-review checklist** (Y/N — an honest N is worth more than a false Y)
- Contracts in `docs/CONTRACTS.md` honored, including the non-standard env API? Y, vacuously: no code was written.
- All tests actually executed and green? N: no test exists in this step, and pytest was NOT RUN.
- Zero modifications to frozen files (proved by the diff stat above)? Y: the stat shows only the two new files.
- Zero new dependencies? Y.
- Every number in this packet produced by a command run in this session? Y. The plan's numbers come from the survey
  scripts its section 10 names, all run at `d5a489d` on 2026-12-06. The CI figures (the ceiling of 501 and its nine
  categories) were read from `.github/ci/ci_baseline.json` in this session.

**Deviations from the brief** (each with a justification)
- **2(c): `git log --follow` was not used for the add commit.** Its similarity-based rename detection named a false add
  commit for 7 files (plan section 2.1(c)). The plan uses `git log --diff-filter=A` and `git log -1`, without `--follow`.
- **Part 4: table H includes more than hypotheses and predictions.** It also holds the section 9 gates, A6's forecast
  and the amendments' registered expectations and directions, each marked by its standing. Questions Q4, Q5, Q6 and Q9
  ask whether to keep them.
- **The recompute-test column** comes from a test survey run by a read-only subagent in this session. Its report is kept
  with the session's tool results, not in the repository. The plan names it and the parser that folded it in
  (`recompute_map.json`).

**Conflicts found between brief and repo** (repo wins — what did you implement instead?)
- **The advisor's counts differ in three places.** Each is explained in plan section 5.1.
  - JSON with no commit: 14 against 15. `p0_baselines_horizon/results.json` records `c41db668…` under the key `git_hash`.
  - Commit and no dirty field: 29 against 28. The same file moves group.
  - Distinct commits: 86 against 83. The extra three are `c41db668…` under `git_hash`, plus `fdf0e2c0…` and `3bfb0073…`,
    the targets of tags `p9.4-plan` and `p9.4-plan-a1`, recorded under `plan.tags.*`.

  The other figures agree: 94 files, 5 files with 6 `true` flags, and the absent `8b647a40…` in `p4_3_rtg.json`.
- **"A0"**: section 12 has no amendment named A0. The plan reads it as the tagged registration body (`v0.1-prereg`).
  Section 12 holds A1–A27 with A22.1 and A26.1.
- **The brief's example of a guard** ("P8.1's compute command refuses a dirty tree") holds. The survey also found that
  25 of the 29 files with a commit and no flag have a writer with no tree check at all at the recorded commit.

**Open questions / risks for the Master chat**
- **The decisions D1–D9 and the questions Q1–Q13 are in plan sections 9 and 4.3.** Q1–Q9 decide the status of 12 of the
  33 H rows. Step 2 cannot build while one is open. **All ruled on 2026-12-08** (section "Rulings commit").
- **The addendum adds Q14–Q17 and D10–D15** (plan sections 11–14, and 9). They are listed in the section "Addendum
  commit" below. **All ruled on 2026-12-08.**
- **Risk: the P(a) class (36 files; 35 after ruling C) is provisional.** The R7 check, whether a commit was read from a
  run worktree's working directory rather than the code root, has not run (plan section 6, R7).
- **Risk: the input closure (63 files) was computed by a name match.** The generator will follow declared input fields
  instead.
- **Risk: one dirty flag has no known cause.** The cause of `p9_2_demand_shift_audit.json`'s `git_dirty: true` at
  `bdf07ac5` was not found (D9). Ruled (I, 2026-12-08): step 2 finds it, read only.
- **Finding: only one of the 94 files is rebuilt in full in CI** (`p8_1_final_statistic.json`). Twenty are rebuilt in
  full only under gates; under ruling C, 7 of those rebuilds are proof, P(g).

**Correction commit, 2026-12-06 (after the advisor's review of `7465012`)**

`7465012` is pushed and is not amended. The corrections are a second commit on `task/evidence-inventory`. No extension
brief has reached this session, so "your extension commit" is read as the commit that extends the branch past
`7465012`, this one. An extension brief, when it comes, lands on top of it.

**What was wrong, and which number.** In both places the wrong numbers came from the plan's first draft, written before
the scripted counts. They survived when those counts were spliced into the neighbouring text.

- Section 6, the scope note, said "29 of the 94 files are cited directly … The other 65". **29 and 65 were wrong.** 30 is
  right, so the other count is 64. The same paragraph's third sentence already said 30: 26 by register rows, 4 only by H
  rows.
- Section 9, D4, said "`register_check.py`, cited by 23 rows". **23 was wrong.** 24 is right, as section 6's R5 said: 21
  rows cite the script and 3 only its JSON.

**The recount**, read only, by `recount_fixes.py` (plan section 10). It reads `7465012`'s plan with `git show`, and reads
`LOGIC_M2.md` after checking its sha256. Real output:
```
$ /home/filip/rltraffic/.venv/bin/python -I recount_fixes.py
1A build seed set: 30
   table F rows parsed: 94
1B table F, register-rows or H-rows cell not empty: 30 (register rows alone: 26)
1C table R rows 31, files 26; table H rows 33, files 19; union 30; H only ['p4_k20_att_engine_rows', 'p5_3c_train', 'p7_0_gate', 'p8_1_context_sweep_cells']
   agreement: A==B True, A==C True, B-regs==R-files True
2A LOGIC_M2.md (sha ok): rows 31; .py 21 ['1', '2', '3', '4', '5', '6', '7', '9', '10', '11', '12', '13', '14', '16', '20', '21', '23', '24', '25', '26', '29']; .json only 3 ['31', '17', '18']; any 'register_check' 24
2B plan table R: .py 21; .json only 3 ['31', '17', '18']; total 24
```
The script's first run gave 32 by route 1C. Two H cells name a second file in parentheses ("p7_3a_zero_shot
(p9_2_sumo_anchors beside)"), and the cells were split only at commas. With the split at parentheses too, the union is
30, as above.

**The same numbers elsewhere.**
- This packet carries neither. Its two 29s are the count of JSON files with a commit and no dirty field, which is right.
- The step-1 report, given in the session, said 30 and 24.
- In the plan, a grep for 23, 24, 29, 30, 64 and 65 found only unrelated uses: section 12's 29 rows, the 29 files with a
  commit and no flag, and register row numbers.

**What changed in the plan.** The two numbers; a dated "Corrections" note under the header; and, in section 10, a row for
`recount_fixes.py` and the sentence saying where the scripts ran. No table, status, question or decision changed.

**Gates**, as CI runs them, with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` set (DEFERRED 41):
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1          # DEFERRED 41, as ci.yml sets them
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1 (6 s)
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the two files) exit=0
$ bash scripts/check_test_hygiene.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the two files) exit=0
$ git diff --stat d5a489d -- tests; git status --porcelain --untracked-files=all -- tests
(nothing printed)
```
The English guard's four findings are the same four pre-existing files as at step 1. The whole-tree hygiene run was not
repeated. The guard reads only `tests/**.py`, and no file under `tests/` differs from `d5a489d` or is untracked (the
last two commands print nothing). Its step-1 result, 16 findings against a baseline of 16, therefore stands. As at step
1, `ci_gate.py` ran under `/home/filip/rltraffic/.venv/bin/python`.

**Diff stat** of this commit and of the branch, taken with both files staged:
```
$ git diff --cached --stat HEAD     # HEAD = 7465012
 docs/plans/evidence_inventory.md   | 22 ++++++++--
 docs/returns/EVIDENCE_INVENTORY.md | 88 ++++++++++++++++++++++++++++++++++++--
 2 files changed, 103 insertions(+), 7 deletions(-)
$ git diff --cached --stat main     # main = d5a489d
 docs/plans/evidence_inventory.md   | 901 +++++++++++++++++++++++++++++++++++++
 docs/returns/EVIDENCE_INVENTORY.md | 218 +++++++++
 2 files changed, 1119 insertions(+)
```

**Commit trailer.** The harness instruction to add a `Co-Authored-By` trailer appeared again in this turn. It was not
followed (`CLAUDE.md` §4b).

**Addendum commit, 2026-12-07 (the paper master's addendum of 2026-12-06)**

The extension brief asked for three things:

- the addendum as a new commit on top of `140884d`, with neither earlier commit amended or rebased;
- nothing pushed;
- the English gate run with `LC_ALL=C.UTF-8`.

`7465012` is pushed; `140884d` and this commit are not.

**What was added, and where** (the plan's header has the same table):

| addendum item | where in the plan | question, decision |
|---|---|---|
| 1. Task 1.3, fair baselines: nine methods, their configuration files and commits, and the recorded source of their values | section 11; section 7, check 10 | Q14, D10 |
| 2. Task 1.5, the cut list: 46 items with their sources and recorded reasons, and the cuts that did not fire | section 12; section 7, check 10 | Q15, D11 |
| 3. R1.2, completeness: the test's check, and its result on today's draft table H | section 13.1; section 7, checks 8 and 11 | Q16, D12 |
| 3. R1.1, reproduction: a regeneration class for each of the 94 files, and five options for one command | table F's last column; section 13.2; section 7, check 9 | Q17, D13 |
| 4. DEFERRED 41: where the thread-pin fix goes in step 2, and how it is tested | section 14 | D14 |
| found while running the gates: the English gate's locale | section 14 | D15 |

The new questions and decisions are numbered in the order of their sections. Two interim progress notes in the session
called H2's question Q14 and the summary-files question Q15; they are now Q16 and Q17.

**What the work found** (details in the plan):

- **Task 1.3.** Only fixed-time has a recorded tuning budget, and only for its cycle multiplier k.
  - The DT's architecture keys come from the literature. So do IQL's τ, β, γ, Polyak, clip and reward normalisation.
    Recorded decisions keep both untuned.
  - BC and both %BC arms take the DT's values.
  - MAPPO runs on the platform's own defaults, untuned. No literature source is recorded.
  - MaxPressure has no parameters, and no literature reference is recorded.
  - Four disagreements between sources are listed, and none is resolved (section 11.2).
- **Task 1.5.** The list has 46 items: 33 registered and 13 planned.
  - 10 have no recorded reason.
  - 2 have neither a run record nor a cut record: the C1 learners on cologne3, and H1's Spearman test.
  - Section 7 of the registration calls IPPO and DQN "non-negotiable". On grid4x4 they were never trained. Elsewhere no
    reason is recorded.
- **R1.2.** One row fails the gate's sentence as worded: H2, withdrawn by A25(a), with no results file (Q16).
- **R1.1.** 4 of the 94 files regenerate today from committed records without training, and 1 more reproduces its
  values only. Of the 30 files cited directly, only `p8_1_final_statistic.json` regenerates.
- **The English gate's locale.** The guard's `grep -P` refuses its own code points outside a UTF-8 locale, so it finds
  nothing and exits 0. `ci_gate.py` catches that only on the whole tree, and a run on named files passes Polish text
  (the gates below, and D15).

**How the new content was made, and how it was checked.** Four read-only subagents surveyed in parallel on 2026-12-07:

- the baselines;
- the cut list;
- the regeneration class of files 1–43;
- the regeneration class of files 44–94.

Their reports stay with the session's tool results. Before the results entered the plan, the session checked them as
follows:

- **Sections 11 and 12,** by `quote_checks.py` (plan section 10), which reads every cited file with
  `git show d5a489d:<path>`. Real output, its summary lines:
  ```
  $ /home/filip/rltraffic/.venv/bin/python -I quote_checks.py > quote_checks.out
  LINE: 95 of 95 quotes found exactly at the cited line
  QUOTES section 11: 23 distinct quotes found in a tracked file, 3 not found
  QUOTES section 12: 66 distinct quotes found in a tracked file, 5 not found
  FACTS: 39 of 39 hold
  ```
  - **The eight quotes not found:**
    - four quotations whose code spans the search strips, each found by the line or fact checks;
    - the master's own wording of task 1.3;
    - two phrases of the plan;
    - one search term.
  - **The commits.** The 21 configuration files' add and last commits equal the survey's.
- **The cut-list survey's one slip.** Six `docs/data` files mention cologne3, not five. Rows 8 and 23 of the cut list
  were rewritten from the JSON files themselves (`att_ladder_v11.json`, `p7_3d_grid4x4.json#/arms/not_evaluated`).
- **The regeneration surveys.** Their classes were relabelled by the agents' own notes into what each file needs:
  - "needs training" was split into a corpus, checkpoints and training;
  - three files marked as needing `output/` need gitignored local inputs instead, so they became N-local.

  One claim was partly wrong. `tier_sweep`'s writer had changed since `b021c40`, but not on the `declare-campaign`
  path. That path was traced, and the command was run.
- **Five cells were settled by runs into the scratchpad,** with `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. Nothing was
  written to `docs/data`. The three commands:
  - `python -m offline.tier_sweep --out-dir DIR declare-campaign`;
  - `python -m offline.backend_alignment --repo-root . --out-dir DIR tables`;
  - `python -m offline.rtg_calibration --manifest /nonexistent-manifest --out-dir DIR effect-sizes`, with its committed
    inputs copied into `DIR`.

  The comparison with the committed files, by `regen_compare.py` (read only). Real output:
  ```
  $ /home/filip/rltraffic/.venv/bin/python -I regen_compare.py
  regen_check/p5_2_declaration.json: IDENTICAL to docs/data/p5_2_declaration.json; sha256 rebuilt b0c195363a9ac904…, committed b0c195363a9ac904…
  regen_check_ba/p7_1_canonical_order.json: IDENTICAL to docs/data/p7_1_canonical_order.json; sha256 rebuilt 3b50a3917faba4bd…, committed 3b50a3917faba4bd…
  regen_check_ba/p7_1_paired_scenarios.json: IDENTICAL to docs/data/p7_1_paired_scenarios.json; sha256 rebuilt 9550cd3f8e0b555a…, committed 9550cd3f8e0b555a…
  regen_check_ba/p7_1_conversion_audit.json: DIFFERS to docs/data/p7_1_conversion_audit.json; sha256 rebuilt 73c5f18635543233…, committed 0a7721a955815d1e…
     differing keys (5): /candidates_root_supplied, /grid4x4_included, /n_pairs, /pairs, /what_this_does_not_say
  regen_check_es/p4_3_p4_gate_effect_sizes.json: DIFFERS to docs/data/p4_3_p4_gate_effect_sizes.json; sha256 rebuilt 088f279a3db523af…, committed 79574be5e9870e12…
     differing keys (7): /runtime/cuda_available, /runtime/cuda_device_name, /runtime/git_commit, /runtime/git_dirty (present in one only), /runtime/written_at_git_commit, /source/path, /source/thresholds_path
  ```
  `backend_alignment tables` writes `p7_1_conversion_audit.json` too. With its default `--out-dir docs/data`, a run in
  a fresh clone, where the RESCO candidates are gitignored, rewrites that file without its grid4x4 pair (plan section
  13.2, "one trap"). The regeneration classes of the other 89 files rest on the surveys' own reading of each writer.

**One subagent wrote outside the scratchpad.** It created `/tmp/claude-1000/tracked.txt`: 68,550 bytes, the same as
`git ls-tree -r --name-only d5a489d` prints. It had been told to work read only. The session removed the file, and the
path no longer exists. Nothing was written in the repository, under `paper/` or under `output/`:

- the tracked tree differs from `140884d` only in the plan and this packet;
- `find /home/filip/rltraffic/output -newermt '2026-12-06 00:00'` printed nothing;
- under `paper/`, only `LOGIC_M2.md` is newer, at 2026-12-06 20:23. That is the author's copy (the brief says the
  author copied it that day), and its sha256 is still the pinned one.

The untracked entries in the worktree's root (`.bashrc`, `.gitmodules` and others) are character devices of 0 bytes
that the sandbox mounts, not files.

**DEFERRED 41.** Nothing is implemented in this step: the fix is step 2's first commit, as plan section 14 says. Every
gate run and every run of the repository's code in this commit's work set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`.
The scratchpad's own scripts import neither numpy nor torch.

**Gates**, as CI runs them. The English gate ran under `LC_ALL=C.UTF-8`, as the extension brief asks, then under
`LC_ALL=C` for the locale reproduction. Real output, on the final bytes of both files:
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1          # DEFERRED 41, as ci.yml sets them
$ LC_ALL=C.UTF-8 bash scripts/check_english.sh > english.out 2>&1; code=$?      # whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ LC_ALL=C.UTF-8 bash scripts/check_english.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the two files) exit=0
$ LC_ALL=C.UTF-8 bash scripts/check_test_hygiene.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the two files) exit=0

# the locale reproduction:
$ LC_ALL=C bash scripts/check_english.sh > english.out 2>&1; code=$?      # whole tree
check_english.sh (whole tree, as CI) exit=0; output lines: 1277, of which 'code point value ... too large': 1277
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=0 baseline=4
FAIL guard-gate[english]: the guard reported no findings at all while 4 are on record. Either they were genuinely fixed -- then tighten the baseline in this same commit -- or the invocation is broken and the gate was about to certify nothing.
ci_gate.py guard-gate --name english exit=1
```
The whole-tree hygiene gate was run again for this commit, under `LC_ALL=C.UTF-8`. Real output:
```
$ LC_ALL=C.UTF-8 bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?      # whole tree
check_test_hygiene.sh (whole tree, as CI) exit=1 (1259 s)
$ python .github/ci/ci_gate.py guard-gate --name hygiene --output hygiene.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: hygiene
findings=16 baseline=16
OK guard-gate[hygiene]: findings=16, no regression against baseline
ci_gate.py guard-gate --name hygiene exit=0
```
The guard reads only `tests/**.py`, and no file under `tests/` differs from `d5a489d`, so the later edits to the two
documents cannot change this result.

**The locale probe** (D15). A two-line scratch file, the second line Polish, was checked under both locales, in the
same run as the gates above. Real output:
```
# the locale probe (D15): a two-line scratch file, the second line Polish; <scratch> is its directory
$ LC_ALL=C.UTF-8 bash scripts/check_english.sh <scratch>/probe.md
exit=1; output lines 5, the first two: BLOCKED: non-English text found. CLAUDE.md §3 requires every on-disk artifact in English: <scratch>/probe.md:2
$ LC_ALL=C bash scripts/check_english.sh <scratch>/probe.md
exit=0; output lines 1, the first two: grep: character code point value in \x{} or \o{} is too large
```

**The questions and decisions this commit adds:**

- **Q14 and D10** (section 11.3): for each method or parameter whose source is not recorded, record a literature
  source, register and run a tuning budget, record "untuned" as the decision, or narrow the comparison.
- **Q15 and D11** (section 12.4): for each item whose reason is not recorded, record a reason, run it, accept
  section 7's "optional" for CQL, or keep it as "reason not recorded".
- **Q16 and D12** (section 13.1): H2 under R1.2.
- **Q17 and D13** (section 13.2): which files are "the summary result files", and which of the five options step 2
  builds.
- **D14** (section 14): `setdefault` or overwrite in the conftest, and whether step 2 may edit DEFERRED 41's row.
- **D15** (section 14): where the English gate's locale is set: `ci.yml`, a patch to the guard, or nowhere.

All six were ruled on 2026-12-08 (section "Rulings commit" below).

**Diff stat** of this commit and of the branch, taken with both files staged:
```
$ git diff --cached --stat HEAD     # HEAD = 140884d
 docs/plans/evidence_inventory.md   | 696 +++++++++++++++++++++++++++++++------
 docs/returns/EVIDENCE_INVENTORY.md | 221 +++++++++++-
 2 files changed, 802 insertions(+), 115 deletions(-)
$ git diff --cached --stat main     # main = d5a489d
 docs/plans/evidence_inventory.md   | 1379 ++++++++++++++++++++++++++++++++++++
 docs/returns/EVIDENCE_INVENTORY.md |  427 +++++++++++
 2 files changed, 1806 insertions(+)
```

**Commit trailer.** The harness instruction to add a `Co-Authored-By` trailer appeared again during this work. It was not
followed (`CLAUDE.md` §4b).

**Rulings commit, 2026-12-08 (the paper master's rulings, with the author's decisions F, G, I and R1.1 in H)**

The brief of 2026-12-08 asked for one new commit on top of `3285c43` that writes the rulings into the plan and this
packet: no amend, rebase, push or tag, and no other file. The paper master read the whole plan at `3285c43` on GitHub
and accepts it with the rulings. No number, claim or label of the paper changes. `7465012`, `140884d` and `3285c43` are
pushed; this commit is not.

**Checks before the work** (all passed, read only). They ran at the start, before any edit, with the tracked tree
clean. They ran again before this section was written, after a second `git fetch`, when only the plan was modified, by
this work. Real output of the second run:
```
$ git fetch origin            # two warnings: git could not read .gitmodules, one of the sandbox's 0-byte devices
fetch exit=0
HEAD                           3285c438224043d2b4757a47fa7d4e8b7339381d
origin/task/evidence-inventory 3285c438224043d2b4757a47fa7d4e8b7339381d
origin/main                    d5a489d526d3a528f8cfa52ebb5de22751e3a7a6
branch: task/evidence-inventory
status --porcelain --untracked-files=no:
 M docs/plans/evidence_inventory.md
local tags evidence-inventory*: []                      # git tag -l
remote tags evidence-inventory*: []                     # git ls-remote --tags origin, exit 0
2aa3ef49cff1d7ee777e8ec8d1e9ca11fefa9be8a11c53b53c1f02ed7126c68c   # sha256 of LOGIC_M2.md under RLTRAFFIC_PAPER_DIR
tests/ against d5a489d: []                              # git diff --stat d5a489d -- tests
core.hooksPath: /home/filip/rltraffic/githooks
```

**How the rulings were written.** By scripted edits (plan section 10): each names its old text, which must occur
exactly once, or nothing is written. The plan's header has a table of where each ruling is. Each ruling is marked with
its letter, its part and the date, for example "(A5, 2026-12-08)", and every Q and D of the plan's section 9 ends with
its ruling. The questions and their options stay, as the record of what was asked.

**Table H after ruling A, beside the master's count.** `count_h.py` counts table H from the plan's own text. Real
output, its summary:
```
rows: 30
  confirmed      13   master  13   same
  refuted         5   master   5   same
  inconclusive    6   master   6   same
  withdrawn       1   master   1   same
  not computed    5   master   5   same
  outside the five: none
total 30 against the master's 30: same
```
There is no difference to explain.

- **Inconclusive:** G-P7.0 (A5); E-A24e-adapt and E-A26e-mappo1000 (A7); P-A27e-2, P-A27e-4 and P-A27g-mappo1000 (A8).
- **Not computed:** H1.1 and E-A19b, as drafted; H1.2 (A2); H3.2-grid (A3); H3.3-hz1x1 (A4).
- **Not rows (A6):** E-A17d, E-A22.1 and S10-collapse left table H for the list "Not rows", each with its source.

**Ruling C's reclassification of the 20 gated rebuilds** (read only; plan section 5.2). `pg_survey.py` found every
committed file under `docs/returns/` that names each test. The records were then read in full, and each run's commit
was checked to hold the file's bytes at `d5a489d`.

- **7 rebuilds are P(g):**
  - the five `p9_1_*` files, by `docs/returns/P9.1.md` and its `g4_t_regress.txt` (at `c0daeb7`);
  - `p9_2_demand_shift`, by `docs/returns/P9.2.md` P3.6 (at `9364a1f`);
  - `p9_2_sumo_anchors`, by `docs/returns/P9.2.md` Amendment C (at `7f0cb0c`).
- **13 are S,** each with the element it lacks: the pinning, recorded for no run (7) or only for the run before it (2,
  B2); a line naming the node (2, B1); or any committed file naming the test (2).

  The 13 are `p5_2_statements`, `p5_2b_iql_correction`, `p5_3c_context_sweep`, `p7_2b_calibration`,
  `p7_3a_zero_shot`, `p7_3b_anchor`, `p7_3c_grid4x4`, `p7_3d_grid4x4`, `p8_1_context_sweep_cells`, `p8_2_compute`,
  `p9_3_hz4x4`, `p9_3_old_cells` and `p9_4_declaration`.
- **One file changes class:** `p9_2_sumo_anchors.json`, from P(a) to P(g).
- **Six files keep S** although their rebuild is P(g): a gap holds them until step 2. They are the five `p9_1_*` files
  (R6, the capture lines) and `p9_2_demand_shift.json` (R3, which follows D9).

`count_classes.py` counts table F's class column. Real output:
```
files: 94
  P(d)    1
  P(g)    1
  P(a)    35
  P(a+b)  1
  S       40
  N       16
  other: none
gated rebuilds under ruling C: {'S': 13, 'P(g)': 7} total 20
files held at S with a P(g) rebuild: 6 ['p9_1_budget.json', 'p9_1_exposure_parity.json', 'p9_1_iql_targets.json', 'p9_1_mixture.json', 'p9_1_random_fresh.json', 'p9_2_demand_shift.json']
```
Before ruling C the classes were P(d) 1, P(a) 36, P(a+b) 1, S 40, N 16.

Three readings of ruling C decide the margins (plan section 5.2). Each is the plan's, for the master to correct:

- **B1:** a pinned whole-suite run that names no node is not counted. If it counts, P(g) is 3 and P(a) 33.
- **B2:** a pinning stated only for the run before is not counted. If it counts, P(g) is 3 and P(a) 33.
- **B3:** "one thread" in the run's own record is counted as the pinning. If it is not, P(g) is 0 and P(a) 36.

**The cut list after G.** `count_cuts.py` counts the plan's sections 12.1 and 12.2. Real output:
```
tables: 2 rows per table: [33, 13] total: 46
  recorded at the time      34
  recorded after the fact   10  [4, 6, 8, 9, 10, 11, 12, 21, 32, 45]
  nothing owed               1  [5]
  open                       1  [14]
cuts or items not carried out: 45 ; open: 1
deviations-table rows: [2, 4, 32]
state 'recorded as cut (G)': [4, 6, 8, 9, 10, 11, 12, 32, 45]
reason cells still '**not recorded**': none
```
Row 21's state was already "cut", so 9 rows, not 10, gained "recorded as cut".

**Every place where a ruling changed what the plan said.** The ruling wins in each.

- **The header's status:** the plan is accepted with the rulings (all).
- **Section 1.1:** `status` had four values and now has five (A1). New fields: `reason`, required for `inconclusive`,
  `not computed` and `withdrawn` (A1, H), and `note` (A3, A7). `register_status`: the inventory's value stands (B).
- **Section 1.2:** `provenance` names P(d), P(g), P(a) and P(a+b) (C); the literature's numbers are outside 1.4 (E).
- **Section 1.3:** `path` subtracted the inventory's own files from `docs/data`; they now live under `docs/inventory/`,
  and nothing is excluded (I, D6). `recompute_tests` and `class_1_4` carry the classes of ruling C.
- **Section 2.1:** (a) the P8.4a flag is read as its writer defines it (D, R3); the P4-era files predate the flag, and
  the commit plus the review is support (D, R4); the P9.1 capture lines go into `docs/inventory/` (D, R6). (b) G-A26c's
  reproduction of `p4_k20_att_engine_rows.json` behind the clean-tree guard (D, R3); the unidentified writer is named
  from the packet (D, R8). (d) The CI runs #599 and #600 (C).
- **Section 2.2:** the S row "a gated byte-for-byte rebuild … Decision D3: does a recorded local run with its output
  tail make it proof?" is replaced by the P(g) row and an S row for a run that lacks one of the five elements (C).
  P(d) on HEAD's code is enough (C).
- **Section 4.1:** "Every other value is not mapped … There is no fifth status" is replaced by rule 5, `inconclusive`
  (A1), and the ruled mapping of each value the draft left unmapped (A3–A8). Rule 2 gains no test, unscored and VOID
  (A2–A4).
- **Section 4.2:** twelve draft statuses under Q1–Q9 are replaced (A2–A8); three rows moved to "Not rows" (A6); "Counts
  of the draft: 33 rows … 12 awaiting a ruling" became 30 rows; Q10 (A9).
- **Section 4.3:** Q4's option (c), which would have taken the gates out of table H, is not taken (A5); every Q ends
  with its ruling.
- **Section 4.4:** "none resolved here", D1's "the master picks the column value" and D5's "has no status under the
  rule (Q1)" are replaced by ruling B's reading and by A2.
- **Section 5.2:** the class table (P(a) 36 → 35, a new P(g) row, the S row's definition) and the heading's "proposed
  rule" (C).
- **Section 5.3:** rows 6, 11 and 16 lose S10-collapse, E-A17d and E-A22.1 (A6); row 17 (D, R6); the references to the
  results check's tables (D, R5 (c)); a list of the rulings that touch table R.
- **Section 5.4, table F:** 20 recompute cells carry their class under C; `p9_2_sumo_anchors` P(a) → P(g); the
  `p9_1_*` files and `p9_2_demand_shift` gain "rebuild P(g)"; four H-rows cells lose the Not rows (A6).
  `p8_1_final_statistic`'s R1.1 cell said "no recorded CI run has executed it yet" and now names CI runs #599 and #600
  (C). Four R1.1 cells name step 2's R1.1 command (H).
- **Section 6:** "Options only; no decision is taken here" is replaced: every gap ends with its ruling (D, E), and the
  DOI archive comes only in module 12 (D).
- **Section 7:**
  - the outputs move from `docs/data/` to `docs/inventory/` (I, D6), so check 6 needs no exclusion list;
  - check 3 had four values and now has five, each needing a reason (A1, H);
  - check 8 said "That includes `withdrawn` with no file, which is H2 today (Q16)"; H2 now passes, and R1.2 is quoted
    as the paper plan now words it (H);
  - check 9 said that option (a) of section 13 would run the commands; the R1.1 command now does (H);
  - check 10 gains task 1.3's three sources (F) and the cut list's reasons and marks (G); check 11 gains three
    positive controls;
  - the files table gains step 2's new work (D, R5 and R6; H; I, D14 and D15);
  - "as the master rules on them" is replaced by F and G;
  - the register cites `docs/inventory/` (I, D6);
  - ruling B's corrections of the register will be a new register version (B).
- **Section 8:** "proposals only" and "yes, after the rulings, not now" are replaced by I, D8: the section 6 item is
  added in step 2, and the author tags this commit.
- **Section 9:** D1–D15 each end with their ruling.
- **Section 11:** task 1.3's wording (F). Section 11.2 said "none resolved here"; the DT disagreement is resolved (F).
  Section 11.3 said "with options only"; it is ruled (F).
- **Section 12:** thirteen rows change: the ten given the author's reason, recorded after the fact; row 5, nothing owed;
  row 14, open; and the deviation marks on rows 2, 4 and 32 (G). Section 12.4's "have no recorded reason" became
  "As drafted: … had" (G).
- **Section 13.1:** "On today's draft table H … the check would give", H1.2's "Q1", H3's "Q2, Q3" and H2's "fails as
  the sentence is worded: Q16" are replaced: every row passes (A, H).
- **Section 13.2:** "The repository records no CI run that has executed it yet" is replaced by the CI runs #599 and
  #600 (C); "options only" by Q17's ruling (H); option (d) is placed in module 12 (D, H).
- **Section 14:** "Decision D14 offers overwriting instead" became `setdefault`, and "if the step-2 brief allows that
  edit" became the fix recorded in DEFERRED 41's row in the same commit (I, D14); D15 is (b) (I).

**Twelve quotations corrected.** A quotation check over the whole plan (`quote_checks_rulings.py`, plan section 10)
searches every double-quoted string outside code spans in the tracked text at `d5a489d`, the decoded strings of
`docs/data` and `LOGIC_M2.md`. Nine of these places were found by it; three more, statements about a quote's source,
were found by reading. Eleven come from `7465012`, and one from `3285c43`. No status, count or option depends on them.

1. Section 2.1(a): BRIEF_46's rule G.2 was quoted as "a run's code commit is its session's"; it reads "a P9.1 run's code
   commit is its session's" (the files' `code_commit_rule`).
2. Table H, H2: A25(a) was quoted in lower case; it is now quoted in its own capitals.
3. Table H, H3.1-grid: the artifact's status was cut short; it is now quoted in full.
4. E-A17d (now under "Not rows"): a paraphrase stood in quotation marks; A17(d)'s own words replace it.
5. Table H, E-A19b: A19(b) was quoted in lower case; it is now quoted in its own capitals.
6. "Not rows", A27(h): the plan said that the "beat it on all three files" slot was BRIEF_47 Amendment J's, not the
   registration's. The registered sentence holds the slot with two alternatives; Amendment J fixed the reading.
7. Q2's title: "not scored" was attributed to A20(e). It is the artifact's wording; A20(e) is now quoted for its own.
8. Q5 (b): "never promoted to a claim whichever way it comes out" was attributed to A17(d). A17(d) says "does not
   promote the contrast"; the artifact says "is never promoted to a claim".
9. Section 4.4, D2: as 7.
10. Section 4.4, D5: the register's words are "descriptively it is not supported (row 5)".
11. Section 6, R6: the register's words are "not recomputed" and "(it needs the corpus)".
12. Section 13.1, Q16: A25(a)'s lower-case quotes, as in 2 (from `3285c43`).

The final run of the quotation check: 187 quotes found, 41 not found. Every one of the 41 was looked at:

- labels and the plan's own words;
- the master's and the author's wording of 2026-12-08, and the master's earlier wording;
- code spans that the search strips;
- `grep`'s error message.

Four of them, quoted over a line break inside a nested list, are found once the whitespace is folded; the script folds
only a newline followed by two spaces. They were checked again in their sources by hand: A17(d) and A22.1 in
`PREREGISTRATION.md`, `p7_3a_zero_shot.json#/what_this_does_not_say`, and `docs/returns/P5.3c.md`.

**What could not be written as ruled, or needs the master's check:**

- **Ruling C's five elements and the class order** are the plan's reading (plan section 2.2), with B1–B3 above. Ruling
  C did not say how a gap that holds a file at S (R3, R6) combines with a P(g) rebuild; the plan keeps the file at S
  until step 2.
- **CI runs #599 and #600.** The GitHub API, read on 2026-12-08, gives both runs as CI, push, success, at `1c0b260` and
  `d5a489d`, with the pinned test-suite step successful. `tests/test_p8_1_recompute.py` exists, ungated, at both
  commits. The runs' logs could not be read from this session, so that they ran this test rests on the master's
  statement.
- **F102.** `FACTS.md` is not under `RLTRAFFIC_PAPER_DIR` (it holds only `LOGIC_M2.md`, `register_check.py` and
  `register_check.json`). F102 is cited as the master's citation, as the brief says.
- **Not named by F:** section 6.3's half of the fixed-time disagreement ("Baselines receive the same tuning budget as
  our method"), fixed-time's green splits (untuned, DEFERRED 15), and the shared environment settings, which are not a
  method. Each is flagged in plan sections 11.2 and 11.3.
- **G** is read as Q15's option (a): the rows given the author's reason are recorded as cut. G does not name cut 2 of
  2026-08-14, which has no record either way (plan section 12.3).
- **A3's reason** reads, as ruled, "A20(e), not scored". A20(e) itself says "clause 2 is reported as the inequality it
  is"; "not scored" is the artifact's wording. The row quotes each with its own source.
- **Step 2's work grew** with the rulings: the read-only report on the P8.4b cells (D, R3), the cause of the
  demand-shift audit's flag (I, D9), the P9.1 capture lines (D, R6), `register_check` as a module (D, R5), the R1.1
  command (H), the `PROJECT_PLAN` section 6 item (I, D8) and the English guard's patch (I, D15). They follow the thread
  pin (DEFERRED 41), which is step 2's first commit.

**Tests.** `pytest`: **NOT RUN.** This commit changes two documents and no code or test.

**Gates**, as CI runs them, with `LC_ALL=C.UTF-8`, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, on the final bytes of
both files. Real output:
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the two files) exit=0
$ bash scripts/check_test_hygiene.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the two files) exit=0
$ git diff --stat d5a489d -- tests | wc -l          # no file under tests/ differs from d5a489d
0
```
The whole-tree hygiene gate was not run again: the guard reads only `tests/**.py`, and no file under `tests/` differs
from `d5a489d` (the last line above). Its last whole-tree result, 16 findings against a baseline of 16, is the
addendum's, above.

**The plan's sha256,** for the message of the tag `evidence-inventory-plan`:
`85dc3531153a637dac3c045cd7631ded373ce04eeaad4a68d087957478e3f8a9` (1,774 lines).

**Diff stat** of this commit and of the branch, taken with both files staged:
```
$ git diff --cached --stat HEAD     # HEAD = 3285c43
 docs/plans/evidence_inventory.md   | 797 +++++++++++++++++++++++++++----------
 docs/returns/EVIDENCE_INVENTORY.md | 320 ++++++++++++++-
 2 files changed, 897 insertions(+), 220 deletions(-)
$ git diff --cached --stat main     # main = d5a489d
 docs/plans/evidence_inventory.md   | 1774 ++++++++++++++++++++++++++++++++++++
 docs/returns/EVIDENCE_INVENTORY.md |  709 ++++++++++++++
 2 files changed, 2483 insertions(+)
```

**Self-review for this commit** (Y/N):

- Only the two documents changed? Y: the stat above.
- Zero modifications to frozen files, and zero new dependencies? Y.
- Every number produced by a command run in this session? Y: by the scripts named in plan section 10, run on
  2026-12-08.
- Tests executed? N: there is no code or test in this commit, and pytest was NOT RUN.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again in
this session. It was not followed (`CLAUDE.md` §4b).

## Step 2 (2026-12-08): the build, stopped after B

**Status of step 2:** IN PROGRESS, stopped after B. The brief of 2026-12-08 orders the work A to H. A is committed
(`6c0e1c7`). B's two read-only reports are below, and each changes what the plan says about a file. D9 finds a cause
the plan says was not found. R3 finds that the P8.4b cells' values reach more register rows and more files than the
plan's reading of `p8_4b_rederivation.json` covers. Each may also change a class. The brief's rule ("If either finding
changes a class, a status, a register row's evidence or the plan's reading of a file, stop and report before you build
on it") therefore stops the build here, before C, with a report to the author. C, D, E, F, G and H, and the two
whole-suite runs, are NOT RUN.

**Where this brief and the tagged plan differ.** Nowhere in A or B.

### A. The thread pin: commit `6c0e1c7`

DEFERRED 41; plan section 14; ruling I, D14 (`setdefault`).

- `tests/conftest.py` (new): sets `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to `1` with `os.environ.setdefault` when
  pytest imports it, which is before any test module.
- `tests/test_thread_pin.py` (new), three tests:
  1. the suite's own process is pinned: both variables, and `torch.get_num_threads()`;
  2. a child pytest run of test 1, started with neither variable, passes;
  3. the same child run with `--noconftest` fails on test 1: the positive control.
- `docs/notes/DEFERRED.md`: row 41's Item cell opens with a CLOSED note in the file's own style. The row keeps its
  seven cells.

Tests first. The state before the commit, reproduced for this packet in a scratch copy that holds only
`pyproject.toml` and the test file at `6c0e1c7` (the first red run, "1 failed, 2 passed in 6.48s", was seen in this
session before the conftest was written, but its output was not kept):
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$ python -m pytest tests/test_thread_pin.py -q -p no:cacheprovider    # no tests/conftest.py
.F.                                                                      [100%]
...
E         E         Differing items:
E         E         {'OMP_NUM_THREADS': None} != {'OMP_NUM_THREADS': '1'}
E         E         {'MKL_NUM_THREADS': None} != {'MKL_NUM_THREADS': '1'}
...
FAILED tests/test_thread_pin.py::test_conftest_pins_a_run_started_without_the_pin
1 failed, 2 passed in 3.43s
```
With the conftest, first in a pinned shell, then in a shell with both variables unset (that record keeps only the
output):
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$ python -m pytest tests/test_thread_pin.py -q -p no:cacheprovider    # with tests/conftest.py
...                                                                      [100%]
3 passed in 5.60s

...                                                                      [100%]
3 passed in 4.38s
```
Section 14's mutations were applied to `tests/conftest.py` before the commit and reverted. The committed file equals
the original kept before them (sha256 `86945d56…` both):
```
$ diff <original> tests/conftest.py    # mutation M1: the two setdefault lines deleted
...
FAILED tests/test_thread_pin.py::test_conftest_pins_a_run_started_without_the_pin
1 failed, 2 passed in 4.29s
$ diff <original> tests/conftest.py    # mutation M2: torch imported before the two setdefault lines
...
E         E        +  where 16 = <built-in function get_num_threads>()
...
FAILED tests/test_thread_pin.py::test_conftest_pins_a_run_started_without_the_pin
1 failed, 2 passed in 4.09s
```
Test 2 kills both mutants. M2 shows why the pin must come before the first import of torch: the child's torch read
the unset variables and took 16 threads.

Gates, with `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `LC_ALL=C.UTF-8`:
```
$ bash scripts/check_english.sh tests/conftest.py tests/test_thread_pin.py docs/notes/DEFERRED.md
exit=0
$ bash scripts/check_test_hygiene.sh tests/conftest.py tests/test_thread_pin.py
exit=0
$ bash scripts/claude_guard.sh --frozen-only
exit=0
$ git show --stat --format= 6c0e1c7
 docs/notes/DEFERRED.md   |  2 +-
 tests/conftest.py        | 24 +++++++++++++++++++
 tests/test_thread_pin.py | 62 ++++++++++++++++++++++++++++++++++++++++++++++++
 3 files changed, 87 insertions(+), 1 deletion(-)
```

### B.1, R3: the P8.4b campaign's cells

*Corrected on 2026-12-08 and 2026-12-09: four statements of B.1 are wrong. The master's correction of fact,
the gap paragraph and the list of what B.1 got wrong are in the section "Step 2, phase 1" below. B.1's text is
kept here as it was reported.*

Ruling D, R3, for `p8_4b_rederivation.json`: "step 2 first reports, read only, which numbers of the paper rest on the
P8.4b campaign's cells, and whether the cells have a recorded check that they reproduce the committed `att_ours`
under `==`". A read-only subagent started on this was stopped at a usage limit before it reported. Nothing of it is
used. Every fact below comes from a command run in this session, read only. The one script that is more than a
command, `step2/perturb_register_check.py`, is in the scratchpad.

**The campaign on disk** (`/home/filip/rltraffic/output/p8_4b_rederivation/`):
- 38,500 `cell_*.json` files over 12 (scenario, tier) pairs: 22,800 on hz1x1 and 15,700 on grid4x4.
- `campaign_manifest.json`: `n_cells` 38,500, file sha256 `9a618ec2…`.
- `CAMPAIGN_COMPLETE`: carries the manifest's `declared_cells_sha256`, `1f29b469…`.
- Every cell has the same 24 keys. None records a commit, a tree flag or a command, and neither do the manifest and
  the completion marker.
- The cells were written on 2026-08-31 between 01:38:08 and 20:34:43 (file times). Eight commits changed the runner,
  `offline/att_rederivation.py`, from just before the first cell to the last change inside the window, all ancestors
  of `main`: `b0507a6` (01:30:20), `40beb68`, `c4d8e87`, `ff8fc80`, `c574a5d`, `2be2324`, `fd3c4c1` and `64b434d`
  (17:16:00). The record does not say which of them each worker ran. The handover packet's command runs the workers
  from the worktree `/home/filip/rltraffic-p84b-g0` (`docs/returns/P8.4b-campaign-handover.md`, "What to run").

**The second question first: is there a recorded check under `==`? Yes, in four places.**
1. **The runner refuses before it writes.** `assert_reproduces_committed` raises unless the re-derived `att_ours`
   equals the committed value under `==`; its docstring says "`==` and not `isclose`". The runner writes a cell only
   after the call returns, with `committed_att_ours` and `reproduces_committed: true`. Each of the eight runner
   commits has the call, the `==` test and then the write (at `b0507a6`, lines 1113 and 1121; at `64b434d`, 1261 and
   1293). The guard was there for every cell: `b0507a6` at 01:30:20, the first cell at 01:38:08.
2. **The cells.** All 38,500 carry `reproduces_committed: true` and an `att_ours` equal to their `committed_att_ours`
   under `==` (counted in this session).
3. **The record.**
   - The P8.4b packet, `docs/returns/P8.4b.md`. Section 4b: "38,500 of 38,500 cells, 0 refused, every one
     reproducing its committed `att_ours` exactly". Section 5: "verified independently by the author against the files
     on disk".
   - The review, `docs/reviews/P8.4b.md` (`6339bd1`): "every cell carries `reproduces_committed: true`". It
     re-derived the verdicts from the cells by a route that imports nothing from the module.
4. **Every later reader refuses a cell without it.**
   - `corrective_report._joined_row` builds P9.1's records. It requires `reproduces_committed is True` and an
     `att_ours` equal under `==` to the committed artifact's.
   - `iql_correction._p8_4b_rows` serves P5.2c's pinned loader and P9.3, with the same requirements.
   - `iql_correction.assert_p8_4b_campaign` recomputes the campaign's digest from the manifest. It compares it with
     `CAMPAIGN_COMPLETE`'s and with the pin.

**What the check does not establish.** It checks `att_ours`, the number each cell reproduces. It shows that each
cell loaded the policy and rolled the episode that produced the committed number. It does not check `att_engine`, the
number the campaign added, which had no committed value to match. The per-second observer measured it in the same
rollout, on code whose commit no cell records, and the artifact records `code_dirty: true`.

**`att_engine` re-measured on committed code: 500 of the 38,500 cells.** Gate G-A26c compared `att_engine` and
`att_ours` of 500 new evaluations of P4's five K = 20 checkpoints on the 100 held-out draws with
`p4_k20_att_engine_rows.json`, under `==`: 500 compared, 0 differing, `passed: true`.
- The gate's record is `output/p5_3c/reference_gate.json`, sha256 `8e31278d…`, the value
  `p5_3c_context_sweep.json#/reference_gate` pins.
- The gate pins the K = 20 file's sha256, `b36b8c77…`, which is the committed file's.
- The evaluations ran at `9c4603ca` (`p5_3c_context_sweep.json#/provenance`). The runner there refuses a chunk whose
  `code_dirty` is not false (`offline/context_sweep.py` at `9c4603ca`, lines 2249–2250).
- The file's 500 rows are copies of the P8.4b cells `cell_hz1x1_dt_at_mappo1000_seed*_draw*.json`. Each row names its
  cell and the cell's sha256; all 500 cell files have that sha256 and the row's values today. The manifest's sha256
  equals the one the file records.

No other re-measurement of the cells' `att_engine` was found.

**The artifact's two versions.**
- `p8_4b_rederivation.json` was added by `5986f4b` (2026-08-31 22:40), whose provenance records `b1cb0886…` with both
  flags true.
- It was rewritten by `2873c11` (2026-09-01 11:47, "BL-2 EXECUTED"), whose provenance records `3f8d0490…` with both
  flags true.
- The review (`6339bd1`, 2026-09-01 01:10) regenerated the first version's `contrasts` block byte for byte.
- The second version adds `pooling` and `pooling_applies` to each of the eight contrasts and changes nothing else in
  the block (compared in this session).

So every verdict value in the version on `main` is one the review regenerated. The eight pooling blocks were not part
of that regeneration. Pooling applies only to V3 (`n_pooling_applicable` 1), and its verdict does not depend on it
(`n_pooling_dependent` 0).

**The first question: which numbers rest on the cells.** Every creation-clock number (`att_engine`, the primary
definition on hz1x1 and grid4x4 under Rule R) of a cell from before P9.1: P4.4–P4.7's on hz1x1, P5.1–P5.2's on
grid4x4. Numbers that do not rest on the cells:
- the entry-clock numbers (`att_ours`) of the same cells: they come from the committed artifacts, and the cells
  reproduce them;
- the numbers of P9.1's new cells, of the context sweep's own cells, of SUMO, of the demand shift and of the compute
  measurement.

The committed files that carry the cells' values:

| file | what it takes from the cells | how the copy is tied to the cells | plan class |
|---|---|---|---|
| `p8_4b_rederivation.json` | V1–V5 under both definitions | the review's regeneration (first version) | S, R3 |
| the five `p9_1_*` files | `att_engine` and A11(b)'s companions of 69 record sets, 33,700 records: 38 re-rolled hz1x1 sets of P4.4–P4.7, 28 grid4x4 sets of P5.1–P5.2 read through P5.2c's loader, 3 constructed mixture references | each of the 33,700 records equals a cell on (seed, draw, `att_ours`, `att_engine`) under `==` (this session) | S, R6; rebuild P(g) |
| `p4_k20_att_engine_rows.json` | 500 rows: hz1x1, `dt@mappo1000`, K = 20 | each row's cell sha256; G-A26c | S, R3 (ruled: the G-A26c record) |
| `p9_2_sumo_anchors.json` | grid4x4 behaviour at MaxPressure and fixed time, per draw, both definitions; the CityFlow side of its H3 readings | each draw's cell sha256 | P(g) |
| `p5_2_statements.json`, `p9_3_old_cells.json`, `p5_2b_iql_correction.json` (its original cell), `p5_3b_decomposition.json` | values read from `output/p8_4b_rederivation/` when each file was built | P5.2c's and P9.3's loaders refuse a row without the reproduction; the decomposition was not checked here | P(a) |
| `p8_1_final_statistic.json` | values computed from the `p9_1_*` records | its recompute test, from the committed records | P(d) |

A 70th record set, `p5_2b:iql@random`, names "P8.4b's rows" in its source. Its `att_engine` comes from P5.2b's own
run of the same runner (`output/p5_2b/rederivation/`), not from the campaign, and none of its 500 records matches a
campaign cell. `p5_3b_nortg.json` names `output/p8_4b_rederivation/` as the place its reused `dt@random` rows live;
that link was not traced further here.

**In the register** (`LOGIC_M2.md` 2.21), three mechanical routes:
1. **Rows citing `p8_4b_rederivation.json`:** 2, 3, 13.
2. **Quantities of `p8_1_final_statistic.json` with an arm on a campaign set's creation clock**, grouped by the
   quantity's own `row` field: rows 1, 2, 3, 5, 12, 16, 27 and 31. Row 1 has 4 such quantities of its 6, row 2 has 2
   of 4, row 3 has 4 of 8, row 31 has 39 of 80, and rows 5, 12, 16 and 27 have all of theirs (1, 2, 1 and 1). Rows 8,
   9, 10 and 23 have none, and neither does the group labelled "2-3".
3. **The `register_check` names a row's Evidence cell cites, by perturbation.** The script is
   `step2/perturb_register_check.py` in the scratchpad. In a scratch copy of `docs/data`, every record of the 69
   campaign sets, and the grid4x4 CityFlow anchors, had its `att_engine` moved by an offset specific to its set and its
   draw. That was done in two independent draws, so no difference, ratio, ordering or equality between two moved sets
   survives by chance. The port ran on the original and on each copy. A cited name counts when any value under it
   moved. Values under the cited names moved in rows 1, 2, 3, 4, 5, 6, 7, 12, 16, 17, 20, 21, 25, 26 and 31. They did
   not move in rows 9, 10, 11 and 14 (`transfer_sumo_seconds`), 18 (the hz4x4 keys), 23 (the hz4x4 keys; in
   `fixed_time_replay`, only the hz1x1 and grid4x4 DT counts moved, not hz4x4's), 24 or 29 (`demand_shift`). Every
   `att_ours` twin of a moved key stayed put.

The result per row:
- **At least one number traced to the cells: 17 rows.** 1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 20, 21, 25, 26, 27, 31.
  Row 13's only route is `p8_4b_rederivation.json`, and rows 2 and 3 have it besides the other two. The other 14 rows
  are reached only through other files: the `p9_1_*` records, the final statistic and `register_check`. In row 20
  the values that moved are the ones it cites "for the scope"; its own fresh-random-tier keys did not move.
- **Not resolved by these routes: 9 rows.** 9, 10, 14, 15, 18, 19, 22, 23, 30. Each cites a file that holds cell values
  (`p9_2_sumo_anchors.json`, a `p9_1_*` file's own summary keys, `p9_3_old_cells.json` or a `p5_3b_*` file), and the
  routes above do not reach the row's own numbers.
- **No route: 5 rows.**
  - 8: its numbers are the sweep's own cells; its gate's reference is the 500 cells above.
  - 11: its only key, `transfer_sumo_seconds`, did not move.
  - 24 and 29: only `demand_shift` keys, which did not move.
  - 28: it cites no file.

The row-level result rests on the final statistic's own `row` labels and on the scratch port. The port's output equals
the paper track's `register_check.json` on all 37 of its keys (D, below). A value that did not move under two
independent perturbations very probably does not depend on the cells; that is not a proof. The paper track owns the
register and can check the result.

**What this changes** (nothing is decided here):
1. **The plan's reading of `p8_4b_rederivation.json`** (section 6, R3) says the review "regenerated the contrasts
   block byte for byte". The review regenerated the first version's block, and the version on `main` adds only the
   pooling fields. The reading also does not say that the guard on `att_ours` predates every cell, or that no record
   says which of eight commits rolled each cell, though all eight are on `main`.
2. **Register rows' evidence.** Ruling D (R3) limits the tree note to rows 2, 3 and 13 until this report. The cells'
   `att_engine` reaches at least 17 rows, and 14 of them only through other files: the `p9_1_*` records, the final
   statistic and `register_check`.
3. **Classes.** The plan classes a file by its own writer. Two files carry the campaign's flag and are held at S under
   R3. The files that copy or compute from the same cells are P(a), P(g) or P(d) (table above). Whether R3 on the
   campaign reaches them is a question for the master.

**Options for the master** (options only; they are not exclusive):
- (r1) Close R3 for the campaign on the record above. The reproduction of `att_ours` is proven per cell; `att_engine`
  stands as support, re-measured on committed code for 500 cells (G-A26c). The inventory notes, on each file that
  copies the cells, which of its numbers are old cells' creation-clock numbers. No class changes.
- (r2) Carry R3 to every file that copies or computes from the cells. `p8_1_final_statistic.json`,
  `p9_2_sumo_anchors.json`, `p5_2_statements.json`, `p5_2b_iql_correction.json`, `p5_3b_decomposition.json` and
  `p9_3_old_cells.json` move to S until the gap closes. One of R1.1's two summary files (ruling H) would then not be
  P(d).
- (r3) Re-measure a declared sample of the cells on committed code, under `==` on both definitions, as G-A26c did for
  500. This is a run; its size and cost are not estimated here.
- (r4) Re-run the whole campaign on committed code. This is a run; the P8.4b packet's own wall-time estimate was
  withdrawn (`docs/returns/P8.4b.md` section 5).

Ruling D's (c) for rows 2, 3 and 13 stands until the master rules.

### B.2, D9: the cause of `p9_2_demand_shift_audit.json`'s `git_dirty` flag

Ruling I, D9; ruling D, R3: "the cause of the flag is found in step 2, read only (D9), and `p9_2_demand_shift.json`
follows the outcome". A read-only subagent surveyed it. Every claim below that carries the finding was re-checked in
this session, and one of the subagent's attributions is corrected: the packet passage it cited concerns the gate
record, not the audit.

The evidence:

- **The file.** Its top level records `git_commit` `bdf07ac5527670c74e127e89ce063a8e0138e934`, `git_dirty: true` and
  `passed: true`. Nothing else about the tree is recorded: no dirty paths, no time, no command, no machine. Its
  `files/*/config` paths name the P9.2 worktree, `/home/filip/rltraffic-p92`.
- **The writer at `bdf07ac5`.** `offline/demand_shift.py` builds the record with `**tc._git_provenance()` (line 353).
  `offline/transfer_curve._git_provenance` (line 894) runs `git -C <code root> status --porcelain` (lines 880 and
  902; `_REPO_ROOT`, line 541, is the repository root above `offline/`). Its docstring says "untracked files included"
  (line 898). It reads the code root, not the process's working directory.
- **The commit that added the file**, `cd8031f` (2026-10-15 22:58:25), came 72 s after `bdf07ac5` (22:57:13) and adds
  only this file. Its message ends: "git_dirty true is the sandbox's eleven dotfile bind mounts (packet)".
- **The P9.2 plan, written before the audit** (`docs/plans/p9.2.md` at `f1614b4`, 2026-10-15 21:35:43): "Inside the
  sandbox `git status` lists eleven dotfile paths (`.bashrc` …, character devices bound to `/dev/null` by the
  sandbox); they do not exist outside it, so in-session `_git_provenance()` reads `git_dirty: true`".
- **The packets.** `docs/returns/P9.2-preflight.md` (lines 43–44) and `docs/returns/P9.2-code.md` (line 430) give the
  same cause for the same session's **gate record**, which the same helper wrote; neither names the audit's flag. The
  preflight packet's section 2 records the audit's command, `python -m offline.demand_shift audit --scratch
  $TMPDIR/pf_audit`, whose scratch directory lies outside the tree.
- **File times** in `/home/filip/rltraffic-p92` (`stat`, read only). The audit was born at 22:58:04.888. The two
  packets were born at 23:24:51 and 23:25:37, after it, so neither was an untracked file when the flag was read.
- **The audit's code.** `run_audit`, `audit_file`, `_draw_check`, `_route_check`, `_scenario_dir` and
  `source_flow_sha256` are byte-identical in `offline/demand_shift.py` at `bdf07ac5` and at `dafa3eb`, the commit of
  the campaign's clean run (`ast` source segments compared). `bdf07ac5` is an ancestor of `dafa3eb`.
- **The same mechanism in this session.** This worktree's root holds eleven character devices bound to `/dev/null`
  (`.bash_profile` … `.zshrc`), which `git status --porcelain` lists as untracked; the step-1 report noted them.
- **`p9_2_demand_shift.json`.** Its own `git_commit` is `dafa3ebcc120bf88539fa8ad00f3d848a908d693` with
  `git_dirty: false`, and all 18,600 cells record that pair. Its `audit/sha256` equals the committed audit's sha256
  (`202b7357…`), and `audit/record` copies the audit, flag included. It reads no P8.4b cell.

The subagent also read two things that were not re-checked here:
- the P9.2 worktree's reflog: HEAD did not move between `bdf07ac5` and `cd8031f`, and no stash entry exists;
- the modification times of the 1,375 files tracked at `bdf07ac5`: 1,348 unchanged since before the commit and equal
  to its blobs. `offline/demand_shift.py` is among the 27 rewritten later.

**The finding.** The cause was recorded at the time: the commit that added the audit attributes its flag to the
sandbox's eleven placeholder dotfiles, which the writer counts as untracked files. It is not proven:
- no `git status` output from that session was saved, so another untracked path cannot be excluded;
- no record excludes a change to tracked code at the moment of the audit, though nothing points to one.

A re-run of `demand_shift audit` at `bdf07ac5` from a clean worktree outside the sandbox, compared field by field,
would settle it: only `git_dirty` and the absolute `files/*/config` paths should differ. That is a run, and it is not
done here.

**What it changes** (nothing is decided here):
- **The plan's reading of `p9_2_demand_shift_audit.json`** (section 6, R3) says: "The cause was not found in this
  survey." The cause is now found, in the add commit's message. Section 6's option (c), "read the flag as
  untracked-only, which needs evidence that has not been found", now has that evidence, at the strength above.
- **Its class** stays S under section 2.2 ("A flag that says `true` is never proof, whatever else exists"), unless the
  master rules otherwise, as ruling D did for `p8_4a_admission_escalated.json` ((c), as its writer defines the flag).
- **`p9_2_demand_shift.json` follows the outcome.** If the found cause resolves R3 for it, it takes its strongest
  class, section 5.2's P(g) rebuild (`P9.2.md` P3.6, at `9364a1f`): S → P(g), and the counts become P(g) 2, S 39. If
  not, it stays at S (R3). R3's option (r2) above would move `p9_2_sumo_anchors.json` the other way; the two
  combine.

### Addition 6: CI run #599's `junit.xml`

The master's addition 6 asks whether #599's `junit.xml` is in `output/p8_1_scratchpad` or
`output/ci_runs/p8_1_ceiling`, and whether it records `tests/test_p8_1_recompute.py`. It is in both, and it does:

| leg | path under `/home/filip/rltraffic/` | sha256 |
|---|---|---|
| ubuntu-22.04 | `output/ci_runs/p8_1_ceiling/46488944336/ci-artifacts-ubuntu-22.04/junit.xml` | `9c9938220701e1575cbe4278bc8365ad4613dacb2fbeb28ead75ee145e8eb55c` |
| ubuntu-24.04 | `output/ci_runs/p8_1_ceiling/46488944336/ci-artifacts-ubuntu-24.04/junit.xml` | `18e63cb64e76c29129885f5c4fc172e20d8da847b31a0928de1cfc0780e0f69a` |

- `output/p8_1_scratchpad/7049d70c-3cf1-4430-8590-40cade369f4f/scratchpad/ci_runs/46488944336/` holds two `junit.xml`
  files with the same two sha256.
- Each leg's suite records 4,854 tests, 0 failures, 0 errors and 501 skipped.
- Both test cases of `tests/test_p8_1_recompute.py` carry no failure, error or skip element, so they passed:
  `test_the_plan_s_generator_seeds_and_replicate_count` and
  `test_the_committed_final_statistic_is_recomputed_byte_for_byte`.

C's declaration cites both legs by path and sha256 as the record that CI ran the test. #600 stays support. Not
written yet: C is not built.

### D, prepared and not committed: `register_check`

- **The paper track's script.** `register_check.py` under `RLTRAFFIC_PAPER_DIR` has the sha256 the brief names,
  `e42e93d4…`. Run on this worktree's `docs/data`, it reproduces the paper track's `register_check.json`
  (`/home/filip/rltraffic/paper/register_check.json`, sha256 `4738222a…`) byte for byte.
- **The port.** It is in the scratchpad, at `step2/register_check_port.py`, not in the repository. Run on `docs/data`,
  its output equals that `register_check.json` value for value on all 37 of its keys. The same 37 keys, serialised as
  the paper track serialises them, equal its bytes.
- **What the port adds.** `format_version`, `ported_from` and `inputs`, and two keys computed from `docs/data` only:
  - **Problem 22 (rows 9 and 10).** `offline.dt_gate.wilcoxon_signed_rank` on P7.3d's per-draw e_sumo, the
    registered arm minus fixed time. Every difference has one sign. The two p values reproduce both the register's
    print (4.0 × 10⁻¹⁸ and 8.5 × 10⁻¹⁸) and the paper track's recomputation (3.96 × 10⁻¹⁸ and 8.46 × 10⁻¹⁸):
    - 100 draws: p = 3.9559116088995575e-18;
    - 98 draws, without draws 1020 and 1042: p = 8.459913539251515e-18.
  - **Problem 24 (row 11).** P7.3a's calibrated prompt minus the source-domain prompt, e_sumo, per draw over the five
    seeds, both at the register's printed digits:
    - mappo1000: +0.45 [−0.88, +1.78] s;
    - mix50: +4.29 [+0.29, +8.29] s.
- **Before D is committed:** the port's `printed_in_the_register` field for problem 22 quotes only the rows' print. It
  will quote the recomputed print beside it.

### Not done in this step

- C, D, E, F, G and H, and the two whole-suite runs: NOT RUN.
- Once the gated tests land, CI should observe 505 skips: shallow_checkout 9, paper_register 4, campaign_output 128.
  That is the brief's count; nothing has observed it.

### This commit

```
$ git diff --cached --stat HEAD     # HEAD = 6c0e1c7
 docs/returns/EVIDENCE_INVENTORY.md | 424 ++++++++++++++++++++++++++++++++++++-
 1 file changed, 422 insertions(+), 2 deletions(-)
```

Gates, run by `gates_step2b.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1` and `LC_ALL=C.UTF-8`. The whole-tree hygiene gate ran again because `tests/` changed in A; it took
about 21 minutes. The English gate then ran a second time on the committed bytes of the packet, whole tree and packet
alone, with the same output.
```
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
$ bash scripts/check_english.sh docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the packet) exit=0
$ bash scripts/check_test_hygiene.sh docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the packet) exit=0
$ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
## guard gate: hygiene
findings=16 baseline=16
OK guard-gate[hygiene]: findings=16, no regression against baseline
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only the packet changed? Y: the stat above.
- Zero modifications to frozen files, and zero new dependencies? Y.
- Nothing written under `output/` or `paper/`? Y: no file under `output/` changed in the 26 hours before this commit,
  and `paper/` was read only through `RLTRAFFIC_PAPER_DIR`.
- Every number produced by a command run in this session? Y: read-only commands and the scratchpad scripts named
  above, run on 2026-12-08.
- Tests executed? Y for A: the outputs above. N for this commit: it adds no code and no test, and the whole suite
  was NOT RUN.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during step 2. It was not followed (`CLAUDE.md` §4b), in `6c0e1c7` or in this commit.

## Step 2, phase 1 (2026-12-08 and 2026-12-09): the master's verdict, and the re-roll of the rest of the campaign

**Status:** IN PROGRESS. The paper master's verdict of 2026-12-08 accepted A and B, with one correction of fact to
B.1, and ordered a re-measurement of a declared sample of the campaign's cells. On 2026-12-08 the session stopped before
its first commit. The records under `output/` showed that 18,705 of the campaign's cells had already been re-rolled on
committed code. That contradicted the correction's last paragraph, B.1 itself and the brief's premise for
`output/p5_2b/rederivation` (findings F1–F3 below). On 2026-12-09 the master accepted F1–F3 and replaced the sample with
a re-roll of the rest of the campaign. Phase 1 builds the re-roll's module and its declaration in five commits, then
stops. The author runs the re-roll and the demand-shift audit's re-run. Phase 2 and parts C–H follow after the run.
On 2026-12-09 phase 1's five commits were made, and the step stopped for the author's run.

**CI for `b592d9d`.** Run #606 (`48149871676`): success on both legs and on libc-matrix. Each leg: 4,356 passed,
501 skipped, 0 failed; English 4 and hygiene 16, no regression against the baselines. Run #600 at `d5a489d` had 4,353
passed and 501 skipped on each leg. The three tests more are those of `tests/test_thread_pin.py`.

### The paper master's verdict of 2026-12-08 on A and B (quoted)

> THE VERDICT. Part A is accepted. Both reports of part B are accepted, with one correction of fact to B.1. Accepted
> unchanged: addition 6 (#599's junit.xml for both legs, cited by path and sha256; #600 stays support) and the prepared
> register_check (37 keys; problems 22 and 24), committed in D with both p-values of problem 22 side by side.

### The correction of fact to B.1, points 1–3 (the master's, 2026-12-08, unchanged)

> 1. The cells' att_engine was not measured by the per-second observer. It is CityFlow's own reading, att_engine =
> float(env._eng.get_average_travel_time()), taken in probe_episode (offline/admission_probe.py) at the horizon of the
> same episode whose att_ours the cell reproduces under ==, after the rollout and before env.close(). The runner
> attaches no observer; offline/att_rederivation.py's header at b0507a6 and at 64b434d says "the re-derivation does not
> observe".
> 2. offline/admission_probe.py has the same blob, e5439423f048c8246572a59bb090d810bbfb0fea, at all eight runner
> commits, at 9c4603ca (G-A26c) and at d5a489d; its last change is cf569af (2026-08-29), before the campaign.
> offline/engine_att_reference.py (env_settings_for, build_factory) changed inside the campaign window only in b1cb088,
> where one entry of its __all__ list became a comment.
> 3. The code_dirty and git_dirty flags of p8_4b_rederivation.json were read when the summary was written (code_root
> /home/filip/rltraffic-p84b-g0, commit 3f8d0490; runtime.measurement_git_commits is empty), not when the cells were
> rolled. The cells record no flag. The helper counts every path outside docs/ as code, so untracked files at the root
> would also set code_dirty; what set it then is not recorded.

Checked in this session against the repository, read only:
- Point 1: `att_engine = float(env._eng.get_average_travel_time())` is `offline/admission_probe.py:558`, and
  `env.close()` follows at line 560. "the re-derivation / does not observe" is lines 86–87 of
  `offline/att_rederivation.py` at `b0507a6`, `64b434d` and `d5a489d`.
- Point 2: `git rev-parse <commit>:offline/admission_probe.py` gives `e5439423…` at `b0507a6`, `40beb68`, `c4d8e87`,
  `ff8fc80`, `c574a5d`, `2be2324`, `fd3c4c1`, `64b434d`, `9c4603ca` and `d5a489d`. The file's last change is `cf569af`
  (2026-08-29 21:45:21 +0200). The campaign's cells were written from 2026-08-30T23:38:08Z to 2026-08-31T18:34:43Z.
  Inside that window, `engine_att_reference.py` changed only in `b1cb088`, whose diff turns the `__all__` entry
  `"PerSecondEngineObserver"` into a comment. The file's previous change, `e4ba53c` (2026-08-30T22:47:29Z), is about
  51 minutes before the first cell.
- Point 3: `p8_4b_rederivation.json#/provenance/code_provenance` holds `code_root` `/home/filip/rltraffic-p84b-g0`,
  `git_commit` `3f8d0490…`, `code_dirty` true and `git_dirty` true. `#/provenance/runtime/measurement_git_commits` is
  `[]`. The helper, `admission_probe._git_dirtiness`, reads `git status --porcelain`, which lists untracked files. It
  counts as code every path that does not start with `docs/` (`_NON_CODE_PREFIXES`).

### The gap paragraph (the master's, 2026-12-09, verbatim; it replaces the correction's last paragraph)

> No commit was recorded; att_ours reproduced in every cell under ==. 18,705 cells were re-rolled on committed code,
> with the commit recorded at the time, and every one was equal under ==: 18,200 by P9.1 at c58afb8, on every field
> except seconds and seconds_rollout (its driver refused changes to tracked files, a HEAD that is not the commit, a
> branch and a module loaded from outside the tree; it did not check untracked files); 500 by gate G-A26c at 9c4603ca,
> on att_engine and att_ours (context_sweep refuses a dirty code tree on the cell path); 5 by P5.2b's preflight at
> a71a72cf (preflight.json records dirty: false). The other 19,795 were not re-rolled, both arms of the thesis number
> among them.

### What B.1 said that is wrong

B.1, committed in `b592d9d`, says four things that the correction and F1–F3 replace. The errors are the session's.
- "The per-second observer measured it in the same rollout": wrong, see point 1. The runner attaches no observer, and
  `att_engine` is CityFlow's own reading at the horizon.
- "the artifact records `code_dirty: true`", given as if it described the cells: wrong, see point 3. The flags were
  read when the summary was written, and the cells record none.
- "`att_engine` re-measured on committed code: 500 of the 38,500 cells" and "No other re-measurement of the cells'
  `att_engine` was found": wrong, see F1–F3. 18,705 cells were re-rolled on committed code, and every one was equal
  under `==`.
- The files table treats all 69 record sets of the five `p9_1_*` files as copies of the cells. For the 38 hz1x1 sets
  they are not. `corrective_round.roll_old_cells` re-rolled those cells into `output/p9_1_runs/old_cells/hz1x1`, and
  `corrective_report.old_hz1x1_rows` reads the records from there, not from the campaign directory. Under decision 3
  of 2026-12-09, a number read from these re-rolls gets "no" in the R3 field.

### Findings F1–F3 (the stop report of 2026-12-08, accepted on 2026-12-09)

`step2/phase1_survey.py` in the scratchpad recomputes them; it reads `output/` only and writes nothing. Its output was
kept beside it as `phase1_survey.out`.

- **F1. P9.1 re-rolled 18,200 of the campaign's cells: 38 whole hz1x1 groups.**
  - Where: `output/p9_1_runs/old_cells/hz1x1`, written by `corrective_round.roll_old_cells` through `run_campaign`
    with P8.4b's own builder (`factory_builder=None`).
  - When: from 2026-11-05T22:47:45Z to 2026-11-06T16:46:29Z. That is inside P9.1's evaluate sessions; all three
    token lines in `output/p9_1_runs/evaluate_capture.txt` name `c58afb8`, an ancestor of `main`, and the detached
    run tree `/home/filip/rltraffic-p91-run-d`.
  - The guard: the driver at `c58afb8` (`offline/campaigns/p9_1_corrective.sh`) prints the token line at line 145,
    after its refusals. It refuses changes to tracked files (line 110, `git status --porcelain
    --untracked-files=no`), a HEAD that is not the commit (line 111), a branch (lines 112–113) and a module loaded
    from outside the run tree (lines 118–119).
  - The values: every one of the 18,200 equals the campaign cell of the same name in every field except `seconds`
    and `seconds_rollout`, `att_engine` included. `seconds` differs in all 18,200, so they are re-rolls, not copies.
  - The committed records: P9.1's files cite these re-rolls 28,700 times ("att_engine and companions re-rolled,
    reproduces committed att_ours"): 18,200 in `p9_1_iql_targets.json`, 4,000 in `p9_1_mixture.json`, 4,000 in
    `p9_1_budget.json` and 2,500 in `p9_1_random_fresh.json`.
- **F2. P5.2b's preflight re-rolled 5 grid4x4 campaign cells:** `iql@random`, seed 101, draws 1000–1004, in
  `output/p5_2b_runs/preflight_20261006T195405Z/reproduce_p8_4b`. They were written on 2026-10-06 between 19:54:57Z
  and 19:55:05Z. `preflight.json` records `git`: code root `/home/filip/rltraffic-p52b`, commit `a71a72cf…` (an
  ancestor of `main`), `dirty` false. All five equal the campaign's in every field except the two times. No
  `docs/data` file names the directory.
- **F3. `output/p5_2b/rederivation` has its own commit, recorded at the time.**
  - Its 500 cells were written on 2026-10-07 between 16:12:06Z and 16:28:45Z. That is inside the run whose token line
    (`output/p5_2b_runs/correction_capture.txt`) names `4e849fa4…`, an ancestor of `main`, and the run tree
    `/home/filip/rltraffic-p52b-run`.
  - The driver at `4e849fa4` (`offline/campaigns/p5_2b_correction.sh`) prints that line at line 147, after its
    refusals: changes to tracked files (line 101), a module loaded from outside the tree (lines 107–108), a HEAD that
    is not the commit (line 133) and a branch (lines 134–135).
  - Its file names are the campaign's grid4x4 `iql@random` names, but none of its 500 cells is equal to the
    campaign's. It measured the corrected IQL policy, so it re-measures nothing of the campaign.
- **In sum:** 18,705 cells were re-rolled on committed code with the commit recorded at the time: 18,200 by P9.1,
  500 by G-A26c (hz1x1 `dt@mappo1000`, not among P9.1's 38 groups) and 5 by the preflight. Every one was equal under
  `==`. The other 19,795 were not re-rolled: 4,100 hz1x1 cells in 9 groups (`bc@mappo1000`, `bc_any_20`,
  `bc_best2_20`, `bc_best2_all`, `bc_top10@mappo1000`, `bc_worst2_20`, `iql@mappo1000`, `mappo500`, `maxpressure`)
  and 15,695 of the 15,700 grid4x4 cells.

**The directories under the brief's rule (a)**, with the record made at the time and the treatment the stop report
proposed:

| directory under `output/` | cells | record made at the time | treatment proposed |
|---|---|---|---|
| `p8_4b_rederivation` | 38,500 | none | re-measured |
| `p5_2b/rederivation` | 500 | token line `4e849fa4`, with the driver's guard | out (ruled 2026-12-09) |
| `p5_2b_runs/preflight_20261006T195405Z/reproduce_p8_4b` | 5 | `preflight.json`: `a71a72cf`, `dirty: false` | reaches no `docs/data` file; evidence only |
| `p9_1_runs/old_cells/hz1x1` | 18,200 | token lines `c58afb8`, with the driver's guard | not re-measured |
| `p9_1_runs/eval_ii/hz1x1` and `grid4x4` (A27's arms) | 13,500 + 13,000 | token lines `c58afb8`, with the driver's guard | not re-measured |
| `p9_4_runs/eval_ii` | 500 | token line `f2e1a5f6`, with the driver's guard, which also checks ignored files | not re-measured |
| `p9_4_scratchpad/reviews/B/q5` and `D/e2a` (review re-runs) | 2 + 500 | none | reach no `docs/data` file; outside the rule |
| `demand_shift` (P9.2; it reuses the per-cell body without `run_campaign`) | 18,600 | `p9_2_demand_shift.json`: `dafa3eb`, `git_dirty: false` | not re-measured |
| `sumo_anchor_rescore` (P9.2; the same kind of reuse) | not counted | `p9_2_sumo_anchors.json`: `03b722cf`, `git_dirty: false` | not re-measured |
| `context_sweep.run_campaign_cell` (P5.3c; the same kind of reuse) | not counted | `p5_3c_context_sweep.json#/provenance`; the runner refuses a chunk whose `code_dirty` is not false | not re-measured |

Left outside the rule, which the author may widen: `nortg_campaign`, `hz4x4_ladder`, `hz4x4_phase_b`,
`engine_att_reference`, `rtg_calibration` and P8.4a's own campaign. They call `probe_episode` through their own
per-cell code, not through `rederivation_env_settings` or `build_cell_factory`. The rulings of 2026-12-09 add nothing
beyond the P8.4b campaign.

### The rulings of 2026-12-08 on R3 and D9 (quoted)

> RULING R3: (r1) with (r3) added.
> 1. Classes unchanged (r1): a file's class is about the moment of its own writing (plan section 2.2). (r2) is
> rejected: it would carry the measurement's gap into every copy's class. Instead the inventory gives every file and
> every register row the field "rests on creation-clock values of the P8.4b cells: yes or no", with the route. The
> measurement's own evidence is described once: no commit recorded; att_ours reproduced in every cell under ==;
> att_engine re-measured on committed code for a stated number of cells (G-A26c's 500 and the sample below).
> 2. A re-measurement of a declared sample (r3), before the module-1 gate. Task 1.4 is done only after it, at zero
> differences. (r4) is not an option now.
> 3. Register rows: ruling D's (c) for rows 2, 3 and 13 stands, and the tree note covers every row that rests on the
> cells. In C, each of the nine unresolved rows (9, 10, 14, 15, 18, 19, 22, 23, 30) gets yes or no by tracing the
> fields its numbers come from; no row is left without an answer. No route is not "no": row 28 cites no file, but its
> numbers come from rows 1–4, 12, 16 and 27 (its Evidence column), so it rests on the cells. Rows 8, 11, 24 and 29:
> no, with the reasons of your report. Trace also the dt@random rows of p5_3b_nortg.json.

> RULING D9.
> 1. p9_2_demand_shift_audit.json: reading (c), as p8_4a_admission_escalated.json. The cause was recorded at the time
> (cd8031f, 72 s after the audit), P9.2's plan described the mechanism before the audit (f1614b4), it is visible
> today, and the audit's code is identical at bdf07ac5 and dafa3eb. The file stays S: a true flag is never evidence.
> 2. p9_2_demand_shift.json: its 18,600 cells record clean code and its flag is a copy of the audit's, so the R3 gap
> closes: S → P(g). Classes: P(d) 1, P(g) 2, P(a) 35, P(a+b) 1, S 39, N 16 (94 files).
> 3. An extra check, in the author's same session as (r3): the demand-shift audit re-run at bdf07ac5, in a fresh
> worktree outside the sandbox, with git status --porcelain printed before the start, compared field by field with
> the committed file. Only git_dirty and the absolute paths files/*/config may differ. If anything else differs, D9
> returns to the master and p9_2_demand_shift.json goes back to S.

On D9.1's "the audit's code is identical": compared in this session with `ast` source segments, every top-level
name of `offline/demand_shift.py` that `run_audit` reaches (13 names) is identical at `bdf07ac5` and at `dafa3eb`.
The module as a whole differs (blobs `44266aab…` and `38879367…`): its CLI (`build_parser`, `main`), the guard, the
report and the evaluation code changed. The re-run runs at `bdf07ac5` itself. In the committed audit file, only the
four `files/*/config` strings are machine paths.

### The rulings of 2026-12-09 on the stop report (quoted)

> - F1–F3 are accepted. The master's sentence of 2026-12-08 about the gap ("only G-A26c's 500 … no grid4x4 cell") was
> taken from your B.1 without checking; the correct numbers are those of F1–F3.
> - Decision 1, the gap paragraph. Points 1–3 of the correction of fact go into the packet unchanged; its last
> paragraph is replaced by this text, verbatim: [the gap paragraph above]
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

What the rulings of 2026-12-09 replace in those of 2026-12-08:
- R3.2's sample, with its rule (b) and its seed, is replaced by the re-roll of 20,300 cells.
- R3.1's "a stated number of cells (G-A26c's 500 and the sample below)" is replaced by the gap paragraph's count, and
  after the run by "P9.1: 18,200; this run: 20,300".
- `output/p5_2b/rederivation` is out of the re-roll.
- (k1) gives phase 1 five commits. The declaration's commit holds `docs/` only, because the run refuses a tree that
  differs outside `docs/` from the code commit. The consistency test and the author's commands come in a fifth commit,
  which names the fourth.

**Context for reading a difference after the run, not a prediction.** The run uses the per-cell code at commit 3,
which descends from `d5a489d`. The modules on that path that changed after the campaign's last runner commit
(`64b434d`) are `att_rederivation`, `collect`, `dt_gate`, `engine_att_reference`, `materialise_draws`,
`method_tier_grid`, `offline_baselines`, and two files under `offline/policies/`. `agent/`, `envs/`, `algorithms/`,
`metrics/`, `states/`, `utils/`, `rewards.py` and `admission_probe.py` did not change.

Inside `att_rederivation.py`, `build_cell_factory`, `normalise_arm`, `committed_att_index`, `cell_file_name`,
`shard_cells` and every top-level name of the module they reach are unchanged (compared with `ast` source segments).
The one changed name that `rederivation_env_settings` reaches is `rederivation_corpus_dirs`. It adds A27's tiers
(`random_fresh` on both scenarios, `mix_m1000_m500` on hz1x1) beside the registered ones. No campaign cell names an
A27 tier, so every campaign tier resolves through the same declaration as at `64b434d`.

All 38,500 old cells hold the same 24 keys and no non-finite value. No string in them names the campaign's code root.
The paths in them are 35,700 checkpoint paths under `/home/filip/rltraffic/output`, and the manifest named under
`/home/filip/rltraffic/datasets_v11` in the detail text of the 600 fixed-time cells. Both are roots the run declares,
so no field is declared as one that may differ.

### This commit (phase 1, commit 1 of 5: the rulings and the findings, docs only)

```
$ git diff --cached --stat HEAD     # HEAD = b592d9d
 docs/plans/evidence_inventory.md   |  87 +++++++++++
 docs/returns/EVIDENCE_INVENTORY.md | 287 +++++++++++++++++++++++++++++++++++++
 2 files changed, 374 insertions(+)
```

Gates, run by `gates_p1.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1` and `LC_ALL=C.UTF-8`. No file under `tests/` changed since `6c0e1c7`, after which the whole-tree
hygiene gate ran (16 findings against a baseline of 16; CI run #606 observed the same at `b592d9d`), so it did not run
again.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
whole-tree hygiene gate: not run (no file under tests/ differs from the last commit at which it ran)
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only the plan and the packet changed? Y: the stat above.
- The plan's tagged text unchanged? Y: the plan's diff against `a7bf4fb` adds section 15 after section 14 and deletes
  no line.
- Zero modifications to frozen files, and zero new dependencies? Y.
- Nothing written under `output/` or `paper/`? Y: no file under `output/` is newer than 2026-12-08T22:00Z
  (`find /home/filip/rltraffic/output -newermt ...` printed none), and `paper/` was not read in phase 1.
- Every number produced by a command run in this session? Y: the read-only commands above and
  `step2/phase1_survey.py` in the scratchpad, run on 2026-12-08 and 2026-12-09.
- Tests executed? N: this commit adds no code and no test, and the whole suite was NOT RUN.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
in phase 1. It was not followed (`CLAUDE.md` §4b), in this commit or in any later one.

### Phase 1, commits 2 to 4: the re-roll's module and its declaration

| commit | subject (shortened) | files |
|---|---|---|
| `3a2e938` | 2 of 5 (test): 46 tests against a signature-only skeleton, 46 fail on `NotImplementedError` | `offline/p8_4b_remeasure.py` (skeleton), `tests/test_p8_4b_remeasure.py` |
| `5db95e1` | 3 of 5 (feat): the module; the 46 tests pass, unchanged | `offline/p8_4b_remeasure.py` |
| `8cf7af6` | 4 of 5 (docs): the declaration, built at `5db95e1` from `output/`, read only | `docs/inventory/p8_4b_remeasure_declaration.json`, `docs/inventory/p8_4b_remeasure_list.txt`, `docs/inventory/p8_4b_remeasure_declaration.md` |

**Tests first.** `tests/test_p8_4b_remeasure.py` was committed red in `3a2e938`, against a skeleton whose 55
functions all raise:
- 46 failed and 0 passed;
- `grep -c "^E       NotImplementedError"` returned 46, and no other `E` line appeared;
- the failures were first reached at 12 functions.

The same file, unchanged, passes 46 of 46 at `5db95e1`. The module was drafted in the scratchpad before the tests
were written, and the tests were run against that draft before `3a2e938`. That changed the draft four times and the
tests three times. `3a2e938`'s message lists each change. Two are findings:
- a dry run of the draft's declaration on the real campaign showed that the thesis quantity lists both arms with
  their coefficients;
- a second start in the same second could overwrite a run record.

**Mutation check** (`step2/mut/run_mutations.py` in the scratchpad): 36 mutations of the module, each run against the
test file, and 36 killed. The first round of 25 left one survivor, "a listed name that is no campaign cell accepted",
and its test was added before `3a2e938`. The mutations cover:
- the list rule;
- the comparison: which fields it ignores, the old cell's sha256, missing and failed records;
- `reproduces_committed` computed, and `committed_att_ours` taken from the index;
- no systemic stop;
- every refusal of the run;
- the engine seed passed to `probe_episode`;
- the thesis check's values and its arms;
- the audit's allowed paths;
- resume, the stop file, the hours bound and the exit codes;
- the CLI's list and manifest checks.

**The declaration** (`8cf7af6`), written in 3.4 s by
`python -m offline.p8_4b_remeasure declare --code-commit 5db95e1e9ccbd37ad21048a60da3f85a0b14410e` at `5db95e1`,
reading `output/` only:
- **the rule:** every `cell_*.json` of `output/p8_4b_rederivation/`, except a cell that P9.1's manifest declares,
  whose file in `output/p9_1_runs/old_cells/hz1x1` is equal to the campaign cell on every field except `seconds`
  and `seconds_rollout`, under `==`;
- **the list:** `docs/inventory/p8_4b_remeasure_list.txt`, one line per cell, `<cell file name> <sha256 of the old
  cell>`, sorted with `sorted()`. Its digest, the sha256 of the file's bytes, is
  `786116bcf9fabbb3e628e5b1f60cdc7d6c28e970e4a4e0d50649e6b9bbcbedc6`, and its bytes are those of the dry run's list
  before `5db95e1`;
- **counts:** 20,300 cells: hz1x1 4,600 in 10 groups, grid4x4 15,700 in 33 groups. Every group holds 500 cells,
  except hz1x1 `maxpressure` and grid4x4 `dt_nomix@mappo1000` and `dt_spatial@mappo1000`, with 100 each;
- **check (a):** 38,500 campaign cells; P9.1's manifest declares 18,200; all 18,200 are left out, each with an equal
  re-roll; 20,300 are listed; 0 exceptions;
- **check (b):** the quantity `p1.grid4x4.mappo1000.dt_nomix.creation` of `p8_1_final_statistic.json`, register
  row 31: −1.59 % [−2.62, −0.96]. It is the gap `p5_1:dt_nomix@grid4x4_mappo1000` minus
  `p5_1:behaviour@grid4x4_mappo1000` on `att_engine` at the creation clock, both arms read from `p9_1` records
  through `final_statistic.RecordStore`, the reader the final statistic uses. Each of its 1,000 records, 500 per
  arm, maps by (scenario, arm, seed, draw) to a distinct campaign cell, equal on `att_ours` and `att_engine` under
  `==`. All 1,000 cells are on the list, and no record is without a cell;
- **the committed index**, the session's addition: the index the run reads (`att_rederivation.committed_att_index`
  at the code root) against each listed old cell's `committed_att_ours`, under `==`: 20,300 of 20,300 equal;
- **the comparison:** every field under `==`, recursively, except `seconds` and `seconds_rollout`. No field is
  declared as one that may differ: with the handover's roots every path string comes out as the campaign's, as P9.1's
  18,200 re-rolls show;
- **D9:** the commands below, and the two allowed differences, `/git_dirty` and `/files/*/config`.

**Expected time**, from the declaration:
- one process: 13.29 h at P8.4a's rates (`att_rederivation.MEASURED_SECONDS_PER_EPISODE`, one process: 1.29 s per
  hz1x1 episode and 2.67 s per grid4x4 episode), and 19.48 h by the old cells' own recorded `seconds`;
- five processes: the longest shard takes 2.66 h at the rates, and 3.91 h by the recorded seconds; the five shards
  take 3.84 to 3.91 h by the recorded seconds.

The campaign's own wall time, quoted from `docs/returns/P8.4b.md` (section 4c,
disclosure 3, and section 5): "Clean 5-way is 1.973 cells/s; the campaign took ≈3.2 h". That quote does not agree
with the campaign's own records:
- at the quoted rate, 38,500 cells take 5.42 h;
- each of the campaign's five shards' recorded `seconds` sums to between 5.73 and 5.80 h. One process rolls its cells
  one after another, so its wall time is at least that sum.

The run's plan line therefore uses the recorded seconds, and the quote is given beside it only for comparison, as the
brief asks.

**Policy loads.** Every learned arm's factory loads its checkpoint inside `factory(env)`, which `probe_episode` calls
once per episode:
- the loaders are `att_rederivation.build_cell_factory`, `method_tier_grid._dt_factory`,
  `offline_baselines._baseline_factory` and `dt_gate._mappo_factory`;
- so every load is inside an old cell's recorded `seconds`;
- a factory build outside them happens once per (scenario, arm, seed) per process, 203 per process here. The builds
  are counted, and the time of one was not recorded anywhere.

**Dry runs on real data before `5db95e1`** (read only; output only in the scratchpad):
- the declaration gave the same counts as above;
- `compare`'s code path, run on the 18,200 left-out cells against P9.1's re-rolls, printed `18200 compared, 0
  differing`. Those cells were written between 2026-08-31T10:45:20Z and 18:32:58Z;
- in a process started like the run, every repository package resolved inside the code root.

**Beyond the brief, each for a stated reason** (none changes a rule of the brief):
1. `--hours`, required, and a stop file (CLAUDE.md section 5). A session plans itself, prints the plan, and ends
   between cells at its bound or on the stop file, with exit 3. As in P9.1 and P9.3, no session starts while the stop
   file exists.
2. The work directory must be an immediate child of `output/`, because `admission_probe.default_protected_roots`
   protects every other child of `output/`. The captures and the stop file therefore go to a sibling,
   `output/p8_4b_remeasure_captures`.
3. The run also refuses a campaign manifest whose sha256 is not the declared one, and a listed name that is not a
   campaign cell.
4. The module check also resolves the repository packages that are not imported yet (`importlib.util.find_spec`). The
   venv's editable install maps `agent`, `algorithms`, `envs`, `experiments`, `metrics`, `rewards`, `states` and
   `utils` to the main tree, so a package imported late could come from there.
5. A failed cell is written as `failed_*.json` and retried on the next start. A run record is never overwritten.
6. `status` and `compare` refuse a list that is not the declared one, and `compare` refuses a work directory that
   declares another run.
7. `declare` refuses another HEAD or a tracked change, and records the full `git status --porcelain` in the
   declaration: in this session, the eleven sandbox placeholders.
8. The declaration checks the committed index that the run will read against every listed old cell's
   `committed_att_ours`.

### Commands for the author: the re-roll at `8cf7af6` and the D9 audit at `bdf07ac5`

Run nothing before the experiments master has checked the commits on GitHub. Commit `8cf7af6` is commit 4 of 5, the
declaration, and the run's worktree is created at it. Every command runs from the author's own terminal, outside the
sandbox. **No command deletes or moves anything.** The one exception is optional and the author's own: the stop file,
if the author creates it, is removed by hand before the next session, as in P9.1 and P9.3. The commands write only
into:
- the two new worktrees;
- `/home/filip/rltraffic/output/p8_4b_remeasure/`, the run's records (the declaration's `work_dir`);
- `/home/filip/rltraffic/output/p8_4b_remeasure_captures/`, the captures and the stop file (`captures_dir`);
- `/home/filip/rltraffic/output/p9_2_audit_rerun/`, the new audit file and its captures;
- `/tmp/p9_2_audit_rerun_scratch/`, the audit's scratch. The audit removes its two materialisations itself and
  leaves its copies of the four sim configs there.

**0. Nothing exists yet (seconds).**
```bash
for p in /home/filip/rltraffic-p84b-remeasure /home/filip/rltraffic-p92-audit-rerun \
         /home/filip/rltraffic/output/p8_4b_remeasure /home/filip/rltraffic/output/p8_4b_remeasure_captures \
         /home/filip/rltraffic/output/p9_2_audit_rerun /tmp/p9_2_audit_rerun_scratch; do
  if test -e "$p"; then echo "EXISTS: $p -- stop here"; else echo "absent: $p"; fi
done
```
Expected: six lines that begin `absent:`.

**1. The two worktrees and the two capture directories (seconds).**
```bash
git -C /home/filip/rltraffic worktree add --detach /home/filip/rltraffic-p84b-remeasure 8cf7af66b7acd97a60b43dbfe497d4462edccd46
git -C /home/filip/rltraffic worktree add --detach /home/filip/rltraffic-p92-audit-rerun bdf07ac5527670c74e127e89ce063a8e0138e934
mkdir /home/filip/rltraffic/output/p8_4b_remeasure_captures /home/filip/rltraffic/output/p9_2_audit_rerun
```

**2. The handover's exports, in every terminal or tmux window that runs a command below (seconds).**
```bash
cd /home/filip/rltraffic-p84b-remeasure
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RLTRAFFIC_CORPUS_V11=/home/filip/rltraffic/datasets_v11
export RLTRAFFIC_CORPUS=/home/filip/rltraffic/datasets
```

**3. The run tree's state, printed and captured (seconds).**
```bash
git status --porcelain | tee /home/filip/rltraffic/output/p8_4b_remeasure_captures/git_status_porcelain.txt
git rev-parse HEAD | tee /home/filip/rltraffic/output/p8_4b_remeasure_captures/git_rev_parse_head.txt
```
Expected: the first prints nothing; the second prints `8cf7af66b7acd97a60b43dbfe497d4462edccd46`.

**4a. The run, five ways: about 3.9 h without a break, each session at most 4 h.** One command per shard, each in
its own tmux window after step 2. Each shard has 4,060 cells. At P8.4a's rates a shard takes 2.66 h; by the old
cells' own recorded seconds, measured while the campaign ran five processes, it takes 3.84 to 3.91 h.
```bash
{ /home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure run --shard 0 --of 5 --hours 4 --torch-threads 1; echo "exit=$?"; } 2>&1 | tee -a /home/filip/rltraffic/output/p8_4b_remeasure_captures/run_shard0of5.txt
{ /home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure run --shard 1 --of 5 --hours 4 --torch-threads 1; echo "exit=$?"; } 2>&1 | tee -a /home/filip/rltraffic/output/p8_4b_remeasure_captures/run_shard1of5.txt
{ /home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure run --shard 2 --of 5 --hours 4 --torch-threads 1; echo "exit=$?"; } 2>&1 | tee -a /home/filip/rltraffic/output/p8_4b_remeasure_captures/run_shard2of5.txt
{ /home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure run --shard 3 --of 5 --hours 4 --torch-threads 1; echo "exit=$?"; } 2>&1 | tee -a /home/filip/rltraffic/output/p8_4b_remeasure_captures/run_shard3of5.txt
{ /home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure run --shard 4 --of 5 --hours 4 --torch-threads 1; echo "exit=$?"; } 2>&1 | tee -a /home/filip/rltraffic/output/p8_4b_remeasure_captures/run_shard4of5.txt
```

**4b. Or the run in one process: about 13 to 20 h of work, in sessions of at most 4 h.** The same work in one
process: 13.3 h at P8.4a's rates, 19.5 h by the old cells' recorded seconds. Each session ends by itself after 4 h;
the same command resumes it.
```bash
{ /home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure run --shard 0 --of 1 --hours 4 --torch-threads 1; echo "exit=$?"; } 2>&1 | tee -a /home/filip/rltraffic/output/p8_4b_remeasure_captures/run_shard0of1.txt
```
Use 4a or 4b, never both at once. Before anything is written, every start prints its refusals or a `PLAN:` line: the
cells, those already written, the hours expected and the bound. Its exit code says how it ended:

| exit | meaning |
|---|---|
| 0 | the shard is done, and every cell this session rolled reproduced its committed `att_ours` |
| 1 | the shard is done, and a cell this session rolled failed or did not reproduce: it is recorded, and `compare` lists it |
| 2 | refused, nothing written: read the `REFUSED:` lines |
| 3 | ended at the hours bound or on the stop file: the same command resumes it |

The exit code covers only the cells its session rolled. `status` counts every cell, and `compare` checks every cell.

To end every running shard after the cell in flight:
`touch /home/filip/rltraffic/output/p8_4b_remeasure_captures/STOP`. No session starts while that file exists. Remove
it by hand before the next session.

**5. Status, at any time (seconds).**
```bash
/home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure status | tee -a /home/filip/rltraffic/output/p8_4b_remeasure_captures/status.txt
```
The run is complete when it prints `"complete": true` and `"written": 20300`.

**6. Compare, after the run is complete (a few minutes: it reads the 20,300 old cells and their 20,300 new
records).**
```bash
{ /home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure compare --out /home/filip/rltraffic/output/p8_4b_remeasure_captures/compare.json; echo "exit=$?"; } 2>&1 | tee /home/filip/rltraffic/output/p8_4b_remeasure_captures/compare_output.txt
```
Expected first line: `20300 compared, 0 differing`, then exit 0. Any difference is printed, one line each.

**7. D9: the audit re-run at `bdf07ac5`, in the same session (about 30 s; the original took 31 s,
`docs/returns/P9.2-preflight.md` section 2).** The audit is independent of the run, and may run before or after it.
```bash
cd /home/filip/rltraffic-p92-audit-rerun
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RLTRAFFIC_CORPUS_V11=/home/filip/rltraffic/datasets_v11
export RLTRAFFIC_CORPUS=/home/filip/rltraffic/datasets
git status --porcelain | tee /home/filip/rltraffic/output/p9_2_audit_rerun/git_status_porcelain.txt
git rev-parse HEAD | tee /home/filip/rltraffic/output/p9_2_audit_rerun/git_rev_parse_head.txt
{ /home/filip/rltraffic/.venv/bin/python -m offline.demand_shift audit --out /home/filip/rltraffic/output/p9_2_audit_rerun/p9_2_demand_shift_audit.json --scratch /tmp/p9_2_audit_rerun_scratch; echo "exit=$?"; } 2>&1 | tee /home/filip/rltraffic/output/p9_2_audit_rerun/audit_output.txt
```
Expected: `git status` prints nothing, `HEAD` is `bdf07ac5527670c74e127e89ce063a8e0138e934`, and the audit exits 0.

**8. compare-audit, from the run's worktree (seconds).**
```bash
cd /home/filip/rltraffic-p84b-remeasure
{ /home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure compare-audit --new /home/filip/rltraffic/output/p9_2_audit_rerun/p9_2_demand_shift_audit.json --out /home/filip/rltraffic/output/p9_2_audit_rerun/compare_audit.json; echo "exit=$?"; } 2>&1 | tee /home/filip/rltraffic/output/p9_2_audit_rerun/compare_audit_output.txt
```
Expected, when step 7's `git status` printed nothing, five lines that end `allowed`:
- `/files/bc-tyc/config`, `/files/kn-hz/config`, `/files/qc-yn/config` and `/files/sb-sx/config`, whose old value
  names `/home/filip/rltraffic-p92` and whose new value names `/home/filip/rltraffic-p92-audit-rerun`;
- `/git_dirty old=True new=False`.

Then `5 differences, 0 not allowed: only the allowed fields differ`, and exit 0. Any line that ends `NOT ALLOWED`
returns D9 to the paper master, and `p9_2_demand_shift.json` stays at S.

### The run's preflight at `8cf7af6`, called read-only

Before this commit the session called the run's own `preflight_refusals` at `8cf7af6`, as a function, with the
arguments `_cmd_run` passes (`step2/preflight_probe.py` in the scratchpad). The call reads only; it starts no run and
writes nothing.
- With `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`: one refusal, `git status --porcelain` not empty. Its entries are
  the eleven sandbox placeholders, which a fresh worktree outside the sandbox does not have.
- With both variables unset: the same refusal, and the threads refusal.
- No other refusal fired: the tree against `5db95e1` outside `docs/`, the engine seed, the campaign manifest's
  sha256, the list's digest, the work directory (absent), the stop file (absent), and the module origins (every
  repository package inside `/home/filip/rltraffic-inv`).

Neither `output/p8_4b_remeasure` nor `output/p8_4b_remeasure_captures` exists, and no file under `output/` is newer
than 2026-12-08 22:00 local time (`find /home/filip/rltraffic/output -newermt ...` printed none, at
2026-12-09T10:35:51Z).

### This commit (phase 1, commit 5 of 5: the declaration's test and the commands)

```
$ git diff --cached --stat HEAD     # HEAD = 8cf7af6
 docs/returns/EVIDENCE_INVENTORY.md        | 371 +++++++++++++++++++++++++++++-
 tests/test_p8_4b_remeasure_declaration.py |  80 +++++++
 2 files changed, 449 insertions(+), 2 deletions(-)
```

- `tests/test_p8_4b_remeasure_declaration.py`: 4 tests, ungated. They read only `docs/inventory/` and
  `docs/data/p9_2_demand_shift_audit.json`, as committed. They recompute the list's digest, its line count and its
  counts by scenario and by group from the list's own bytes, by routes that do not call the module's counting
  functions. They check the Markdown against the declaration's rendering, and pin the counts of the rulings of
  2026-12-09 and row 31's 1,000 records. Positive controls: the module's check reports a list one line short and a
  Markdown one byte longer, and the line pattern refuses a 63-digit sha256.
- A mutation check of the new test, on copies of the committed files in the scratchpad: the unchanged copy passes 4
  of 4. One changed digit of a sha256 in the list, one scenario count in the JSON, and another code commit each fail
  2 of 4.
- CI installs no CityFlow and no MOSS. With `cityflow`, `moss` and `libsumo` made unimportable before pytest starts
  (`step2/no_engines.py` in the scratchpad), the two test files pass: 50 passed (46 and 4). CityFlow is imported only
  on the cell path, never when the module is imported.
- The tests that read every tracked or every `offline/` module pass with the new files in place: 15 passed. They are
  `tests/test_offline_naming_guard.py`, `tests/test_packaging.py` (a wheel built from the tracked files),
  `test_every_offline_module_with_a_main_can_actually_be_run`,
  `test_no_module_outside_calibration_imports_a_calibration_dependency` and
  `test_the_driver_derives_its_tree_from_its_own_location_and_refuses_the_implementers`.
- Phase 1 adds no gated test. CI on the push is therefore expected to observe 501 skipped on each leg, as run #606
  did, and 50 more passed than #606's 4,356. That is an expectation, not an observation. The whole suite was NOT RUN
  in phase 1; the brief's two whole-suite runs come at the end of step 2.

Gates, run by `gates_p1.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`. The whole-tree hygiene gate ran once for this commit, with the new test in place; the English
gate and the frozen guard ran again on the final bytes of both files.

| commit | English, whole tree | the commit's files | hygiene, whole tree | frozen guard |
|---|---|---|---|---|
| `3a2e938` | 4, baseline 4 | English and hygiene exit 0 | 16, baseline 16 | exit 0 |
| `5db95e1` | 4, baseline 4 | English and hygiene exit 0 | not run: no file under `tests/` changed | exit 0 |
| `8cf7af6` | 4, baseline 4 | English and hygiene exit 0 | not run: no file under `tests/` changed | exit 0 |
| this commit | 4, baseline 4 | English and hygiene exit 0 | 16, baseline 16 | exit 0 |

```
# run 1 of 2: the new test in place, the whole-tree hygiene gate included
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh tests/test_p8_4b_remeasure_declaration.py
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh tests/test_p8_4b_remeasure_declaration.py
check_test_hygiene.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
## guard gate: hygiene
findings=16 baseline=16
OK guard-gate[hygiene]: findings=16, no regression against baseline
ci_gate.py guard-gate --name hygiene exit=0
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
# run 2 of 2: both files, before this transcript and the stat were pasted in; the whole-tree hygiene gate
# is skipped because run 1 ran it on the same files under tests/
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh tests/test_p8_4b_remeasure_declaration.py docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh tests/test_p8_4b_remeasure_declaration.py docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
whole-tree hygiene gate: not run (no file under tests/ differs from the last commit at which it ran)
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for phase 1, commits 2 to 5** (Y/N):

- Tests written first and committed red? Y: `3a2e938`, 46 failed, every one on `NotImplementedError`.
- A test edited to make it pass? N: `tests/test_p8_4b_remeasure.py` is byte-identical at `3a2e938` and at this
  commit.
- The run's worktree at `8cf7af6` differs from `5db95e1` only under `docs/`? Y: `git diff --name-only 5db95e1 8cf7af6
  -- . ':(exclude)docs'` prints nothing.
- The per-cell functions imported, never copied? Y: each is looked up on its own module at call time, and the call
  equivalence test compares every argument with `run_campaign`'s.
- Zero modifications to frozen files, and zero new dependencies? Y: the frozen guard exits 0 at every commit. The
  module imports the standard library, the repository's own modules and, inside the run command only, torch.
- Nothing written under `output/` or `paper/`? Y: `declare` and the probes read `output/` only, and the `find` above
  printed none. `paper/` was not read in phase 1.
- An episode rolled, an audit run or a worktree created? N.
- Every number produced by a command run in this session? Y.
- The whole suite run? N: NOT RUN in phase 1. The suite runs at the end of step 2, as the brief orders.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during commits 2 to 5. It was not followed (`CLAUDE.md` §4b).

## Step 2, phase 2 (2026-12-09): the run recorded, then parts C–H

**Status:** IN PROGRESS. The author ran the re-roll and the D9 audit re-run on 2026-12-09, and both came out at zero
differences. Item 5 records them in one commit; parts C to H follow, one commit each, then the two whole-suite runs.

**CI for `413f376`.** Run #607 (`48288964349`): success on both legs and on libc-matrix. Each leg: 4,406 passed and
501 skipped; English 4 and hygiene 16, no regression against the baselines; "skip ceiling 501 (0 to spare)". That is
#606's 4,356 passed and 50 more: the 46 tests of `tests/test_p8_4b_remeasure.py` and the 4 of
`tests/test_p8_4b_remeasure_declaration.py`, as phase 1 expected.

### The author's session of 2026-12-09

As relayed in the brief of 2026-12-09 (phase 2), the author ran the packet's commands from his own terminal, outside
the sandbox:
- **D9**, in `/home/filip/rltraffic-p92-audit-rerun`: `git status --porcelain` empty, HEAD `bdf07ac5…`, "audit PASSED;
  wrote …", exit 0. `compare-audit` printed the four `/files/*/config` paths and `/git_dirty old=True new=False`, each
  "allowed", then "5 differences, 0 not allowed: only the allowed fields differ", exit 0.
- **The re-roll**, in `/home/filip/rltraffic-p84b-remeasure`: `git status --porcelain` empty, HEAD `8cf7af6…`. Five
  shards ran in tmux with `--hours 4 --torch-threads 1`. Shard 0 started first, and shards 1 to 4 once its manifest
  existed. All five ended with exit 0. `status` reported the run complete, with 20,300 cells written and reproducing.
  `compare` printed "20300 compared, 0 differing", exit 0.

The session read every file of the run, read only, and found the same. The five run records:

| shard | run record | UTC start | UTC end | git status | OMP, MKL, torch threads | written | failed, not reproducing |
|---|---|---|---|---|---|---|---|
| 0 | `run_2026-12-09T112104Z_shard0of5_897413_0.json` | 11:21:04 | 15:03:03 | empty | 1, 1, 1 | 4,060 | 0, 0 |
| 1 | `run_2026-12-09T112257Z_shard1of5_898191_0.json` | 11:22:57 | 15:06:28 | empty | 1, 1, 1 | 4,060 | 0, 0 |
| 2 | `run_2026-12-09T112257Z_shard2of5_898196_0.json` | 11:22:57 | 15:06:33 | empty | 1, 1, 1 | 4,060 | 0, 0 |
| 3 | `run_2026-12-09T112257Z_shard3of5_898208_0.json` | 11:22:57 | 15:07:09 | empty | 1, 1, 1 | 4,060 | 0, 0 |
| 4 | `run_2026-12-09T112257Z_shard4of5_898193_0.json` | 11:22:57 | 15:06:28 | empty | 1, 1, 1 | 4,060 | 0, 0 |

- **Every record** shows HEAD `8cf7af6`, declared code commit `5db95e1`, code root
  `/home/filip/rltraffic-p84b-remeasure`, interpreter `/home/filip/rltraffic/.venv/bin/python` and `--hours 4`.
  Versions: CityFlow 0.1, numpy 2.5.1, Python 3.12.13, torch 2.11.0+cu128. Its command line is
  `…/offline/p8_4b_remeasure.py run --shard N --of 5 --hours 4 --torch-threads 1`, and no shard was stopped.
- **Time:** each shard took 3.70 to 3.74 h. Each shard's plan line had predicted 2.66 h at P8.4a's rates and 3.84 to
  3.91 h by the old cells' recorded seconds.
- **The work directory** holds the 20,300 listed cells' records, no `failed_*` file, the five run records, and the run
  manifest: code commit `5db95e1`, list digest `786116bc…`, engine seed 1000, campaign manifest sha256 `9a618ec2…`.
- **The captures:** the run tree's `git status --porcelain` is empty and its HEAD `8cf7af6…`; the audit tree's status
  is empty and its HEAD `bdf07ac5…`.
- **The old cells' write times**, from their files' modification times as `compare` reads them: first
  2026-08-30T23:38:08Z, last 2026-08-31T18:34:43Z, a span of 18 h 56 min 35 s. A modification time says when a file was
  last written, not necessarily when its episode ran. It is recorded beside the campaign's quoted ≈3.2 h (section
  "Phase 1, commits 2 to 4") and not interpreted.

**The session's re-runs, read only.** The session ran `compare` and `compare-audit` at `413f376`, writing into its
scratchpad. There, `offline/p8_4b_remeasure.py` is byte-identical to `5db95e1`'s and `docs/inventory/p8_4b_remeasure_*`
to `8cf7af6`'s. Both printed the author's lines, and both wrote files byte-identical to the author's:
- `compare.json`, sha256 `248d31fb28389e8c00ea1432fdf6e079722b04fa23bf9cb31ea382efb53e9f9e` (`compare` took 10.9 s);
- `compare_audit.json`, sha256 `715a6a481139f2fb1e852398565c600f7883938dfc41d45d2f1414c8e9cf658d`.

### The record: `docs/inventory/p8_4b_remeasure_result.json`

Format `p8.4b-remeasure-result/1.0`. Every copied file is keyed by its path relative to `output/`, and every run record
also by its shard. The record copies:
- the commands: the packet's ten blocks, each checked to occur in the packet;
- the two trees' captures, and the run manifest;
- the five run records' start, end, command line, git status, environment (the two thread variables among it),
  `torch.get_num_threads()`, HEAD, declared code commit, outcome and versions;
- the five shards' first and last lines, and the status;
- the comparison with its printed line, and the old cells' write-time span;
- the audit's printed line and sha256, the audit comparison, its verdict and the verdict's consequence under D9.

It computes nothing but sha256 digests and counts of files. The session assembled it with `step2/phase2/build_result.py`
in its scratchpad, which reads `output/` only; a committed test checks every copied value against its source.

`tests/test_p8_4b_remeasure_result.py`, 5 tests:
- **1 ungated test** checks the record against the committed declaration (its sha256, the list's digest and count, the
  code commit), the committed audit's sha256 and the packet's commands. It also checks the record against itself:
  - one run record per shard, each with HEAD `8cf7af6`, code commit `5db95e1`, an empty git status, the pins 1, 1 and
    1, its command line, and 4,060 cells written with none failed;
  - the status, the comparison, and the audit comparison's five allowed differences.

  Positive controls: a pin of 2, a missing shard, one differing cell and a command not in the packet are each reported.
- **4 gated tests, category `campaign_output`.** They find `output/` at `RLTRAFFIC_OUTPUT_ROOT`, else at the record's
  `output_root`. When it is absent, each skips with a reason that begins `campaign_output:`. None calls the module's
  list, comparison or audit functions:
  - **the list, recomputed from `output/` by its rule.** Of the 38,500 campaign cells, P9.1's manifest declares
    18,200, each with its file. A cell whose re-roll equals it, except `seconds` and `seconds_rollout`, is left out.
    The rest, with their sha256, are byte-identical to the committed list: digest `786116bc…`, hz1x1 4,600,
    grid4x4 15,700;
  - **the comparison, recomputed.** Every listed old cell has the declared sha256 and a new record, equal on every field
    but those two. There is no `failed_*` file, and the write-time span matches;
  - **the audit comparison, recomputed** by a walk of both files. It finds exactly the five recorded paths, each
    matching an allowed pattern, with `git_dirty` true in the committed file and false in the re-run;
  - **every copied fact:** each file's sha256, and the values copied from it.
- **In CI the four gated tests skip: +4 skips, category `campaign_output`.** With `RLTRAFFIC_OUTPUT_ROOT=/nonexistent`
  and the engines unimportable, the file gives 1 passed and 4 skipped, each reason naming `campaign_output`.
- **Tests first.** The file was written before the record, and it failed on the record's absence: a collection error,
  `FileNotFoundError`. With the record in place, 5 passed; recomputing the list takes 8.6 s.
- **A mutation check** on copies of the record in the scratchpad. The unchanged copy passes 5 of 5. Each of these is
  caught, by 1 or 2 tests:
  - a changed end time;
  - a changed write-time span, in both places;
  - a sixth kind of audit difference;
  - a changed shard line;
  - a dirty captured status.

### What the result settles (quoted from the brief of 2026-12-09, phase 2)

> - Every one of the campaign's 38,500 cells now has a re-roll on committed code, compared on every field except
> seconds and seconds_rollout, all equal: 18,200 by P9.1 at c58afb8, and 20,300 by this run at 8cf7af6 (code 5db95e1),
> G-A26c's 500 and the preflight's 5 among them. Task 1.4 is done at zero differences.
> - D9's extra check passed: p9_2_demand_shift.json is P(g); p9_2_demand_shift_audit.json stays S, with reading (c).
> - Classes: P(d) 1, P(g) 2, P(a) 35, P(a+b) 1, S 39, N 16 (94 files). Classes are unchanged by R3 (R3.1: a file's
> class is about the moment of its own writing; (r2) is rejected).

### This commit (phase 2, item 5: the run recorded)

```
 docs/inventory/p8_4b_remeasure_result.json | 571 +++++++++++++++++++++++++++++
 docs/returns/EVIDENCE_INVENTORY.md         | 173 +++++++++
 tests/test_p8_4b_remeasure_result.py       | 277 ++++++++++++++
 3 files changed, 1021 insertions(+)
```

Gates, run by `gates_p1.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`. Two runs are merged below. The whole-tree hygiene gate ran once, on the final bytes of `tests/`:
the test file was last written at 16:26:04Z, before that run started at 16:27Z. The other gates ran again on the final
bytes of all three files.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh tests/test_p8_4b_remeasure_result.py docs/inventory/p8_4b_remeasure_result.json docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh tests/test_p8_4b_remeasure_result.py docs/inventory/p8_4b_remeasure_result.json docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
## guard gate: hygiene
findings=16 baseline=16
OK guard-gate[hygiene]: findings=16, no regression against baseline
ci_gate.py guard-gate --name hygiene exit=0
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only the record, its test and the packet changed? Y: the stat above.
- The run's files read only? Y: `output/` is outside the sandbox's writable paths, and the session's re-runs wrote only
  into its scratchpad.
- Every value in the record copied from a file read in this session, and checked by a committed test? Y.
- Tests executed? Y: 5 passed with `output/` present, and 1 passed with 4 skipped as in CI. The whole suite was NOT
  RUN; it runs after part H.
- Zero modifications to frozen files, and zero new dependencies? Y.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during phase 2. It was not followed (`CLAUDE.md` §4b).

### Part C (2026-12-09): the generator, the declaration and the inventory

**What this commit adds.**

| file | what it is |
|---|---|
| `offline/evidence_inventory.py` | the generator, stdlib only: `history` (needs the full history), `build` and `check` |
| `docs/inventory/evidence_inventory_declaration.json` | the reviewed inputs: table H, the Not rows, the register's transcription, the per-file facts, the baselines and the cut list, as ruled |
| `docs/inventory/evidence_inventory_history.json` | written by `history`: each file's add and last commits, the 87 recorded commits resolved, the two guards, the configuration files' commits |
| `docs/inventory/evidence_inventory.json` and `.md` | written by `build`; the Markdown is rendered from the JSON alone |
| `tests/test_evidence_inventory.py` | 42 ungated tests: checks 1–10 of plan section 7, each with its positive controls (check 11), and the rulings by a second route |
| `tests/test_evidence_inventory_gated.py` | 4 gated tests, each skip naming its category: `shallow_checkout` 2, `paper_register` 1, `campaign_output` 1 |
| `docs/plans/evidence_inventory.md` | revision 15.2: what part C built, and where it differs from the sections above |

**Commands.** `python -m offline.evidence_inventory history --out docs/inventory/evidence_inventory_history.json`
(full clone), then `python -m offline.evidence_inventory build --out-dir docs/inventory`, then
`python -m offline.evidence_inventory check`, which printed "0 problems".

**The rulings, as the inventory holds them.**
- **Classes:** P(d) 1, P(g) 2, P(a) 35, P(a+b) 1, S 39, N 16 (94 files). `p9_2_demand_shift.json` is P(g);
  `p9_2_demand_shift_audit.json` is S, with reading (c).
- **Statuses:** 13 confirmed, 5 refuted, 6 inconclusive, 1 withdrawn, 5 not computed (30 H rows), and 8 Not rows.
- **The cut list:** 46 items. 34 reasons were recorded at the time, 10 after the fact (the author's reason of
  2026-12-08), 1 owed nothing (row 5) and 1 is open, not a cut (row 14). Rows 2, 4 and 32 are deviations from the
  registration.
- **The master's additions of 2026-12-08:**
  - (1) ruling C's text, in the declaration's `rulings`;
  - (2) task 1.3's notes (a), (b) and (c);
  - (3) cut 2 of 2026-08-14 did not fire, with its note that no record exists either way;
  - (4) A3's two sources at H3.2-grid;
  - (5) F102 replaced by `docs/plans/p4.md` sections 3.1–3.2 and `docs/returns/P4.4.md` section 4.3;
  - (6) CI #599's two `junit.xml`, by path and sha256, checked by the gated `campaign_output` test; #600 stays support.
- **The measurement, described once:** the campaign recorded no commit; `att_ours` was reproduced in every cell under
  `==`; every one of the 38,500 cells has been re-rolled on committed code and is equal on every field except
  `seconds` and `seconds_rollout` (18,200 by P9.1 at `c58afb8`, 20,300 by the run of 2026-12-09 at `8cf7af6`).

**The R3 field** ("rests on creation-clock values of the P8.4b cells"). Each route is traced in the inventory
(`docs/inventory/evidence_inventory.md`, "Routes and notes, by row"). A "yes" route names both re-rolls. A "no" route
that reads a P9.1 re-roll records that re-roll's equality with the campaign cell under `==`.

| answer | register rows |
|---|---|
| yes (17) | 2, 3, 5, 6, 7, 12, 13, 16, 17, 18, 19, 20, 21, 26, 27, 28, 31 |
| no (14) | 1, 4, 8, 9, 10, 11, 14, 15, 22, 23, 24, 25, 29, 30 |

- **The nine rows R3.3 left open:**
  - 9, 10, 14, 15 and 30: no; their numbers are SUMO measurements, and ρ is computed within SUMO.
  - 22: no; `p9_1_budget` reads P9.1's re-rolls and new P9.1 cells.
  - 23: no; `p9_3_hz4x4` holds P9.3's own cells.
  - 18: yes; its supplement's return-token contrast is `p5_3b_nortg`'s comparison, whose DT column was read from the
    hz1x1 `dt@mix50` cells.
  - 19: yes; its supplement's original random tier is P5.3b's, identified through `p5_3b_nortg`'s `dt@random` rows.
- **Row 28:** yes, through rows 1–4, 8, 12, 16 and 27 (its Evidence column), of which 2, 3, 12, 16 and 27 rest on the
  cells.
- **Rows 8, 11, 24 and 29:** no, with the reasons of B.1.
- **Rows 2, 3 and 13:** ruling D's (c), with the tree note. The tree note is on every "yes" row.
- **The `dt@random` rows of `p5_3b_nortg.json`:** read from the campaign cells. The file is "yes"; those cells' re-roll
  is P9.1's.
- **The final statistic's hz1x1 route:** its hz1x1 quantities read P9.1's re-rolls (no). The file is "yes" through its
  grid4x4 quantities: 15 of the 80 for row 31, the thesis number among them, 2 of 2 for row 12 and 1 of 1 for row 16.
- **Files, 11 "yes":** `p4_k20_att_engine_rows`, `p5_2_statements`, `p5_2b_iql_correction`, `p5_3b_nortg`,
  `p8_1_final_statistic`, `p8_4b_rederivation`, `p9_1_exposure_parity`, `p9_1_iql_targets`, `p9_1_random_fresh`,
  `p9_2_sumo_anchors` and `p9_3_old_cells`.

**Red, then green.**
- **Red:** the first 42 tests (38 ungated, 4 gated) ran against a signature-only skeleton, with a `{}` placeholder for
  each of the three built files: 38 failed (35 on `NotImplementedError`, 3 on `KeyError` against the placeholder
  inventory), and 4 passed, because they read only the declaration ("38 failed, 4 passed in 1.35s").
- **Not run red:** three tests were added later, with the code they test: the two flag tests and the row-citation test.
  The mutation check below kills a mutation of each code path they test (`flags_unexplained`,
  `provenance_ignores_rows`).
- **Red, for the routes:** the re-roll test, and the additions test strengthened for addition 1, ran red first: "1 failed"
  (`KeyError: 'reroll'`), then "2 failed" (also `KeyError: 'ruling_c'`).
- **Green:** "46 passed in 25.59s" (42 ungated, 4 gated), with `RLTRAFFIC_PAPER_DIR` set and `output/` present. Again
  on the final bytes, after row 28's route was made to name row 8 (revision 15.2, item 7): "46 passed in 26.88s".

**Mutation check.**
- **24 mutations of the module,** each a deliberate defect in one check or in the build, run by the session's scratchpad
  harness `step2/phase2/mutate_c.py`: "24 of 24 killed; module restored".
- **Two more, of the route rendering added afterwards:** both killed by check 1's byte test.

**As in CI.**
- **The setup:** a depth-1 clone of the branch at `2e45e7d`, with this commit's files added to its index; `cityflow`,
  `moss` and `libsumo` unimportable; `RLTRAFFIC_OUTPUT_ROOT=/nonexistent`; no `RLTRAFFIC_PAPER_DIR`.
- **The result:** "42 passed, 4 skipped in 16.61s", and on the final bytes "42 passed, 4 skipped in 15.19s". The four
  skips:
  - `shallow_checkout: the repository is SHALLOW ...`, twice;
  - `paper_register: needs RLTRAFFIC_PAPER_DIR ...`;
  - `campaign_output: /nonexistent/ci_runs/p8_1_ceiling/46488944336/... is not present ...`.

**Found while building (revision 15.2), for the master:**
- **Q-C1.** Row 28 cites "Review of 2026-10-03, §4.1, §4.5(a), §4.5(d)", which the plan's table R missed. No document
  of the repository holds it. `docs/reviews/P8.2-G1.md` has that date, but no section 4.1 or 4.5. The inventory lists the
  review as another source, not in the repository, with no ruling.
- **R7 per file: not done.** 39 files are flagged by their writer; the per-packet check is open. Classes do not change.
- **Part F and the classes.** When part F puts the P9.1 capture lines and the provenance blocks under
  `docs/inventory/` (R6 (a)), section 2.2's rule would let the seven R6 files be classed again: a gap holds a file at S
  only until its ruled action lands. The brief states the classes P(g) 2 and S 39. Part C keeps them, and part F
  raises the question rather than moving a class.

### This commit (phase 2, part C)

```
 docs/inventory/evidence_inventory.json             | 18982 +++++++++++++++++++
 docs/inventory/evidence_inventory.md               |   437 +
 docs/inventory/evidence_inventory_declaration.json | 10934 +++++++++++
 docs/inventory/evidence_inventory_history.json     |  1839 ++
 docs/plans/evidence_inventory.md                   |    82 +
 docs/returns/EVIDENCE_INVENTORY.md                 |   167 +
 offline/evidence_inventory.py                      |  1267 ++
 tests/test_evidence_inventory.py                   |   439 +
 tests/test_evidence_inventory_gated.py             |   150 +
 9 files changed, 34297 insertions(+)
```

Gates, run by `gates_p1.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`. Two runs are merged below. The whole-tree hygiene gate ran once, in the first run, on the final
bytes of `tests/`: the two test files were last written at 17:26:47Z and 17:34:24Z, before that gate started at
17:39Z. The other gates ran again on the final bytes of all nine files, with the same output.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh offline/evidence_inventory.py tests/test_evidence_inventory.py tests/test_evidence_inventory_gated.py docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory_history.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh offline/evidence_inventory.py tests/test_evidence_inventory.py tests/test_evidence_inventory_gated.py docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory_history.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
## guard gate: hygiene
findings=16 baseline=16
OK guard-gate[hygiene]: findings=16, no regression against baseline
ci_gate.py guard-gate --name hygiene exit=0
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only part C's files changed? Y: the stat above.
- The plan's tagged text unchanged? Y: the plan's diff is 82 added lines at its end, revision 15.2, and no line removed.
- Every count the brief states, held by the inventory and checked by a test by a second route? Y.
- Tests executed? Y: 46 passed with `output/` and the paper directory present; 42 passed and 4 skipped as in CI.
  The whole suite was NOT RUN; it runs after part H.
- Zero modifications to frozen files, and zero new dependencies? Y: the module uses the standard library only.
- `docs/data` and `PREREGISTRATION.md` unchanged? Y.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during part C. It was not followed (`CLAUDE.md` §4b).

### Part D (2026-12-09): `register_check` in the repository (R5)

Ruling D (R5 (a) and (a'), 2026-12-08), as the brief of 2026-12-09 restates it: the paper track's `register_check.py`
becomes a module under `offline/`, its output goes to `docs/inventory/register_check.json` with an ungated
byte-for-byte test, and the numbers of the register's problems 22 and 24 are added to it, from `docs/data` only. Part D
comes before part E because E's command regenerates this output.

| file | what it is |
|---|---|
| `offline/register_check.py` | the module: `build(data_dir)`, `serialise`, and `python -m offline.register_check [--data-dir D] [--out F] [--check]` |
| `docs/inventory/register_check.json` | its output, format `register-check/1.0`: 60,869 bytes, sha256 `21c2916dc8b54a4c986bf7fea29de5975e649498bfa9720ea441bad159bf8af2` (2026-12-13, after the merge: row 15's key added, section "After the merge (2026-12-13)"; at part D, 58,504 bytes and `3baf66cc…`) |
| `tests/test_register_check.py` | 8 tests: 7 ungated and 1 gated (`paper_register`) |
| `offline/evidence_inventory.py` | one new ungated check, `check_other_sources`, which the `check` command runs |
| `tests/test_evidence_inventory.py` | 5 new tests: the check, its three positive controls, and the `check` command running it |
| the declaration, the JSON and the Markdown under `docs/inventory/` | rebuilt: three other sources are now in the repository |

**Where it comes from.** The paper track's script, read in place through `RLTRAFFIC_PAPER_DIR` and never copied:
`/home/filip/rltraffic/paper/register_check.py`, sha256
`e42e93d457ef3961dbf382657030fc32a7506a1381aaee7a54c14fe9a999a2b1`.
- The port keeps the script's arithmetic and its order.
- The flat script became one function, `build`. Its `assert` statements became refusals, which `python -O` cannot
  remove.
- The output records both paper-track sha256 under `ported_from`, and the sha256 of its 15 inputs under `inputs`. It
  records no commit and no time.

**The comparison the brief asks for.** The paper track's output is `/home/filip/rltraffic/paper/register_check.json`,
sha256 `4738222a96347194cc56135807489a6155d70b2130dda01154224654b822b6c5` (re-read on 2026-12-09).
- Its 37 keys equal the module's value for value, with the same key order and the same types: 2,928 leaves, counting
  each key list, each list length and each value.
- A scratchpad script compared them on 2026-12-09. The gated test compares them leaf by leaf, after checking the
  file's sha256.

**The added numbers.** All come from `docs/data` only, and each reproduces to its printed digits:

| key | value | the register prints |
|---|---|---|
| `register_problem_22_signed_rank_p`, all 100 draws | p = 3.9559116088995575e-18 (`3.96e-18`) | 4.0 × 10⁻¹⁸ (rows 9 and 10) |
| the same, without draws 1020 and 1042 (98 draws) | p = 8.459913539251515e-18 (`8.46e-18`) | 8.5 × 10⁻¹⁸ |
| `register_problem_24_prompt_contrast_seconds`, `mappo1000` | +0.45 [−0.88, +1.78] s; 100 draws, 50 slower | +0.45 [−0.88, +1.78] s (row 11) |
| the same, `mix50` | +4.29 [+0.29, +8.29] s; 100 draws, 66 slower | +4.29 [+0.29, +8.29] s |

- **Problem 22:** the two p-values sit side by side under one key. They equal what P7.3d's artifact recorded for the
  same test (`p7_3d_grid4x4.json`, `rho.registered_arm.paired_att.e_sumo.fixedtime.wilcoxon_p`, and the same path
  under `robustness_without_draws_1020_1042`). The module recomputes them from the cells with
  `offline.dt_gate.wilcoxon_signed_rank`.
- **Problem 24:** the test recomputes both intervals with numpy from P7.3a's cells, a route that calls nothing of the
  module.

**The inventory.**
- **Three sources move inside.** `register_check.py`, `register_check.json` and "paper-module computation" are now
  in the repository, each listing the tracked files that hold it (`paths`). The two `docs/returns` sources list
  themselves.
- **A new ungated check holds the claim.** Under `check_other_sources`, a source in the repository must name its
  files, each tracked, and a source outside must name none.
- **Gap R5's state:** (a) and (a') have landed. The results check's tables R1–R8 and `FACTS.md` stay (c), for the
  paper track to replace.
- **What moves.** Two of the 31 register rows were in the repository before part D, 8 and 27. Five are now: 8, 11, 25,
  27 and 31. R5 was the only gap of rows 11, 25 and 31:
  - row 11 cited the script and the paper module's computation (problem 24);
  - row 25 cited the script;
  - row 31, the thesis number's row, cited the JSON.
- **What does not move.**
  - Rows 9 and 10 carry problem 22's p-values, but they also cite the results check's table R7, so they stay outside
    under R5 (c).
  - No class moves: no file under `docs/data` changed.

**Red, then green.**
- **Red:** the eight `register_check` tests and the four new inventory tests ran against a signature-only skeleton
  of the module, with a `{}` placeholder for its output, before either was written: "12 failed, 42 deselected
  in 0.21s". Each failed for its reason: 2 on the skeleton's `NotImplementedError`; 5 on a `KeyError` and 1 on an
  assertion against the placeholder; 3 on the missing `check_other_sources`; 1 on the declaration's missing
  `paths`.
- **Red, for the `check` command:** the test that `ungated_problems` runs the new check failed while the check was
  left out of it. It reported only the stale build, not the untracked path ("1 failed"). It passed once the check was
  wired in.
- **Green:** "59 passed in 37.36s": the 8 tests of `tests/test_register_check.py` and the 51 of the two inventory files,
  with `RLTRAFFIC_PAPER_DIR` set and `output/` present. Without `RLTRAFFIC_PAPER_DIR`, `tests/test_register_check.py`
  gives "7 passed, 1 skipped in 7.16s", its skip reading `paper_register: needs RLTRAFFIC_PAPER_DIR ...`.

**Mutation check.** 25 mutations, run by the session's scratchpad harness `step2/d/mutate_d.py`: "24 of 25 killed; both modules
restored".
- **Of the module, 21:** the interval's z and its sd, the rounding, the margin, the Welch degrees of freedom,
  problem 22's dropped draws, its counts, its printed digits and its baseline arm, problem 24's arms, its seed
  mean and its second subject, the inputs' digests and their order, the output's encoding, the `--check` mode's
  exit code and its writing, the ported sha256, the key order and the hz1x1 leader. 20 were killed.
- **The survivor:** `replay_count` keeping the last fixed-time episode of a draw instead of the first. It is
  equivalent on the committed inputs: every fixed-time key has one distinct value per draw, on both clocks
  (`p4_6`: 1 episode per draw; `p5_2` and `p9_3`: 5 equal episodes per draw; checked on 2026-12-09).
- **Of the inventory's new check, 4:** a source outside naming files, an untracked file, a source inside naming no
  file, and the check left out of the `check` command. All 4 were killed.

**As in CI.** A depth-1 clone of the branch at `e312b47`, with this commit's files added to its index, `cityflow`, `moss` and
`libsumo` unimportable, `RLTRAFFIC_OUTPUT_ROOT=/nonexistent` and no `RLTRAFFIC_PAPER_DIR`: "54 passed, 5 skipped
in 25.16s". The new skip is `tests/test_register_check.py`'s, reading `paper_register: needs RLTRAFFIC_PAPER_DIR:
the paper track's register_check.json, read in place, never copied`; the other four are part C's.

### This commit (phase 2, part D)

```
 docs/inventory/evidence_inventory.json             |  227 +-
 docs/inventory/evidence_inventory.md               |   14 +-
 docs/inventory/evidence_inventory_declaration.json |   27 +-
 docs/inventory/register_check.json                 | 3772 ++++++++++++++++++++
 docs/plans/evidence_inventory.md                   |   30 +
 docs/returns/EVIDENCE_INVENTORY.md                 |  165 +
 offline/evidence_inventory.py                      |   17 +-
 offline/register_check.py                          |  757 ++++
 tests/test_evidence_inventory.py                   |   42 +
 tests/test_register_check.py                       |  163 +
 10 files changed, 5125 insertions(+), 89 deletions(-)
```

Gates, run by `gates_p1.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`. Two runs are merged below. The whole-tree hygiene gate ran once, in the first run, on the final
bytes of `tests/`: the two changed test files were last written at 18:05:18Z and 18:08:40Z on 2026-12-09, before
that run started at 18:15:27Z. The other gates ran again on the final bytes of all ten files, on 2026-12-12, with
the same output.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh offline/register_check.py docs/inventory/register_check.json tests/test_register_check.py offline/evidence_inventory.py tests/test_evidence_inventory.py docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh offline/register_check.py docs/inventory/register_check.json tests/test_register_check.py offline/evidence_inventory.py tests/test_evidence_inventory.py docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
## guard gate: hygiene
findings=16 baseline=16
OK guard-gate[hygiene]: findings=16, no regression against baseline
ci_gate.py guard-gate --name hygiene exit=0
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only part D's files changed? Y: the stat above.
- The plan's tagged text unchanged? Y: the plan's diff adds revision 15.3 at its end, and removes no line.
- Each of the 37 keys equal to the paper track's file, and both added numbers reproduced to their printed digits? Y.
  Each is computed in this session and checked by a committed test.
- Tests executed? Y: 59 passed with the paper directory and `output/` present; 54 passed and 5 skipped as in CI. The whole suite was NOT RUN; it runs after part H.
- Zero modifications to frozen files, and zero new dependencies? Y: the module imports the standard library and
  `offline.dt_gate`, and its test imports numpy.
- `docs/data`, `PREREGISTRATION.md` and `paper/` unchanged? Y: `paper/` was read only, through `RLTRAFFIC_PAPER_DIR`.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during part D. It was not followed (`CLAUDE.md` §4b).

### Part E (2026-12-12): the R1.1 command (section 13.2; ruling H)

The brief's part E has three requirements:
- **The command.** From committed records and without training, one command regenerates
  `p8_1_final_statistic.json` (its recorded provenance re-injected), `docs/inventory/register_check.json`,
  `p5_2_declaration.json`, `p7_1_canonical_order.json` and `p7_1_paired_scenarios.json`.
- **What it leaves alone.** It never rewrites `p7_1_conversion_audit.json`, and it lists every other `docs/data` file
  with its class. `git diff --exit-code` is clean after it.
- **The test.** An ungated test runs the command into a temporary directory and compares the bytes.

| file | what it is |
|---|---|
| `offline/reproduce.py` | the command: `python -m offline.reproduce [--out-root DIR]` |
| `tests/test_reproduce.py` | 4 ungated tests |
| `tests/test_evidence_inventory.py` | check 9's expected regeneration classes, now Y-CI 4 and Y-cmd 0 |
| the declaration, the JSON and the Markdown under `docs/inventory/` | rebuilt: four regeneration entries name the command and its test, and the audit's entry says the command never rewrites it |

**How each file is made.** Nothing trains, and nothing runs a simulator.
- **`p8_1_final_statistic.json`:** `offline.final_statistic.build_artifact` over the committed records, with the plan's
  seeds (20261128 and 20261129) and 10,000 replicates, serialised by that module. The committed `provenance` block is
  re-injected unchanged, as `tests/test_p8_1_recompute.py` does. The command refuses if `build_artifact` ever starts
  producing that block itself.
- **`register_check.json`:** `offline.register_check` (part D).
- **`p5_2_declaration.json`:** `python -m offline.tier_sweep --out-dir DIR declare-campaign`, in a subprocess, into a
  scratch directory.
- **`p7_1_canonical_order.json` and `p7_1_paired_scenarios.json`:** `python -m offline.backend_alignment --repo-root
  ROOT --out-dir DIR tables`, in a subprocess, into a scratch directory. That command also writes the conversion audit.
  The scratch copy is discarded with the directory, so the committed audit is never rewritten.
- **The thread pin.** The subprocesses inherit the environment, with `OMP_NUM_THREADS` and `MKL_NUM_THREADS` set to 1
  where unset (`DEFERRED` 41).
- **Writing.** All five files are computed before any is written, and each is written atomically.
- **The refusal.** Before computing anything, the command refuses (exit 2, nothing written) if a tracked file under
  `docs/data` has no regeneration class in the inventory.

**Run in this worktree** on 2026-12-12, at `80f3fc5` with part E's files staged and `OMP_NUM_THREADS=1
MKL_NUM_THREADS=1`. `python -m offline.reproduce` exited 0 in 32.78 s, and `git diff --exit-code` then exited 0. The
command's output, with 89 of its 90 listing lines left out:
```
regenerated docs/data/p8_1_final_statistic.json (373400 bytes, sha256 0cb157a5de294f97b3252cd38c3c3347e6317f3072b33fad9dea99e199349e9c)
regenerated docs/inventory/register_check.json (58504 bytes, sha256 3baf66ccd1da78b8ff2c164af6de26971f7a0474f9a0bcca4ada7f587a44b249)
regenerated docs/data/p5_2_declaration.json (11492 bytes, sha256 b0c195363a9ac90411a95c0256451572495d4362bde8ab9f7911cb2dc451e6c6)
regenerated docs/data/p7_1_canonical_order.json (67289 bytes, sha256 3b50a3917faba4bd02cc65a6079455f79be88f3253d4047eb5fc7e70525f4e13)
regenerated docs/data/p7_1_paired_scenarios.json (235631 bytes, sha256 9550cd3f8e0b555ac54a1a94f240605c4e30dde202df20f0f8c2517b622623e4)
never rewritten: docs/data/p7_1_conversion_audit.json (the tables command's copy, made without the gitignored RESCO candidates, was discarded)
not regenerated by this command: 90 tracked files under docs/data, each with its regeneration class from docs/inventory/evidence_inventory.json:
  N-corpus  docs/data/att_ladder_v11.json
now run: git diff --exit-code
```

**Run as a reviewer would.** On 2026-12-12, in a fresh depth-1 clone of the branch with part E's files committed in
it:
- **Missing from the clone:** `scenarios/draws` and the RESCO candidates.
- **Blocked:** `cityflow`, `moss`, `libsumo`, `traci` and `sumolib` were unimportable, in the command and in its
  subprocesses (a `sitecustomize` on `PYTHONPATH`).
- **Unset:** every `RLTRAFFIC_*` variable.

`python -m offline.reproduce` exited 0, `git diff --exit-code` exited 0, and `git status --porcelain` printed nothing.
The five sha256 and the 90-line listing were the same as in the worktree.

**The regeneration classes move**, as revision 15.4 records. Y-CI means an ungated test rebuilds the file byte for
byte from committed files; Y-cmd means a command does, and no test runs it. The R1.1 test runs the command, so
`p5_2_declaration`, `p7_1_canonical_order` and `p7_1_paired_scenarios` are now Y-CI. The counts were Y-CI 1 and Y-cmd
3 at the tag, and are Y-CI 4 and Y-cmd 0 now. No provenance class moves.

**Red, then green.**
- **Red:** the three tests of `tests/test_reproduce.py` and check 9 ran against a signature-only skeleton of
  `offline/reproduce.py` (its constants, with `main` raising `NotImplementedError`) and the declaration of `80f3fc5`:
  `4 failed, 46 deselected in 0.19s`.
  - Two tests failed on the skeleton's `NotImplementedError`.
  - The third failed on `docs/data/p8_1_final_statistic.json`, whose regeneration entry did not name the command yet.
  - Check 9 failed on the expected classes: the declaration still had Y-CI 1 and Y-cmd 3.
- **Red, for the thread pin:** the fourth test was written after the module. It ran red against the module with its
  pin removed (`KeyError: 'OMP_NUM_THREADS'`, "1 failed"), and green against the module as committed.
- **Green:** with the module and the rebuilt declaration, part E's tests with part C's and part D's gave `62 passed in
  69.05s`, with the paper directory and `output/` present. With the fourth test, they gave `63 passed in 67.78s`.

**Mutation check.** 13 mutations of `offline/reproduce.py`, each run against `tests/test_reproduce.py`; all 13 were killed, and
the module was restored byte for byte (sha256 `a103f107…`). The mutations:
- the provenance block not re-injected;
- one bootstrap replicate fewer;
- the check seed replaced by the primary seed;
- the paired scenarios read from the conversion audit's scratch copy;
- the canonical order dropped from the regenerated files;
- the conversion audit written too;
- the refusal removed;
- the class column not padded;
- the conversion audit dropped from the listing;
- the `git diff --exit-code` line printed for any output root;
- the class read from the file's provenance class instead of its regeneration class;
- the `OMP_NUM_THREADS` pin removed;
- `register_check` built from `docs/inventory` instead of `docs/data`.

**As in CI.** In a fresh depth-1 clone with part E's files committed, with no `RLTRAFFIC_*` variable, `RLTRAFFIC_OUTPUT_ROOT`
pointing nowhere and the engines blocked: `58 passed, 5 skipped in 59.73s` for part E's tests with part C's and part
D's. The five skips are part C's and part D's: `shallow_checkout` 2, `paper_register` 2 and `campaign_output` 1.
Part E adds no gated test, so CI's skip count does not move. `git status --porcelain` in the clone printed nothing
afterwards.

**After the shutdown.** The machine shut down unexpectedly on 2026-12-12 after 11:06 local time (10:06Z), as the author
reported, and restarted at 11:20:53 local time (`uptime -s`).
- **What was lost:** the shutdown cleared `/tmp`, and the session's scratchpad with it: the gate and CI-emulation
  helpers, the declaration builder, and the drafts for parts F, G and H. The first gates run of this commit was killed
  in its whole-tree hygiene check, and its result does not count.
- **What was not:** the staged files were unchanged. `git status` showed the tree equal to the index, and
  `offline/reproduce.py` had the sha256 that the mutation check had restored, `a103f107…`.
- **Re-checked after the restart:** part E's tests, with part C's and part D's, gave `63 passed in 76.04s`. The
  command in place exited 0 with the same five sha256 and 90 listing lines, and `git diff --exit-code` exited 0.
- **The gates:** the gate script was rebuilt from `ci.yml`'s three guard steps, and the gates below ran from the start.

### This commit (phase 2, part E)

```
 docs/inventory/evidence_inventory.json             |  64 ++++++--
 docs/inventory/evidence_inventory.md               |   8 +-
 docs/inventory/evidence_inventory_declaration.json |  62 +++++--
 docs/plans/evidence_inventory.md                   |  28 ++++
 docs/returns/EVIDENCE_INVENTORY.md                 | 181 +++++++++++++++++++++
 offline/reproduce.py                               | 173 ++++++++++++++++++++
 tests/test_evidence_inventory.py                   |   6 +-
 tests/test_reproduce.py                            | 101 ++++++++++++
 8 files changed, 590 insertions(+), 33 deletions(-)
```

Gates, run by `gates.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`. Part D's `gates_p1.sh` was lost with `/tmp` in the shutdown; `gates.sh` was rebuilt from
`ci.yml`'s guard steps, and it prints the same lines. Two runs are merged below. The whole-tree hygiene gate ran
once, in the first run, on the final bytes of `tests/`: the two changed test files were last written at 09:43:23Z and
09:48:24Z on 2026-12-12, before that run started at 10:38:38Z. The other gates ran again on the final bytes of all
eight files, with the same output.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh offline/reproduce.py tests/test_reproduce.py tests/test_evidence_inventory.py docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh offline/reproduce.py tests/test_reproduce.py tests/test_evidence_inventory.py docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
## guard gate: hygiene
findings=16 baseline=16
OK guard-gate[hygiene]: findings=16, no regression against baseline
ci_gate.py guard-gate --name hygiene exit=0
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only part E's files changed? Y: the stat above.
- The plan's tagged text unchanged? Y: the plan's diff adds revision 15.4 at its end, and removes no line.
- The command regenerates the five files byte for byte, in this worktree and in a fresh clone, and `git diff
  --exit-code` is clean after it? Y: the two runs above.
- The conversion audit never rewritten? Y: the command never writes it, and the test checks that nothing but the five
  files is written.
- A test changed? Y: check 9's expected regeneration classes, because part E's test now rebuilds three files that were
  Y-cmd (revision 15.4). It was changed first, and ran red against the old declaration.
- Tests executed? Y: 63 passed locally, with the paper directory and `output/` present; 58 passed and 5 skipped as in
  CI. The whole suite was NOT RUN; it runs after part H.
- Zero modifications to frozen files, and zero new dependencies? Y: the command imports the standard library and the
  repository's own `offline` modules.
- `docs/data` and `PREREGISTRATION.md` unchanged? Y: every regenerated file came back byte for byte.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during part E. It was not followed (`CLAUDE.md` §4b).

### Part F (2026-12-12): R6's small text under `docs/inventory/`

Ruling D, R6 (a), 2026-12-08, as the brief of 2026-12-09 restates it: the P9.1 commit-capture lines and the records'
provenance blocks go under `docs/inventory/`, read from `output/` (read only), and a gated `campaign_output` test
checks them against `output/`.

| file | what it is |
|---|---|
| `offline/r6_output_records.py` | the writer: `python -m offline.r6_output_records [--output-root DIR] [--out F] [--check]` |
| `docs/inventory/r6_output_records.json` | its output, format `r6-output-records/1.0`: 146,070 bytes, sha256 `1260ff7162abd59e2b681f5bdda9f8f302228631214f7164886faad7136b6d01` |
| `tests/test_r6_output_records.py` | 6 tests: 5 ungated and 1 gated (`campaign_output`) |
| `offline/evidence_inventory.py` | `check_gap_records`, run by the `check` command: a gap that names its record names a tracked file |
| `tests/test_evidence_inventory.py` | 2 ungated tests of that check, one of them a positive control |
| the declaration, the JSON and the Markdown under `docs/inventory/` | rebuilt: gap R6's state and its record |

**What it holds.** Everything is read from `/home/filip/rltraffic/output`, read only. Paths are recorded relative to
it, and the root is recorded as the artifacts record it, so the bytes do not depend on where `output/` is mounted.
- **The P9.1 commit-capture lines.** The five capture files under `p9_1_runs/` are cited by the five `p9_1_*`
  artifacts and by `p9_2_stage2_iql_t_pins.json`.
  - For each file: its sha256, size and line count, and its "token consumed; stage …" lines. There are 14 in all: 1, 1,
    1, 3 and 8 for `campaign`, `collect`, `d4rl`, `evaluate` and `train`.
  - The 87 citations that point into those lines, each by artifact, JSON pointer, file and line: 70 sessions, 15
    evaluation token lines, 1 d4rl token line and 1 pinned first line.
- **The run records' provenance blocks.** The `provenance` block of each of `p7_3c_finetune.json`'s 30 checkpoints,
  with the checkpoint's sha256. All 30 name commit `42119554` and record `runtime.git_dirty` false.
- **The context-sweep cells.** Section 6's third R6 source: the 2,500 cells behind `p8_1_context_sweep_cells.json`, in
  `output/p5_3c/cells`.
  - The artifact pins each cell file by its sha256, and all 2,500 match.
  - Each cell's code commit and dirty flag sit only in the cell file. The record gives them as a tally: all 2,500 at
    `9c4603ca`, with `code_dirty` false. It adds the sha256 of the sorted per-cell lines (`1581edb7…`). 2,500 copied
    blocks would not be small text.
- **Its rules** come from the declaration's `output_facts`, which part C's gated `check_output_facts` already applies
  to `output/`.
- **What it leaves out.** Section 6's other two R6 sources are settled elsewhere: P8.4b's cells by the re-rolls, and
  row 17 by ruling (c).

**The checks.**
- **Ungated, against the committed files alone.**
  - Every citation resolves to a recorded line. A session's line starts "token consumed; stage <stage> <stamp> from
    <run tree> at <commit>;" with its artifact's values. A token line names its block's stage, run tree and commit. A
    pinned line is the artifact's own copy.
  - Every checkpoint's path, sha256 and commit are its run's, with a clean flag.
  - The cells are the artifact's 2,500, each with one of its `chunk_code_commits` and a clean flag.
- **Positive controls**, one for each check, each reported by that check:
  - a changed commit in a line cited by sessions and by the pins;
  - a changed commit in a token line;
  - a dropped line;
  - a dropped citation;
  - a dropped checkpoint;
  - a dirty checkpoint;
  - a dirty tally;
  - a wrong cell count;
  - a moved cells directory;
  - another output root.
- **Ungated, on a synthetic directory:** the cells' block on two cells, its digest recomputed from two lines written
  out in the test. A cell that differs from its row's sha256 is refused, and so is a row named twice.
- **Ungated, the command:** with its reading of `output/` replaced by the committed record, it writes the record and
  leaves no `.partial` file. `--check` reports a missing file and a changed line as differing, and the written bytes
  as identical. Without `--output-root`, the root is `$RLTRAFFIC_OUTPUT_ROOT`.
- **Gated (`campaign_output`):** the record rebuilt from `output/` equals the committed bytes. Each copied text is
  re-read by a second route: the capture lines with `str.splitlines`, each checkpoint's sha256 with `hashlib`, and the
  cells' lines rebuilt from a listing of their directory.

**Gap R6 and the classes.** R6 (a) has landed. The declaration's gap R6 says so and names its record,
`docs/inventory/r6_output_records.json`. `check_gap_records` keeps that name pointing at a tracked file, as part D's
`check_other_sources` does for the register's sources. **No class moves, and that differs from the plan's section
2.2** (revision 15.5, item 4).
- Section 2.2 says that a gap holds a file at S "until its ruled action lands in step 2; the generator then derives
  the class again", and the master's addition (1) of 2026-12-08 says the same.
- Part F keeps the classes that the brief of 2026-12-09 states, because part C's packet said that part F would raise
  the question rather than move a class.

The options for the master:
- (i) keep the classes as the brief states them, with gap R6 recorded as landed;
- (ii) derive them again under section 2.2:
  - the five `p9_1_*` files ("S R6; rebuild P(g)" at the tag) take P(g), which gives P(g) 7 and S 34;
  - `p7_3c_finetune.json` takes P(a) or stays at S: its clean flags are now in the repository, but in the record
    rather than in the file itself;
  - `p9_2_stage2_iql_t_pins.json` stays at S under R4 and R8;
  - register rows 5 and 22, whose only gap is R6, join the five rows in the repository (8, 11, 25, 27 and 31),
    whichever class `p7_3c_finetune.json` takes. This was computed with the generator's own `_provenance` on a
    changed copy of the declaration.

**After the shutdown.** The declaration builder of parts C to E was lost with `/tmp`.
- Part F changes the declaration with a new script, `step2/f/apply_f.py` in the scratchpad. It loads the declaration,
  changes gap R6's `record` and `state`, and writes it back with the builder's serialisation
  (`json.dumps(..., sort_keys=True, indent=1, ensure_ascii=False)` and a final newline). Before the change, that
  serialisation was checked to reproduce the committed declaration byte for byte. The declaration's diff is the
  `record` line and the `state` line.
- Part F's module and tests were written again after the shutdown, from the repository and `output/`. Every run below
  is from after the restart.

**Red, then green.**
- **Red 1:** the six tests of `tests/test_r6_output_records.py` ran against a signature-only skeleton of the module and
  a placeholder record, `{}`, with the two new tests of `tests/test_evidence_inventory.py`: `8 failed in 0.22s`.
  - The skeleton keeps only the two readers that the test module calls while it is collected (`output_facts` and
    `output_root_from_environment`). Every other function raises `NotImplementedError`.
  - The six failed on the placeholder (`KeyError: 'format_version'` and `KeyError: 'capture_files'`) and on the
    skeleton (`NotImplementedError`, four times). The two failed on `AttributeError`: no `check_gap_records` yet.
- **Red 2:** with `check_gap_records` added and not yet run by `ungated_problems`, the two tests gave `2 failed`. One
  failed because the declaration named no record yet, the other because `ungated_problems` did not report the
  positive control.
- **Red 3:** with the check wired in, `1 failed, 1 passed`. The test that still failed was waiting for the declaration.
- **Green:** with the module, its record written from `output/`, the declaration changed and the inventory rebuilt
  (`check`: "0 problems"), this task's nine test files gave `129 passed in 136.45s`. The paper directory and `output/`
  were present, so every gated test ran.

**Mutation check.** 26 mutations, all killed, each module restored byte for byte afterwards. They ran on part F's
final bytes in the clone described under "As in CI", with `output/` present so that the gated test ran too. The bytes:
module `19a8b0d7…`, its tests `e483d4f6…`, `offline/evidence_inventory.py` `984e4104…` and
`tests/test_evidence_inventory.py` `ab018dc0…`.
- **23 mutations of `offline/r6_output_records.py`**, each run against `tests/test_r6_output_records.py`:
  - the capture lines split on a newline instead of `str.splitlines`; the pinned line not cited, or cited as line 2;
    a token line's number off by one;
  - each check of `check_record` disabled in turn: the format and root, the citations, a session's line, a pinned
    line, a token line, the runs, a checkpoint's flag, the cells' directory, their count and their flag;
  - a cell's sha256 not checked; a row named twice allowed; a cell's flag written in Python's form;
  - the record indented by 2; the checkpoints in reverse order;
  - the command: `--check` always identical, or comparing sizes only; the `.partial` file never moved into place;
    `$RLTRAFFIC_OUTPUT_ROOT` ignored.
- **3 mutations of `check_gap_records`** in `offline/evidence_inventory.py`, each run against its two tests: it never
  reports; it reports tracked records instead of untracked ones; `ungated_problems` does not run it.

An earlier run, made before the command's test and its four mutations were added, killed the first 19 with the five
tests the file held then.

**As in CI.** On 2026-12-12, in a fresh depth-1 clone of the branch at `fe366df` with part F's files added:
- `cityflow`, `moss`, `libsumo`, `traci` and `sumolib` were made unimportable;
- `RLTRAFFIC_PAPER_DIR`, `RLTRAFFIC_CORPUS` and `RLTRAFFIC_CORPUS_V11` were unset, and `RLTRAFFIC_OUTPUT_ROOT` pointed
  at a directory that does not exist.

This task's nine test files gave `119 passed, 10 skipped in 96.16s`. Every skip reason starts with its category:

| category | skips | tests |
|---|---|---|
| `shallow_checkout` | 2 | part C (2) |
| `paper_register` | 2 | part C (1), part D (1) |
| `campaign_output` | 6 | part C (1), item 5 (4), part F (1) |

### This commit (phase 2, part F)

```
 docs/inventory/evidence_inventory.json             |    5 +-
 docs/inventory/evidence_inventory.md               |    4 +-
 docs/inventory/evidence_inventory_declaration.json |    3 +-
 docs/inventory/r6_output_records.json              | 5589 ++++++++++++++++++++
 docs/plans/evidence_inventory.md                   |   54 +
 docs/returns/EVIDENCE_INVENTORY.md                 |  210 +
 offline/evidence_inventory.py                      |    9 +-
 offline/r6_output_records.py                       |  304 ++
 tests/test_evidence_inventory.py                   |   22 +
 tests/test_r6_output_records.py                    |  207 +
 10 files changed, 6401 insertions(+), 6 deletions(-)
```

Gates, run by `gates.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`. Two runs are merged below. The whole-tree hygiene gate ran once, in the first run, on the final
bytes of `tests/`: the two changed test files were last written at 10:56:02Z on 2026-12-12, before that run started at
11:05:13Z. The other gates ran again on the final bytes of all ten files, with the same output.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh offline/r6_output_records.py tests/test_r6_output_records.py docs/inventory/r6_output_records.json offline/evidence_inventory.py tests/test_evidence_inventory.py docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh offline/r6_output_records.py tests/test_r6_output_records.py docs/inventory/r6_output_records.json offline/evidence_inventory.py tests/test_evidence_inventory.py docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
## guard gate: hygiene
findings=16 baseline=16
OK guard-gate[hygiene]: findings=16, no regression against baseline
ci_gate.py guard-gate --name hygiene exit=0
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only part F's files changed? Y: the stat above.
- `output/` read only? Y: the writer opens files under it only to read them, and it wrote its record into the
  worktree.
- The plan's tagged text unchanged? Y: the plan's diff adds revision 15.5 at its end, and removes no line.
- Every copied line and block equal to its source, by a second route? Y: the gated test, run with `output/` present.
- A class moved? N. Section 2.2 would derive the classes again, and the question goes to the master (revision 15.5).
- Tests executed? Y: 129 passed locally; 119 passed and 10 skipped as in CI. The whole suite was NOT RUN; it runs
  after part H.
- Zero modifications to frozen files, and zero new dependencies? Y: the writer imports the standard library and
  `offline.evidence_inventory`, and imports torch only to read the checkpoints.
- `docs/data` and `PREREGISTRATION.md` unchanged? Y.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during part F. It was not followed (`CLAUDE.md` §4b).

### Part G (2026-12-12): D15, the English guard's locale, as a patch

The author's decision D15 (ruling I, 2026-12-08), as the brief of 2026-12-09 restates it:
- a patch to `scripts/check_english.sh` under `docs/patches/`;
- the guard sets `LC_ALL=C.UTF-8` itself, and exits with an error when `grep` reports one;
- the patch is tested on a scratch copy: under `LC_ALL=C` a file with Polish text must be reported, and the whole tree
  under C.UTF-8 must still give 4 findings against the baseline of 4;
- the session does not edit `scripts/`, and the author applies the patch.

| file | what it is |
|---|---|
| `docs/patches/check_english_locale.patch` | the patch, derived against `scripts/check_english.sh` at `9edfc33` (unchanged since; an ancestor of `main`'s `d5a489d`) |
| `docs/patches/README.md` | its entry, at the top (the file is newest first), in the form of the 2026-09-15 entry for `check_english_explicit_paths.patch` |

**The patch.** Three hunks, with one line of context, so that the context carries none of the Polish letters that the
guard's comments quote. A three-line context would have carried line 13's quoted class: the 2026-09-16 correction in
the README records that such a patch once put CI red.
1. `export LC_ALL=C.UTF-8` after `set -uo pipefail`, with a comment naming D15: the guard sets its locale and never
   inherits it.
2. The grep's own exit status is kept, by `exit "${PIPESTATUS[1]}"` inside the command substitution, in place of
   `|| true`. On a status above 1 the guard prints "BLOCKED: grep failed on <file> (exit <n>; LC_ALL=<locale>), so
   nothing was checked." and exits 2.
3. The header names exit 2.

Why exit 2. The plan's section 14 says only "exits with an error". The guard already uses 0 for clean and 1 for
findings. `ci_gate.py guard-gate` refuses any other exit ("these guards return 0 (clean) or 1 (findings), so anything
else means…", `.github/ci/ci_gate.py`). In CI, which runs the guard on the whole tree, a guard that cannot search
therefore fails the gate loudly. A run on named files, which has no baseline behind it, exits 2 where it used to exit 0.

**How it was made.** A `cp` of `scripts/check_english.sh` into the scratchpad was refused by the permission layer,
correctly: `cp` is one of the routes `CLAUDE.md` rule 1 names. The refusal was not worked around. As for the
2026-09-15 patch, the script was read and the modified copy written to the scratchpad
(`step2/g/check_english.patched.sh`). The refused command ran nothing, so it never created the scratch directory. The
next command's `cd` into that directory therefore failed, and its `diff` redirection created an empty
`check_english_locale.patch` at the worktree's root (11:47 local time). The file was the session's own, untracked and
never staged, and it was deleted at once. Nothing under `scripts/` was written.

**The cases,** run by `step2/g/run_cases.sh` at `d33abbb` under `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, the
current guard against the patched copy. The Polish test file is written by the script from UTF-8 bytes, so no Polish
letter enters a tracked file.

| case | the current guard | the patched copy |
|---|---|---|
| 1. a file with Polish text, `LC_ALL=C` | exit 0, no finding, 1 grep error (wrong) | **exit 1, the finding** |
| 2. the same file, `LC_ALL=C.UTF-8` | exit 1, the finding | exit 1, the finding |
| 3. an English file with an arrow and a dash, `LC_ALL=C` | exit 0, after a grep error | exit 0, no error |
| 4. the whole tree, `LC_ALL=C.UTF-8`, as CI runs it | exit 1, 4 findings | exit 1, output byte-identical; `ci_gate.py`: findings=4 baseline=4, OK |
| 5. the whole tree, `LC_ALL=C` | exit 0, and all 1,302 output lines are grep errors (wrong); `ci_gate.py` exit 1, findings=0 baseline=4 | **exit 1, the same 4 findings**: output byte-identical to case 4's |
| 6. the patched copy with its locale line set to `C` | - | **exit 2**: "BLOCKED: grep failed on <file> (exit 2; LC_ALL=C), so nothing was checked." |
| 7. `git apply --check` | - | exit 0 |

The script's output:
```
== 1. a file with Polish text, LC_ALL=C
current                            LC_ALL=C        exit=0  findings=0  grep-errors=1
patched                            LC_ALL=C        exit=1  findings=1  grep-errors=0
== 2. the same file, LC_ALL=C.UTF-8
current                            LC_ALL=C.UTF-8  exit=1  findings=1  grep-errors=0
patched                            LC_ALL=C.UTF-8  exit=1  findings=1  grep-errors=0
== 3. an English file with an arrow and a dash, LC_ALL=C
current                            LC_ALL=C        exit=0  findings=0  grep-errors=1
patched                            LC_ALL=C        exit=0  findings=0  grep-errors=0
== 4. the whole tracked tree, LC_ALL=C.UTF-8, as CI runs it
current exit=1 lines=8; patched exit=1 lines=8
the two outputs are byte-identical
ci_gate.py guard-gate on the patched output: exit=0
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
== 5. the whole tracked tree, LC_ALL=C
current exit=0 lines=1302 of which grep errors: 1302
patched exit=1 lines=8 of which grep errors: 0
the patched outputs under C and under C.UTF-8 are byte-identical
ci_gate.py guard-gate on the current output under C: exit=1
findings=0 baseline=4
FAIL guard-gate[english]: the guard reported no findings at all while 4 are on record. Either they were genuinely fixed 
== 6. the patched guard with its locale line set to C (no UTF-8 locale): grep fails
patched, LC_ALL=C forced inside    LC_ALL=C.UTF-8  exit=2  findings=0  grep-errors=1
BLOCKED: grep failed on <scratchpad>/step2/g/cases/english.md (exit 2; LC_ALL=C), so nothing was checked.
== 7. git apply --check of the patch against this tree
git apply --check exit=0
```

**Also checked.** `git apply --check` exit 0 at `d33abbb`. Applied in a scratch repository, the patch gives exactly the
patched copy. The English guard exits 0 on the patch file.

### This commit (phase 2, part G)

```
 docs/patches/README.md                  |  50 +++++++++++
 docs/patches/check_english_locale.patch |  25 ++++++
 docs/plans/evidence_inventory.md        |  11 +++
 docs/returns/EVIDENCE_INVENTORY.md      | 141 ++++++++++++++++++++++++++++++++
 4 files changed, 227 insertions(+)
```

Gates, run by `gates.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`, twice: once before this transcript and the stat were written into the packet, and once on the
final bytes of all four files, with the same output. The whole-tree hygiene gate did not run. It reads only
`tests/**.py`, and no file under `tests/` differs from part F's commit `d33abbb`, where it gave 16 findings against
the baseline of 16.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh docs/patches/check_english_locale.patch docs/patches/README.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh docs/patches/check_english_locale.patch docs/patches/README.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
whole-tree hygiene gate: not run in this run (WHOLE=no)
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only part G's files changed? Y: the stat above.
- `scripts/` untouched? Y: the frozen-files guard above, and `git diff --stat` shows no path under `scripts/`.
- A file with Polish text reported under `LC_ALL=C` by the patched guard? Y: case 1.
- The whole tree under C.UTF-8 still 4 findings against the baseline of 4? Y: case 4, with the gate's own check.
- The patch applies? Y: `git apply --check` exit 0, and the scratch application equals the patched copy.
- Tests executed? NOT RUN for this commit: it changes no code and no test. The cases above are its checks. The whole
  suite runs after part H.
- Zero new dependencies? Y.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during part G. It was not followed (`CLAUDE.md` §4b).

### Part H (2026-12-12): the `PROJECT_PLAN` section 6 item

Ruling I, D8 (2026-12-08), as the brief of 2026-12-09 restates it: the item `EVIDENCE_INVENTORY` under Phase P10,
unticked, following the file's own conventions (its version line, and a Decisions-Log row if its rules ask for one). It
is ticked at the merge.

**What changes in `docs/PROJECT_PLAN.md`:** one line changed and two added, and nothing else.
- **The item**, first under "Phase P10 — Paper & release": `- [ ] **EVIDENCE_INVENTORY**`, labelled so that this
  packet, `docs/returns/EVIDENCE_INVENTORY.md`, matches it by its base name. One item, not four, as the plan's
  section 8 proposed. It names the plan and its tag, the packet, and what step 2 built.
- **The version line.** The file states no rule for it, so it follows the file's own record. The four edits since
  3.51 (`8764eb1`, `2a3a449`, `a17518f` and `1c0b260`) each changed the version line and added one Decisions-Log row.
  An edit made on a branch only named its branch:
  `8764eb1` set "3.51-p9.4 (branch `task/p9.4-mix50-fresh` only; `main` stays at 3.51)", and the merge set 3.52.
  This edit sets "3.53-evidence-inventory (branch `task/evidence-inventory` only; `main` stays at 3.53)", dated
  2026-12-12, so that no version of `main` is claimed before the merge.
- **One Decisions-Log row**, dated 2026-12-12, first under the log's header (newest first), naming ruling I, D8.

**The diff:**
```diff
diff --git a/docs/PROJECT_PLAN.md b/docs/PROJECT_PLAN.md
index 815e264..ecfe333 100644
--- a/docs/PROJECT_PLAN.md
+++ b/docs/PROJECT_PLAN.md
@@ -3 +3 @@
-**Version:** 3.53 · **Last updated:** 2026-11-29 · **Maintained in:** Master Coordination Chat
+**Version:** 3.53-evidence-inventory (branch `task/evidence-inventory` only; `main` stays at 3.53) · **Last updated:** 2026-12-12 · **Maintained in:** Master Coordination Chat
@@ -759,0 +760 @@ Python ≥3.12, PyTorch, type hints (`from __future__ import annotations`), nump
+- [ ] **EVIDENCE_INVENTORY** The evidence inventory, one task with one packet (`docs/returns/EVIDENCE_INVENTORY.md`): tasks 1.1, 1.3, 1.4 and 1.5 of the paper plan, the gate of its module 1 (R1.1 and R1.2) and the thread pin of `DEFERRED` 41. Plan `docs/plans/evidence_inventory.md` at the tag `evidence-inventory-plan` (`a7bf4fb`), with its dated revisions in section 15; built on `task/evidence-inventory` in step 2 (2026-12-08 to 2026-12-12): `offline/evidence_inventory.py` with the inventory under `docs/inventory/`, `offline/register_check.py`, `offline/reproduce.py` (R1.1's one command), `offline/p8_4b_remeasure.py` (the author's re-roll of 20,300 campaign cells on committed code, "20300 compared, 0 differing") and `offline/r6_output_records.py`. Unticked until the merge commit, which ticks it (`CLAUDE.md` section 6).
@@ -1824,0 +1826 @@ is still running"* are two claims, and the second needs its own command.
+| 2026-12-12 | **EVIDENCE_INVENTORY gets its §6 item, under Phase P10, on its branch only and unticked (ruling I, D8, 2026-12-08).** One item for tasks 1.1, 1.3, 1.4 and 1.5 of the paper plan, the gate of its module 1 and the thread pin of `DEFERRED` 41, because they are one task with one packet. The merge commit ticks it. | The plan's section 8 proposed one item, not four, labelled so that `docs/returns/EVIDENCE_INVENTORY.md` matches it by its base name, as the manual drift check reads (automation: `DEFERRED` 26). `CLAUDE.md` section 6 makes the ticked box part of the merge commit. The version line names the branch, as P9.4's did (`3.51-p9.4`), so that no version of `main` is claimed before the merge. |
```

**The drift check** (`PROJECT_PLAN` section 6) reads `main` only and is not automated (`DEFERRED` 26). This box counts
from the merge commit, which ticks it (`CLAUDE.md` section 6).

### This commit (phase 2, part H)

```
 docs/PROJECT_PLAN.md               |  4 +-
 docs/plans/evidence_inventory.md   |  8 ++++
 docs/returns/EVIDENCE_INVENTORY.md | 84 ++++++++++++++++++++++++++++++++++++++
 3 files changed, 95 insertions(+), 1 deletion(-)
```

Gates, run by `gates.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`, twice: once before this transcript and the stat were written into the packet, and once on the
final bytes of all three files, with the same output. The whole-tree hygiene gate did not run: no file under
`tests/` differs from part F's commit `d33abbb`, where it gave 16 findings against the baseline of 16.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh docs/PROJECT_PLAN.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh docs/PROJECT_PLAN.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
whole-tree hygiene gate: not run in this run (WHOLE=no)
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only `docs/PROJECT_PLAN.md`, the plan and this packet changed? Y: the stat above.
- The item unticked? Y: `- [ ]`.
- `main` untouched? Y: the commit is on `task/evidence-inventory`, and `main` is still `d5a489d`.
- Tests executed? NOT RUN for this commit: it changes no code and no test. The whole suite runs next, at this commit.
- Zero new dependencies? Y.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during part H. It was not followed (`CLAUDE.md` §4b).

### Step 7 (2026-12-12): the first whole-suite run, and a fix to part D

**The first run**, at `df11d6c`, with `OMP_NUM_THREADS` and `MKL_NUM_THREADS` unset so that `tests/conftest.py` was
the only pin, and with the paper directory and `output/` present: `4 failed, 4690 passed, 289 skipped, 30 warnings in
1409.93s (0:23:29)`.
- **Three failures were the sandbox:** the tmux tests of `test_p7_3c_campaign.py`, `test_p7_3c_corpus_driver.py` and
  `test_p7_3d_campaign_path.py`, each failing with "couldn't create directory /tmp/tmux-1000 (Read-only file
  system)". P9.4's packet records the same three failing inside the sandbox and passing outside it.
- **One was this task's:** `tests/test_att_rederivation.py::test_every_offline_module_with_a_main_can_actually_be_run`
  reported `register_check.py`. The test reads every module under `offline/` that defines `main()`, and looks for the
  text `__name__ == "__main__"`. Part D's port kept the paper track's quoting, `if __name__ == '__main__':`, which the
  test does not recognise.
  - **The command worked all along.** Before the fix, `python -m offline.register_check --check` printed
    "docs/inventory/register_check.json: identical" and exited 0, so what parts D and E say about the command holds.
  - **The fix:** the block is now written with double quotes, as the other 50 modules under `offline/` that define
    `main()` write it. The test is unchanged.
  - **Red, then green:** the test alone gave `1 failed in 0.06s` before the fix and `1 passed in 0.06s` after it.
    `tests/test_register_check.py` and `tests/test_reproduce.py`, with the paper directory present, gave `12 passed
    in 45.13s`, and `--check` still printed "identical".
  - **Why part D missed it:** part D's runs covered this task's test files, not `tests/test_att_rederivation.py`. CI
    runs that test ungated, so it would have failed there.

The second run of the brief's pair did not start at `df11d6c`. Both runs start again at this commit.

### This commit (step 7, the fix to part D)

```
 docs/returns/EVIDENCE_INVENTORY.md | 67 ++++++++++++++++++++++++++++++++++++++
 offline/register_check.py          |  2 +-
 2 files changed, 68 insertions(+), 1 deletion(-)
```

Gates, run by `gates.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`, twice: once before this transcript and the stat were written into the packet, and once on the
final bytes of both files, with the same output. The whole-tree hygiene gate did not run: no file under `tests/`
differs from part F's commit `d33abbb`, where it gave 16 findings against the baseline of 16.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh offline/register_check.py docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh offline/register_check.py docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
whole-tree hygiene gate: not run in this run (WHOLE=no)
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only the `__main__` line of `offline/register_check.py` changed in code? Y: the stat above, one line.
- A test changed? N. The failing test is unchanged; the code now satisfies it.
- `docs/inventory/register_check.json` unchanged? Y: `--check` prints "identical".
- Tests executed? Y: the red and green runs above. The whole suite runs next, twice, at this commit.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
during step 7. It was not followed (`CLAUDE.md` §4b).

### Step 7 (2026-12-12): the two whole-suite runs at `53160b2`

**The runs.** `step7/run_suite.sh` in the scratchpad ran `python -u -m pytest -q -p no:cacheprovider -r fEs` in this
worktree at `53160b2`, with no tracked change, one run after the other and never in parallel.
- **The environment:** both runs set `RLTRAFFIC_PAPER_DIR` to the paper directory and unset `RLTRAFFIC_CORPUS`,
  `RLTRAFFIC_CORPUS_V11` and `RLTRAFFIC_OUTPUT_ROOT`, so the main tree's `output/` was read. No skip in either run falls
  in `campaign_output`, `paper_register` or `shallow_checkout`: every gated test of this task ran.
- **The log:** `-u` sends each progress character to the log at once, so a silent log means a silent run. Each log
  prints the two thread variables as the run's Python sees them.

| run | thread variables | as the run saw them | result | UTC |
|---|---|---|---|---|
| 1 | unset in the shell; `tests/conftest.py` the only pin | `<unset>`, `<unset>` | `3 failed, 4691 passed, 289 skipped, 29 warnings in 1427.39s (0:23:47)` | 11:52:38 to 12:16:27 |
| 2 | both set to 1, as CI does | `1`, `1` | `3 failed, 4691 passed, 289 skipped, 29 warnings in 1521.27s (0:25:21)` | 12:51:22 to 13:16:45 |

- **Equal, as section 14 requires.** Passed, skipped and failed are the same. The 289 skip lines are identical once
  sorted, and so are the three failure lines. 4,983 tests were collected in each.
- **The three failures are the sandbox's,** in both runs: the tmux tests of `tests/test_p7_3c_campaign.py`,
  `tests/test_p7_3c_corpus_driver.py` and `tests/test_p7_3d_campaign_path.py`. Each log shows "couldn't create
  directory /tmp/tmux-1000 (Read-only file system)" three times. Run outside the sandbox at `53160b2`, with both
  variables set to 1, the three gave `3 passed in 29.14s`, and none of their tmux sessions was left.

**A first attempt at run 2 stalled. It is not a record.**
- **Where:** it started at 12:16:36Z and wrote nothing after 12:19:39Z, after 1,136 results (1,075 passed, 61
  skipped, 0 failed). The next test in the collection order, 1,137 of 4,983, is
  `tests/test_engine_att_reference.py::test_first_seen_is_start_time_plus_one_interval_on_a_synthetic_flow`. It builds
  `cityflow.Engine(config, 1)`, takes 60 steps, checks two assertions and returns.
- **What the process showed,** read from outside the sandbox at 12:47Z, because a sandboxed `ps` sees only its own
  processes:
  - one thread and no child;
  - blocked in `futex` (syscall 202, op `0x189`): a private wait with no timeout;
  - the CityFlow module mapped;
  - `py-spy dump` put the innermost Python frame at pytest's call of the test (`_pytest/python.py:167`), with no frame
    of the test above it. The test had returned, and its locals were being released.
- **The cause:** every sign matches `DEFERRED` 104. `Engine::~Engine()` sets the plain `bool finished` and then walks
  a two-party barrier. The engine's one worker thread, reading `finished` at its loop head first, has already left,
  so the destructor waits forever. The row recorded the race four times: P5.3c's canary and one of its campaign
  workers (2026-09-29 and 2026-09-30), and P9.1's evaluate stage (2026-11-05 and 2026-11-06). This is an occurrence
  in the test suite. `CityFlow/` is frozen. The row records this occurrence as its fifth since the paper master's
  point 7 (2026-12-13), which replaced this packet's "the row is not this task's to edit".
- **The pin is not involved.** `DEFERRED` 41's pin governs the OpenMP and MKL thread pools. The engine's worker is a
  `std::thread` that the pin does not govern, so this stall bears neither for nor against section 14's statement.
- **Stopped:** with SIGTERM at 12:51:14Z, from outside the sandbox, 31 minutes after the log's last write. pytest
  exited 143, and no process was left. Its diagnostics are in the scratchpad (`step7/stall_diagnostics.txt`). Run 2
  then started again and is the record.

**As in CI, at the tip.** A fresh depth-1 clone of the branch at `53160b2`, set up as in part F: this task's nine
test files gave `119 passed, 10 skipped in 80.58s`. The skips are `campaign_output` 6, `paper_register` 2 and
`shallow_checkout` 2.

**What CI should observe** once the author has applied the D15 patch and pushed:
- **Skipped: 511.** That is run #607's 501 at `413f376` and this task's 10 gated tests. By category:
  - `shallow_checkout` 9 (7 + 2: part C);
  - `paper_register` 5 (3 + 2: parts C and D);
  - `campaign_output` 133 (127 + 6: item 5's 4, part C's 1 and part F's 1);
  - the other six unchanged: `corpus_or_checkpoint` 187, `cityflow` 63, `sumo_traci` 21, `matplotlib` 2,
    `grid4x4_resco_candidates` 18, `main_tree_interpreter` 73.
- **The plan's 505** (shallow_checkout 9, paper_register 4, campaign_output 128) counted part C's four gated tests.
  Item 5, part D and part F add six more.
- **Passed: 4,472.** That is run #607's 4,406 and 66: the nine files' 119, less the 53 that run #607 already
  counted (`tests/test_thread_pin.py` 3, `tests/test_p8_4b_remeasure.py` 46, `tests/test_p8_4b_remeasure_declaration.py`
  4). No other file under `tests/` changed since `413f376`.
- **Failed: 0.** The patch moves no test: no test runs the guard's code or pins its bytes, and `git apply --check`
  exits 0 at `53160b2`.
- **Red at one step only,** "Gate - counts, cross-check and skip ceiling", with "511 tests skipped against a declared
  ceiling of 501". That run is the observation. The ceiling is then raised, 501 to 511, in its own ci(ceiling)
  commit, as `10702e8` did after P8.1's run 46251038937.

### This commit (step 7, the runs recorded)

```
 docs/returns/EVIDENCE_INVENTORY.md | 114 ++++++++++++++++++++++++++++++++++++-
 1 file changed, 113 insertions(+), 1 deletion(-)
```

Gates, run by `gates.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`, twice: once before this transcript and the stat were written into the packet, and once on the
final bytes, with the same output. The whole-tree hygiene gate did not run: no file under `tests/` differs from part
F's commit `d33abbb`, where it gave 16 findings against the baseline of 16. `tests/test_p8_4b_remeasure_result.py`,
the one test that reads this packet, gave `5 passed` on the edited file.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
whole-tree hygiene gate: not run in this run (WHOLE=no)
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only the packet changed? Y: the stat above.
- Both runs at one head, with no tracked change, one after the other? Y: each log's header names `53160b2` and 0
  tracked changes, and their times do not overlap.
- Every count above read from a log or an output of this session? Y. The expected CI counts are arithmetic on run
  #607's recorded counts and the emulation's, and are marked as expected.
- The stalled attempt left behind? N: stopped, and no process was left.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
after the fix commit. It was not followed (`CLAUDE.md` §4b).

### After the push (2026-12-12): run #608, the D15 patch `288f97d`, the ceiling `f3e0b0e` and run #609

The author pushed `413f376..7a012e8`, then `7a012e8..f3e0b0e`. The experiments master's checks of the nine commits of
phase 2 are reported in the brief of 2026-12-12 and are not repeated here.

**Run #608** (id 48980702018) at `7a012e8`: the first run with this task's gated tests, and the observation step 7
expected.

| leg | job | collected | passed | skipped | failed | errors | pytest's summary line |
|---|---|---|---|---|---|---|---|
| ubuntu-24.04 | 150652626686 | 4,983 | 4,472 | 511 | 0 | 0 | `4472 passed, 511 skipped, 4 warnings in 1200.54s (0:20:00)` |
| ubuntu-22.04 | 150652626850 | 4,983 | 4,472 | 511 | 0 | 0 | `4472 passed, 511 skipped, 4 warnings in 751.65s (0:12:31)` |

- **Red at one step only,** on both legs: step 8, "Gate - counts, cross-check and skip ceiling". It printed
  `counts: passed=4472 skipped=511 failed=0 errors=0`, then `FAIL pytest-gate: 511 tests skipped against a declared
  ceiling of 501.` The suite, the three guards, the wheel gate, the upload and the `libc-matrix` job passed.
- **The skips,** read from each leg's `junit.xml` with a verbatim copy of `output/ci_runs/skips.py`:
  - Both legs skipped the same 511 tests, with 127 distinct texts.
  - Against main's last green run, #600 (47681144243 at `d5a489d`: 4,854 collected, 4,353 passed, 501 skipped),
    10 skips are new, in 8 texts, and none was removed. All 10 are this task's gated tests.
  - The branch's last green run, #607 (48288964349 at `413f376`: 4,907 collected, 4,406 passed, 501 skipped),
    skipped exactly what #600 did, by text and by test.

| category | the 501 (the committed breakdown) | #608 | the new skips |
|---|---|---|---|
| `shallow_checkout` | 7 | 9 | `test_evidence_inventory_gated.py` 2 |
| `paper_register` | 3 | 5 | `test_evidence_inventory_gated.py` 1, `test_register_check.py` 1 |
| `campaign_output` | 127 | 133 | `test_p8_4b_remeasure_result.py` 4, `test_evidence_inventory_gated.py` 1, `test_r6_output_records.py` 1 |
| the other six | 364 | 364 | none |

Every count is the one step 7 expected.

**`288f97d`: the author's application of the D15 patch,** made with the command in `docs/patches/README.md`, on top
of `7a012e8`.
- It changes `scripts/check_english.sh` only, with its mode (100755) unchanged, and its message carries no trailer.
- **It is the patch, exactly.** In a scratch index, `7a012e8`'s tree with `docs/patches/check_english_locale.patch`
  applied gives tree `2210aad5…`, which is `288f97d`'s tree. By a second route, `git diff -U1 7a012e8 288f97d` gives
  the patch's hunks; the only difference is the function name that `git diff` adds to one hunk header.
- **The guard.** The author's run under `LC_ALL=C` printed the baseline's four findings and `exit=1`. The session's
  whole-tree run as CI runs it, under `LC_ALL=C.UTF-8`, gave 4 findings against the baseline of 4, the same four
  lines: `.claude/agents/master-coordinator.md:175`, `docs/patches/claude_guard_g1.patch:32`,
  `docs/patches/claude_guard_hygiene.patch:4` and `scripts/claude_guard.sh:47`.

**`f3e0b0e`: the ceiling, 501 to 511,** on top of `288f97d`: `ci(ceiling): 501 -> 511 OBSERVED on run 48980702018
at 7a012e8 -- the evidence inventory's output-, paper- and history-gated tests`.
- **Files:** `.github/ci/ci_baseline.json` and `tests/test_ci_gate.py`, as in `10702e8`.
- **What changed in the baseline:**
  - `skip_ceiling` 501 to 511; `skip_breakdown` as in the table above; `ceiling_if_cityflow_were_built` 438 to 448
    (511, less the 63 CityFlow-gated skips).
  - `measured`: a new block for run 48980702018, with its counts, each new text and test, how it was obtained, the
    tree and the date. The 501 block moved into `superseded` unchanged, with `why_it_was_wrong`: "Not wrong --
    EXPIRED AS DECLARED". Most of the diff's 403 lines are that block, indented one level deeper.
  - **One sentence beyond `10702e8`'s pattern.** The `paper_register` entry of `ceiling_is_a_consequence_of`
    described only P8.1's tests. It now also names this task's two, which read `LOGIC_M2.md` and
    `register_check.json` in place. It is the master's to keep or strike.
- **The test:** `CEILING_CHAIN` gains 511 at its head.
- **How it was built:** by a builder in the scratchpad (`ceiling/build_ceiling_inv.py`), adapted from P8.1's
  `output/ci_runs/p8_1_ceiling/build_ceiling_p81.py`. It read the three runs' artifacts, downloaded into the
  scratchpad, and wrote nothing under `output/`. It refuses before writing on any mismatch:
  - a leg with a failure, or two legs that differ;
  - a removed skip, or a new skip outside this task's four gated test files;
  - #600 and #607 differing;
  - a classification entry that is not a whole new text, or a new text left unclassified;
  - a count other than the brief's.

  Two controls showed it refusing without writing: one text left out of the classification, and #608 given as the
  branch's last green run. Two of the session's own errors were caught the same way before the commit:
  - The classification had dropped the category name that begins three of the texts.
  - Relative paths broke the gate check, and the builder restored both files.

  Both were fixed, and the committed files come from a clean re-run.
- **The proof,** run by the builder after the edit: `tests/test_ci_gate.py` gave `34 passed`. On each leg's
  artifacts, `ci_gate.py pytest-gate` failed with the old baseline (`511 tests skipped against a declared ceiling of
  501`) and passed with the new one (`OK pytest-gate: passed=4472 skipped=511 failed=0 errors=0, skip ceiling 511 (0
  to spare)`).
- **Gates:** English 4 against 4; the two files, exit 0 on both guards; the whole-tree hygiene gate, 16 against 16,
  since a file under `tests/` changed; the frozen guard, exit 0.

**Run #609** (id 49014689936) at `f3e0b0e`: green on both legs, on every condition of the author's instruction of
2026-12-12.

| leg | job | collected | passed | skipped | failed | errors | pytest's summary line |
|---|---|---|---|---|---|---|---|
| ubuntu-24.04 | 150761908422 | 4,983 | 4,472 | 511 | 0 | 0 | `4472 passed, 511 skipped, 4 warnings in 703.79s (0:11:43)` |
| ubuntu-22.04 | 150761908056 | 4,983 | 4,472 | 511 | 0 | 0 | `4472 passed, 511 skipped, 4 warnings in 1251.49s (0:20:51)` |

- **Every step passed** on both legs, and so did the `libc-matrix` job (`OK libc-matrix: 2 legs spanning 2 C
  libraries ['2.35', '2.39']`). The run's conclusion is `success`.
- **The ceiling gate,** on each leg: `OK pytest-gate: passed=4472 skipped=511 failed=0 errors=0, skip ceiling 511 (0
  to spare)`.
- **The English guard,** now the patched one, on each leg: `findings=4 baseline=4`, with the same four lines in each
  leg's `english.out`. The hygiene guard: `findings=16 baseline=16`. The wheel gate: OK.
- **The skips are #608's:** the same 511 tests, with the same 127 texts, on both legs.
- **How it was read:** the verdict lines from the run's log (`gh run view --log`); the counts from each leg's
  `junit.xml` and `pytest.txt`, downloaded into the scratchpad and checked by `green/check_609.py`.

### This commit (after the push: runs #608 and #609 recorded)

```
 docs/returns/EVIDENCE_INVENTORY.md | 157 +++++++++++++++++++++++++++++++++++++
 1 file changed, 157 insertions(+)
```

Gates, run by `gates.sh` in the scratchpad as `ci.yml` runs them, under `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`
and `LC_ALL=C.UTF-8`, twice: once before this transcript and the stat were written into the packet, and once on the
final bytes, with the same output. The whole-tree hygiene gate did not run: no file under `tests/` differs from
`f3e0b0e`, where it gave 16 findings against the baseline of 16, as run #609 did on both legs.
`tests/test_p8_4b_remeasure_result.py`, the one test that reads this packet, gave `5 passed` on the edited file.
```
$ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
$ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
$ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
## guard gate: english
findings=4 baseline=4
OK guard-gate[english]: findings=4, no regression against baseline
ci_gate.py guard-gate --name english exit=0
$ bash scripts/check_english.sh docs/returns/EVIDENCE_INVENTORY.md
check_english.sh (the commit's files) exit=0
$ bash scripts/check_test_hygiene.sh docs/returns/EVIDENCE_INVENTORY.md
check_test_hygiene.sh (the commit's files) exit=0
whole-tree hygiene gate: not run in this run (WHOLE=no)
$ bash scripts/claude_guard.sh --frozen-only
claude_guard.sh --frozen-only exit=0
```

**Self-review for this commit** (Y/N):

- Only the packet changed? Y: the stat above.
- Every count above read from a run's artifacts or log, or from an output of this session? Y.
- Run #609 green on every condition of the author's instruction before this commit? Y: the section above.
- Anything pushed, tagged or merged by the session? N.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again
before the ceiling commit and before this one. It was not followed (`CLAUDE.md` §4b).

### The corrections of 2026-12-13, before the merge

**The brief.** "EVIDENCE INVENTORY, STEP 2: THE PAPER MASTER'S CORRECTIONS OF 2026-12-13, BEFORE THE MERGE." The paper
master accepted step 2 on 2026-12-13 and ruled on its open points (points 3–14). This round carries out points 3, 4,
5, 7, 8, 10, 11 and 12, in four commits:

| commit | what |
|---|---|
| a, `a1f124d` | the generator's per-file R7 record and its checks, with 32 tests |
| b, `fbf8547` | the R7 records, ten checked and 29 not, with a pin test; no class changes |
| c, `5afa76b` | part F's classes, derived again (point 3), with the tests that pin them |
| d, this commit | the declaration's texts (points 4, 5 and 10), `DEFERRED` 104 (point 7), this record, the AI-assistance record (point 11), the scripts (point 12) and the plan's revision 15.8 |

Not this round's:
- point 6: the `paper_register` sentence in `ci_baseline.json` stays as it is;
- point 9: accepted, and nothing changes;
- point 13: `docs/returns/P8.4b.md` stays unchanged;
- point 14: Dependabot, at task 1.6;
- the `PROJECT_PLAN` tick, at the merge.

**R7 changes no class, on the session's reading of three files.** Of the ten files R7 can lower, four started from
another worktree and six did not. Each keeps its class, and `p7_3c_finetune.json` takes the P(a) that point 3 grants
on this check. **Three answers rest on less than a printed command,** and each record's `basis` says so in its first
word. If the master reads one of them as not settled by its packet, that file goes to S. The merge rule then sends the
report to the paper master before the merge.
- `p5_2_spatial_footprint.json` and `p5_3b_nortg.json` are INFERRED. No command line or capture of the run survives.
  The packet says the file was generated from a clean tree at the recorded commit, and the run's own record gives the
  working directory's HEAD as that commit: a task-branch commit (`886df0f`, `82a4128`) that was never `main`'s tip
  (`git rev-list --first-parent main`). So the working directory was a tree checked out at it, and nothing records a
  `PYTHONPATH` that points elsewhere.
- `p7_3b_anchor_training.json` is SETTLED BY RECORDS UNDER `output/`, which the review names, not by a packet line: the
  launcher `output/p7_3b_runs/train_anchor.sh` sets `WORK_TREE`, exports it as `PYTHONPATH`, changes into it and
  refuses a dirty tree, and the capture prints the commit and the copy into that worktree's `docs/data`.

**R7, file by file (point 8).** The rule: if the run did not start from a worktree other than the process's working
directory, the class stays and stops being provisional; if it did, the code root's commit is recorded from the packet
(R7 (a)), and the file takes the class that a record made at the time gives, or S. Each record is in the declaration's
`r7.files` and in the inventory's Markdown section "R7, file by file"; every cited line is checked: a line in the
working tree by `check`, a line at a commit through the history file's `r7_lines`, and a line under `output/` by the
gated `campaign_output` test.

| file | class R7 gives | from another worktree | working directory | code root | code root's commit | where the run started (`path:line`) | the code root's commit from the packet | the record made at the time |
|---|---|---|---|---|---|---|---|---|
| `p5_2b_iql_correction.json` | P(a) | yes | `/home/filip/rltraffic` | `/home/filip/rltraffic-p52b-run` | `4e849fa` | `offline/campaigns/p5_2b_correction.sh@4e849fa:57`, `offline/campaigns/p5_2b_correction.sh@4e849fa:74`, `offline/campaigns/p5_2b_correction.sh@4e849fa:111`, `offline/campaigns/p5_2b_correction.sh@4e849fa:116`, `docs/data/p5_2b_iql_correction.json:309` | `docs/returns/P5.2b.md:92` | `docs/data/p5_2b_iql_correction.json:310`, `docs/data/p5_2b_iql_correction.json:311`, `offline/iql_correction.py@4e849fa:1891`, `offline/compute_latency.py@4e849fa:198`, `offline/compute_latency.py@4e849fa:771`, `output/p5_2b_runs/correction_capture.txt:42` (sha256 `0b205123f70e…`) |
| `p5_3c_context_sweep.json` | P(a) | yes | `/home/filip/rltraffic` | `/home/filip/rltraffic-p53c-run` | `9c4603c` | `offline/campaigns/p5_3c_eval.sh@9c4603c:89`, `offline/campaigns/p5_3c_eval.sh@9c4603c:91`, `offline/campaigns/p5_3c_eval.sh@9c4603c:160`, `offline/campaigns/p5_3c_eval.sh@9c4603c:394`, `docs/returns/P5.3c.md:167`, `docs/returns/P5.3c.md:174` | `docs/returns/P5.3c.md:183`, `docs/returns/P5.3c.md:192` | `docs/data/p5_3c_context_sweep.json:7107`, `docs/data/p5_3c_context_sweep.json:7108`, `offline/context_sweep.py@9c4603c:280`, `offline/context_sweep.py@9c4603c:284`, `docs/returns/P5.3c.md:220` |
| `p7_3c_finetune.json` | P(a) | yes | `/home/filip/rltraffic` | `/home/filip/rltraffic-p73c-run` | `4211955` | `offline/campaigns/p7_3c_finetune.sh@4211955:68`, `offline/campaigns/p7_3c_finetune.sh@4211955:70`, `offline/campaigns/p7_3c_finetune.sh@4211955:136`, `offline/campaigns/p7_3c_finetune.sh@4211955:301`, `docs/returns/P7.3c.md:1572` | `docs/returns/P7.3c.md:397`, `docs/returns/P7.3c.md:1333` | `docs/inventory/r6_output_records.json:270`, `docs/inventory/r6_output_records.json:278`, `offline/few_shot.py@4211955:305`, `offline/few_shot.py@4211955:314`, `offline/few_shot.py@4211955:320` |
| `p8_4a_admission.json` | P(a) | yes | `/home/filip/rltraffic` | `/home/filip/rltraffic-p84a` | `cf569af` | `docs/data/p8_4a_admission.json:44564`, `docs/data/p8_4a_admission.json:44558`, `docs/data/p8_4a_admission.json:44563`, `offline/admission_probe.py@cf569af:1563`, `docs/returns/P8.4a.md:502`, `docs/reviews/P8.4a.md:52` | `docs/returns/P8.4a.md:531` | `docs/data/p8_4a_admission.json:44557`, `docs/data/p8_4a_admission.json:44559`, `docs/data/p8_4a_admission.json:44560` |
| `p5_2_spatial_footprint.json` | P(a) | no | `/home/filip/rltraffic-p54` | `/home/filip/rltraffic-p54` | `886df0f` | `docs/returns/P5.4.md:171`, `docs/briefs/BRIEF_40_p5.4_spatial_footprint.md:3`, `docs/reviews/P5.4.md:49`, `docs/data/p5_2_spatial_footprint.json:3972`, `docs/data/p5_2_spatial_footprint.json:3973` | - | - |
| `p5_3b_decomposition.json` | P(a) | no | `/home/filip/rltraffic-p53b` | `/home/filip/rltraffic-p53b` | `570f460` | `docs/returns/P5.3b-fix.md:3`, `docs/returns/P5.3b-fix.md:443`, `docs/reviews/P5.3b-fix-preflight.md:13`, `offline/campaigns/p5_3b_decomp.sh@570f460:69`, `offline/campaigns/p5_3b_decomp.sh@570f460:97`, `offline/campaigns/p5_3b_decomp.sh@570f460:100`, `docs/data/p5_3b_decomposition.json:168246` | - | - |
| `p5_3b_nortg.json` | P(a) | no | `/home/filip/rltraffic-p53b` | `/home/filip/rltraffic-p53b` | `82a4128` | `docs/returns/P5.3b-fix.md:3`, `docs/returns/P5.3b-fix.md:521`, `offline/campaigns/p5_3b_decomp.sh@570f460:250`, `offline/campaigns/p5_3b_decomp.sh@570f460:252`, `docs/data/p5_3b_nortg.json:41071`, `docs/data/p5_3b_nortg.json:41072` | - | - |
| `p5_3c_train.json` | P(a+b) | no | `/home/filip/rltraffic-p53c-run` | `/home/filip/rltraffic-p53c-run` | `1f446f2` | `offline/campaigns/p5_3c_train.sh@1f446f2:93`, `offline/campaigns/p5_3c_train.sh@1f446f2:157`, `offline/campaigns/p5_3c_train.sh@1f446f2:333`, `output/p5_3c_runs/train_capture.txt:1` (sha256 `ca280f358ee9…`), `output/p5_3c_runs/train_capture.txt:8` (sha256 `ca280f358ee9…`), `docs/returns/P5.3c.md:143`, `docs/briefs/BRIEF_42_p5.3c_context_length.md:442` | - | - |
| `p7_3b_anchor_training.json` | P(a) | no | `/home/filip/rltraffic-p73b` | `/home/filip/rltraffic-p73b` | `b35216c` | `output/p7_3b_runs/train_anchor.sh:36` (sha256 `fe30f8a2864e…`), `output/p7_3b_runs/train_anchor.sh:46` (sha256 `fe30f8a2864e…`), `output/p7_3b_runs/train_anchor.sh:52` (sha256 `fe30f8a2864e…`), `output/p7_3b_runs/train_anchor.sh:61` (sha256 `fe30f8a2864e…`), `output/p7_3b_runs/train_capture.txt:3` (sha256 `83a7e43e29d8…`), `output/p7_3b_runs/train_capture.txt:25` (sha256 `83a7e43e29d8…`), `docs/returns/P7.3b.md:141`, `docs/reviews/P7.3b.md:94` | - | - |
| `p8_4b_g0_reference.json` | P(a) | no | `/home/filip/rltraffic-p84b-g0` | `/home/filip/rltraffic-p84b-g0` | `e4ba53c` | `docs/data/p8_4b_g0_reference.json:1840`, `docs/data/p8_4b_g0_reference.json:1834`, `docs/data/p8_4b_g0_reference.json:1839`, `offline/admission_probe.py@e4ba53c:1563`, `docs/returns/P8.4b.md:9`, `docs/plans/p8.4b-g0.md:9`, `docs/briefs/BRIEF_32_p8.4b_gate0_engine_att_reference.md:417`, `docs/reviews/P8.4b.md:130` | - | - |

Not checked, class S or N (29): `p4_3_p4_gate_effect_sizes.json`, `p4_3_probe.json`, `p4_3_rtg.json`, `p4_4_baselines.json`, `p4_4_training.json`, `p4_5_baselines.json`, `p4_5_selection.json`, `p4_6_declaration.json`, `p4_6_grid.json`, `p4_6_selection_diagnostics.json`, `p4_6_training.json`, `p4_7_declaration.json`, `p4_7_selection_diagnostics.json`, `p4_7_training.json`, `p4_dt_config.json`, `p4_gate.json`, `p4_heldout_thresholds.json`, `p4_k20_att_engine_rows.json`, `p4_secondary_training_draws.json`, `p4_training.json`, `p5_1_declaration.json`, `p5_1_grid.json`, `p5_2_declaration.json`, `p5_2_declaration_fixedtime.json`, `p5_2_declaration_mappo1000.json`, `p5_2_declaration_maxpressure.json`, `p5_2_declaration_random.json`, `p5_3a_rtg_probe.json`, `p8_4a_admission_escalated.json`.

The four from another worktree each have a helper that reads the code root, never the process's working directory:
`compute_latency._git_provenance` (`git -C` the module's root) for `p5_2b_iql_correction`,
`context_sweep._code_provenance` for `p5_3c_context_sweep`, `few_shot._code_commit` and `_code_tree_dirty` for
`p7_3c_finetune` (its thirty records are in `docs/inventory/r6_output_records.json` since part F), and
`admission_probe.code_provenance`, which records the working directory and the code root apart, for `p8_4a_admission`.
That is exactly what section 2.2's P(a) asks for.

**Part F's classes (point 3).** Option (ii) of revision 15.5: gap R6 landed in part F, so the classes are derived
again under section 2.2.

| | P(d) | P(g) | P(a) | P(a+b) | S | N |
|---|---|---|---|---|---|---|
| before (the brief of 2026-12-09) | 1 | 2 | 35 | 1 | 39 | 16 |
| after (point 3) | 1 | 7 | 36 | 1 | 33 | 16 |

- the five `p9_1_*` files ("S R6; rebuild P(g)" at the tag) take P(g), the gated rebuild that their `ruling_c` names;
- `p7_3c_finetune.json` takes P(a), on point 8's check, which it passes;
- `p9_2_stage2_iql_t_pins.json` stays at S under R4 and R8;
- the register rows in the repository: 5, 8, 11, 22, 25, 27 and 31 (before: 8, 11, 25, 27 and 31). Rows 5 and 22
  were held only by R6. The set is derived by `_provenance`, and it equals the ruling's.

**The texts (points 4, 5 and 10).**
- Q-C1 (point 4): the "Review of 2026-10-03" that row 28 cites is the paper track's "reviewer 2" review, written by a
  Claude session (`claude/recenzja_reviewer2_rltraffic_2026-10-03.md` in the paper project, with sections 4.x). It
  stays outside the repository, as FACTS.md does (R5 (c)). The declaration records it as a source of the paper track
  outside the repository and as an AI review, not an independent one. Row 28 claims nothing, so nothing is blocked.
  The source's note is replaced and its ruling is recorded. **One test changes with it, as the ruled change:**
  `tests/test_evidence_inventory.py` asserted that the source had no ruling (`... ["ruling"] is None`); it now asserts
  that the ruling is Q-C1's of 2026-12-13.
- The declaration's `assembled` text (point 5) now names the lost scripts (`step2/phase2/build_declaration.py`, with
  `extra_blocks.py` and `decl_h.py`), says that "reviewed" means checked by an AI session, the implementing Claude Code
  session, not by a person, names part F's `apply_f.py`, and states the rule of 2026-12-13: the declaration is
  changed only by a committed script or by a manual edit, each with the tests passing. Every change of this round to
  the declaration was a manual edit, with the Edit tool, checked afterwards for the file's canonical form (sorted
  keys, one-space indent) and by the tests.
- Row 28's route (point 10): "the ruling's text of 2026-12-08, repeated on 2026-12-09, names all of them but row 8".
  The route itself is unchanged.

**`DEFERRED` 104 (point 7).** The row's Item cell, where its occurrences are recorded, gets a fifth: 2026-12-12, the
second whole-suite run at `53160b2`, stalled after
`tests/test_engine_att_reference.py::test_first_seen_is_start_time_plus_one_interval_on_a_synthetic_flow`, stopped
with SIGTERM after 31 minutes, pytest exit 143, with a reference to this packet's section "Step 7 (2026-12-12): the
two whole-suite runs at `53160b2`". The row's other columns are unchanged. That section's sentence "the row is not
this task's to edit" is replaced, as the ruling says.

**The AI-assistance record (point 11).** All thirteen "Human verification performed" points now state only what the
author did himself, or "none recorded". The masters' checks are in a separate sentence, each marked "(an AI chat)";
the first point's "advisor" is the experiments master. The session's checks stay the session's. "The author and the
experiments master check the commits on GitHub before the run" is replaced by what happened. The author's push and his
application of the patch stay as actions, not as verification. The author's own check before the merge is recorded
when he has made it.

**The scratchpad scripts (point 12).**
- **The copies were not made.** `mkdir /home/filip/rltraffic/output/ci_runs/evidence_inventory` failed in the sandbox
  with "Read-only file system", so, as the brief says, nothing was worked around and the commands are below for the
  author. The directory does not exist.
- **The five, all still in the scratchpad** (`/tmp/claude-1000/s/495875670845/scratchpad/`):

  | file | bytes | sha256 |
  |---|---|---|
  | `ceiling/build_ceiling_inv.py` | 18304 | `ef9f697604a89ca6e169e816fbddbd1b8b4ea1a8b02e3007d54531a535d80de5` |
  | `green/check_609.py` | 3816 | `7ee380407ec343b660a69f9fdae3b674fbdfaa4cdf605fa42d80848d778c1b52` |
  | `scripts610/check_610.py` | 6976 | `3416fc4a0afb03cda1d7e532ab52826beeda9d1c9c8053ff07c293db2231c2da` |
  | `gates.sh` | 3617 | `4a6b1f628271fcde21cfd17b209b562fa7bc9bd0166543d0b747c3b8e438f949` |
  | `step7/stall_diagnostics.txt` | 1213 | `d29d313fb5bf21476fd0a39d66c5e7ec0d56a1423223ff5e5af153d9850af830` |

  **The copies now exist (2026-12-13, before the merge).** The author ran the commands below at 15:54 from his own
  terminal. `/home/filip/rltraffic/output/ci_runs/evidence_inventory/` holds exactly these five files, and each is
  `OK` under `sha256sum -c` (section "Before the merge (2026-12-13)" below).
- **The commands for the author,** from his own terminal, outside the sandbox, before the machine restarts (a restart
  clears `/tmp`). `mkdir` refuses an existing directory, `cp -n` never overwrites, and nothing is moved:
  ```bash
  (
  set -eu
  S=/tmp/claude-1000/s/495875670845/scratchpad
  D=/home/filip/rltraffic/output/ci_runs/evidence_inventory
  if [ -e "$D" ]; then echo "REFUSING: $D already exists"; exit 1; fi
  mkdir "$D"
  cp -n "$S/ceiling/build_ceiling_inv.py" "$S/green/check_609.py" "$S/scripts610/check_610.py" "$S/gates.sh" \
        "$S/step7/stall_diagnostics.txt" "$D/"
  cd "$D"
  sha256sum -c <<'EOF'
  ef9f697604a89ca6e169e816fbddbd1b8b4ea1a8b02e3007d54531a535d80de5  build_ceiling_inv.py
  7ee380407ec343b660a69f9fdae3b674fbdfaa4cdf605fa42d80848d778c1b52  check_609.py
  3416fc4a0afb03cda1d7e532ab52826beeda9d1c9c8053ff07c293db2231c2da  check_610.py
  4a6b1f628271fcde21cfd17b209b562fa7bc9bd0166543d0b747c3b8e438f949  gates.sh
  d29d313fb5bf21476fd0a39d66c5e7ec0d56a1423223ff5e5af153d9850af830  stall_diagnostics.txt
  EOF
  ls -la "$D"
  )
  ```
  Expected: five lines ending `OK`, then the five files. It takes seconds.
- **Lost, not recreated:** `build_declaration.py`, `extra_blocks.py` and `decl_h.py` (the declaration's builder), step
  1's survey scripts (the plan's section 10), `build_result.py` and `gates_p1.sh`. The shutdown of 2026-12-12 cleared
  the scratchpad. What they produced is committed, and checked:
  - the declaration, by `tests/test_evidence_inventory.py`, which re-checks every structured fact in it against the
    repository;
  - the plan's tables at the tag, from the survey: the facts the declaration took from them are re-checked the same way;
  - `docs/inventory/p8_4b_remeasure_result.json` (`build_result.py`), by `tests/test_p8_4b_remeasure_result.py`: one
    ungated test against the declaration, the committed audit and this packet, and four gated tests that recompute it
    from `output/`;
  - the gate transcripts that `gates_p1.sh` printed, from phase 1 to part D, are records of runs in this packet; CI runs
    the same three guards on every push.
- **Other scratchpad scripts that wrote committed content,** named and not copied:

  | script | sha256 | what it wrote |
  |---|---|---|
  | `step2/f/apply_f.py` | `86d04a048265bf1460252cb7b0fd68d10a6ab52c28792d4960b1b5ae522f9b81` | part F (`d33abbb`): the two gap-record tests, `check_gap_records` and its wiring, and the declaration's gap R6 record and state |
  | `step2/h/apply_h.py` | `5847c3f393db23752f5d3631af3f8387565883e678e19133c2e85ef4cc1593ff` | part H (`df11d6c`): the `PROJECT_PLAN` item, its version line and its Decisions-Log row |
  | `green/apply_green.py` | `dbfea1d6ca16fa38aceda7091ac9112c79f24f546c2e0fa31ce3bc84d476e245` | `250c110`: this packet's record of runs #608 and #609 |

  `ceiling/build_ceiling_inv.py`, one of the five, wrote `f3e0b0e`'s two files. The rest write no committed content:
  the gate, mutation and red-run helpers restore what they change or write into the scratchpad, and
  `step2/f/r6_output_records.py` and `test_r6_output_records.py` are drafts byte-identical to the committed files.

**The merge rule (the paper master's, 2026-12-13).** The experiments master merges without another report to the
paper master only when all of these hold: R7 changes no class; no gated test is added (the ceiling stays 511); CI is
green at the tip; the author's own check gives five identical files and "0 problems". If R7 changes a class, the
report goes to the paper master before the merge. **The first two hold:** R7 changes no class, on the session's
reading of the three answers above, and no gated test is added. The other two wait for the push.

**What CI should observe at the tip:** on both legs, 5,017 collected, 4,506 passed, 511 skipped and 0 failed. That is
run #610's 4,983, 4,472 and 511 with this round's 34 new tests, all ungated: 32 in a, 1 in b and 1 in c. The ceiling
gate should print "511 (0 to spare)", the English guard 4 against 4 and the hygiene guard 16 against 16.

**The checks at the tip.** This task's test files, with `output/` and as in CI, `offline.reproduce --out-root` into a
temporary directory with a byte comparison of its five files, and the whole suite once run at the tip, after this
commit. Their results are in the session's report of 2026-12-13 to the author. The packet records them with the
author's own check, before the merge.

**The author's check at the tip** (the brief's "one check that the author makes himself"):
It takes about two minutes and needs no break. It writes only into two new directories under `/tmp`, and deletes and
moves nothing.
```bash
(
set -eu
C=/tmp/ei-check-clone-20261213
O=/tmp/ei-check-out-20261213
if [ -e "$C" ] || [ -e "$O" ]; then echo "REFUSING: $C or $O already exists"; exit 1; fi
TIP=$(git -C /home/filip/rltraffic rev-parse origin/task/evidence-inventory)
echo "the pushed tip: $TIP"
git clone --quiet --no-local --branch task/evidence-inventory /home/filip/rltraffic "$C"
cd "$C"
if [ "$(git rev-parse HEAD)" != "$TIP" ]; then echo "REFUSING: the clone's HEAD is not the pushed tip"; exit 1; fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/filip/rltraffic/.venv/bin/python
"$PY" -c 'import offline; print("offline is imported from", offline.__file__)'
mkdir "$O"
"$PY" -m offline.reproduce --out-root "$O"
for f in docs/data/p8_1_final_statistic.json docs/inventory/register_check.json docs/data/p5_2_declaration.json \
         docs/data/p7_1_canonical_order.json docs/data/p7_1_paired_scenarios.json; do
  if cmp "$O/$f" "$f"; then echo "identical: $f"; else echo "DIFFERS: $f"; fi
done
"$PY" -m offline.evidence_inventory check
git status --porcelain
)
```
Expected:
- `offline` imported from `/tmp/ei-check-clone-20261213/offline/__init__.py`;
- five `identical:` lines and `0 problems`;
- nothing from `git status --porcelain`.

### Commits a to d (the corrections of 2026-12-13)

Every run below set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`, and every run of the English guard set
`LC_ALL=C.UTF-8`. The gates are `gates.sh` in the scratchpad, as `ci.yml` runs them; at each commit `python -m
offline.evidence_inventory check` printed `0 problems`. The test counts are of the two inventory test files,
`tests/test_evidence_inventory.py` and `tests/test_evidence_inventory_gated.py`, with `output/` and the paper directory
present.

**Commit a, `a1f124d` (feat, tests): the generator's per-file R7 record.**
```
 docs/inventory/evidence_inventory.json         | 102 +++++++++++++++++++++++++++-
 docs/inventory/evidence_inventory.md           |  11 ++-
 docs/inventory/evidence_inventory_history.json |   5 +-
 offline/evidence_inventory.py                  | 198 ++++++++++++++++++++++++++++++++++++++++++++++++++++--
 tests/test_evidence_inventory.py               | 235 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
 5 files changed, 543 insertions(+), 8 deletions(-)
```
- **Red first,** against a signature-only skeleton of the new functions: `26 failed`. By their tracebacks:
  - 24 on `NotImplementedError`;
  - 1 on `KeyError: 'r7'`, the inventory's file row without its record;
  - 1 on the missing problem "an R7 candidate without a record", since `ungated_problems` did not yet run `check_r7`.

  A first red run had failures for a wrong reason: the tests' helper that finds a cited line by its text found the
  text on two lines of `docs/returns/P8.4a.md` (531 and 532). The cited text was made unique and the red run repeated.
- **Green:** `85 passed`. After the green run, the record's positive controls were split so that each asserts its own
  branch's message, which took the R7 tests from 26 to 32. All mutations ran against the final tests.
- **35 mutations of the R7 code, all killed:** each citation kind and its checks; the line key; the history's lines,
  read off by one, for every kind, or with git's failure ignored; each key, root and empty-string check; the commit
  from the packet; the class a record made at the time gives, and the move to S; the class against the file's; the
  code root's commit against the file's commits; the coverage in both directions; the history's extra lines; each
  output check; and the wiring of the output check and of `check_r7` itself.
- **Gates:** two runs. The first ran the whole-tree hygiene check, `findings=16 baseline=16`. Its English steps ran
  while a mutation was in place, so they are not counted. The second ran on the final bytes:
  ```
  $ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
  $ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
  check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
  $ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
  ## guard gate: english
  findings=4 baseline=4
  OK guard-gate[english]: findings=4, no regression against baseline
  ci_gate.py guard-gate --name english exit=0
  $ bash scripts/check_english.sh offline/evidence_inventory.py tests/test_evidence_inventory.py docs/inventory/evidence_inventory_history.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md
  check_english.sh (the commit's files) exit=0
  $ bash scripts/check_test_hygiene.sh offline/evidence_inventory.py tests/test_evidence_inventory.py docs/inventory/evidence_inventory_history.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md
  check_test_hygiene.sh (the commit's files) exit=0
  whole-tree hygiene gate: not run in this run (WHOLE=no)
  $ bash scripts/claude_guard.sh --frozen-only
  claude_guard.sh --frozen-only exit=0
  ```

**Commit b, `fbf8547` (docs, tests): the R7 records.**
```
 docs/inventory/evidence_inventory.json             | 894 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++----
 docs/inventory/evidence_inventory.md               | 122 ++++++++-
 docs/inventory/evidence_inventory_declaration.json | 847 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++-
 docs/inventory/evidence_inventory_history.json     |  33 ++-
 tests/test_evidence_inventory.py                   |  34 +++
 5 files changed, 1875 insertions(+), 55 deletions(-)
```
- **The records** are manual edits of the declaration with the Edit tool. The file is still in its canonical form,
  `json.dumps(indent=1, ensure_ascii=False, sort_keys=True)` plus a newline. A separate check re-read the 88
  citations: 0 missing.
- **The history** was regenerated with the committed generator: 30 lines at commits in `r7_lines`, none unreadable.
- **One pin test,** `test_r7_the_ten_answers_change_no_class`. It pins the ten classes and flags and the 29 unchecked
  records, and checks each class against the tag's text by a second route. 4 of 4 one-string mutations of the
  declaration made it fail.
- **9 mutations of the code that only a record makes visible, all killed:** the history's lines, the file row, the
  counts, the Markdown's rows, citations and unchecked list, and the top level. One mutation was first written so
  that the module no longer compiled, and its "kill" meant nothing. It was replaced by a valid one, which a test
  caught. The harness now refuses a mutation that does not compile, and all 44 of sets A and B compile.
- **Green,** on commit b's exact content: `86 passed`.
- **Gates:** the first run's whole-tree hygiene check gave `findings=16 baseline=16`, with the frozen guard at exit 0.
  Its English steps overlapped the mutation run and are not counted. The second ran on the final bytes:
  ```
  $ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
  $ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
  check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
  $ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
  ## guard gate: english
  findings=4 baseline=4
  OK guard-gate[english]: findings=4, no regression against baseline
  ci_gate.py guard-gate --name english exit=0
  $ bash scripts/check_english.sh docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory_history.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md tests/test_evidence_inventory.py
  check_english.sh (the commit's files) exit=0
  $ bash scripts/check_test_hygiene.sh docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory_history.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md tests/test_evidence_inventory.py
  check_test_hygiene.sh (the commit's files) exit=0
  whole-tree hygiene gate: not run in this run (WHOLE=no)
  $ bash scripts/claude_guard.sh --frozen-only
  claude_guard.sh --frozen-only exit=0
  ```

**Commit c, `5afa76b` (docs, tests): part F's classes.**
```
 docs/inventory/evidence_inventory.json             | 219 ++++++++++++++++++++++---------------------------------------
 docs/inventory/evidence_inventory.md               |  52 +++++++--------
 docs/inventory/evidence_inventory_declaration.json |  61 +++++++----------
 tests/test_evidence_inventory.py                   |  36 ++++++++--
 4 files changed, 161 insertions(+), 207 deletions(-)
```
- **Which tests encode the old classes:** the unchanged tests, run on the new declaration, gave `2 failed, 84
  passed`. The two failures were the counts' pin and the rows' pin: P(g) 7 against 2, P(a) 36 against 35, S 33
  against 39, and the rows' list.
- **The ruled pins and one new test,** `test_point_3_derives_part_f_classes_again`:
  - red against commit b's declaration, `3 failed`;
  - green against commit c's, `3 passed`;
  - both files `87 passed`.

  Changing the two pins is the ruling (point 3), not a test made to pass.
- **5 of 5 one-string mutations of the declaration** made the new test fail: a `p9_1_*` file back to S; P(g) for
  `p7_3c_finetune`; R6 kept on `p9_2_stage2_iql_t_pins`; a ruling that does not name point 3; and the R7 record's
  class.
- **Gates,** with the whole-tree hygiene check, since `tests/` changed. The declaration's edits for commit d began
  about a minute after this run's English steps, so the English guard was run again on commit c's staged bytes
  (exit 0, and a positive control with one Polish letter exits 1). The whole-tree hygiene check read commit c's
  exact test file, unchanged since before the run:
  ```
  $ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
  $ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
  check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
  $ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
  ## guard gate: english
  findings=4 baseline=4
  OK guard-gate[english]: findings=4, no regression against baseline
  ci_gate.py guard-gate --name english exit=0
  $ bash scripts/check_english.sh docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md tests/test_evidence_inventory.py
  check_english.sh (the commit's files) exit=0
  $ bash scripts/check_test_hygiene.sh docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md tests/test_evidence_inventory.py
  check_test_hygiene.sh (the commit's files) exit=0
  $ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
  check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
  ## guard gate: hygiene
  findings=16 baseline=16
  OK guard-gate[hygiene]: findings=16, no regression against baseline
  ci_gate.py guard-gate --name hygiene exit=0
  $ bash scripts/claude_guard.sh --frozen-only
  claude_guard.sh --frozen-only exit=0
  ```

**Commit d, this commit (docs, tests): the texts, `DEFERRED` 104, this record and revision 15.8.**
```
 docs/inventory/evidence_inventory.json             |   8 +-
 docs/inventory/evidence_inventory.md               |   4 +-
 docs/inventory/evidence_inventory_declaration.json |   8 +-
 docs/notes/DEFERRED.md                             |   2 +-
 docs/plans/evidence_inventory.md                   |  89 +++++++++++
 docs/returns/EVIDENCE_INVENTORY.md                 | 515 +++++++++++++++++++++++++++++++++++++++++++++++++++++++++----
 tests/test_evidence_inventory.py                   |   7 +-
 7 files changed, 590 insertions(+), 43 deletions(-)
```
- **The ruled change (point 4).** The unchanged tests on commit d's declaration gave `1 failed, 86 passed`. The one
  failure is the assertion that row 28's source had no ruling. It now asserts Q-C1's ruling of 2026-12-13 and the
  record point 4 asks for: outside the repository, an AI review and not an independent one, no gap. Against commit c's
  inventory it fails (`AssertionError: None`). Against this commit's, both inventory test files give `87 passed`.
- **5 of 5 mutations** of row 28's source record in the inventory made it fail: the note's "an AI review, not an
  independent one", its "outside the repository", the ruling's date, a gap, and `in_repository`.
- `tests/test_p8_4b_remeasure_result.py`, the one test that reads this packet: `5 passed`, on the packet with this record in it.
- **Gates,** twice. The first run, below, includes the whole-tree hygiene check, since `tests/` changed; it ran
  before this transcript and the stat were written into the packet. The second ran the English, file and frozen
  guards on the final bytes and printed the same lines for them:
  ```
  $ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
  $ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
  check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
  $ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
  ## guard gate: english
  findings=4 baseline=4
  OK guard-gate[english]: findings=4, no regression against baseline
  ci_gate.py guard-gate --name english exit=0
  $ bash scripts/check_english.sh docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/notes/DEFERRED.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md tests/test_evidence_inventory.py
  check_english.sh (the commit's files) exit=0
  $ bash scripts/check_test_hygiene.sh docs/inventory/evidence_inventory_declaration.json docs/inventory/evidence_inventory.json docs/inventory/evidence_inventory.md docs/notes/DEFERRED.md docs/plans/evidence_inventory.md docs/returns/EVIDENCE_INVENTORY.md tests/test_evidence_inventory.py
  check_test_hygiene.sh (the commit's files) exit=0
  $ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
  check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
  ## guard gate: hygiene
  findings=16 baseline=16
  OK guard-gate[hygiene]: findings=16, no regression against baseline
  ci_gate.py guard-gate --name hygiene exit=0
  $ bash scripts/claude_guard.sh --frozen-only
  claude_guard.sh --frozen-only exit=0
  ```

**Self-review for the four commits** (Y/N):
- R7 changes no class? Y, on the session's reading of the three answers flagged above.
- No gated test added, so the ceiling stays 511? Y: every new test runs in CI.
- `docs/inventory/` rebuilt only with the committed generator? Y.
- Every change to the declaration a manual edit, with the tests passing? Y.
- A test changed to make it pass? N. The two pins of c and the Q-C1 assertion of d change as the rulings (points 3
  and 4) say, and each was shown failing against the old state first.
- Nothing under `docs/data`, `scripts/`, `.claude/`, `.github/`, `paper/` or `output/` changed, and
  `PREREGISTRATION.md` and the plan's tagged text are unchanged? Y.
- Anything pushed, tagged or merged by the session? N.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again in
this round. It was not followed (`CLAUDE.md` §4b), and none of the four commits carries one.

### Before the merge (2026-12-13): run #611, the author's check and the box ticked

**The brief.** "EVIDENCE INVENTORY, STEP 2: THE LAST COMMIT BEFORE THE MERGE." One docs commit after `ced9e17`
records what happened after the session's report on commits a to d, and ticks the box. It touches only this packet
and `docs/PROJECT_PLAN.md`.

**The merge rule now (the paper master's, 2026-12-13).** It replaces the rule in the section "The corrections of
2026-12-13". The experiments master merges without another report when all of these hold:
- one docs commit after `ced9e17` records the above and ticks the box, and it touches only
  `docs/returns/EVIDENCE_INVENTORY.md` and `docs/PROJECT_PLAN.md`;
- CI at that new tip is green: 5,017 collected, 4,506 passed, 511 skipped, 0 failed, ceiling 511 (0 to spare);
- `main` goes to that tip by fast-forward, with no merge commit and no trailer. The author pushes `main`.

If the commit must touch anything else (`offline/`, `docs/data`, `docs/inventory`, the plan, tests), or CI fails,
there is no merge. This commit touches only the two files.

**CI run #611 at `ced9e17`,** read by the session, read only, once it had ended:

| | ubuntu-22.04 | ubuntu-24.04 |
|---|---|---|
| collected | 5,017 | 5,017 |
| passed | 4,506 | 4,506 |
| skipped | 511 | 511 |
| failed / errors | 0 / 0 | 0 / 0 |
| ceiling gate | "skip ceiling 511 (0 to spare)" | the same |
| English guard | 4 against 4 | the same |
| hygiene guard | 16 against 16 | the same |
| commit checked out | `ced9e17` | `ced9e17` |

- **The run:** #611 (`49124384322`), a push at `ced9e17`, from 14:55:11Z to 15:45:02Z, concluded success. All three
  jobs, the two suite legs and `libc-matrix` (C libraries 2.35 and 2.39), succeeded with no failed step. The wheel
  gate passed on both legs.
- **The skips are identical to #610's** on each leg, by message (127 distinct texts) and by test, and the two legs
  are identical to each other. `english.out` and `hygiene.out` are byte-identical to #610's.
- **The collected tests** are #610's 4,983 and 34 more, with none removed. All 34 are in
  `tests/test_evidence_inventory.py`, the only test file the corrections changed. They equal a local collection of
  that file at `ced9e17` (83 tests) minus #610's 49.
- **How:** from the API's metadata, both legs' artifacts and each job's raw log, by `scripts611/check_611.py` in the
  scratchpad (9,230 bytes, sha256 `7832eb1ca894e920598d1f18318bb2864bb4a0e55907423df9b8011c46bf7374`), adapted from
  `check_610.py`. It ends with `CONDITIONS: ALL HOLD`, exit 0. Five altered copies each made it fail for the right
  reason: a count off by one in `pytest.txt`, the ceiling line in a job log, one skip message in `junit.xml`, the
  hygiene line in a job log, and one test case removed from `junit.xml`. The script writes no committed content and
  is not one of point 12's five, so it stays in the scratchpad.

**The session's checks at `ced9e17`,** which the section "The corrections of 2026-12-13" said this packet would
record:
- this task's nine test files, with `output/` and the paper directory: `163 passed`;
- the same nine as in CI, in a fresh depth-1 clone at `ced9e17` with the engines unimportable and no paper
  directory, corpus or `output/`: `153 passed, 10 skipped`, the same ten skips as at `53160b2`. The clone's tracked
  tree was unchanged after the run;
- `python -m offline.reproduce --out-root` into a new temporary directory: the five files identical under `cmp`, the
  worktree unchanged, and `check` "0 problems". These three checks ran from 13:50:18Z to 13:56:43Z;
- the whole suite once, pinned, with the paper directory set, from 13:56:54Z to 14:29:26Z: `3 failed, 4725 passed,
  289 skipped` in 32:29, 5,017 collected. Its skip lines and its three failures are those of step 7's pinned run;
  only `passed` moved, by the corrections' 34 tests. The three failures are the tmux tests, whose socket the sandbox
  denies ("Operation not permitted"). Outside the sandbox the same three gave `3 passed in 38.72s`, with no tmux
  server before or after. The run never went silent.

**The author's check at `ced9e17`,** as the brief of 2026-12-13 reports it. He ran the block of the section "The
corrections of 2026-12-13" from his own terminal, outside the sandbox, with one refusal that the experiments master
added: the block refuses unless `offline` is imported from the clone.
- **First run, 15:56:** it created `/tmp/ei-check-clone-20261213`, a clone at `ced9e17`, and
  `/tmp/ei-check-out-20261213`. Its output was not kept.
- **Second run, the record,** in the new directories `/tmp/ei-check-clone-20261213b` and
  `/tmp/ei-check-out-20261213b`; the block had refused the old names, as designed. It printed:
  - "the pushed tip: ced9e17729edecf619cfb30c2294d8c943bae073";
  - "offline is imported from /tmp/ei-check-clone-20261213b/offline/__init__.py";
  - from `python -m offline.reproduce`: the five files regenerated with sha256 `0cb157a5…`, `3baf66cc…`,
    `b0c19536…`, `3b50a391…` and `9550cd3f…` (`p8_1_final_statistic`, `register_check`, `p5_2_declaration`,
    `p7_1_canonical_order` and `p7_1_paired_scenarios`), each "identical" under `cmp`; "never rewritten:
    docs/data/p7_1_conversion_audit.json"; and the list of the 90 files not regenerated, with their classes;
  - from `python -m offline.evidence_inventory check`: "0 problems";
  - nothing from `git status --porcelain`.
- **The session's comparison:** each printed prefix begins the sha256 of the same file committed at `ced9e17`:
  `0cb157a5de294f97…`, `3baf66ccd1da78b8…`, `b0c195363a9ac904…`, `3b50a3917faba4bd…` and `9550cd3f8e0b555a…`.

**Point 12's copies.** The author's action and his check, as the brief reports them:
- at 15:54 he created `/home/filip/rltraffic/output/ci_runs/evidence_inventory/` with the five files;
- `sha256sum -c` printed "OK" for each of `build_ceiling_inv.py`, `check_609.py`, `check_610.py`, `gates.sh` and
  `stall_diagnostics.txt`;
- `ls -la` listed exactly those five (18304, 3816, 6976, 3617 and 1213 bytes), and `cp` printed only its warning
  that `-n` is non-portable.

The session then checked the copies, read only. The directory is flat, and its five files were written at 14:54:40Z,
15:54:40 local time. Each passes `sha256sum -c` against point 12's table and is byte-identical to its scratchpad
source.

**The R7 readings, accepted (2026-12-13).** The paper master (an AI chat) checked at `ced9e17` the declaration's r7
records, the lines they cite and `main`'s first-parent history. On 2026-12-13 it accepted the three readings the
corrections flagged (`p5_2_spatial_footprint`, `p5_3b_nortg` and `p7_3b_anchor_training`): R7 changes no class. Its
record is `claude/inwentarz_r7_decyzja_mastera_2026-12-13.md` in the paper project, outside the repository. The
declaration is not changed: the merge rule keeps `docs/inventory/` out of this commit, and the three records stay as
committed, each saying first what its answer rests on.

**The experiments master's check (an AI chat).** It checked commits a to d on GitHub:
- files as reported, no trailers, and the protected paths untouched;
- the plan's tagged text still a byte prefix;
- the inventory's counts, the R7 records and the texts.

In another environment it ran `check` ("0 problems") and `tests/test_evidence_inventory.py`: 83 passed, 49 of which
existed before the corrections and 34 are new.

**What CI should observe at this commit:** the same as at `ced9e17`. On both legs: 5,017 collected, 4,506 passed,
511 skipped and 0 failed. The ceiling gate should print "511 (0 to spare)", the English guard 4 against 4 and the
hygiene guard 16 against 16. This commit changes no code and no test.

### This commit (before the merge)

```
 docs/PROJECT_PLAN.md               |   5 +-
 docs/returns/EVIDENCE_INVENTORY.md | 206 +++++++++++++++++++++++++++++++++++++
 2 files changed, 209 insertions(+), 2 deletions(-)
```
- **`docs/PROJECT_PLAN.md`,** by the file's own conventions:
  - the item `EVIDENCE_INVENTORY` under Phase P10 ticked. As P8.1's tick did, it opens with "DONE" and the merge,
    gives one sentence on what the task gave, and keeps the planned text after "*(As planned:)*";
  - the version line set to 3.54, `main`'s next version, and its date to 2026-12-13. The plan's section 15.7 says:
    "The merge commit sets `main`'s next version and ticks the box";
  - one Decisions-Log row, at the top of the log.
- **This packet:** the status line at the top, the line beside point 12's table, this section, and in the
  AI-assistance record the point "Human verification performed before the merge", with this commit's tool,
  authorship and decision lines.
- **Tests, before the commit,** from 16:00:52Z to 16:08:57Z, on the two files as edited and before the stat, this
  list and the gates' output were written in:
  - the test files that read this packet or the plan, found by grep under `tests/`: 19 test files mention
    `PROJECT_PLAN` or this packet, and only `tests/test_p8_4b_remeasure_result.py` opens either file, this packet. It
    is one of the nine below. The three that name the plan in their code or a comment (`tests/test_tier_statements.py`,
    `tests/test_p0_baseline_anchors.py` and `tests/test_transfer_calibration.py`) ran too: `258 passed, 22 skipped`,
    each skip a test that needs `output/` at the worktree's own root;
  - `python -m offline.evidence_inventory check`: "0 problems";
  - this task's nine test files, with `output/` and the paper directory: `163 passed`;
  - the nine as in CI: the two files committed in a scratch clone at `ced9e17`, a commit that never left the
    scratchpad, then a depth-1 clone of that, with the engines unimportable and no paper directory, corpus or
    `output/`: `153 passed, 10 skipped`, the same ten skips as at `ced9e17`. The clone's tracked tree was unchanged
    after the run.

  The Decisions-Log row's last wording edit came during the worktree run. No test reads the plan, and the scratch
  commit holds the plan's final bytes.
- **Gates,** twice. The first run, below, includes the whole-tree hygiene check, as the brief asks, though no file
  under `tests/` changes; it ran before this transcript and the stat were written into the packet. The second ran the
  English, file and frozen guards on the final bytes and printed the same lines for them:
  ```
  $ export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8   # DEFERRED 41, as ci.yml sets them; the locale, as the brief asks
  $ bash scripts/check_english.sh > english.out 2>&1; code=$?      # ci.yml "Guard 2 of 3", whole tree
  check_english.sh (whole tree, as CI) exit=1; output lines: 8, of which 'code point value ... too large': 0
  $ python .github/ci/ci_gate.py guard-gate --name english --output english.out --guard-exit "$code" --baseline .github/ci/ci_baseline.json
  ## guard gate: english
  findings=4 baseline=4
  OK guard-gate[english]: findings=4, no regression against baseline
  ci_gate.py guard-gate --name english exit=0
  $ bash scripts/check_english.sh docs/returns/EVIDENCE_INVENTORY.md docs/PROJECT_PLAN.md
  check_english.sh (the commit's files) exit=0
  $ bash scripts/check_test_hygiene.sh docs/returns/EVIDENCE_INVENTORY.md docs/PROJECT_PLAN.md
  check_test_hygiene.sh (the commit's files) exit=0
  $ bash scripts/check_test_hygiene.sh > hygiene.out 2>&1; code=$?   # ci.yml "Guard 3 of 3", whole tree
  check_test_hygiene.sh (whole tree, as CI) exit=1; output lines: 40
  ## guard gate: hygiene
  findings=16 baseline=16
  OK guard-gate[hygiene]: findings=16, no regression against baseline
  ci_gate.py guard-gate --name hygiene exit=0
  $ bash scripts/claude_guard.sh --frozen-only
  claude_guard.sh --frozen-only exit=0
  ```

**Self-review for this commit** (Y/N):
- Only `docs/returns/EVIDENCE_INVENTORY.md` and `docs/PROJECT_PLAN.md` changed? Y.
- Nothing under `offline/`, `docs/data`, `docs/inventory`, `docs/plans/`, `tests/`, `scripts/`, `.claude/`,
  `.github/`, `paper/` or `output/` changed, and `PREREGISTRATION.md` is unchanged? Y.
- `check` gives "0 problems", and the tests pass with no change outside the two files? Y.
- Anything pushed, tagged or merged by the session? N.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again for
this commit. It was not followed (`CLAUDE.md` §4b), and the commit carries none.

### After the merge (2026-12-13): register row 15's resampled interval, H4's "registered test" note and the record of the merge

**The brief.** "EVIDENCE INVENTORY, AFTER THE MERGE: ROW 15'S RESAMPLED INTERVAL, THE "REGISTERED TEST" NOTE, AND THE
RECORD OF THE MERGE": the paper master's points of 2026-12-13, set when it accepted the merge. The work is on
`task/evidence-inventory`, as P8.1's follow-up (`d5a489d`) worked on its own branch after its merge. It is three
commits, each staged by name and with no trailer:
- a, `ece867a`: the key, its tests and the regenerated `docs/inventory/register_check.json`;
- b, `22a8001`: H4's note and the rebuilt inventory;
- c, this commit: this packet, `docs/PROJECT_PLAN.md` and the plan's revision 15.9.

**The merge rule for this follow-up (the paper master's, 2026-12-13):**
- green CI at the new tip;
- no new gated test;
- the author's own check at the new tip: five identical files and "0 problems";
- `main` fast-forwarded by the author;
- a report after the merge.

If the 20261128 interval had not rounded to [0.31, 0.87], the report would have gone to the paper master before the
merge. It rounds to [0.31, 0.87].

**The merge.** The author fast-forwarded `main` on GitHub on 2026-12-13 from `d5a489d` to `3b4af76`, with
`git push origin 3b4af7615dbf3204a8cf5053329dbe63490b28a7:refs/heads/main`, after run #612 was green at `3b4af76`. The
session checked, read only:
- `origin/main` and `origin/task/evidence-inventory` are both `3b4af76`;
- `d5a489d..3b4af76` holds 28 commits, all on the first-parent line: no merge commit, and no message with a trailer
  line;
- origin holds 35 tags, none of them new and none on `3b4af76`.

The local `main` branch stays at `d5a489d`: the session does not move it.

**CI runs #612 and #613,** read by the session, read only, as it read #611:

| | #612 | #613 |
|---|---|---|
| id | `49135045911` | `49149312676` |
| commit, branch | `3b4af76`, `task/evidence-inventory` | `3b4af76`, `main` (the merge push) |
| from – to (UTC) | 16:35:48Z – 17:13:31Z | 18:50:07Z – 19:29:47Z |
| collected, each leg | 5,017 | 5,017 |
| passed / skipped / failed / errors, each leg | 4,506 / 511 / 0 / 0 | 4,506 / 511 / 0 / 0 |
| ceiling gate | "skip ceiling 511 (0 to spare)" | the same |
| English / hygiene guard | 4 against 4 / 16 against 16 | the same |
| skips and collected tests | identical to #611's | identical to #612's |

- **Both runs,** a push each, concluded success: the two suite legs and `libc-matrix` (C libraries 2.35 and 2.39),
  with no failed step. The wheel gate passed on both legs.
- **The legs** of each run are identical to each other, by skip message (127 distinct texts), by skipped test and by
  collected test. Each leg's skips and collected tests equal the same leg's in the run before, with none added and
  none removed. pytest's wall time: #612, 796.10 s on ubuntu-22.04 and 996.89 s on ubuntu-24.04; #613, 1,044.91 s and
  752.90 s.
- **How:** from the API's metadata, both legs' artifacts and each job's raw log, by `check_612.py` and
  `check_613.py`, adapted from `check_611.py`. Each ends with `CONDITIONS: ALL HOLD`, exit 0. Altered copies each made
  the check fail for the right reason: for each run, a count off by one in `pytest.txt`, the ceiling line in a job log,
  one skip message in `junit.xml`, the hygiene line in a job log and one test case removed from `junit.xml`; for #613,
  also the run's branch changed in its metadata.

**The check scripts' copies.** On 2026-12-13 at 21:17 the author copied `check_613.py` into
`/home/filip/rltraffic/output/ci_runs/evidence_inventory/` as the directory's eighth file: 8,215 bytes, sha256
`b93a4f1edacdfd1a2adea5ca5117684ba20a15784ef2b95abdd862c2c88251e4`, and `sha256sum -c` printed "OK". The sixth and
seventh, `check_611.py` (9,230 bytes, `7832eb1c…`) and `check_612.py` (7,887 bytes, `e78439f5…`), he had copied at
18:49:41Z with the session's commands of the same day. The session then checked the directory read only: it is flat
and holds eight files; the three copies pass `sha256sum -c` and are byte-identical to their scratchpad sources;
`check_613.py` was written at 20:17:46Z, 21:17:46 local time.

**Gate R1 is not closed on `main` (the paper master's correction of 2026-12-13).** `main` carries the gate's tools:
R1.1's command, `python -m offline.reproduce`, and table H, which the inventory's check 8 holds against R1.2. A
reviewer passes the gate: a fresh session that runs R1.1 and checks R1.2. The author's check at `ced9e17` stays the
record of human verification. The ticked item in `docs/PROJECT_PLAN.md` section 6 read as if the gate were passed: it
is ticked DONE, and its planned text names "the gate of its module 1 (R1.1 and R1.2)" among the task's parts. Commit c
adds one clause to it: "**Gate R1 of module 1 is not closed on `main`** (the paper master's correction of 2026-12-13):
`main` carries its tools, R1.1's command and table H, and a reviewer passes it, a fresh session that runs R1.1 and
checks R1.2."

**This task's record: what changed, and why.**
1. **Register row 15's gap closure, resampled (commit a; the paper master's point 1).** `offline/register_check.py`
   gains the key `register_row_15_gap_closure_resampled`, the file's last.
   - **Inputs,** from `docs/data` only: `p7_3c_grid4x4.json`, the fine-tuned arm (subject `ft_k100`, arm
     `b_mean_k100`) and `clause_3` (G and `closure_fraction`); `p7_3d_grid4x4.json`, the zero-shot arm (subject
     `mappo1000_dt_nomix_h4`, arm `b_mean_k100`); `rho_e_sumo` per (seed, draw), 5 seeds × 100 draws, each arm's grid
     built by `final_statistic.arm_grid`.
   - **Method:** P8.1's, through `offline/final_statistic.py`'s own functions (`draw_indices`, `group_seed_indices`,
     `grid_means` and `percentile_interval`; `N_REPLICATES` = 10,000), with seed 20261128 and P8.1's check seed
     20261129.
     - Both arms are resampled in P8.1's seed group of the zero-shot arm, `p7_3d:mappo1000_dt_nomix_h4/b_mean_k100`.
       Each seed's fine-tuned model starts from that seed's zero-shot model, so each replicate draws the same seeds
       and the same draws for both.
     - Each replicate's closure is (the fine-tuned mean ρ − the zero-shot mean ρ) / G, with G held at `clause_3`'s
       registered value, 0.11453573207299894.
     - As P8.1 refuses on this clock, the module refuses a cell whose stored `rho_e_sumo` is not `transfer_curve.rho`
       of its `e_sumo` and its draw's two anchors, under `==`. All 1,000 cells pass.
   - **The values:**

     | seed | interval | to three decimals | to two decimals |
     |---|---|---|---|
     | 20261128, the primary | [0.30605185374180494, 0.8668942552336244] | [0.306, 0.867] | [0.31, 0.87] |
     | 20261129, the check | [0.3005843137459887, 0.865920080887189] | [0.301, 0.866] | [0.30, 0.87] |

     Both equal the brief's outside reimplementation to three decimals. The primary rounds to [0.31, 0.87], so the
     brief's stop condition did not fire.
   - **Copied unchanged from the artifact:** the point estimate, 0.6189340689274045; A24's registered interval,
     [0.5028031274248487, 0.7350650104299604]; its verdict, "(i)"; and the label "An analysis added after the results
     (2026-12-13), exploratory: A24's closure fraction with the seeds and the draws resampled as P8.1 resamples them.
     A24(d)'s registered interval and verdict do not change."
   - **`docs/inventory/register_check.json`,** regenerated by the module: 60,869 bytes, sha256
     `21c2916dc8b54a4c986bf7fea29de5975e649498bfa9720ea441bad159bf8af2`. Against `3b4af76`'s file, only the new key
     and `p7_3c_grid4x4.json`'s digest among the `inputs` are new; every other key and its place are unchanged, and
     the paper track's 37 keys stay value for value. `FORMAT_VERSION` stays `register-check/1.0`, since the change only
     adds a key.
   - **Tests.** `tests/test_register_check.py` now holds 13 tests: 12 ungated and 1 gated (`paper_register`). The
     five new ones are ungated and read `docs/data` only. They were written first and run red: 6 failed, 6 passed and
     1 skipped, each failure for the right reason (the key missing, the key set one short, and a ρ check that did not
     raise). Green: 12 passed and 1 skipped without the paper directory, as in CI, and 13 passed with it. The five:
     - both intervals equal those computed directly with `final_statistic`'s functions, under `==`;
     - both again by a second route, numpy alone with the seed sequences rebuilt from `hashlib`, within 1e-12;
     - the registered part equals `clause_3`, with the label, G and the two arms;
     - three negative controls each change the interval: an unpaired seed group, G recomputed in each replicate, and
       a wrong seed;
     - a stored ρ changed by 1e-9 in a copy of `p7_3c_grid4x4.json` is refused, and the unchanged copy rebuilds the
       committed bytes.
   - **One test renamed, its property changed and not weakened.** `test_the_ported_keys_and_the_two_added_keys` is now
     `test_the_ported_keys_and_the_three_added_keys`. It asserts the 37 ported keys and the three added ones, last
     and in order.
     - The property it held before, exactly two added keys, is retired by the paper master's point 1 of 2026-12-13,
       which adds the third.
     - The net test count rises by five, and the new assertion pins the change (`PROJECT_PLAN` section 7, on deleting
       a test).
     - The rename was made with the tests, before the module, and the test failed red for that reason.
     - Commit a's message describes the tests but does not name the rename; this packet and commit c's message do.
   - **Mutations:** 20 of 20 killed, in a scratch clone, each twice. Each died against the committed output, and
     again against the output the mutant regenerates, where tests that check meaning rather than bytes killed it.
   - **The session's reading:** the brief's "a recomputed G" is read as G recomputed in each replicate from that
     replicate's zero-shot mean. The brief's other words fix the rest.
2. **H4's note (commit b; the paper master's point 2).** The declaration's H4 record, whose note was null, now
   carries: "The artifact's key (p5_3c_context_sweep.json /confirmatory) and the registration (A26(d)) say
   "confirmatory", while the paper calls this test a "registered test" (the paper track's labels; its R2 gate note of
   2026-12-13); docs/data is frozen, so the artifact keeps its key." It is anchored at A26(d), whose words "The
   confirmatory family is {T1, T2, T3}" check 3 resolves in `PREREGISTRATION.md`.
   - **A manual edit, with the tests passing** (the rule of 2026-12-13). The session also extended the `assembled`
     text's list of the changes of 2026-12-13 that are manual edits with "and after the merge H4's note", so that the
     list stays complete. That addition is the session's, for the master to keep or strike. The declaration still
     equals its canonical serialisation.
   - **Rebuilt with the committed generator:** `history` rewrote its file unchanged; `build` changed
     `evidence_inventory.json` in two leaves only, H4's note and the declaration's sha256 (now `1b64a9f2…`), and the
     Markdown in the same two places; `check` gave "0 problems".
   - **No class, status or R3 answer changes:** P(d) 1, P(g) 7, P(a) 36, P(a+b) 1, S 33, N 16 (94 files); 13
     confirmed, 5 refuted, 6 inconclusive, 1 withdrawn and 5 not computed (30 rows).
3. **The records (commit c).** This section and the status line at the top; the dated note in part D's table of
   files; in `docs/PROJECT_PLAN.md`, the version line 3.55, one Decisions-Log row and the item's clause; and the plan's
   revision 15.9.
   - **The version and the row.** `PROJECT_PLAN` states no written rule for its version line. Its practice is that
     each merge to `main` sets the next version with one Decisions-Log row: `a17518f` set 3.52, `1c0b260` 3.53 and
     `3b4af76` 3.54. The plan's section 15.7 records it: "The merge commit sets `main`'s next version". This commit is
     the one `main` fast-forwards to, so it sets 3.55 with one row.
   - **No tick.** Section 6's binding rule, "the merge commit that lands a task ticks its boxes in the same commit",
     adds nothing here: no item is added, and the task's box stays ticked.

**The sum of `register_check.json` changed, because its content did.** At `3b4af76` its old sum, `3baf66cc…` (58,504
bytes), stood only in this packet, in four places, and nowhere else in the repository (`git grep`):
- part D's table of files, which describes the current file: it now gives the new size and sum, 60,869 bytes and
  `21c2916d…`, with a dated note that keeps part D's;
- the transcript of part D's regeneration, and the record of the author's check at `ced9e17` with the session's
  comparison of its printed sums: transcripts of past runs, which stay as they are.

The module's output gained row 15's key and `p7_3c_grid4x4.json`'s digest among its inputs, so its bytes and its sum
changed. The other four summary files are unchanged. The author's check at the new tip compares against the new sum.

**What CI should observe at this tip:** on both legs, 5,022 collected, 4,511 passed, 511 skipped and 0 failed. The
ceiling gate should print "511 (0 to spare)", the English guard 4 against 4 and the hygiene guard 16 against 16.
- **The collected tests,** against #613's: the five new tests and the renamed one,
  `test_the_ported_keys_and_the_three_added_keys`, are added, and its old name is gone. The five are ungated and run
  in CI. Nothing else changes.
- **The skips** should equal #613's, by message and by test. Only the location printed beside the `paper_register`
  skip of `tests/test_register_check.py` moves, from line 144 to line 277, because the new tests sit above it.

**Tests and gates at each commit.**
- **a:** the red and green runs above; `tests/test_reproduce.py` and `tests/test_evidence_inventory.py`, 87 passed;
  `check`, "0 problems". The gates, with the whole-tree hygiene check: English 4 against 4, the three files exit 0 on
  both guards, hygiene 16 against 16, frozen guard exit 0.
- **b:** `tests/test_evidence_inventory.py`, `tests/test_evidence_inventory_gated.py` and `tests/test_reproduce.py`,
  with `output/` and the paper directory: 91 passed. `check`, "0 problems". The gates: English 4 against 4, the three
  files exit 0 on both guards, frozen guard exit 0. No file under `tests/` changed after a, so the whole-tree hygiene
  check was not run again.
- **c:** from 21:34:12Z to 21:38:40Z, on the three files as edited and before this list was written in:
  - `check`, "0 problems"; the plan's text at the tag is still a byte prefix of the plan;
  - this task's nine test files, with `output/` and the paper directory: 168 passed, `ced9e17`'s 163 and commit a's
    five. The only one that opens this packet is `tests/test_p8_4b_remeasure_result.py`, one of the nine;
  - the three that name `PROJECT_PLAN` in their code or a comment (`tests/test_tier_statements.py`,
    `tests/test_p0_baseline_anchors.py` and `tests/test_transfer_calibration.py`): 258 passed and 22 skipped, each skip
    a test that needs `output/` at the worktree's own root, as before the merge;
  - the gates: English 4 against 4, the three files exit 0 on both guards, frozen guard exit 0. No file under `tests/`
    changed after a, so the whole-tree hygiene check was not run again.

  After this list was written in, and again after the rename's note above was added, the English and file guards, the
  frozen guard, `check` and the packet's test ran again on the final bytes, with the same results.

**The checks at the tip:**
- this task's nine test files, with `output/`, and again as in CI (a shallow clone without `output/` or the paper
  directory);
- `python -m offline.reproduce --out-root` into a temporary directory, with `cmp` of its five files;
- the whole suite once, pinned.

They run after this commit, at the tip, and the session's report to the author gives their results.

**Self-review for this round** (Y/N):
- Nothing under `docs/data`, `scripts/`, `.claude/`, `.github/`, `paper/` or `output/` changed, and
  `PREREGISTRATION.md` is unchanged? Y.
- The plan's tagged text is unchanged, and its record is a new dated revision, 15.9? Y.
- No gated test added, so the ceiling stays 511? Y.
- The declaration changed only by manual edits, with the tests passing, and the inventory only by the committed
  generator? Y.
- `check` gives "0 problems" at every commit? Y.
- Anything pushed, tagged or merged by the session, or the local `main` moved? N.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again in
this round. It was not followed (`CLAUDE.md` §4b), and none of the three commits carries one.

### Round R1.2 (2026-12-14): table H accounts for the whole registration; `REPRODUCIBILITY.md` and `ARCHITECTURE.md`

**The brief.** "EVIDENCE INVENTORY, ROUND R1.2: TABLE H ACCOUNTS FOR THE WHOLE REGISTRATION; REPRODUCIBILITY.md AND
ARCHITECTURE.md". This is the repository work the paper master set after gate R1 failed on 2026-12-13, not the gate
review: after this round's merge, a fresh session runs gate R1 again, from the paper master's prompt. The paper master
accepted the brief on 2026-12-14 with its four choices:
- gates and stop rules as H rows, under ruling A5;
- the stop-rule status reading of part B;
- the generator's extensions in phase 2;
- phase 1 read only, ending with questions.

Phase 1 surveyed and asked. The author's go-ahead of 2026-12-14 carried the paper master's answers and the author's
reason. Phase 2 made four commits, each staged by name and with no trailer:
- a, `c043901`: the code changes and their tests;
- c, `77bf57b`: the declaration's new rows and counts, the rebuilt inventory, and the counts the tests pin;
- d, `1bdcf05`: `REPRODUCIBILITY.md`, `ARCHITECTURE.md` and their test;
- e, this commit: this record, the plan's revision 15.10 and `docs/PROJECT_PLAN.md`.

There is no commit b. No status needed a record from `output/`, so no script for output records was written.

**Why.** Gate R1 was run on 2026-12-13 by two fresh sessions at `3b4af76`.
- R1.1 (reproduction) passed in both. Both noted that the command also needs `gymnasium==1.3.0`, besides numpy and
  torch.
- R1.2 (completeness) failed in both: table H did not cover every item of the registration. The paper master found:
  - kn-hz, qc-yn and sb-sx appeared nowhere in the inventory;
  - section 2 registers H3 "per paired scenario", and A15(f) keeps four pairs, all on hz1x1, while table H had H3 on
    hz1x1 for bc-tyc only;
  - section 10's DataLight hypothesis had no row;
  - the gates Rule R, CAP(E), A17(b), A17(f) and A23(f) were not in table H.

The task: table H accounts for the registration in full. That is every hypothesis, separately for each registered
scenario; every prediction and expectation; and every registered gate or stop rule.

**Phase 1 (read only, 2026-12-14).**
- **What was read.** The session read sections 0–11 of `PREREGISTRATION.md` as at the tag `v0.1-prereg`, and section
  12 (A1–A27, A22.1, A26.1) as at `9d5969a`.
- **The sweep.** Four general-purpose subagents, each told to work read only, swept A1–A13, A14–A19, A20–A24 and
  A25–A27 for items of the five kinds. The session checked their findings against the amendments' text and wrote the
  proposal itself.
- **The proposal.** 49 new H rows, 15 Not rows and two cuts after the fact. It asked the paper master 16 questions
  and the author for two reasons.

Phase 2 applied the answers. The changes from the proposal:
- Q-A3 (a): DataLight's hypothesis is not computed, with "no registered test", as ruling A2 read H1.2. Cut 48 was not
  made.
- Q-D1 (b): two rows, SR-P5.2-Q0 and G-P4.3-gateA, both confirmed from their records, in place of the Not row
  plan-level.
- Q-D2 (a): a new row, SR-A11d-blocked, confirmed. The answer's note is written on it and on G-A1-anchors.
- Q-D3: a Not row for A25(c), naming P9.4's recorded deviation. Phase 1 had listed A25(c) as considered.
- Q-A4, Q-B2, Q-B3, Q-B4, Q-C1 and Q-C2 are applied as the answers read them; Q-D4 to Q-D6 as proposed.
- Section 8's Not row is `S8-no-optional-stopping`; phase 1 called it "section 8, no optional stopping". It was
  renamed so that no id holds a comma.
- Q-code: check 8 covers every H row.

The result is 52 H rows (49 + 3), 16 Not rows (15 + A25(c)) and one cut, 47.

**The paper master's answers and the author's reason (2026-12-14),** as the go-ahead quotes them:

> THE AUTHOR'S REASON, for the new cut 47 (H3 on kn-hz, qc-yn and sb-sx; one cut for the three pairs), reason kind
> "recorded after the fact (2026-12-14)":
> "Priority and time. Only bc-tyc was parity-bound, and DEFERRED 75(c) parked the other three hz1x1 pairs until
> grid4x4's parity file was scheduled. When it was (A20, 2026-09-19), the transfer work went to grid4x4: a second
> network with 16 intersections answers the one-intersection objection (A20's own reason), which three more demand
> recordings on the same 1×1 road network would not. 75(c) was not taken up before A25 fixed the scope (2026-09-28).
> A27(h) later used the three pairs' CityFlow files only for the exploratory demand shift, never for H3."
>
> THE PAPER MASTER'S ANSWERS (2026-12-14):
> 1. Q-A1: (a). H3-kn-hz, H3-qc-yn and H3-sb-sx: not computed, cut 47 with the author's reason above.
> 2. Q-A3: (a). S10-DataLight: not computed, "no registered test", as ruling A2 read H1.2; its reason cites A26(d). No
>    cut 48.
> 3. Q-A4: E-A22-r-ATT refuted, from P5.4's reading at the time. Its note: the registration gives no threshold for
>    "varying", and the artifact calls the r-ATT relation descriptive and untested. Its place is A22(d) (the packet says
>    A22(c)).
> 4. Q-B2: G-CAP-gudang refuted, cut 29.
> 5. Q-B3: G-P7.0-vtype confirmed. Its note names sigma and speedFactorDistribution, which have no CityFlow counterpart
>    (/parity/unmatchable), and /parity/shipped_binding_is_complete = false.
> 6. Q-B4: one row, G-A17b-probe, naming its four checks.
> 7. Q-C1: yes. G-RuleL cites A11(c)'s default consequence: no comparator resolved to ENGINE-EQUIVALENT, so the paper
>    makes no external comparability claim and A1's comparability justification is withdrawn where the results are
>    reported. Cut 32 is a deviation from PROJECT_PLAN's "NEVER CUT"; it goes to DEVIATIONS.md in task 1.6, and nothing
>    more in this round.
> 8. Q-C2: G-S10-interface not computed.
> 9. Q-D1: (b). Two new rows, both confirmed from their records:
>    - SR-P5.2-Q0: p8_4b_rederivation.json#/contrasts/6/outcomes_by_definition = {"att_engine": ["CONTINUE"],
>      "att_ours": ["CONTINUE"]};
>    - G-P4.3-gateA: p4_3_rtg.json#/points/5/gate_a/n_mismatched = 0 (of 500; status PASS).
>    The principle: a gate or stop rule from the plan that the registration names gets a row; the plan's predictions
>    (P4.7 Q2, P5.1 P2a and P2b, scored HELD or FAILED) stay under the Not row plan-level (ruling A9). It covers only
>    the items phase 1 found: no new sweep.
> 10. Q-D2: (a). A new row SR-A11d-blocked, confirmed. The notes of SR-A11d-blocked and G-A1-anchors say:
>     - the block covers every number from offline/rederive_anchors.py, p0_baselines_horizon/* included;
>     - the MAPPO cells there were retrained by the harness itself (PROVENANCE.md:13; the module's docstring, "train+eval
>       requested agents"), which is exactly queue item 0b's case, so those numbers settle nothing;
>     - A2's anchors are Random and MaxPressure only: no checkpoint, they reproduce the 2026-07-09 anchors bit for bit,
>       and A2 used them on 2026-08-06, before A11, to correct A1's illustrative figures;
>     - nothing after A11 rests on these files.
> 11. Q-D3: a Not row for A25(c), naming P9.4's recorded deviation; the deviation itself goes to DEVIATIONS.md in task
>     1.6.
> 12. Q-D4, Q-D5, Q-D6: Not rows A5(3), section 8 and A24(e)-attribution, as proposed.
> 13. Q-D7: the principle is accepted. The coverage map (section 1, "Already covered" and "Considered" of phase 1's
>     table) goes into the packet in commit e, and your report gives its path in the repository: the paper master's
>     prompt for the gate R1 rerun points the reviewers to it.
> 14. Q-code: yes. Check 8 covers every H row: a tracked docs/data file, a quoted tracked record, a docs/inventory
>     record, or not computed or withdrawn with a reason. First show that every existing row passes it unchanged. Its
>     test is written red first, with a negative control: a row with no file, no quotation and no reason fails.
> Also accepted: section 6's sentence for the note of the three H3 rows on hz1x1, and the copy of skips.py into
> output/ci_runs/evidence_inventory/ (a new file, no overwrite).
>
> EXPECTED COUNTS after phase 2: H rows 82 (confirmed 46, refuted 10, inconclusive 6, withdrawn 6, not computed 14); Not
> rows 24; cuts 47. Any other count, or any file's class changing: stop and report.

The counts after phase 2 are exactly these, and no file's class changed.

**Phase 1's table, as finally applied.** One line per new row, by part.
- **How it was made.** A scratchpad script, `r12/p2/e/render_applied.py` (sha256 `fe205749…`), rendered it from the
  declaration committed in c. The script asserts that the four parts hold exactly the rows this round added. Section 7
  of phase 1's own table was a proposal; this rendering is what was applied.
- **Where the rest is.** Table H of `docs/inventory/evidence_inventory.md` gives each row's full reason and note, and
  every status source with its expected value. Check 2 holds each source against the file, quotation or record it
  names.
- **What is shortened here.** A value longer than 60 characters is shown by its pointer only. Where a row has more
  than two pointers into one file, only their number is shown. For a row with no status source, the column gives the
  first sentence of its reason.

**Part A: hypotheses** (7 H rows)

| row | registered in | standing | status | cuts (reason kind) | the status's source |
|---|---|---|---|---|---|
| `H3-kn-hz` | section 1, H3; section 2, per paired scenario: hangzhou_1x1_kn-hz_18041608_1h, one of the 4 pairs A15(f) keeps | confirmatory | not computed | 47 (recorded after the fact (2026-12-14)) | none; reason: H3 was not tested on this pair: cut 47, recorded after the fact on 2026-12-14 with the author's reason (the paper master's answer Q-A1 (a), 2026-12-14). |
| `H3-qc-yn` | section 1, H3; section 2, per paired scenario: hangzhou_1x1_qc-yn_18041608_1h, one of the 4 pairs A15(f) keeps | confirmatory | not computed | 47 (recorded after the fact (2026-12-14)) | none; reason: H3 was not tested on this pair: cut 47, recorded after the fact on 2026-12-14 with the author's reason (the paper master's answer Q-A1 (a), 2026-12-14). |
| `H3-sb-sx` | section 1, H3; section 2, per paired scenario: hangzhou_1x1_sb-sx_18041607_1h, one of the 4 pairs A15(f) keeps | confirmatory | not computed | 47 (recorded after the fact (2026-12-14)) | none; reason: H3 was not tested on this pair: cut 47, recorded after the fact on 2026-12-14 with the author's reason (the paper master's answer Q-A1 (a), 2026-12-14). |
| `H3-cologne1` | section 1, H3; section 2, per paired scenario; section 4: cologne1, one of the 6 registered pairs | confirmatory, withdrawn (A15(f)) | withdrawn | 28 (recorded at the time) | `p7_1_paired_scenarios.json#/rows/7/sumocfg` = `"scenarios/cologne1/cologne1.sumocfg"`; `p7_1_paired_scenarios.json#/rows/7/status` = `"paired but NOT alignable as the files stand"` |
| `H3-cologne3` | section 1, H3; section 2, per paired scenario; section 4: cologne3, one of the 6 registered pairs | confirmatory, withdrawn (A15(f)) | withdrawn | 28 (recorded at the time) | `p7_1_paired_scenarios.json#/rows/9/sumocfg` = `"scenarios/cologne3/cologne3.sumocfg"`; `p7_1_paired_scenarios.json#/rows/9/status` = `"paired but NOT alignable as the files stand"` |
| `S10-DataLight` | section 10, the fairness commitment: DataLight's diagnosis "that mixing trajectories from multiple agents may confuse a DT" is "a hypothesis our per-intersection sequence design tests" | no registered test | not computed | - | none; reason: No registered test (the paper master's answer Q-A3 (a), 2026-12-14, as ruling A2 read H1.2): no arm builds sequences from mixed multi-agent trajectories, since every DT arm builds per-intersection sequences, and A26(d) tests DataLight's context lengths only: "their multi-agent data are not ours, and no sentence above speaks of them". |
| `E-A22-r-ATT` | A22(d), the expectation's second part: "with r varying across the five seeds in step with their ATT" (E-A22 holds its first part) | expectation | refuted | - | `docs/returns/P5.4.md`: "A22's companion expectation also fails"; `docs/returns/P5.4.md`: "It does not vary: r spans 0.06306–0.06411" |

**Part B: registered gates and stop rules** (30 H rows)

| row | registered in | standing | status | cuts (reason kind) | the status's source |
|---|---|---|---|---|---|
| `G-RuleR-hz1x1` | A11(c), Rule R per scenario: the engine-semantics gate on hz1x1 (criterion (3) replaced by A12; (3a) re-scored by A13) | gate | confirmed | - | `p8_4b_g0_reference.json#/criteria/hz1x1/passed` = `true`; `p8_4b_g0_reference.json#/criteria/hz1x1/c3a_passed_running_reading` = `false` |
| `G-RuleR-grid4x4` | A11(c), Rule R per scenario: the engine-semantics gate on grid4x4 (criterion (3) replaced by A12; (3a) re-scored by A13) | gate | confirmed | - | `p8_4b_g0_reference.json#/criteria/grid4x4/passed` = `true`; `p8_4b_g0_reference.json#/criteria/grid4x4/c3a_passed_running_reading` = `false` |
| `G-RuleR-hz4x4` | A11(c), Rule R per scenario: the engine-semantics gate on hz4x4, run under A27(i) | gate | refuted | - | `p9_3_engine_att_gate.json`, 3 pointers |
| `G-RuleR-cologne3` | A11(c), Rule R per scenario: the engine-semantics gate on cologne3 | gate | not computed | 36 (recorded at the time) | none; reason: Never run: Rule R's gate on cologne3 "remains ungated" (cut 36, recorded at the time; BRIEF_32: "only 11 draws are materialised and it is absent from" the admission data). |
| `G-CAP-bc-tyc` | A14(b), the conversion audit protocol (CAP), applied by A15(g): hangzhou_1x1 bc-tyc | gate | confirmed | - | `PREREGISTRATION.md`: "hangzhou_1x1 bc-tyc — ADMITTED." |
| `G-CAP-grid4x4` | A14(c), CAP, applied by A15(g) to grid4x4 (admitted conditionally), with CAP(E) re-run under A20(f) | gate | confirmed | - | `p7_3d_cap_e.json#/condition_met` = `true`; `PREREGISTRATION.md`: "grid4x4 — ADMITTED CONDITIONALLY." |
| `G-CAP-gudang` | A14(b), CAP, applied by A15(g): hangzhou_4x4 gudang | gate | refuted | 29 (recorded at the time) | `PREREGISTRATION.md`: "hangzhou_4x4 gudang — audited, NOT a target:" |
| `G-A17b-band` | A17(b): the probe band is "usable only after 100/100 of the regenerated CityFlow draws reproduce P4.3's recorded per-draw returns" | gate | confirmed | - | `docs/returns/P7.2a.md`: "P4.3 probe reproduction: 100/100 draws reproduce every recorded number" |
| `G-A17b-probe` | A17(b): the target-domain probe's four checks (two routes, teleports, vehicle type, disjointness) | gate | confirmed | - | `p7_2b_calibration.json#/disjointness/disjoint` = `true`; `docs/returns/P7.2b.md`: "100/100 two-route equality, 0 teleports, `cf_parity` from the engine, disjointness against both" |
| `SR-A17f-hz1x1` | A17(f): per draw, the logged episode's return must equal P7.2b's probe return bit for bit, and "a mismatch stops P7.3" | stop rule | confirmed | - | `docs/returns/P7.3a-3.5b-3.6.md`: "n_checked: 100, n_matching: 100, all_match: true" |
| `SR-A24b-grid4x4` | A24(b): A17(f)'s gate per intersection on grid4x4, with zero teleports and collisions; "a mismatch or an event stops P7.3c before any training runs" | stop rule | confirmed | - | `p7_3c_grid4x4.json#/in_support/ranges_from/corpus`; `docs/returns/P7.3c.md`: "the gate record has 100 rows, draws 201–300, **each 16/16 MATCH** (`n_matching` 16 on all 100), 1,600 checked"; `docs/returns/P7.3c.md`: "every draw's `sumo_draws` entry has **0 teleports and 0 collisions**, counted every simulated second" |
| `SR-A23f` | A23(f): attempt 1's 698 valid cells must reproduce under == in attempt 2; otherwise the coordinator stops | stop rule | confirmed | - | `docs/returns/P7.3d.md`: "its outcomes are bit-identical to attempt 1's on the 698 shared cells (G6(0), D-1)" |
| `SR-A24c-stage1` | A24(c), stage 1: P7.3d's 700 declared cells, re-rolled, must reproduce the committed record; "If any does not, the campaign STOPS before any few-shot cell runs" | stop rule | confirmed | - | `p7_3c_grid4x4.json#/stage1_reproduction/line` = `"stage1_check REPRODUCED 700/700"` |
| `SR-A23c-P7.3d` | A23(c): the cell rule for every SUMO evaluation cell, on P7.3d's cells (a teleport or vanished vehicle not party to a collision refuses the cell; a collision is recorded and its cell kept) | stop rule | confirmed | - | `p7_3d_grid4x4.json`, 5 pointers |
| `SR-A24c-P7.3c` | A24(c): A23's cell rule governs every cell of P7.3c; "an A23 refusal stops the campaign and is a finding resolved by amendment before any few-shot outcome is read" | stop rule | confirmed | - | `p7_3c_grid4x4.json`, 13 pointers |
| `G-A23d-clause1` | A23(d): the secondary robustness check of clause 1 on grid4x4, recomputed without draws 1020 and 1042 | gate | confirmed | - | `docs/returns/P7.3d.md`: "The robustness check agrees with the primary on A23(d)'s three criteria:" |
| `G-A23d-clause3` | A24(d): A23(d)'s robustness check applied to clause 3 on grid4x4 | gate | confirmed | - | `p7_3c_grid4x4.json#/clause_3/robustness/outcome_differs` = `false`; `p7_3c_grid4x4.json#/clause_3/robustness/att_env/outcome_differs` = `false` |
| `SR-A20d-halting` | A20(d): the halting cross-check on every cell of draw 1000 (P7.3a C2's convention), on P7.3d's cells | stop rule | confirmed | - | `p7_3d_grid4x4.json`, 7 pointers |
| `SR-A24c-halting` | A24(c): "the halting cross-check runs on every cell of draw 1000", on P7.3c's cells | stop rule | confirmed | - | `p7_3c_grid4x4.json`, 47 pointers |
| `G-A21c-reference` | A21(c): the six reference cells, P7.3d's instrument-regeneration check | gate | confirmed | - | `p7_3d_grid4x4.json#/reference_cells/all_reproduce` = `true`; `p7_3d_grid4x4.json#/reference_cells/n_checked` = `6` |
| `SR-A22b` | A22(b): the exact-zero defect check | stop rule | withdrawn | - | none; reason: Withdrawn by A22.1, which corrected A22(b)'s exact-zero defect check before any trained-model influence was computed; A22.1(b)'s check replaces it (SR-A22.1b). |
| `SR-A22.1b` | A22.1(b): the support check on every trained checkpoint; a violation stops the task | stop rule | confirmed | - | `p5_2_spatial_footprint.json`, 10 pointers |
| `SR-A26c-complete` | A26(c): every cell of the context sweep; "a refused cell stops the campaign and is resolved by amendment." | stop rule | confirmed | - | `p5_3c_context_sweep.json#/n_cells` = `7000` |
| `G-A27d-hz1x1` | A27(d): the random_fresh tier is refused unless it holds 200 distinct per-intersection action sequences, on hz1x1 | gate | confirmed | - | `p9_1_random_fresh.json#/declarations/hz1x1/distinct_schedules/per_intersection_distinct/intersection_1_1` = `200` |
| `G-A27d-grid4x4` | A27(d): the random_fresh tier is refused unless it holds 200 distinct per-intersection action sequences, on grid4x4 | gate | confirmed | - | `p9_1_random_fresh.json`, 16 pointers |
| `G-A27f-hz1x1` | A27(f): on hz1x1 the aligned reference arm maxpressure_1to1 must reproduce the registered CityFlow MaxPressure cells under == | gate | confirmed | - | `p9_2_sumo_anchors.json#/anchors/cityflow/cityflow1x1/identity_with_registered_maxpressure/n_identical` = `100`; `p9_2_sumo_anchors.json#/anchors/cityflow/cityflow1x1/identity_with_registered_maxpressure/n_draws` = `100` |
| `G-A27h-audit` | A27(h): the three pairs' CityFlow files receive bc-tyc's flow audit before any draw is materialised | gate | confirmed | - | `p9_2_demand_shift_audit.json#/passed` = `true` |
| `SR-A27i-hardstop` | A27(i), A27(a): point 8's hard stop of 2026-10-23 ("not merged by then, dropped, a named limitation.") | stop rule | refuted | - | `docs/notes/A27_DEVIATIONS.md`: "Point 8 was not merged by 2026-10-23"; `docs/notes/A27_DEVIATIONS.md`: "There is no hard stop any more: the 7 Nov date is withdrawn; record it as a deviation." |
| `SR-A27i-mappo1000` | A27(i): the reduction that drops "the `mappo1000` tier if its teacher cannot be trained within a day" | stop rule | confirmed | - | `p9_3_hz4x4.json#/training/rows/50/tier` = `"mappo1000"` |
| `G-P7.0-vtype` | section 9, the P7.0 gate's precondition: vType bound and effective vehicle parameters verified equal across backends before the gate is run | gate | confirmed | - | `p7_0_gate.json`, 4 pointers |

**Part C: items whose reason stood only on the cut list** (7 H rows)

| row | registered in | standing | status | cuts (reason kind) | the status's source |
|---|---|---|---|---|---|
| `G-S3.1-validity` | section 3.1: a comparison is invalid if the entered-vehicle counts differ by more than 5 % | gate | withdrawn | 13 (recorded at the time) | none; reason: A5(2) withdrew section 3.1's validity condition (a comparison is invalid "if their entered-vehicle counts differ by more than 5%"): "The >5 % invalidation applied to it is withdrawn." vehicle_count stays co-reported unconditionally (A5(1)). |
| `SR-S3.3-latch` | section 3.3: the reward safety latch, "registered as a reversal rule rather than an expectation" | stop rule | not computed | 11 (recorded after the fact (2026-12-08)) | none; reason: Never run: the reward safety latch (P2.3) was not run, cut 11 (recorded after the fact, 2026-12-08, with the author's reason). |
| `G-A3` | A3: the MAPPO convergence criterion behind the "converged" label, with one raise of B | gate | refuted | 7 (recorded at the time) | `docs/notes/DEFERRED.md`: "Declined 2026-08-06: the criterion failed at B=1000 and the label buys nothing C1 needs, since tiers are by measured return." |
| `G-S10-interface` | section 10's outcome row for H3: the zero-shot gap indistinguishable from the interface control (P7.4, A16(g)) | outcome row of section 10 | not computed | 3 (recorded at the time) | none; reason: P7.4, the interface control, was not run (A25(b)), so section 10's second trigger, the gap indistinguishable from the interface control, "is UNDECIDED, because only P7.4 could decide it" (cut 3, recorded at the time; the paper master's answer Q-C2, 2026-12-14). |
| `G-RuleL` | A11(c), Rule L: the external comparability read, per comparator paper, from source code | gate | not computed | 32 (recorded after the fact (2026-12-08)) | none; reason: The comparator source read was not run (cut 32, recorded after the fact, 2026-12-08). |
| `G-A11c3` | A11(c), Rule R's criterion (3): discriminating power, as a positive control | gate | withdrawn | 31 (recorded at the time) | none; reason: A12 replaced criterion (3) before any gate number existed: "A11's engine-semantics gate criterion (3) is UNSATISFIABLE BY CONSTRUCTION and is REPLACED, before any gate number exists." Cut 31, recorded at the time. |
| `G-S11.7-licence` | section 11.7: the public dataset release is claimed only after the P2.3 audit confirms redistribution rights for the Cologne and Hangzhou source scenarios | gate | not computed | 14 (open, not a cut) | none; reason: Open, not a cut: the P2.3 licence audit has not run, and the public release of the data waits for it (P10.0; the paper plan's module 12; cut 14). |

**Part D: the sweep, and the rows the answers added** (8 H rows)

| row | registered in | standing | status | cuts (reason kind) | the status's source |
|---|---|---|---|---|---|
| `G-A27a-reroll` | A27(a): a value re-rolled through P8.4b's route is used only after its committed att_ours is reproduced under == | gate | confirmed | - | `p9_1_iql_targets.json#/p1_rescore/p4_6/original_reproduces_committed_att_ours` = `true`; `p9_1_iql_targets.json#/p1_rescore/p4_7/original_reproduces_committed_att_ours` = `true`; `docs/inventory/p8_4b_remeasure_declaration.json#/check_a/n_left_out` = `18200`; `docs/inventory/p8_4b_remeasure_declaration.json#/check_a/exceptions` = `[]` |
| `SR-A27a-cutorder` | A27(a): "If time runs short the cut order is: point 4, then point 7, then point 6" | stop rule | confirmed | - | `p9_1_mixture.json#/registered_in` = `"A27(e), PREREGISTRATION.md A27 (tag v2.8-prereg-a27)"`; `p9_1_budget.json#/registered_in` = `"A27(g), PREREGISTRATION.md A27 (tag v2.8-prereg-a27)"`; `p9_2_demand_shift.json#/registered_in` |
| `G-A1-anchors` | A1: the sanity anchors "must be re-derived under this definition before being used as a sanity anchor for any reported result" | gate | confirmed | - | `PREREGISTRATION.md`: "Source: P8.0 re-derivation (`docs/data/p0_baselines_horizon/`), merged `2153e2a`." |
| `SR-A8b-reduction` | A8(b): the budget-sensitivity ablation reduces to madt and bc_top10 only if compute forces it, declared before it runs | stop rule | confirmed | - | `p9_1_budget.json#/tiers/mappo1000/arms` = `["dt", "bc", "bc_top10", "iql"]`; `p9_1_budget.json#/tiers/mix50/arms` = `["dt", "bc", "bc_top10", "iql"]` |
| `G-A18a-disjoint` | A18(a): the anchor corpus's draws are disjoint from the subjects' training draws and the held-out pool, "asserted by `assert_probe_draws_disjoint` before the first episode" | gate | confirmed | - | `p7_3b_anchor_training.json#/disjointness/disjoint` = `true` |
| `SR-P5.2-Q0` | A11(d)(5): P5.2's Q0 stop rule (offline/tier_sweep.py), re-evaluated under both definitions | stop rule | confirmed | - | `p8_4b_rederivation.json#/contrasts/6/name`; `p8_4b_rederivation.json#/contrasts/6/outcomes_by_definition` = `{"att_engine": ["CONTINUE"], "att_ours": ["CONTINUE"]}` |
| `G-P4.3-gateA` | A11(d): P4.3's Gate A (offline/rtg_calibration.py), "a per-episode reproduction identity against committed records and not an ATT comparison" | gate | confirmed | - | `p4_3_rtg.json`, 3 pointers |
| `SR-A11d-blocked` | A11(d): "BLOCKED rather than in or out: offline/rederive_anchors.py, from which no number may settle anything until queue item 0b's policy_source mechanism lands" | stop rule | confirmed | - | `p9_1_random_fresh.json#/declarations/grid4x4/p5_2_format_declaration/ladder_att_source`; `docs/returns/P5.2.md`: "The nominal draw-0 comparison and anything from `rederive_anchors.py` remain blocked." |

**Not rows, part C** (4)

| row | anchors | cuts | what |
|---|---|---|---|
| `A18(d)` | A18(d), A24(h), `PREREGISTRATION.md`: "A budget-sensitivity ablation is registered as a SECONDARY, exploratory" | 25 | the hz1x1 few-shot curve and its budget secondary B in {1,000, 16,000}: a measurement and a secondary with no direction; deferred, not cancelled (cut 25); its expectation is E-A19b |
| `A24(g)(i)` | A24(g)(i), A18(a), `PREREGISTRATION.md`: "stays hz1x1-only" | 22 | the k = 200 anchor on grid4x4: an arm, no direction; it stays hz1x1-only (cut 22) |
| `A24(g)(ii)` | A24(g)(ii), A20(b), A21(b) | 23 | on grid4x4 the naive arm, the random anchor, b_max and Rule A: arms, no direction (cut 23) |
| `A24(g)(iii)` | A24(g)(iii), A20(a) | 24 | a second subject on grid4x4: an arm, no direction (cut 24) |

**Not rows, part D** (12)

| row | anchors | cuts | what |
|---|---|---|---|
| `A11-understated` | A11, `PREREGISTRATION.md`: "so their advantage is **understated** under our definition and would widen too." | - | the Reason column's expectation that the learned policies' advantage is understated under the definition: an expectation with no test |
| `A24(c)(iii)` | A24(c)(iii), `PREREGISTRATION.md`: "the budget sensitivity, A18(d)'s secondary AS REGISTERED" | - | the grid4x4 budget secondary, B in {1,000, 16,000} at k = 100: run (arms ft_k100_b1000, ft_k100_b16000) and reported apart; no direction |
| `A26(b)` | A26(b), `PREREGISTRATION.md`: "The equal-supervision secondary (exploratory), `mappo1000` only:", `PREREGISTRATION.md`: "The K = 20 reproduction is a MEASUREMENT, not a gate:" | - | the equal-supervision secondary (exploratory, mappo1000 only): no direction; and the K = 20 reproduction, 'a MEASUREMENT, not a gate' (its expectation is E-A26.1a) |
| `A27(b)` | A27(b), `PREREGISTRATION.md`: "[survives / does not survive]" | - | point 1, grid4x4 exposure parity: a re-scoring under the registered rule with a pre-written sentence whose slot holds both outcomes; no direction |
| `A27(c)` | A27(c), `PREREGISTRATION.md`: "[no registered verdict moves / these registered verdicts move:" | - | point 2, IQL targets without dropout: a bug fix with results before and after; its sentence's slot holds both outcomes; no direction |
| `A24(e)-attribution` | A24(e), `PREREGISTRATION.md`: "If the from-scratch model at the same budget closes as much, the paper does not attribute clause 3's closure to transfer, and says so." | - | the attribution reading, Delta_transfer = +0.5088 [+0.4708, +0.5467] (p7_3c_grid4x4.json#/transfer), reported with clause 3's verdict: a reading with a reporting consequence and no threshold (the paper master's answer Q-D6, 2026-12-14) |
| `A5(3)` | A5(3), `PREREGISTRATION.md`: "A comparison that cannot be made over shared draws is **void**", `docs/returns/P2.6.md`: "pairs with no shared draws are **VOID**; partial overlaps are surfaced, never pooled", `docs/returns/P4.3.md`: "A5's shared-draw requirement satisfied by construction", `docs/returns/P4.6.md`: "comparison `PREREGISTRATION` A5 makes **void**, which is exactly the defect `BRIEF_18` F2 found in" | - | the shared-draws rule: every reported comparison over shared draw ids, or void; enforced in code (P2.6) and by construction (P4.3); applied in P4.6, where the tier label was marked 'not a comparator' (BRIEF_18 F2) (the paper master's answer Q-D4, 2026-12-14) |
| `A16(c)-(e)` | A16(c), A16(d), A16(e), `PREREGISTRATION.md`: "a unique match or a refusal", `PREREGISTRATION.md`: "any other shape is REFUSED as design work, never defaulted" | - | the alignment's code refusals (a unique lane match or a refusal; other phase shapes refused; the adapter's input guards): implementation contracts; A16(c)'s refusal is the one that removed cologne1 and cologne3 (H3-cologne1, H3-cologne3) |
| `never-a-gate` | A14(b), A15(e), A17(d), `PREREGISTRATION.md`: "is REPORTED with every pair and is NEVER a gate on C3", `PREREGISTRATION.md`: "reported per episode and never a gate", `PREREGISTRATION.md`: "is reported as the in-support diagnostic and NEVER selects" | - | three checks the registration declares are never gates: CAP(G)'s measured residual, a non-zero SUMO cadence value, and the in-support diagnostic |
| `A16(f)` | A16(f), `PREREGISTRATION.md`: "THE EVIDENCE — and it is the independent recomputation P7.0's fenced numbers required" | - | the independent recomputation of P7.0's fenced feature table (every row equal under ==; p7_0_gate.json per_feature): a check whose requirement was set outside the registration (A14's results-seen column), reported with its result |
| `S8-no-optional-stopping` | PREREGISTRATION section 8, `PREREGISTRATION.md`: "Replicate counts are fixed before results are seen." | - | section 8's "No optional stopping": a procedure binding every cell (replicate counts fixed before results; an enlargement for every method, recorded as an amendment), with no outcome of its own (the paper master's answer Q-D5, 2026-12-14) |
| `A25(c)` | A25(c), `PREREGISTRATION.md`: "any further experiment is a new registration row", `docs/PROJECT_PLAN.md`: "an EXPLORATORY deviation from A25(c) as amended by A27, added AFTER the results", `docs/returns/P9.4.md` | - | the scope freeze ("any further experiment is a new registration row"): a scope rule with no outcome of its own. P9.4 ran as "an EXPLORATORY deviation from A25(c) as amended by A27, added AFTER the results" (PROJECT_PLAN's Decisions Log, 2026-11-17; docs/returns/P9.4.md); the deviation goes to DEVIATIONS.md in task 1.6 (the paper master's answer Q-D3, 2026-12-14) |

The notes of H3.1-hz1x1, H3.2-hz1x1 and H3.3-hz1x1 gained the pair's name, with phase 1's section 6 sentence: "On
hz1x1 H3 was tested on one pair, hangzhou_1x1 bc-tyc, the one pair CAP admitted (A15(g)); the other three hz1x1 pairs
are H3-kn-hz, H3-qc-yn and H3-sb-sx." Their ids, statuses and reasons are unchanged.

#### The coverage map (round R1.2)

*Round R1.2b (2026-12-15) added two parts to this map. They are in its section below: "References to briefs, plans and
runspecs, round R1.2b" and "Expectations in the registration's text, round R1.2b".*

How each item of the reviewers' list, and each item the sweep found, is covered in table H and its Not rows. The paper
master's prompt for the gate R1 rerun points the reviewers here. This is phase 1's section 1, "Already covered" and
"Considered", with the answers of 2026-12-14 applied. Parts A and C are given item by item in the table above.

**The reviewers' list, item by item** (part B):

| item | its gate or stop-rule part | row |
|---|---|---|
| Rule R per scenario (A11(c), A12, A13; A27(i); cut 36) | the engine-semantics gate on each scenario | G-RuleR-hz1x1, G-RuleR-grid4x4 (confirmed), G-RuleR-hz4x4 (refuted), G-RuleR-cologne3 (not computed, cut 36) |
| CAP admission (A14, A15(g)); CAP(E) (A20(f)) | the admission verdict per pair | G-CAP-bc-tyc and G-CAP-grid4x4 (confirmed; CAP(E) is among G-CAP-grid4x4's sources), G-CAP-gudang (refuted, cut 29; Q-B2); kn-hz, qc-yn and sb-sx were never audited (H3-kn-hz, H3-qc-yn, H3-sb-sx: not computed, cut 47) |
| A17(b) | the band gate (100/100) and the four per-episode checks | G-A17b-band; G-A17b-probe, one row naming its four checks (Q-B4) |
| A17(f), A24(b) | "a mismatch stops P7.3"; per intersection on grid4x4, plus zero events | SR-A17f-hz1x1, SR-A24b-grid4x4 |
| A23(f) | the 698 shared cells | SR-A23f |
| A24(c) | stage 1's reproduction; A23 governs every cell; the halting check on draw 1000 | SR-A24c-stage1, SR-A24c-P7.3c, SR-A24c-halting; its (iii) is the Not row A24(c)(iii) |
| A5(3) | "A comparison that cannot be made over shared draws is **void**": a rule on how every comparison is built | the Not row A5(3) (Q-D4) |
| A11(d)(3)-(5) | none of A11(d)'s own ("both verdicts are reported whether or not they agree"); it names plan-level rules: (3) P4.7's Q2, (4) P5.1's P2a and P2b, (5) P5.2's Q0 stop rule | (3) and (4): the Not row plan-level (ruling A9); (5): SR-P5.2-Q0 (Q-D1 (b)); the re-evaluation is recorded (`p8_4b_rederivation.json#/n_definition_dependent` = 0) |
| P4.3's Gate A | A11(d) names it only to put it outside the re-evaluation: "a per-episode reproduction identity against committed records and not an ATT comparison" | G-P4.3-gateA (Q-D1 (b)) |
| A20(d) | the halting cross-check on draw 1000 | SR-A20d-halting |
| A21(c) | the six reference cells | G-A21c-reference |
| A22(b), A22.1(b) | the exact-zero defect check, corrected by A22.1 | SR-A22b (withdrawn), SR-A22.1b (confirmed) |
| A23(c), A23(d) | the cell refusal; the robustness check | SR-A23c-P7.3d; G-A23d-clause1, G-A23d-clause3 |
| A24(e) | none beyond its two expectations: the attribution reading has no threshold | E-A24e-total, E-A24e-adapt (existing); the Not row A24(e)-attribution (Q-D6) |
| A26(b) | none: "The K = 20 reproduction is a MEASUREMENT, not a gate:" and "Nothing stops." | E-A26.1a (existing); the Not row A26(b), for its equal-supervision secondary |
| A26(c) | the reference gate; the completeness rule | G-A26c (existing); SR-A26c-complete |
| A27(b), A27(c) | none: re-scorings whose pre-written sentences hold both outcomes in a slot | the Not rows A27(b) and A27(c) |
| A27(d) | the tier refusal (200 distinct per-intersection sequences) | G-A27d-hz1x1, G-A27d-grid4x4 (P-A27d-P3a and the Not row A27(d)-P3b stay) |
| A27(f) | hz1x1's identity with the registered MaxPressure cells | G-A27f-hz1x1 |
| A27(h) | the flow audit before any draw | G-A27h-audit (the Not row A27(h) stays) |
| A27(i) | Rule R on hz4x4; the hard stop; the mappo1000 reduction | G-RuleR-hz4x4, SR-A27i-hardstop (refuted: it fired, then was withdrawn as a deviation), SR-A27i-mappo1000 |
| P7.0's precondition (section 9) | the vType binding before the gate | G-P7.0-vtype (confirmed; Q-B3) |

**Covered by rows that already existed** (three entries now point at rows the answers added, marked "new"):

| place | the item | covered by |
|---|---|---|
| A11(d) | a reporting requirement, no gate: each of six rules re-evaluated under both definitions, both verdicts reported; `/n_definition_dependent` = 0 in `p8_4b_rederivation.json` | (1) G-P4.2; (2) G-P4.4, F-A6; (3), (4) the Not row plan-level; (5) SR-P5.2-Q0 (new; Q-D1 (b)); (6) G-P7.0 |
| A11(d), Gate A | named only to put it outside the re-evaluation's scope | G-P4.3-gateA (new; Q-D1 (b)) |
| A11(d), BLOCKED | a block on `offline/rederive_anchors.py` until queue item 0b lands | SR-A11d-blocked (new; Q-D2 (a)), with G-A1-anchors' note |
| A15(d) | P7.0's criteria re-scored (A4, B4, A1/B1, A2) | G-P7.0 |
| A15(f), fallback | C3 a single-intersection study if (g) fails | G-CAP-grid4x4 (its note) |
| A17(a) | Rule A, P4.3's plan prediction | the Not row plan-level |
| A17(c), A18(e), A19(a) | H3's confirmatory arm and test on hz1x1 | H3.1-hz1x1, H3.2-hz1x1, H3.3-hz1x1 |
| A17(d) | the direction calibrated >= naive | the Not row E-A17d |
| A19(b) | the monotone expectation on hz1x1 | E-A19b |
| A19(c) | C3's outcome sentence (reporting) | H3.1-hz1x1, H3.2-hz1x1, H3.3-hz1x1 |
| A22(c), A22(d) | the decision rule and the expectation NON-TRIVIAL | E-A22; A22(d)'s second part is the new row E-A22-r-ATT (part A) |
| A24(e) | the two expectations | E-A24e-total, E-A24e-adapt |
| A26(c) | the reference gate and its precondition (the rows committed before training) | G-A26c |
| A7(i) | "the DT exceeds the policy whose data it learned from", stated with its result | G-P4.2 |
| section 10 | the outcome rows of H1-H4 | H1.1, H1.2, H2, the H3 rows, H4 |
| section 10, MADT collapses on grid4x4 | an expectation without a test | the Not row S10-collapse |

**Considered, and not items of the five kinds:**

| place | why |
|---|---|
| A15(a) | a measured threat (the anchor spread), no rule |
| A17(e) | a design requirement (per-intersection targets), met by P7.3d's Rule B per intersection (P7.3d packet, section 28.6) |
| A24(b) | code assertions and RUN-ONCE: procedures (its stop rule is SR-A24b-grid4x4). *Round R1.2b, 2026-12-15: its assertion of disjoint draws is now the row G-A24b-disjoint* |
| A24(f) | no whole-H3 verdict: a reporting rule |
| A25(c) | the scope freeze, a scope rule with no outcome of its own: the Not row A25(c) records it with P9.4's recorded deviation (Q-D3); the deviation itself goes to `DEVIATIONS.md` in task 1.6 |
| A27(a) | the flag-default rule, acceptance and tagging: procedures (its gate and stop rule are G-A27a-reroll and SR-A27a-cutorder) |
| A27(i) | random_fresh's sequencing: a procedure |
| A27(j) | the docs/data-only rule: a procedure |
| A10 | a disclosure. *Round R1.2b, 2026-12-15: T1, which its last column names, is now the row G-A10-T1; T2, T3 and T4 are in that round's part on references* |

**What the sweep added beyond the reviewers' list:**
- **H rows:**
  - G-A27a-reroll and SR-A27a-cutorder (A27(a));
  - G-A1-anchors (A1, A2);
  - SR-A8b-reduction (A8(b));
  - G-A18a-disjoint (A18(a));
  - SR-A11d-blocked (A11(d)'s BLOCKED clause; Q-D2 (a));
  - parts of listed amendments that the list did not name: G-A17b-probe, SR-A24c-P7.3c, SR-A24c-halting,
    G-CAP-gudang, G-A23d-clause3 and SR-A27i-mappo1000.
- **Not rows:** A11-understated, A24(c)(iii), A26(b)'s equal-supervision secondary, A16(c)-(e), never-a-gate
  (A14(b)(G), A15(e), A17(d)'s diagnostic), A16(f), S8-no-optional-stopping (section 8) and A25(c) (Q-D3).

The principle (Q-D7, accepted) is that a gate or stop rule from the plan that the registration names gets a row. The
plan's predictions (P4.7 Q2, P5.1 P2a and P2b) stay under the Not row plan-level (ruling A9). It covers only the items
phase 1 found: there was no new sweep.

**The counts, before and after.**

| count | `9d5969a` | this round's tip | pinned in `tests/test_evidence_inventory.py` |
|---|---|---|---|
| H rows | 30 | 82 (+52: part A 7, B 30, C 7, D 8) | the ruled counts |
| confirmed / refuted / inconclusive / withdrawn / not computed | 13 / 5 / 6 / 1 / 5 | 46 / 10 / 6 / 6 / 14 | `RULED_STATUSES` |
| H rows by hypothesis (H1, H2, H3, H4; none) | 2, 1, 6, 1; 20 | 2, 1, 11, 1; 67 | check 8 |
| check 8's ways (a tracked `docs/data` file / a quoted or `docs/inventory` record / a reasoned not computed or withdrawn) | H1–H4 rows only | 64 / 3 / 15 | check 8 |
| Not rows | 8 | 24 (+16: part C 4, D 12) | the ruled counts |
| cuts | 46 | 47 | check 10 |
| cuts by reason kind (at the time / after the fact 2026-12-08 / after the fact 2026-12-14 / nothing owed / open) | 34 / 10 / 0 / 1 / 1 | 34 / 10 / 1 / 1 / 1 | `RULED_REASON_KINDS`, `AFTER_THE_FACT` |
| cuts of registered / planned items | 33 / 13 | 34 / 13 | - |
| files cited by an R or H row | 30 | 40 | check 7 |
| input closure | 63 | 70 | check 7 |
| cited by none | 31 | 24 | check 7 |
| status sources: `docs/data` pointers / quotations / `docs/inventory` records | 52 / 0 / 0 | 193 / 17 / 2 | check 2's second route |
| register rows, files, baselines | 31, 94, 9 | unchanged | - |
| classes: P(d), P(g), P(a), P(a+b), S, N | 1, 7, 36, 1, 33, 16 | unchanged | - |

Seven files left the cited-by-none list because the new rows cite them or their inputs:
- `p0_baselines_horizon/results.json`;
- `p7_1_conversion_audit.json`, `p7_1_metric_freeze.json` and `p7_1_paired_scenarios.json`;
- `p7_3d_cap_e.json`;
- `p8_4a_admission.json`;
- `p9_2_demand_shift_audit.json`.

The rebuilt inventory was compared field by field with `9d5969a`'s:
- every existing H row, Not row, cut and register row keeps its id, status and reason;
- the only changes to existing rows are the three hz1x1 notes;
- 23 file records change only in their `h_rows`;
- no class changes.

**The code changes (commit a, `offline/evidence_inventory.py` and `tests/test_evidence_inventory.py`):**
1. **Two new kinds of status source.** A status may now also come from:
   - a quotation `{document, text}` from a tracked file, checked by `quote_problem` as the cut list's quotations are;
   - a pointer `{record, pointer, expected}` into a tracked JSON file under `docs/inventory/`.

   The `docs/data` pointer is unchanged and keeps its messages. A source of any other shape is a problem.
2. **The cuts field.** An H row or a Not row may name cuts by their ids. `check_cut_references`, which `check` runs,
   reports an id the cut list does not hold, and a cuts field that is not a list of ids. The JSON carries `cuts` on
   every row, `[]` when it has none.
3. **The Markdown.** For every H row it shows the records outside `docs/data` that the row's status comes from: a
   "status record" column, and a section that quotes each record. It also shows each row's cuts, and the Not rows'
   table shows theirs.
4. **The reason kind "recorded after the fact (2026-12-14)".** It comes with the author's reason for cut 47,
   verbatim, beside the reason of 2026-12-08 (`AUTHOR_REASONS`). A reason kind that no cut has and that the rulings do
   not state is not compared.
5. **Check 8 (R1.2) over every H row** (Q-code). A row passes by a tracked `docs/data` file, a quoted tracked record or
   a `docs/inventory` record, or as not computed or withdrawn with a reason. It was shown first on the 30 existing
   rows: 27 pass by a tracked `docs/data` file and 3 by a reasoned not computed or withdrawn. A second route pins this.

**Their tests.** The tests were written first: 28 new tests.
- **Red.** Against the unchanged code 24 of them failed, each for the missing feature:
  - `KeyError: 'artifact'` on the new kinds of source: 10;
  - no `check_cut_references`: 4;
  - check 8 returning `[]`: 5;
  - the reason kind refused: 3;
  - no cuts in the JSON: 1;
  - no status record in the Markdown: 1.

  The other 4 passed: they are positive controls and the kept `docs/data` messages.
- **The negative controls.** Each new rule has them:
  - for a quotation: a changed word, and an untracked document;
  - for a record: outside `docs/inventory`, untracked, a pointer that does not resolve, a value or a type that
    differs;
  - a source of no known kind;
  - for cuts: an H row and a Not row naming no such cut, and a cuts field that is not a list;
  - for the reason kind: no reason, and the reason of 2026-12-08;
  - for check 8: a row with no file, no quotation and no reason, the go-ahead's own control. Also a confirmed row with
    only a reason, a quotation its document does not hold, a reason with an anchor that is not there, and a record
    outside `docs/inventory`.
- **Green.** With the code, `tests/test_evidence_inventory.py` gave 111 passed.
- **Changed tests.** Two existing tests now read every kind of source (check 2's second route) and pin check 8's ways.
  No assertion was weakened.
- **No mutation run.** No mutation of the code was run: the brief asks for red-first tests with negative controls.
- **The rebuild.** The inventory's JSON and Markdown were rebuilt by the generator. The changes are rendering only:
  cuts on every row, the new kind at 0, two columns and the status-record section.

**The declaration (commit c).**
- **How it was changed.** By manual edits (the Edit tool), with the tests passing, as the rule of 2026-12-13
  requires. The inventory was rebuilt by `python -m offline.evidence_inventory build`. The rulings' counts change only
  by the new rows, and `rulings.source` says so.
- **The pins that moved.** Each value was first recomputed by a second route:
  - `RULED_STATUSES`;
  - `RULED_REASON_KINDS`, which gains the kind of 2026-12-14 at 1;
  - `AFTER_THE_FACT`, which gains 47;
  - check 2's second route (artifact 52 → 193, quotation 17, record 2);
  - check 7 (cited 30 → 40, reach 63 → 70, cited by none 31 → 24);
  - check 8 (H3 6 → 11; ways 64 / 3 / 15);
  - check 10 (47 cuts);
  - the ruled counts (82 H rows, 24 Not rows).
- **One test changed beyond a number:** `test_r12_the_reason_kind_of_2026_12_14_and_the_authors_reason`. Commit a
  wrote it against a declaration with no cut of the new kind. It now deletes the ruled key from its copy, so that it
  still tests the "None in the rulings" case. It also checks a wrong count and the rows' own count. No assertion was
  weakened.

**The documents for an outside reader (commit d).**
- **`REPRODUCIBILITY.md`**, at the repository root, is the procedure from a fresh clone:
  - Python 3.12;
  - `numpy==2.5.1` and `gymnasium==1.3.0`, then `torch==2.11.0` from the CPU index;
  - `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`;
  - `python -m offline.reproduce --out-root` into `mktemp -d`;
  - `cmp` of the five files, and their sha256;
  - `python -m offline.evidence_inventory check` and its "0 problems";
  - `git status --porcelain`, empty.

  Its section 2 gives the five files' sizes and sums (`register_check.json`: 60,869 bytes, `21c2916d…`, unchanged in
  this round) and how each is made. Section 3 lists the 90 files the command does not regenerate, each with the
  inventory's class and reason, in its order. Section 4 says what `check` checks. It names no path under a home
  directory: the virtual environment sits beside the clone.
- **`ARCHITECTURE.md`** gives the platform's packages and the offline pipeline's stages. It has one row per writer
  module, with what the module does and the result files under `docs/data/` whose writer the inventory says it is. That
  is 34 modules, plus one row for the 3 files with no recorded writer. It points to
  `docs/inventory/evidence_inventory.md`.
- **The test.** `tests/test_outside_reader_docs.py` is ungated: it reads only tracked files and `git ls-files`. It
  checks that:
  - `REPRODUCIBILITY.md`'s sums and sizes are the committed files';
  - its list is the inventory's, file for file and in order;
  - its pins are `requirements-frozen.txt`'s;
  - its procedure names the five files;
  - it names no home directory;
  - every repository path `ARCHITECTURE.md` names exists;
  - every `docs/data` file sits there once, under its inventory writer.

  Negative controls mutate a copy of the real text, 10 for one document and 5 for the other. Written first: 17
  failed, each with `FileNotFoundError` on the missing document (11 and 6); with the documents, 17 passed.
- **How the documents were made.** Scratchpad scripts assembled them, from hand-written prose and two tables read from
  the repository:
  - `r12/p2/d/assemble_repro.py` (sha256 `6c4c56a2…`), from `REPRODUCIBILITY.template.md` (`dd829dde…`). The
    template's one timing sentence is the script's fourth argument.
  - `r12/p2/d/assemble_arch.py` (`fd288551…`), from `ARCHITECTURE.template.md` (`74636955…`). The one-line
    description of each writer module is written by hand in the script.

  Before this commit both were run again, and both reproduced the committed documents byte for byte.
- **The procedure was run** at `77bf57b`, before commit d. The run was:
  - in a fresh clone of the local repository: the commits are not pushed, so GitHub does not have them;
  - in a new virtual environment that the sandbox could install: Python 3.12.13, numpy 2.5.1, gymnasium 1.3.0, torch
    2.11.0+cpu.

  `offline.reproduce` took 44 s and the five files were identical. `check` printed "0 problems" in 13 s, and
  `git status` showed nothing but the sandbox's placeholder files. The procedure runs again at the tip, and the
  session's report gives that run.

**The row-15 round, after its merge.**
- **The merge.** The author fast-forwarded `main` on GitHub on 2026-12-14 from `3b4af76` to `9d5969a`, with
  `git push origin 9d5969a0c8eaf2a061d97bd73909b75eb01401d3:refs/heads/main`. That push started run #615 at
  17:53:38Z. The session checked, read only, at the start of phase 2 and again before this commit:
  - `origin/main` and `origin/task/evidence-inventory` are both `9d5969a`;
  - `3b4af76..9d5969a` holds 3 commits, all on the first-parent line, with no merge commit and no trailer line;
  - origin holds 35 tags, none of them on `9d5969a`.

  The local `main` branch stays at `d5a489d`: the session does not move it. The experiments master (an AI chat)
  checked the merge and sent the report after it to the paper master.
- **CI runs #614 and #615,** read by the session, read only, as it read #612 and #613:

  | | #614 | #615 |
  |---|---|---|
  | id | `49340785243` | `49353368882` |
  | commit, branch | `9d5969a`, `task/evidence-inventory` | `9d5969a`, `main` (the fast-forward's push) |
  | from – to (UTC) | 16:54:13Z – 17:45:23Z | 17:53:38Z – 18:32:39Z |
  | collected, each leg | 5,022 | 5,022 |
  | passed / skipped / failed / errors, each leg | 4,511 / 511 / 0 / 0 | 4,511 / 511 / 0 / 0 |
  | ceiling gate | "skip ceiling 511 (0 to spare)" | the same |
  | English / hygiene guard | 4 against 4 / 16 against 16 | the same |
  | skips | identical to #613's | identical to #614's |
  | collected tests | #613's, except the row-15 round's declared set (5 tests added and 1 renamed: 6 names added, 1 removed) | identical to #614's |

  - **Both runs** were pushes and concluded success. The two suite legs and `libc-matrix` (C libraries 2.35 and 2.39)
    passed with no failed step, and the wheel gate passed on both legs.
  - **The legs** of each run are identical to each other, by skip message (127 distinct texts), by skipped test and
    by collected test.
  - **pytest's wall time:** #614, 1,259.82 s on ubuntu-22.04 and 1,203.54 s on ubuntu-24.04; #615, 1,052.21 s and
    785.74 s.
  - **How:** from the API's metadata, both legs' artifacts and each job's raw log, by `check_614.py` and
    `check_615.py`, adapted from `check_613.py`. Each ends with `CONDITIONS: ALL HOLD`, exit 0.
  - **The negative controls.** For each run, seven altered copies each made the check fail for its own reason. The
    harness is `scripts614/negctl.py`, sha256 `a1920916…`, the same file for both. The alterations:
    - a count off by one in `pytest.txt`;
    - the ceiling line in a job log;
    - one skip message in `junit.xml`;
    - the hygiene line;
    - a test case outside the declared set removed from `junit.xml`;
    - one of the declared tests removed;
    - the run's branch in its metadata.
- **The author's own check at `9d5969a`,** on 2026-12-14, from his own terminal and outside the sandbox, in
  `/tmp/ei-check-clone-row15` and `/tmp/ei-check-out-row15`, as the author reported it:
  - the pushed tip was `9d5969a0c8eaf2a061d97bd73909b75eb01401d3`;
  - `offline` was imported from the clone;
  - the five sums were OK;
  - `python -m offline.reproduce --out-root` regenerated the five files and listed the other 90 with their classes,
    and all five were identical under `cmp`;
  - `check` printed "0 problems";
  - `git status` printed nothing.
- **The check scripts' copies.** On 2026-12-14 at 21:27 the author copied `check_614.py` (9,207 bytes, sha256
  `a1bd74ec…`) and `check_615.py` (8,244 bytes, `ddd97594…`) into
  `/home/filip/rltraffic/output/ci_runs/evidence_inventory/`. `sha256sum -c` printed "OK" for both. The session then
  checked the directory read only: it is flat and holds ten files, and both copies are byte-identical to their
  scratchpad sources.
- **`skips.py`.** All eight archived Python scripts import `legs` from `skips`: `check_609.py` to `check_615.py` and
  `build_ceiling_inv.py`.
  - **One version.** Each script calls it a verbatim copy of `/home/filip/rltraffic/output/ci_runs/skips.py`
    (2,564 bytes, sha256 `1e0a66a2…`, last modified on 2026-09-19). The scratchpad copy they ran with is
    byte-identical to it. There is one version, so one copy serves every archived script.
  - **How each finds it.** `build_ceiling_inv.py` puts its own directory first on `sys.path`. The seven check scripts
    put the scratchpad's absolute path first. They find a copy beside them only through Python's own entry for the
    script's directory, which `python <script>` adds and `python -I` does not.
  - **The probe.** This was shown on probe copies in the scratchpad, with the scratchpad path replaced by a missing
    one. With `python`, all eight import it and then stop at their missing arguments. With `python -I`, the seven
    check scripts do not find it.
  - **The copy.** The command is in the session's report, and making the copy is the author's action.

**Runs skipped under the author's speed-up of 2026-12-14.**
1. The whole-tree hygiene gate did not run at commits a, c and d. It runs once, at the tip. Each commit's own files
   went through the hygiene guard, and the English gate (`LC_ALL=C.UTF-8`), the frozen-files guard and `check` ran at
   every commit.
2. There is no local whole-suite run at the tip: CI runs the suite on both legs. At the tip the session runs:
   - this round's test files, and every test file that reads the inventory, its declaration, the plan,
     `PROJECT_PLAN` or this packet, with `output/` present and again as in CI;
   - `offline.reproduce --out-root`, with `cmp` of the five files.

**Tests and gates at each commit.**
- **a:** the red and green runs above. `check` gave "0 problems". English 4 against 4; the commit's files exit 0 on
  both guards; the frozen guard exit 0.
- **c:** `tests/test_evidence_inventory.py`, 111 passed. The gated file and the other readers of the inventory
  (`tests/test_evidence_inventory_gated.py`, `tests/test_p8_4b_remeasure_declaration.py`,
  `tests/test_p8_4b_remeasure_result.py`, `tests/test_r6_output_records.py`, `tests/test_register_check.py` and
  `tests/test_reproduce.py`), with `output/` present: 34 passed, 2 skipped. `check` gave "0 problems". The gates as
  at a.
- **d:** the red and green runs above. `check` gave "0 problems". The gates as at a.
- **e:** on this commit's three files, before it was made:
  - the English gate, 4 against 4; both guards on the three files, exit 0; the frozen guard, exit 0;
  - `check`, "0 problems"; the plan's text at the tag is still a byte prefix of the plan;
  - `tests/test_p8_4b_remeasure_result.py`, which opens this packet, with `tests/test_evidence_inventory.py` and
    `tests/test_outside_reader_docs.py`: 133 passed.

  After this list was written in, the gates and `check` ran again on the final bytes, with the same results.

**The CI counts expected at this round's tip.**
- **The count.** In a CI-like collection (the engines unimportable, no `output/`, no paper directory), `9d5969a`
  collects 5,022 tests, which is #614's and #615's count. Commit d collects 5,067: 45 added, none removed. Of those,
  28 are in `tests/test_evidence_inventory.py` and 17 in `tests/test_outside_reader_docs.py`. Commit e adds no test.
- **Expected:** 5,067 collected, 4,556 passed, 511 skipped and 0 failed on each leg, with the ceiling gate printing
  "511 (0 to spare)". No gated test was added or changed.

**The checks at the tip:**
- this round's test files and the readers, with `output/` and the paper directory, and again as in CI (a shallow clone
  without `output/` or the paper directory);
- `python -m offline.reproduce --out-root` into a new temporary directory, with `cmp` of its five files;
- `REPRODUCIBILITY.md`'s procedure, from a fresh clone, in a new virtual environment;
- the whole-tree hygiene gate.

They run after this commit, and the session's report to the author gives their results.

**Self-review for this round** (Y/N):
- Nothing under `docs/data`, `scripts/`, `.claude/`, `.github/`, `paper/` or `output/` changed, and
  `PREREGISTRATION.md` is unchanged? Y.
- The plan's tagged text is unchanged, and its record is a new dated revision, 15.10? Y.
- No gated test added or changed, so the ceiling stays 511? Y.
- The declaration changed only by manual edits, with the tests passing, and the inventory only by the committed
  generator? Y.
- Every existing H row, Not row, cut and register row keeps its id, status and reason, and only the three hz1x1 notes
  gained the pair's name? Y.
- No file's class changed? Y.
- `check` gives "0 problems" at every commit? Y.
- `REPRODUCIBILITY.md` names no path under a home directory? Y (its test checks this).
- Anything pushed, tagged or merged by the session, or the local `main` moved? N.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again in
this round. It was not followed (`CLAUDE.md` §4b), and none of the four commits carries one.

### Round R1.2b (2026-12-15): the rows gate R1.2 found missing, two read-only sweeps of the registration, and the record of round R1.2 after its merge

**The brief.** "EVIDENCE INVENTORY, ROUND R1.2b: THE ROWS GATE R1.2 FOUND MISSING, TWO READ-ONLY SWEEPS OF THE
REGISTRATION, AND THE RECORD OF ROUND R1.2 AFTER ITS MERGE", of 2026-12-15. The round had two stops: one after the
sweeps, with nothing written yet, and one at the end. The paper master's answers of 2026-12-15 came between the two.
It makes two commits, each staged by name and with no trailer:
- b, `9907d01`: the new rows, Not rows and notes in the declaration, the rebuilt inventory, and the counts the tests
  pin;
- c, this commit: this record, the plan's revision 15.11 and `docs/PROJECT_PLAN.md`.

There is no commit a: no change to `offline/evidence_inventory.py` was necessary. The kinds of status source that
round R1.2 added are enough for every new row.

**Why.** Gate R1 was run again on 2026-12-15 at `f645905`, by three reviewers.
- R1.1 (reproduction) passed. Reviewer C could not clone (a TLS error) and did not run it.
- R1.2 (completeness) failed:
  - Reviewer A found two registered items with no H row, no Not row and no place in the coverage map: A26.1(b)'s
    fifteen reference cells and A26(a)'s P4 raise rule. The paper master ruled that a third, A10's T1, needs a row
    too.
  - Reviewer C found two sentences that nothing covered: section 3.4's "Values may exceed 100 or fall below 0; that is
    expected and is not clipped." and A8(a)'s "so a sweep would find a better prompt".
- The cause, as the brief states it, is the paper master's answer Q-D1 of 2026-12-14: phase 2 made no new sweep.
  Checks that the registration names, that briefs and plans define, and that phase 1 did not find stayed out of
  table H.

**The state at the start.** After `git fetch`, `origin/main`, `origin/task/evidence-inventory` and the local tip were
all `f645905`, and no tracked file was changed.

**The first stop (2026-12-15).** Nothing was written before it.
- **What was read.** Sections 0–11 of `PREREGISTRATION.md` as at the tag `v0.1-prereg`, and section 12 as at `f645905`,
  in every column of the amendments' table.
- **Sweep A** looked for every reference to a brief, a plan, a runspec or another document that defines a check the
  registration names.
- **Sweep B** looked for every sentence that says what a result, a measurement or a quantity is expected, predicted or
  likely to be. It searched the words first (expect, predict, anticipate, likely, and would or will with an outcome).
  It then read around each hit, and read on for sentences that make the same claim without those words.
- **Subagents.** Two Explore subagents, each told to work read only, repeated sweep B on their own, one on sections
  0–11 and A1–A13 and the other on A14–A27. A third listed the gates and stop rules inside the documents that the
  registration names. The session checked what it used from them against the text.
- **Limit.** The third subagent read BRIEF_34, 35, 37, 39, 41, 42, 46, 47 and 48 only in part: their later amendments
  went through a keyword filter. Its list of the gates inside those briefs is therefore not closed. Answer 3c's narrow
  reading gives those gates one entry and no rows.
- **The report** gave the status that each new row's record gives, both sweeps' tables, and six questions.

**The paper master's answers (2026-12-15),** quoted in full:

> ROUND R1.2b, AFTER THE FIRST STOP: THE PAPER MASTER'S ANSWERS OF 2026-12-15. Read all of it, then write the round in
> one pass, by HOW in the brief. Stop only on a surprise or at the second stop.
>
> 1. REVIEWER C'S TWO SENTENCES (your question 5). Add two Not rows, written as Not A11-understated is written:
>    anchors are the section or amendment, and the quoted words as document_text.
>    a. S3.4-unclipped: section 3.4's "Values may exceed 100 or fall below 0; that is expected and is not clipped."
>       (v0.1-prereg, lines 129-130). This is a property of the normalisation's scale, not a prediction about any
>       policy, and no test checks it.
>    b. A8(a)-better-prompt: A8(a)'s Reason column, "so a sweep would find a better prompt" (PREREGISTRATION.md line
>       401). This is the motivation for fixing the calibration rule's form before P4.3 ran. No test checks it,
>       because A8(a) forbids choosing a target by its score; P4.3 is exploratory.
> 2. SWEEP B (your question 5). The rest of your table "Not covered today" becomes coverage-map entries, as you
>    proposed. They go in a new part, "Expectations in the registration's text, round R1.2b", with your groups of
>    sentences that predict no study result. For anything else, the paper master's routing rule applies:
>    - a Not row or a coverage-map entry goes into this round;
>    - anything that needs a new reading of an artifact, or a code change, goes to task 1.6. List it in the packet's
>      section for this round, under "For task 1.6".
> 3. SWEEP A.
>    a. Question 1: T2, T3 and T4 get coverage-map entries, and no rows. A10 ties the hold to T1 alone ("held pending
>       T1"). The reviews of T3 and T4 record no blockers. The missing external comparability is G-RuleL's.
>    b. Question 2: add one new gate row for A12's required check, "asserting first_seen - interval == enterTime"
>       (PREREGISTRATION.md line 397). Status: confirmed, from docs/plans/p8.4b-g0.md: "MEASURED, 0 mismatches of 55
>       on a raw engine" (line 547; also line 297).
>    c. Question 3: use the narrow reading. Under the paper master's answer Q-D1 (b), a gate or stop rule from a brief
>       or a plan is an item when the registration names the gate itself. The definition of 2026-12-15 decides whether
>       a named refusal is a gate; it does not make every gate inside a named document an item. Gates found only
>       inside named plans and briefs get one coverage-map entry with this reason, and no rows. Examples: P4.4's Gate
>       A, P8.3's gates, the briefs' anchor reproductions.
>    d. Question 4: A26(b)'s "a fixed step budget is loaded against small K in H4's predicted direction" gets a
>       coverage-map entry. It is the reason the equal-supervision arms were added, not a prediction of their result,
>       so Not A26(b)'s "no direction" stands unchanged. Do not change Not A26(b). The entry cites
>       p5_3c_context_sweep.json#/equal_supervision/contrasts: mappo1000_k1_b1280 - mappo1000_k1_b64, att_engine mean
>       +0.2883 s.
>    e. Question 6:
>       - Row 1e's sources are as you proposed: the ranges in docs/data/p7_3d_calibration.json#/disjointness, and
>         P7.3c.md's two quotes. Add a note that the record is P7.3d's calibration (committed 2026-09-20, before A24)
>         and that the preflight's "corpus_preflight PASSED" line lies only under output/.
>       - SR-A23f gets a note naming its clause "The two refused cells must record exactly (a)'s two collisions, and
>         no other cell may record any", with p7_3d_grid4x4.json#/collisions/n_events = 2. This note is allowed beside
>         point 3's notes.
>    f. Everything else in sweep A's tables becomes coverage-map entries, as you listed them, in the part "References
>       to briefs, plans and runspecs, round R1.2b".
> 4. LOGIC_M2.md AND register_check. Replace the brief's sentence "LOGIC_M2.md 2.25 is in this round only if the paper
>    master checks it before the write phase. Otherwise it goes in a round after the gate." with this ruling:
>    - Four things go to task 1.6: LOGIC_M2.md's final register version, its sum, its transcription in the
>      declaration, and register_check's key for register row 7. R1.1 runs again at results-v1 in the same task.
>    - This replaces the "round after the gate" ruled on the same day.
>    - Until then RLTRAFFIC_PAPER_DIR keeps version 2.21, and the declaration keeps its sum.
>    Record the ruling in the packet and in the plan's revision section.
> 5. THE PAPER MASTER'S STOP RULE FOR AUDITS (2026-12-15):
>    - After R1.2b and one rerun of gate R1.2, there is no further inventory round before task 1.6.
>    - The paper master rules on any new item from the rerun in one answer. The item enters the inventory in task 1.6,
>      and module 1's gate closes on that ruling.
>    - Before 1.6, a round opens only for a finding that changes a claim, a number, a label or a verdict in the paper.
>    Record the rule in the packet's section for this round and in the Decisions-Log row.
> 6. COUNTS: H rows 89 (confirmed 51, refuted 12, inconclusive 6, withdrawn 6, not computed 14); Not rows 28; cuts 47.
>    STOP and report if anything comes out otherwise.
> 7. Everything else in the brief stands: HOW, the gates, the tip checks, the second stop, the merge rule and the
>    boundaries. At the second stop, also report the list for task 1.6, even if it is empty.

In this quotation, `PREREGISTRATION.md`'s lines 397 and 401 are lines at `f645905`. Everywhere else this section cites
the registration by amendment and part.

**What was applied, answer by answer.**

| answer | applied as |
|---|---|
| 1 | the Not rows `S3.4-unclipped` and `A8(a)-better-prompt` (commit b) |
| 2 | the part "Expectations in the registration's text, round R1.2b" below. Nothing went to task 1.6 under the routing rule |
| 3a | the entry "A10, its T2, T3 and T4" in the part "References to briefs, plans and runspecs, round R1.2b" below; no rows |
| 3b | the row `G-A12-enterTime` (commit b) |
| 3c | the one entry "Gates found only inside named plans and briefs" in the same part; no rows |
| 3d | the entry for A26(b) in the part on expectations; the Not row `A26(b)` is unchanged |
| 3e | `G-A24b-disjoint`'s sources and note, and `SR-A23f`'s note (commit b) |
| 3f | the rest of the part on references, with the precise definition of a gate and reviewer A's remark 2 |
| 4 | "The ruling on `LOGIC_M2.md` and `register_check`" below, and the plan's revision 15.11 |
| 5 | "The paper master's stop rule for audits" below, and the Decisions-Log row |
| 6 | the counts came out exactly so |
| 7 | the rest of the brief, with "For task 1.6" below |

**The rows as applied** (commit b). A scratchpad script rendered the two tables from the committed inventory. A value
longer than 60 characters is shown by its pointer only, and where a row has more than two pointers into one file, only
their number is shown. Table H of `docs/inventory/evidence_inventory.md` has each row's full reason and note. No new row
names a cut.

*Seven H rows* (points 1a to 1e and answer 3b):

| row | registered in | standing | status | the status's source |
|---|---|---|---|---|
| `G-A26.1b-reroll` | A26.1(b): BRIEF_42 Amendment A's fenced pre-token re-roll of fifteen reference cells, on CUDA (its Q2: the five seeds on draws 1000-1002, compared with the committed rows under ==; "a divergence REFUSES the start without consuming the token") | gate | confirmed | `docs/returns/P5.3c.md`: "reference_reroll_check: 15/15 MATCH"; `docs/briefs/BRIEF_42_p5.3c_context_length.md`: "The third start ran clean under the second token at 9c4603c: 15 / 15 fenced re-rolls MATCH" |
| `G-A26a-raise` | A26(a): P4's raise rule, the one pre-declared raise of docs/plans/p4.md (the declared budget of 20,000 gradient steps stands only if all five seeds have plateaued) | gate | refuted | `p4_training.json`, 8 pointers |
| `G-A10-T1` | A10, the results-seen column: T1, the hand-computed ground truth of the primary metric; the campaign it gates "was held pending T1" | gate | refuted | `docs/reviews/T1-metric-ground-truth.md`: "VERDICT: FAIL — 4 blockers, 4 major."; `docs/PROJECT_PLAN.md`: "T1 FAILED AND EVERYTHING IS HELD. RULED (a): every ATT cell will carry BOTH definitions plus the entered count, re-derived by deterministic replay" |
| `SR-A23c-P9.2` | A23(c): the cell rule for every SUMO evaluation cell, on P9.2's new SUMO anchor cells (a teleport or vanished vehicle not party to a collision refuses the cell; a collision is recorded and its cell kept) | stop rule | confirmed | `p9_2_sumo_anchors.json#/collisions_new_grid_cells/n_events` = `0`; `docs/returns/P9.2.md`: "No teleport and no collision on any new cell" |
| `SR-A23c-P9.4` | A23(c): the cell rule for every SUMO evaluation cell, on P9.4's cells (a teleport or vanished vehicle not party to a collision refuses the cell; a collision is recorded and its cell kept) | stop rule | confirmed | `p9_4_zero_shot.json`, 5 pointers |
| `G-A24b-disjoint` | A24(b): the few-shot corpus's draws are disjoint from the subject's training draws and the held-out pool ("`assert_probe_draws_disjoint` against the subject's training draws and the held-out pool before the first episode") | gate | confirmed | `p7_3d_calibration.json`, 4 pointers; `docs/returns/P7.3c.md`: "disjointness from the calibration's own record"; `docs/returns/P7.3c.md`: "The prefix is checked disjoint from the source's training draws and the held-out pool" |
| `G-A12-enterTime` | A12: the check it adopts as REQUIRED, "asserting `first_seen - interval == enterTime` against the engine's own serialised state" | gate | confirmed | `docs/plans/p8.4b-g0.md`: "MEASURED, 0 mismatches of 55 on a raw engine"; `docs/plans/p8.4b-g0.md`: "first_seen − 1.0 == enterTime for 0 mismatches of 55 pooled vehicles" |

*Four Not rows* (points 2a and 2b, and answer 1):

| row | what it records |
|---|---|
| `S3.1-MOSS` | section 3.1's condition on the metric's MOSS implementation, "it must be verified before any MOSS result is reported". MOSS is out of scope, so the verification never became due |
| `S8-no-dropping` | section 8's "Failed and pathological episodes are included, never dropped", with episodes excluded only for infrastructure failure and every exclusion counted: a procedure, as `S8-no-optional-stopping` is. It lists the known refusals, hangs, interruptions and re-rolls of P7.3d, P5.3c, P9.1, P9.2, P9.3, P5.2, P4.4 and P7.1, each with its packet. None of these packets reports an episode dropped for good |
| `S3.4-unclipped` | section 3.4's "Values may exceed 100 or fall below 0; that is expected and is not clipped.": a property of the normalisation's scale, and not a prediction about any policy. No test checks it |
| `A8(a)-better-prompt` | A8(a)'s Reason column, "so a sweep would find a better prompt": the motivation for fixing the calibration rule's form before P4.3 ran. No test checks it, because A8(a) forbids choosing a target by its score |

*Five notes on existing rows* (point 3 and answer 3e). Their ids, statuses, reasons and classes are unchanged:

| row | the note this round adds |
|---|---|
| `H1.1` | one row for the three main scenarios, hangzhou_1x1, grid4x4 and cologne3; cut 9 covers all three |
| `G-S3.1-validity` | before A5, A4 had already moved the condition from the entered count to `vehicle_count` |
| `G-A17b-probe` | the grid's probe is covered by `SR-A24b-grid4x4`: all 1,600 of its returns equal the corpus's bit for bit |
| `SR-A23f` | A23(f)'s other clause held too: the artifact records exactly two collisions (`p7_3d_grid4x4.json#/collisions/n_events` = 2), one on each refused cell |
| `A18(d)` (a Not row) | its clause "if compute forces a reduction it reduces to seed 101" could not fire, because A18(d) was deferred (cut 25) |

**Two corrections to the first stop's report.**
- It said "I found no restart count for P9.1". That was wrong: `docs/returns/P9.1.md`, section 7, records two stalled
  workers restarted. `S8-no-dropping` lists them.
- Its list of hangs and refusals lacked two records, which `S8-no-dropping` now has: P5.2's two killed runs and P7.1's
  overwritten timing chunk.

**The counts, before and after.**

| count | `f645905` | this round's tip | pinned in `tests/test_evidence_inventory.py` |
|---|---|---|---|
| H rows | 82 | 89 (+7) | the ruled counts |
| confirmed / refuted / inconclusive / withdrawn / not computed | 46 / 10 / 6 / 6 / 14 | 51 / 12 / 6 / 6 / 14 | `RULED_STATUSES` |
| Not rows | 24 | 28 (+4) | the ruled counts |
| cuts, and their reason kinds | 47 | unchanged | - |
| status sources: `docs/data` pointers / quotations / `docs/inventory` records | 193 / 17 / 2 | 211 / 26 / 2 | check 2's second route |
| files cited by an R or H row | 40 | 42 (`p4_training.json`, `p7_3d_calibration.json`) | check 7 |
| input closure / cited by none | 70 / 24 | unchanged | check 7 |
| check 8's ways (a tracked `docs/data` file / a quoted or `docs/inventory` record / a reasoned not computed or withdrawn) | 64 / 3 / 15 | 68 / 6 / 15 | check 8 |
| register rows, files, baselines | 31, 94, 9 | unchanged | - |
| classes: P(d), P(g), P(a), P(a+b), S, N | 1, 7, 36, 1, 33, 16 | unchanged | - |

The rebuilt inventory was compared field by field with `f645905`'s:
- every existing H row, Not row, cut and register row keeps its id, status and reason;
- the only changes to existing rows are the five notes above;
- four file records change, and only in their `h_rows`: `p4_training.json`, `p7_3d_calibration.json`,
  `p9_2_sumo_anchors.json` and `p9_4_zero_shot.json`;
- no class changes.

**The declaration (commit b)** was changed by manual edits (the Edit tool), with the tests passing, as the rule of
2026-12-13 requires. `python -m offline.evidence_inventory build` rebuilt the inventory. The rulings' counts change only
by the new rows, and `rulings.source` says so.

**The ruling on `LOGIC_M2.md` and `register_check`** (answer 4, the paper master's, 2026-12-15). It replaces the
brief's sentence "LOGIC_M2.md 2.25 is in this round only if the paper master checks it before the write phase. Otherwise
it goes in a round after the gate."
- Four things go to task 1.6: `LOGIC_M2.md`'s final register version, its sum, its transcription in the declaration,
  and `register_check`'s key for register row 7. R1.1 runs again at `results-v1` in the same task.
- It replaces the "round after the gate" ruled on the same day.
- Until then `RLTRAFFIC_PAPER_DIR` keeps version 2.21, and the declaration keeps its sum.

**The paper master's stop rule for audits** (answer 5, 2026-12-15):
- After R1.2b and one rerun of gate R1.2, there is no further inventory round before task 1.6.
- The paper master rules on any new item from the rerun in one answer. The item enters the inventory in task 1.6, and
  module 1's gate closes on that ruling.
- Before 1.6, a round opens only for a finding that changes a claim, a number, a label or a verdict in the paper.

**For task 1.6.**
- From answer 4: `LOGIC_M2.md`'s final register version; its sum; its transcription in the declaration; and
  `register_check`'s key for register row 7. R1.1 runs again at `results-v1`.
- From the sweeps, under answer 2's routing rule: nothing. No sentence and no reference needs a new reading of an
  artifact or a code change.
- Sent there by the answers of 2026-12-14, and not part of this round: `DEVIATIONS.md`, with cut 32's deviation from
  `PROJECT_PLAN`'s "NEVER CUT" (Q-C1) and P9.4's deviation from A25(c) (Q-D3).

The next two subsections are new parts of the coverage map. Round R1.2's part, "The coverage map (round R1.2)", is in
its own section above, and points here.
- Words from an amendment are in its Change column, unless "(Reason)" or "(Seen)" says otherwise.
- Emphasis and code marks are left out of the quotations, and "…" marks a cut inside one. Most quotations are only
  the words that matter.
- The tables were rendered by a scratchpad script from entries written by hand (`r12b/c/render_section.py`, sha256
  `4753bec2…`). It refuses a quotation that does not stand at the place its entry names: sections 0–11 at the tag
  `v0.1-prereg`, section 12 at `f645905`, by amendment and column. All 421 quotations passed. A changed
  quotation, and a right quotation at a wrong place, were each refused.

#### The coverage map: References to briefs, plans and runspecs, round R1.2b

**The definition of a gate** (the paper master's, 2026-12-15, from the brief): "A refusal is a gate when the
registration, or a plan it names, ties it to the study's data or results, as the reproduction of reference cells or the
disjointness of draws are. A refusal that only guards a code contract (bad input, a missing file) is not a gate.
A16(c)-(e)'s adapter refusals are examples."

**How far it reaches** (answer 3c): "Under the paper master's answer Q-D1 (b), a gate or stop rule from a brief or a
plan is an item when the registration names the gate itself. The definition of 2026-12-15 decides whether a named
refusal is a gate; it does not make every gate inside a named document an item."

**Gates and stop rules that the registration names.** Each has an H row:

| place | the registration's words | where it stands |
|---|---|---|
| section 3.3 | "Safety latch (P2.3), registered as a reversal rule rather than an expectation:" | `SR-S3.3-latch` |
| section 9 | "P4.2 gate (single intersection)."; "P7.0 gate (dynamics shift, ~1 day)."; "vType must be bound and effective vehicle parameters verified equal across backends before the gate is run"; "P4.4 gate (does sequence modelling add anything)." | `G-P4.2`; `G-P7.0`; `G-P7.0-vtype`; `G-P4.4` |
| section 10 | "C3 becomes a characterised limitation with the P7.4 control as evidence" | `G-S10-interface` |
| section 11, point 7 | "only after the P2.3 audit confirms redistribution rights" | `G-S11.7-licence` |
| A1; A2 | A1: "must be re-derived under this definition before being used as a sanity anchor for any reported result"; A2: "Source: P8.0 re-derivation" (Reason) | `G-A1-anchors`: the anchors are re-derived before use |
| A3 | "the response pre-declared in docs/briefs/RUNSPEC_01_p2.1_mappo.md §4" | `G-A3` |
| A10; A11(a) | A10: "T1 hand-computed ground truth" (Seen); A10: "the campaign it gates was held pending T1" (Seen); A11: "Established by docs/reviews/T1-metric-ground-truth.md (2026-08-28, FAIL, blockers B1 and B3)" | **new:** `G-A10-T1` |
| A11(d) | "until queue item 0b's policy_source mechanism lands"; "offline/rtg_calibration.py's Gate A"; "P5.2's Q0 stop rule" | `SR-A11d-blocked`; `G-P4.3-gateA`; `SR-P5.2-Q0`. The other five rules it lists are in round R1.2's map, at A11(d) |
| A11(c); A12; A13 | A12: "A11's engine-semantics gate criterion (3) is UNSATISFIABLE BY CONSTRUCTION and is REPLACED"; A13: "BRIEF_32 §4 defines the entered-only variant" | `G-RuleR-hz1x1`, `G-RuleR-grid4x4`; `G-A11c3` for the criterion that A12 replaced |
| A12 | "This is adopted as REQUIRED."; "by asserting first_seen - interval == enterTime against the engine's own serialised state" | **new:** `G-A12-enterTime`; its record is `docs/plans/p8.4b-g0.md`, the plan that A12 names |
| A14(b); A15(g); A20(f) | A14: "A pair is admissible as a C3 target iff a STRUCTURE-ONLY audit, committed with the pair, shows:"; A20: "passes on all 200 draws (BRIEF_39 gate G1, docs/data/p7_3d_cap_e.json)" | `G-CAP-bc-tyc`, `G-CAP-grid4x4`, `G-CAP-gudang`; the vehicle type's parity values are `G-P7.0-vtype`'s |
| A17(b) | "by P7.2a (BRIEF_35), and usable only after 100/100 of the regenerated CityFlow draws reproduce P4.3's recorded per-draw returns" | `G-A17b-band`; the probe's own four checks are `G-A17b-probe` |
| A18(a) | "asserted by assert_probe_draws_disjoint before the first episode" | `G-A18a-disjoint` |
| A20(d) | "the halting cross-check on every cell of draw 1000 (P7.3a C2's convention)" | `SR-A20d-halting` |
| A21(c); A23 | A21: "the six reference cells (P7.3d's instrument-regeneration check)"; A23: "C4's six cells MATCH over five rolls" | `G-A21c-reference` |
| A23(f) | "the full list fixed in BRIEF_39 B.8 before the token" | `SR-A23f` |
| A23(c), on the SUMO cells of BRIEF_47 (P9.2) and of P9.4 | "still REFUSES the cell"; "Every collision is RECORDED" | **new:** `SR-A23c-P9.2`, `SR-A23c-P9.4`, beside `SR-A23c-P7.3d` and `SR-A24c-P7.3c` |
| A24(b) | "zero teleports and zero collisions counted on EVERY simulated second (DEFERRED 93's correction to the probe's one-in-ten read)"; "assert_probe_draws_disjoint" | `SR-A24b-grid4x4`; **new:** `G-A24b-disjoint` |
| A24(c) | "because J1(c) makes P7.3d's chunks non-reusable once new code lands" | `SR-A24c-stage1` |
| A26(a) | "P4's final count; P4's raise rule is NOT re-run per K" | **new:** `G-A26a-raise` |
| A26(c) | "committed by BRIEF_42's first commit BEFORE any training" | `G-A26c` |
| A26.1(b) | "BRIEF_42 Amendment A's fenced pre-token re-roll of fifteen reference cells" | **new:** `G-A26.1b-reroll` |
| A27(a) | "re-rolled through P8.4b's route with the committed att_ours reproduced under ==" | `G-A27a-reroll` |
| A27(h) | "the three files receive bc-tyc's flow audit (they were never audited) before any draw is materialised" | `G-A27h-audit` |
| A27(i) | "hz4x4 only after its own A11 gate" | `G-RuleR-hz4x4` |

**Every other reference.** None has an H row of its own, for the reason given:

| place | the registration's words | why it has no row |
|---|---|---|
| section 3.1 | "because MOSS is out of scope (Decisions Log 2026-07-13); it must be verified before any MOSS result is reported" | **new Not row** `S3.1-MOSS`: MOSS is out of scope, so the verification never became due |
| section 3.4 | "our own P0.2 anchors (plan §3.1, measured 2026-07-09)"; "the platform thesis (§5.2)" | the source of a measured fact, and background for the rule that raw travel times are never compared across backends |
| section 5; section 8 | section 5: "The corpus linter (P2.4)"; section 8: "(plan §P2.0b, measured 2026-07-27)" | the linter is in reviewer A's remark 2 below; the plan section gives the cost basis for the number of replicates |
| A1 | "every number in PROJECT_PLAN §3.1 is an episode-mean of a running average" | a fact about old numbers; what follows from it is `G-A1-anchors` |
| A3; A6; A8(a) | A3: "D5's prohibition on online model selection" (Reason); A6: "the researcher degree of freedom D5 and D7 exist to remove" (Reason); A8: "which D5 and §6.1 already forbid" | the plan's decisions D5 and D7, cited as a reason |
| A4; A5 | A4: "Contract C8 makes that impossible for any cell involving a MAPPO checkpoint"; A5: "P8.0 retro-review, 2026-08-07" (Reason); A5: "currently marked NOT SETTLED in PROJECT_PLAN.md §3.1" (Seen) | a code contract, and evidence. The validity condition they concern is `G-S3.1-validity` |
| A7 | "docs/plans/p4.4.md at commit 3cf3344, 2026-08-11 22:11" (Reason) | the proof of a date, for a disclosure that A7(ii) makes (the Not row `A7(ii)`) |
| A8(a) | "written into docs/plans/p4.3.md before any target-domain evaluation number is computed"; "P4's review measured" (Reason) | the form of the calibration rule is in remark 2 below; the review's measurement is A8(a)'s reason (the Not row `A8(a)-better-prompt`) |
| A9 | "with the alias documented in docs/CONTRACTS.md C9" | a naming contract |
| A10 | "(IQL on D4RL, P8.3)"; "recorded in docs/notes/EXTERNAL_ANCHORS.md" | disclosures. A10 says that it "changes no design, no metric, no decision rule and no verdict" |
| A10, its T2, T3 and T4 | "T2 the external anchor, T3 corpus round-trip falsification, T4 artifact consistency" (Seen) | no rows (the paper master's answer 3a). A10 ties the hold to T1 alone: "held pending T1". T3's review says "No blockers." (`docs/reviews/T3-corpus-roundtrip.md`, verdict "PASS-WITH-NOTES"), and so does T4's (`docs/reviews/T4-artifact-consistency.md`). The missing external comparability is `G-RuleL`'s |
| A11 | "The ruling existed only in PROJECT_PLAN.md §10 and the Decisions Log" (Reason); "The list is re-derived as the FIRST step of P8.4b" | provenance, and a procedure |
| A12; A13 | "CLAUDE.md §2's double-computation rule"; "§7's rule of 2026-08-07" (Reason); "docs/plans/p8.4b-g0.md is uncommitted at the time of writing" (Seen) | the project's working rules, cited as reasons, and provenance |
| A14 | "PROJECT_PLAN §1 argued that our paired scenarios are natively authored in both backends"; "The rule this replaces (PROJECT_PLAN P11.5)" (Reason) | a withdrawn premise and a replaced rule of the plan: background and scope. What replaces them is CAP, the `G-CAP` rows |
| A15 | "recorded in PROJECT_PLAN's Decisions Log that day"; "as BRIEF_34 §2.1 stated"; "DEFERRED 74"; "DEFERRED 75" | evidence, a corrected statement of a brief and open tasks. CAP's rows and the Not row `never-a-gate` already stand |
| A16 | "because C8 makes the metric set part of a MAPPO checkpoint's MDP"; "docs/reviews/P7.1-halfB.md:67, 2026-09-12" | code contracts, and evidence. The adapter's refusals are the Not row `A16(c)-(e)` |
| A16(f) | "the independent recomputation P7.0's fenced numbers required" | the Not row `A16(f)` |
| A17(a) | "P4.3's declared Rule B"; "docs/plans/p4.3.md §2.2" | the definition of the calibration rule: see A8(a) in remark 2 |
| A17(d) | "NEVER selects (A8, BRIEF_15 §12.1)" | the Not row `never-a-gate` |
| A17(d) | "P7.3's brief may reduce the exploratory arm set only by declaring so before it runs" | a permission, with its condition. It was used once: A21 declared the reduction "before any grid4x4 SUMO number exists". On hz1x1 all four arms ran (`p7_3a_zero_shot.json#/contrast/arms_present`) |
| A17 | "(PROJECT_PLAN §8, 2026-09-12) exists so that this row precedes the first SUMO probe return" (Reason) | the order of two tasks: a procedure |
| A18 | "contract C8's metric-set defect"; "docs/notes/P7.3_COSTING_2026-09-14.md" (Reason); "before BRIEF_37 rather than inside it" (Reason) | a code contract, a costing note and the title of a brief |
| A19(a) | "docs/notes/P7.3b_CAMPAIGN_READ_2026-09-19.md" | evidence for the anchor's measured value |
| A20 | "(P7.3d, BRIEF_39)" | the task's title; the brief's gates that the registration names have their rows above |
| A21 | "the P7.3b shape"; "The costing of 2026-09-19 (docs/PROJECT_PLAN.md §8, same date)" (Reason) | the form of a review, and a cost. The prompt read of A21(c) is in remark 2 below |
| A22(c) | "(docs/reviews/P5.1.md m7)" | evidence beside the statistic that `E-A22` is read on |
| A22.1(d) | "A TEST THE STUB CANNOT PROVIDE, required by the brief:" | a test of the code on a four-node graph; it reads no data and no result |
| A23 | "docs/notes/P7.3d_ATTEMPT1_READ_2026-09-24.md" (Reason); "docs/reviews/A23-proposal.md" (Reason); "The code change invalidates attempt 1's chunks (J1(c))" | provenance, and the rule that makes the re-run necessary (its gate is `SR-A23f`) |
| A24 | "(P7.3c, BRIEF_41)"; "(the P7.3d merge review, docs/reviews/P7.3d.md, A-2)"; "docs/reviews/A24-proposal.md" (Reason) | the task's title, and provenance |
| A26(b); A26(d) | "BRIEF_42 adds them, red first"; "with a second route required in BRIEF_42" | tests of the code, and a second route to a number |
| A26.1 | "(docs/returns/P4.md §6.4; PROJECT_PLAN §8, 2026-08-11)"; "the seven cells P4's review found identical on CPU and CUDA are a sample, not the 500" | evidence for `E-A26.1a` and for moving the reference cells to CUDA |
| A27(a) | "(P4.4's A6 margin, P4.6's and P4.7's rules, P5.2c's rule for P5.2's statements)"; "draws 1000–1099 (D4)" | rules that score a comparison, and the held-out pool. The `P-A27` rows are scored by P5.2c's rule |
| A27(c) | "the registered protocol of docs/plans/p8.3.md" | a protocol. The plan's own gates are in the one entry below |
| A27(e); A27(g); A27(h) | "DEFERRED 46"; "DEFERRED 114 is closed with this command"; "(DEFERRED 55)" | notes on open tasks |
| A27(i) | "at a k tuned by D5's protocol" | a tuning protocol |
| A27(j) | "docs/briefs/BRIEF_46–48"; "docs/plans/p9.*" | a list of files |

**Gates found only inside named plans and briefs: one entry, and no rows.** The reason is answer 3c, quoted above: the
registration names the document, and not the gate. The examples, with their records:
- P4.4's Gate A (`docs/plans/p4.4.md`, which A7 names): `p4_4_baselines.json#/gate_a` has status PASS, 1,100 episodes
  compared and 0 mismatches.
- P8.3's gates (`docs/plans/p8.3.md`, section 5, the protocol that A27(c) names), from `p8_3_gates.json`:
  - A, provenance, and B, no terminals: passed;
  - C, the quantisation ceiling: "reported, not gated", and invalid by design, as the plan's section 9b records;
  - D, dynamics fidelity: **failed**. The median reward error is 0.0056, against a threshold of 1e-5. The plan's
    section 10c honours the gate by narrowing the claim;
  - E, determinism, and F, isolation: defined in the plan. This round did not look for E's outcome beyond the packet
    `docs/returns/P8.3.md`, which does not name it.
- The briefs' reproductions of earlier anchors before a campaign: for example BRIEF_34's, 45 of 45 cells equal to P7.0's
  (`docs/returns/P7.1.md`, section 4.1), and BRIEF_37's A9, "PASS" (its Amendment C, C1).

The list is not closed, because some of the briefs were read only in part (the limit under "The first stop" above).

**Reviewer A's remark 2.** Five registered conditions that the reviewer named. None is a gate, a stop rule or a
prediction, each for its own reason:

| place | the registration's words | the reason |
|---|---|---|
| section 4, the top tier | "If no learned policy beats MaxPressure after convergence, the top slice is MaxPressure" | a definition. It says how the ladder's top tier is named from the measured returns. Nothing passes, fails or stops on it. The ladder's own hypothesis is `H1.1` |
| section 5, the corpus linter | "The corpus linter (P2.4) enforces the split mechanically by checking draw ids in manifests, and flags duplicate episode_sha256 within a run as a residual determinism guard." | infrastructure, and not a result. The registration ties no verdict and no stop to it. It was cut, except for the two checks of DEFERRED 59 and 60: cut 15, recorded at the time ("The rest is infrastructure, not a result."). The checks of disjoint draws that the registration requires before a run have their rows: `G-A17b-probe`, `G-A18a-disjoint` and `G-A24b-disjoint` |
| section 8, the minimum of replicates | "≥ 5 training seeds and ≥ 20 held-out evaluation draws per reported cell" | a number that the design is built with, fixed before the runs. No refusal and no verdict is tied to it. Table H shows 5 seeds and 100 draws for every row of H1 to H4 and of A27's predictions that was computed |
| A8(a), the form of the calibration rule | "The calibration rule must be a declared function of the IN-DOMAIN PROBE return distribution — a quantile of it" | a limit on what the rule may be, set before P4.3 ran. It has no outcome of its own. `p4_3_rtg.json` records that no score chose a target (`/selection/att_may_select` is `false`) |
| A21(c), the prompt read | "the prompt read back on all sixteen intersections" | a check that the code set the prompt it was given. It guards a code contract, so by the definition it is not a gate. The other checks of the same sentence have their rows: the parity contract and CAP(E) (`G-P7.0-vtype`, `G-CAP-grid4x4`), the six reference cells (`G-A21c-reference`) and the halting check (`SR-A20d-halting`) |

#### The coverage map: Expectations in the registration's text, round R1.2b

Every sentence of the registration that says what something is expected, predicted or likely to be, or that a reader
could take that way, with where it stands. A sentence with several such clauses is listed by the words that matter.

**The sentences that nothing covered at the first stop.** Three of them now have a Not row. The others stand in this
entry, and where a row holds the claim they speak of, it is named:

| place | the words | where it stands now |
|---|---|---|
| section 3.4 | "Values may exceed 100 or fall below 0; that is expected and is not clipped." | **new Not row** `S3.4-unclipped` (the paper master's answer 1a) |
| A8(a), Reason | "so a sweep would find a better prompt" | **new Not row** `A8(a)-better-prompt` (answer 1b) |
| A26(b), Change | "a fixed step budget is loaded against small K in H4's predicted direction" | this entry (answer 3d). It is the reason the equal-supervision arms were added, and not a prediction of their result, so the "no direction" of the Not row `A26(b)` stands unchanged. The result: `p5_3c_context_sweep.json#/equal_supervision/contrasts`, mappo1000_k1_b1280 - mappo1000_k1_b64, att_engine mean +0.2883 s (95 % CI [0.0326, 0.5439]): the K = 1 arm trained with equal supervision (batch 1,280) did worse than the K = 1 arm at batch 64 |
| A22, Reason | "P5.1's 70× per-seed spread already points that way" | this entry, beside `E-A22`. The words hint at the opposite of the expectation that A22(d) registers (NON-TRIVIAL). The verdict was TRIVIAL, and `E-A22` is refuted |
| A17(c), Change | "a calibration protocol tested only on the subject whose prompt is inert in-domain is a null by construction" | this entry, beside the Not row `E-A17d`. It argues for two subjects instead of one, and speaks of a protocol with one subject, which was not run |
| A11, Reason | "MaxPressure's measured advantage over Random widens from 41.98 to 69.85 percent, which strengthens C1's ladder" | this entry, beside the Not row `A11-understated`. Both percentages were measured before the amendment, and its last column says so |
| A24, Reason | "the fine-tunes are not bit-reproducible on this GPU unless the measurement of (b) shows otherwise" | this entry. The measurement came out as the sentence says: "the same-seed repeat: file and weights both differ (CUDA, non-deterministic by the registered regime)" (`docs/returns/P7.3c.md`, section 20.5) |
| section 7 | "Treating a timeout as terminal causes systematic value underestimation near the end of every episode and would hand our method an unearned win over its own baselines." | this entry. It is the reason for the rule that IQL and CQL bootstrap through the episode's end. The other way was never run |
| section 8 | "seed-only CIs measure policy stochasticity and would badly understate the true variance" | this entry. It is the reason for the design over held-out draws, not a test |
| section 8 | "excluding gridlocked episodes would bias exactly the comparison C1 exists to make" | **new Not row** `S8-no-dropping`, the rule that this sentence gives the reason for |
| A12, Change, criterion (3a) | "the engine-population reconstruction and the entered-only reconstruction must be BIT-IDENTICAL" | this entry, to `G-RuleR-hz1x1` and `G-RuleR-grid4x4`: the criterion failed on the reading A12 registered and was scored again on the population reading under A13, and both readings are in those rows' sources |
| section 3.1; A4, Reason; A5, Reason | section 3.1: "It is therefore free of survivorship bias."; A4: "is already met by the metric's own definition"; A5: "stable across policies on fixed demand" | this entry. The three sentences claim facts about the metric, and A11 corrected them: "the conclusion is inverted for the first", and "the third independent refutation of A5's stated ground" |

**The sentences that a row already covered:**

| place | the words | covered by |
|---|---|---|
| section 1, H1 | "MADT performance improves monotonically with dataset normalised return"; "MADT exceeds its own behaviour policy on at least the mid-quality tiers" | `H1.1`; `H1.2` |
| section 1, H2 | "larger for MADT than for MAPPO"; "sequence models exploit diverse data better than on-policy MARL" | `H2` |
| section 1, H3; A20(e); A24(a) | section 1: "Zero-shot transfer is positive but incomplete — better than fixed-time, worse than within-backend MaxPressure — and closes substantially by k = 100."; A20: "H3's clause 1 (ρ_sumo > 0 against within-backend fixed-time) is CONFIRMATORY on this scenario"; A24: "clause 3 is tested, EXPLORATORY, under (d)" | `H3.1-hz1x1`, `H3.2-hz1x1`, `H3.3-hz1x1`, `H3.1-grid`, `H3.2-grid`, `H3.3-grid`; the other registered pairs: `H3-kn-hz`, `H3-qc-yn`, `H3-sb-sx`, `H3-cologne1`, `H3-cologne3` |
| section 1, H4; A26(d) | section 1: "Performance improves with context length K over {1, 2, 5, 10, 20} up to a plateau, so that K ∈ {1,2} is materially below the plateau."; A26: "means ATT falls with K" | `H4` |
| section 10 | "it is the expected hard case, not a surprise"; "Predicting a failure in advance and then observing it is a result" | the Not row `S10-collapse` |
| section 10 | "that mixing trajectories from multiple agents may confuse a DT, is treated as a hypothesis our per-intersection sequence design tests" | `S10-DataLight` |
| A6, Change | "BC lands within δ of the DT on the paired held-out mean" | `F-A6` |
| A11, Reason | "their advantage is understated under our definition and would widen too" | the Not row `A11-understated` |
| A17(a) | "the alternative P4.3 predicted to be poor" | the Not row `plan-level` |
| A17(d) | "calibrated ≥ naive, and the difference larger on mix50 than on mappo1000" | the Not row `E-A17d` |
| A19(b) | "DEGRADES MONOTONICALLY with k"; "fine-tuning on lower-quality target-domain demonstrations erodes a stronger transferred policy" | `E-A19b` |
| A22(d); A22.1(c) | A22: "NON-TRIVIAL"; A22: "with r varying across the five seeds in step with their ATT"; A22.1: "the expectation on record (non-trivial)" | `E-A22`; `E-A22-r-ATT` |
| A22.1(b) | "Influence at two and three hops is EXPECTED of a correct model and is REPORTED, descriptively, per hop" | the Not row `E-A22.1` |
| A24(e) | "the total effect non-decreasing across 0 → 5 → 20 → 100"; "the adaptation effect non-decreasing across 5 → 20 → 100" | `E-A24e-total`; `E-A24e-adapt` |
| A26(e); A26, Reason | "T1 is expected to reject with a small effect, and T2 and T3 are expected NOT to reject: outcome (ii)."; "are expected to be materially below K = 20 (exploratory)"; "context is unlikely to matter on expert-like data"; "it depends on the data the model is given" | `E-A26e-mappo1000`; `E-A26e-mix50` |
| A26.1(a) | "the paper's expectation is now that equality is LIKELY, with the record cited" | `E-A26.1a` |
| A27(d); A27, Reason (3) | "the DT is not open-loop: on no seed does it emit the same action sequence on two of the 100 held-out draws"; "no directional expectation for the IQL lead on random"; "makes the open-loop finding and IQL's lead on random possible artefacts" | `P-A27d-P3a`; the Not row `A27(d)-P3b` |
| A27(e) | "the predicted order is the registered order on both parent tiers"; "the tier behaves like its parents, not like mix50: every arm within 5 s of bc_top10" | `P-A27e-1`, `P-A27e-2`, `P-A27e-3`, `P-A27e-4`; `P-A27e-5s` |
| A27(f) | "on hz1x1 it must reproduce the registered CityFlow MaxPressure cells under =="; "on grid4x4 it differs on both sides and both are reported" | `G-A27f-hz1x1` |
| A27(g); A27(a) | "the new predictions of (d), (e) and (g) are scored by P5.2c's rule" | `P-A27g-mappo1000`; `P-A27g-mix50` |

**The sentences that predict no result of the study, in seven groups.** The first stop's report had the first five. The
last two were added when every sentence was listed: they hold no new item, and they keep the list complete.

*What a reviewer or a reader would say* (21). These sentences say how a reviewer or a reader would react. No
measurement of the study can hold or fail against them.

| place | the words |
|---|---|
| section 3.4 | "a raw cross-backend number would be rejected on the platform's own evidence" |
| section 4, C2 | "the single most likely rejection reason for this claim" |
| section 6 | "Offline RL is judged harshly on this and rightly so" |
| section 11 | "a documented limitation rather than a discovery a reviewer makes for us" |
| A7, Reason | "an ambiguous term we resolved silently is exactly what they look for" |
| A8(b), Reason | "a fairness objection we expect and cannot currently answer" |
| A8(b), Reason | "a referee would see it" |
| A9, Reason | "would be an error a referee finds in one search" |
| A9, Reason | "invites exactly the criticism we anticipated" |
| A10, Reason | "the kind of limitation a referee is entitled to find stated by us rather than to discover" |
| A12, Change | "A reader seeing a registered criterion replaced three days after registration is entitled to assume it was weakened." |
| A15, Reason (d) | "would be the post-hoc move a referee looks for first" |
| A18, Reason | "Every one of these was a gap a referee would find" |
| A19, Reason | "your anchor is behaviour cloning on MaxPressure, so of course it scores 1" |
| A20, Reason | "is one a referee would otherwise suspect of being chosen after the number" |
| A20, Reason | "The multi-intersection point is what removes one intersection over four demand days from the first line of a referee's report" |
| A21, Reason | "a referee reading why no naive arm, why no ρ_random on grid4x4 finds the answer registered" |
| A24, Reason | "is one a referee would otherwise suspect of being chosen after the curve" |
| A26, Reason | "Every degree of freedom a referee would suspect is fixed here" |
| A26.1, Reason | "a footnote after it would read as an excuse for whichever way the measurement went" |
| A27, Reason (6) | '"under-trained" is the next objection' |

*Time, cost and dates* (22). These sentences plan the work. They say nothing about a result. The cut order and the two
schedule rules of A27 have rows: `SR-A27a-cutorder`, `SR-A27i-hardstop` and `SR-A27i-mappo1000`.

| place | the words |
|---|---|
| section 3.3 | "this reversal costs no recollection" |
| section 8 | "makes this scale of evaluation inexpensive relative to training" |
| section 9 | "(dynamics shift, ~1 day)" |
| A6, Reason | "it costs one sentence now against being unbuyable later" |
| A7, Reason | "it costs nothing to disclose" |
| A9, Reason | "regeneration is not free" |
| A10, Reason | "it needs every simulation re-run" |
| A13, Reason | "a live campaign does not have to wait on an unresolved primacy question" |
| A18(b) | "≈ 3.3 h per seed" |
| A18(b) | "2–3 days of design before the first episode" |
| A18(d) | "≈ 20 s per run on the recorded 5.1 ms/step" |
| A20, Reason | "training one (≈ 7 GPU-hours)" |
| A21(c) | "The reduction removes ≈ 1,000 cells (≈ 2–3 h of SUMO" |
| A21(d) | "it is where the days go and not where the science does" |
| A21, Reason | "at 7.5–11 implementer days and its confirmatory core at 4–5" |
| A24(b) | "≈ 8 min per run" |
| A24(g) | "(≈ 6.8 h of GPU)" |
| A25, Reason | "the one confirmatory test that costs days rather than weeks (H4)" |
| A25, Reason | "C2's 2×2 is weeks of new tooling and training" |
| A27(a) | "points 1–7 merged by 2026-10-21" |
| A27(i) | "a pre-flight of at most one hour" |
| A27, Reason (7) | "make a no-training probe cheap" |

*True by construction or by arithmetic* (32). These sentences follow from a definition, from the code or from a sum.
No result of the study decides them.

| place | the words |
|---|---|
| section 3.4 | "random = 0, MaxPressure = 100 by construction" |
| section 3.4 | "fixed-time = 0, MaxPressure = 1." |
| section 7 | "DT/RTG is unaffected — it does not bootstrap" |
| A5, Reason | "enforces identical demand by construction" |
| A11, Reason | "the engine definition compares policies over an identical population by construction" |
| A11(d) | "Rule R does not move a single tier assignment — it moves the ATT cells reported beside them" |
| A11(d) | "its reported ATT CIs move, but there is no verdict to re-evaluate" |
| A11(d) | "its rho terms are §3.4's within-backend ATT ratio and move, its feature-overlap terms are not ATT and do not" |
| A13, Change | "the campaign's OUTPUT is independent of which definition Rule R makes primary" |
| A14(b) | "so the converter's clearance durations are inert" |
| A17(b) | "calibration and adaptation see identical trajectories and nothing else" |
| A18(a) | "in-domain Rule B returns it identically, P4.3's proven identity" |
| A18(d) | "B is 142, 36 and 7 epochs respectively" |
| A19(b) | "which scores ρ = 1 by the definition of ρ" |
| A19(c) | "pinned near ρ = 1.0 by construction" |
| A19(a) (`H3.3-hz1x1`) | "clause 3 is not tested and cannot fail: it is VOID" |
| A21(b) | "ρ itself does not depend on it" |
| A22(b) (`SR-A22b`; A22.1 corrected it) | "The hard −∞ attention bias makes this an identity, so a violation is a defect" |
| A22.1(a) | "information therefore travels three hops" |
| A24(b) | "142, 36 and 7 nominal epochs" |
| A24(b) | "at k = 100 it is exactly the zero-shot arm's prompt" |
| A24(e) | "the adaptation effect IS Δ₁₀₀" |
| A24(e) | "every fine-tuned arm is prompted above its target-domain demonstrations, as return conditioning intends" |
| A24, Reason | "closure is toward MaxPressure's level by construction of the data" |
| A26(a) | "corpus properties, identical for every K" |
| A26(b) | "supervises up to 1,280 targets at K = 20 and exactly 64 at K = 1" |
| A26(b) | "under a given seed every K trains on the identical stream of sampled windows" |
| A27(b) | "hz1x1's only asymmetry is the top-decile arms', it runs the other way" |
| A27(b) | "so no baseline is over-exposed relative to the DT" |
| A27(c) | "only the module mode changes, so the before/after difference is the dropout alone" |
| A27(e) | "repeats Q1's tautology at every proportion" |
| A27(g) | "so a raised ceiling changes nothing else in the recipe" |

*What would go wrong without a rule, or under another choice* (53). These sentences give the reason for a rule or for
a choice. They say what would go wrong otherwise, and not what the study's own arms will show.

| place | the words |
|---|---|
| section 3.1 | "Under congestion the two diverge sharply and in the flattering direction" |
| section 3.1 | "a policy that gridlocks the network lets only the lucky few finish and scores well" |
| section 3.1 | "can still be gamed by a policy that prevents vehicles from entering" |
| section 3.1 | "Under such a difference the two ATTs are averages over different populations." |
| section 3.3 | "per-intersection RTG would be double-counted" |
| section 4, C2 | "any MADT advantage is confounded between the architecture and the data distribution" |
| section 4, C3 | "k = 1 is excluded as statistically meaningless" |
| section 5 | "once the corpus is collected it can no longer be chosen innocently" |
| section 5 | "would mix two different generative processes into one confidence interval" |
| section 9 (`G-P7.0-vtype`) | "it measures a 5× speed-limit artifact and would descope C3 for an entirely wrong reason" |
| section 11, point 1 (`G-P7.0-vtype`) | "Would masquerade as a dynamics gap." |
| section 11, point 3 | "Any run recorded from an unpinned path and compared against a pinned one is a non-reproducible comparison" |
| section 11, point 4 | "the kind of detail that silently contaminates a CI" |
| section 11, point 5 | "double-counts the global signal" |
| A3, Reason | "the loose reading would have declared cf_hz1x1 converged and stopped there" |
| A4, Change | "adding a metric changes the critic's input width and the checkpoint refuses to run" |
| A5, Reason | "invalidates the effect the study exists to measure" |
| A5, Reason | "would leave prose where a mechanism had been" |
| A6, Reason | "gets made after the number is visible" |
| A6, Reason (ii) | "one branch can mislead: BC landing 0.5 ATT worse than the DT sits inside ±δ" |
| A6, Reason (i) | "are equally derivable and would give a different verdict on the same data" |
| A6, Reason | "a gate would introduce a second chosen threshold to defend" |
| A7(ii), Change | "would report a decisive result in the other direction as the absence of one" |
| A8(a), Change | "violating it would be easy and would look like method development" |
| A8(a), Reason | "P4.3 is worthless in exactly the direction that flatters us" |
| A8(a), Reason | "would be reporting a target chosen by the scoreboard" |
| A8(b), Reason | "would therefore degenerate into a DT-only budget raise in symmetric costume" |
| A9, Reason | "it would risk numbers to change a string, for no scientific gain" |
| A10, Reason | "would shift every result in every task by the same amount, and nothing built here would notice" |
| A12, Change | "Run as registered, the gate would have returned FAIL on both scenarios" |
| A12, Reason | "it could not report anything, because it could never pass" |
| A15(d) | "both A4 and B4 would fire" |
| A16(a) | "a rule true only on hangzhou would have broken silently" |
| A16(d) | "so a non-empty-list rule would say 16" |
| A16(d) | "would send SUMO phase 14 to CityFlow phase 8" |
| A17(c) | "one tested only where the prompt is load-bearing is a selection" |
| A18(d) | "refitting them on five episodes would be noise" |
| A18, Reason | "an anchor with no corpus can become whichever corpus made the curve close" |
| A18, Reason | "a fine-tune budget chosen after seeing k = 5 overfit is model selection on the test scenario" |
| A19, Reason (`E-A19b`) | "would mean writing the expectation with the few-shot numbers one campaign away" |
| A20(a) | "a data-quality contrast on this scenario would confound head count with data" |
| A21, Reason | "taken after the first grid4x4 SUMO number it would be selection" |
| A22.1(a) (`SR-A22b`) | "would have refused all five correct spatial checkpoints and reported a defect that does not exist" |
| A22.1, Reason | "it would have converted P5.2's spatial checkpoints into a reported instrument fault" |
| A23(e) | "would remove draw 1020's fixed-time anchor, so its five DT cells would drop conditionally on an anchor event" |
| A23(e) | "would change only the two collision cells, by one vehicle each" |
| A24, Reason (`H3.3-grid`) | 'would leave "substantially" to be read off the number' |
| A25, Reason | "a hypothesis dropped after its data existed would be selection" |
| A27(b) | "raising the step count changes two things at once" |
| A27(d) | "the draft's P3a would have held on the defective tier too" |
| A27(h) | "would be false once this point exists" |
| A27, Reason (4) | "the mixtures cannot test the filter" |
| A27, Reason | "a new hypothesis registered after three reviews of the results would be selection" |

*Outcome sentences with every branch written* (27). These sentences were written before the number, one for each
outcome. They choose none. The verdict stands in the row named.

| place | the words |
|---|---|
| section 4, C1 (remark 2 above) | "that sharpens RQ1 rather than weakening it" |
| section 9, P4.4 (`G-P4.4`) | "If BC on the expert slice matches MADT within CIs, that is reported as a headline finding" |
| section 10, H1 (`H1.1`, `H1.2`) | "how much data quality buys, with the stitching threshold identified" |
| section 10, H1 | "offline MADT performance is not predicted by behaviour-data quality on this platform" |
| section 10, H2 (`H2`) | "Sequence modelling degrades more gracefully under scenario shift" |
| section 10, H2 | "MADT is not more robust than a domain-randomised MARL baseline given the same data" |
| section 10, H3 (the `H3` rows; `G-S10-interface`) | "with the few-shot budget needed to close the dynamics gap quantified" |
| section 10, H3 | "C3 becomes a characterised limitation with the P7.4 control as evidence, and the paper stands on C1 + C2" |
| section 10, H4 (`H4`) | "DataLight's negative result is explained as a configuration artifact of K ∈ {1,2}" |
| section 10, H4 | "DataLight's negative finding survives a proper K sweep" |
| A22(d) (`E-A22`) | "the trained models used cross-intersection information, and the harm is attributable to it" |
| A22(d) (`E-A22`) | "adding the cross-intersection attention path destabilises training" |
| A24(d) (`H3.3-grid`) | "clause 3's registered criterion is met" |
| A24(d) (`H3.3-grid`) | "short of the registered half" |
| A24(d) (`H3.3-grid`) | "no measurable closure by k = 100" |
| A24(d) (`H3.3-grid`) | "widens the gap: fine-tuning on target-domain MaxPressure demonstrations degrades the transferred model" |
| A24(e) (the Not row `A24(e)-attribution`) | "If the from-scratch model at the same budget closes as much, the paper does not attribute clause 3's closure to transfer" |
| A26(d) (`H4`) | "Context length accounts for a difference of that size on this corpus" |
| A26(d) (`H4`) | "Context length matters measurably on this corpus; a material shortfall is not demonstrated" |
| A26(d) (`H4`) | "an improvement with context length is not detected" |
| A27(b) (the Not row `A27(b)`) | "[survives / does not survive]" |
| A27(c) (the Not row `A27(c)`) | "[no registered verdict moves / these registered verdicts move:" |
| A27(d) (`P-A27d-P3a`) | "is still open-loop on (scenario)" |
| A27(e) (the `P-A27e` rows) | "[every arm stays within 5 s of %BC / (arm) trails %BC by x s]" |
| A27(f) (`H3.1-hz1x1`, `H3.2-grid`, `H3.3-grid`) | "[still beats / no longer beats] the tuned fixed-time plan" |
| A27(g) (the `P-A27g` rows) | "[is unchanged / changes at (pair)]" |
| A27(h) (the Not row `A27(h)`) | "they [beat it on all three files / fall behind it on (file)]" |

*A condition that a gate or a stop rule checks* (37). These sentences say what must hold, or what happens if it does
not. The outcome is the status of the row named. The last four are tests of the code.

| place | the words |
|---|---|
| section 3.1 (`G-S3.1-validity`) | "is reported as invalid, not as a win, if their entered-vehicle counts differ by more than 5%" |
| section 3.3 (`SR-S3.3-latch`) | "the primary reward is switched to pressure and the switch is recorded as an amendment" |
| section 9, P4.2 (`G-P4.2`) | "ATT_MADT ≤ ATT_MaxPressure and ATT_MADT ≤ 1.05 × ATT_best_online" |
| section 9, P4.2 (`G-P4.2`) | "Being within 5% of a weak MAPPO while losing to a 1970s heuristic is not a pass." |
| section 9, P7.0 (`G-P7.0`) | "Pathological shift descopes C3 to a characterised-limitations study." |
| section 11, point 7 (`G-S11.7-licence`) | "If rights are unclear, we release the generation code and draw seeds rather than the rendered corpus." |
| A3, Change (`G-A3`) | "a second raise requires coming back" |
| A8(b) (`SR-A8b-reduction`) | "If compute forces a reduction it reduces to the two arms whose comparison is load-bearing" |
| A11(c) (the `G-RuleR` rows) | "is below 1e-4 s" |
| A11(c) (the `G-RuleR` rows) | "exactly, on every episode" |
| A11(c) (`G-A11c3`) | "differs from the engine value by exactly the att_difference" |
| A11(c), Rule L (`G-RuleL`) | "if no comparator resolves to ENGINE-EQUIVALENT, the paper makes NO external comparability claim" |
| A12, criterion (3b) (the `G-RuleR` rows) | "on every episode where never_entered > 0 the two MUST differ" |
| A12, criterion (3c) (reported, not gating) | "If it reproduces att_ours within 1e-4 s then att_ours - att_engine becomes a MEASURED decomposition" |
| A14(b) (the `G-CAP` rows) | "A, C, D and E must be exact" |
| A15(f); A20(f) (`G-CAP-grid4x4`) | "C3 is a single-intersection study over four demand days" |
| A17(b) (`G-A17b-probe`) | "every probe episode must show n_teleports = 0" |
| A17(f) (`SR-A17f-hz1x1`) | "must equal P7.2b's probe return bit-for-bit" |
| A18(d) (the Not row `A18(d)`) | "if compute forces a reduction it reduces to seed 101" |
| A19(b) (`E-A19b`) | "What refutes this expectation, stated so it can" |
| A22(c) (`E-A22`) | "The footprint is TRIVIAL iff the median of r over the five spatial seeds is below 0.10" |
| A22(b) (`SR-A22b`) | "must be exactly 0 wherever the recorded mask is False" |
| A22.1(b) (`SR-A22.1b`) | "exactly 0 for every ordered pair MORE THAN n_layer = 3 hops apart" |
| A23(f) (`SR-A23f`) | "attempt 1's 698 valid chunks must reproduce under ==" |
| A23(f) (`SR-A23f`) | "The two refused cells must record exactly (a)'s two collisions, and no other cell may record any" |
| A24(b) (`SR-A24b-grid4x4`) | "a mismatch or an event stops P7.3c before any training runs" |
| A24(d) (`H3.3-grid`) | "the criterion is MET" |
| A24, Seen (`SR-A24b-grid4x4`) | "so the corpus's returns are KNOWN before it is collected, which is exactly what A17(f)'s gate tests" |
| A24(c) (`SR-A24c-stage1`) | "Every one of the 700 must reproduce the committed artifact's record" |
| A26(e) (`E-A26e-mappo1000`, `E-A26e-mix50`) | "What refutes each: on mappo1000, T2 and T3 both rejecting after Holm; on mix50, K = 2 within δ of K = 20." |
| A26(c) (`G-A26c`) | "must equal, under ==, the committed reference rows" |
| A27(i) (`G-RuleR-hz4x4`) | "both definitions are reported and no single-definition claim is made" |
| A27(d) (`G-A27d-hz1x1`, `G-A27d-grid4x4`) | "the tier is refused unless it holds 200 distinct per-intersection action sequences" |
| A22.1(d) (a test of the code) | "the two-hop pair influenced, the three-hop pair exactly zero" |
| A27(a) (a test of the code) | "whose default reproduces the registered behaviour byte for byte, and a test proves it" |
| A27(c) (a test of the code) | "the test is shown to fail when the implementation's eval() is replaced by train()" |
| A27(d) (a test of the code) | "a registered random episode regenerated byte-identically under the default is the test" |

*A fact known before the sentence, a limit, or a remark on method* (66). These sentences report something already
measured or fixed in the design, bound what a result may say, or explain a method. None says what a later result will
be.

| place | the words |
|---|---|
| section 3.4 | "already show MaxPressure beating MAPPO@60ep" |
| section 5 | "the engine seed changes nothing observable, so N episodes of a deterministic policy are one trajectory repeated N times" |
| section 5 | "SUMO corpora are small" |
| section 8 | "comes from flow randomisation, not from policy seeds alone" |
| section 11, point 2 (amended by A14(c) and A15(g): the grid4x4 rows of H3) | "it carries C1/C2 only, never C3" |
| section 11, point 8 | "RTG on that scenario conditions on a partially unresolved state" |
| A1, Reason | "so it moves effect sizes rather than merely rescaling them" |
| A1, Reason (`G-RuleL`) | "the one comparable to DataLight / DTLight / RESCO figures" |
| A2, Reason | "strengthens rather than weakens" |
| A3, Change | "the conservative reading buys more training rather than less" |
| A4, Reason | "it is what actually exposes gridlock" |
| A5, Reason | "it is precisely what a good controller drives toward zero" |
| A6, Reason | "whatever the DT gained BC gained too, and the architecture cannot be credited" |
| A8(b), Reason | "it plateaued because its training set is 10× smaller" |
| A10, Change | "a magnitude-and-ordering check, not a value match, since the networks differ" |
| A11, Reason (the Not row `A11-understated`) | "BOTH PLAUSIBLE DIRECTIONS FAVOUR US" |
| A11, Reason | "cannot mistake one for agreement" |
| A11(a) | "it rewards a policy for preventing vehicles from entering" |
| A11(b) | "the only way to defeat it is to omit data from a table, which is visible" |
| A11(d) | "a future normalised quantity would be another" |
| A12, Reason | "The replacement serves that purpose better and more cheaply" |
| A12, Seen | "in one direction this amendment makes the gate EASIER TO PASS" |
| A12, Change | "A pure-population reading predicts zero; the residual is cadence" |
| A13, Reason | "the outcome least compatible with moving a goalpost" |
| A13, Reason | "a loosening shows up as a criterion that now passes NARROWLY" |
| A14(d) | "the pre-adaptation residual gap from CityFlow to SUMO under dynamics parity" |
| A14(c) | "appear to be LibSignal's conversion of it" |
| A14, Reason | "capable of a 27× effect" |
| A14, Reason | "CAP cannot separate the converter's gap from the engine's" |
| A15(a) | "the pair chosen here is the one that is stable under a change unrelated to any verdict" |
| A15(e) (the Not row `never-a-gate`) | "a short trip could evade it" |
| A15, Reason | "A 300 s teleport removes a stuck vehicle from one engine's metric and never from the other's, silently" |
| A15, Seen | "the threat predicting the asymmetry was recorded in the Decisions Log the same day" |
| A15, Reason | "the residue lands in ρ's denominator" |
| A16(b) | "the trained models read it and the corpus cannot move" |
| A17(e) | "this form needs an agent change before any multi-intersection zero-shot point" |
| A17(a) | "a max-based target depends on how many probe episodes were run and a mean-based one does not" |
| A17, Reason | "assumes the return scale shifts multiplicatively between backends" |
| A17, Reason | "nothing here says calibration works" |
| A18(a) | "not an upper bound on achievable SUMO performance" |
| A18(b) | "a MAPPO checkpoint's MDP differs between backends" |
| A18, Reason | "it is held constant" |
| A19(c) | "It bounds what target-domain probe data buys the architecture, and it bounds nothing else." |
| A19(c) | "is a difference in demonstration quality" |
| A19(c) (`E-A19b`) | "reported as a measurement of interference" |
| A19, Reason (`E-A19b`) | "a non-monotone dip, a plateau at the zero-shot value, or a crossing are all consistent with both endpoints" |
| A19, Reason | "a degradation observed there is not a claim about grid4x4" |
| A20(b) | "tracked b_mean within 0.01 of ρ" |
| A20, Reason | "the point says nothing about spatial mixing on SUMO" |
| A21, Reason | "carries no within-scenario evidence on prompt calibration and no random-normalised score" |
| A23(c) | "its trip is shortened by the rest of that edge" |
| A23(d) | "It conditions on an event caused by the policy" |
| A24(a) | "What that result cannot reveal is the few-shot outcome" |
| A24(c) | "evaluation cells are deterministic" |
| A24(g) | "answers the attribution question at the fine-tune's own budget, which the anchor would not" |
| A25(b) (`G-S10-interface`) | "only P7.4 could decide it" |
| A25(b) | "an interface-mismatch component has not been separated from it" |
| A26(d) | "is supported by P5.3b" |
| A26(d) | "the plateau level is K = 20's (the largest registered level)" |
| A26.1(b) (`G-A26.1b-reroll`) | "a reason that is the device and not the evaluation path" |
| A27(b) | "The confound parity does not remove" |
| A27(d) | "changes two things — the generator and the normalisation basis" |
| A27(h) | 'so the paper says "demand shift", never "lower volume"' |
| A27(i) | "it is not a new topology" |
| A27, Reason (2) | "is an implementation defect P8.3's calibration could not exclude" |
| A27, Reason (1) | "says nothing about the learners until it is matched" |

**What remains.** After these lists were written, the session listed every other sentence of sections 0–11 and of the
amendments and read the list through, long sentences by their first 250 to 330 characters. Searches for the words above,
and for should, may, could, cannot, must and favour, covered every sentence whole. What remains is definitions, rules,
measured facts, disclosures of what had been seen, and lists of files. None of it says what a result will be.

#### Round R1.2 after its merge

**The merge.** The author fast-forwarded `main` on GitHub on 2026-12-15 from `9d5969a` to `f645905`. The session
checked, read only:
- `9d5969a..f645905` holds four commits (`c043901`, `77bf57b`, `1bdcf05` and `f645905`), each with one parent and no
  trailer line;
- `main` and `task/evidence-inventory` on GitHub are both `f645905`;
- origin holds 35 tags, none of them on `f645905`.

**CI runs #616 and #617,** read by the session, read only, as it read #614 and #615:

| | #616 | #617 |
|---|---|---|
| id | `49497132224` | `49515998368` |
| commit, branch | `f645905`, `task/evidence-inventory` | `f645905`, `main` (the fast-forward's push) |
| from – to (UTC, 2026-12-15) | 08:25:05Z – 09:04:50Z | 10:12:36Z – 11:03:19Z |
| collected, each leg | 5,067 | 5,067 |
| passed / skipped / failed / errors, each leg | 4,556 / 511 / 0 / 0 | 4,556 / 511 / 0 / 0 |
| ceiling gate | "skip ceiling 511 (0 to spare)" | the same |
| English / hygiene guard | 4 against 4 / 16 against 16 | the same |
| skips | identical to #615's, by text and by test | identical to #616's |
| collected tests | #615's and 45 more: 28 in `tests/test_evidence_inventory.py`, 17 in `tests/test_outside_reader_docs.py`; none removed | identical to #616's |

- **The counts** are the ones round R1.2's record expected at its tip.
- **Both runs** were pushes and concluded success. The two suite legs and `libc-matrix` (C libraries 2.35 and 2.39)
  passed with no failed step, and the wheel gate passed on both legs.
- **The legs** of each run are identical to each other, by skip message (127 distinct texts), by skipped test and by
  collected test.
- **pytest's wall time:** #616, 1,088.38 s on ubuntu-22.04 and 825.15 s on ubuntu-24.04; #617, 1,321.88 s and
  1,049.39 s.
- **How:** from the API's metadata, both legs' artifacts and each job's raw log, by `check_616.py` (9,091 bytes, sha256
  `4818fe32…`) and `check_617.py` (8,492 bytes, `37f78ace…`), adapted from `check_614.py` and `check_615.py`. They take
  `skips.py` from beside themselves and check its sha256. Each ends with `CONDITIONS: ALL HOLD`, exit 0.
- **The negative controls.** For each script, the unaltered data passes, and seven altered copies each fail for their
  own reason (`scripts616/negctl.py`, sha256 `73702f93…`, the same file for both). The alterations: a count off by one
  in `pytest.txt`; the ceiling line; one skip message; the hygiene line; a test case outside the declared set removed;
  one of the declared tests removed; and the run's conclusion.
- **The scripts' copies** into `/home/filip/rltraffic/output/ci_runs/evidence_inventory/` are the author's action. The
  commands are in the session's report.

**The author's own check at `f645905`,** on 2026-12-15, by `REPRODUCIBILITY.md`, as the brief reports it:
- a fresh clone from GitHub, and a new virtual environment with the versions that `REPRODUCIBILITY.md` pins;
- the five sums were OK, and the five regenerated files were identical;
- the other 90 files were listed with their classes;
- `check` printed "0 problems", and the tree was clean.

**The two masters' checks before the merge,** on 2026-12-15, as the brief reports them.

The experiments master (an AI chat) checked the history, the protected paths and the tags on GitHub. It confirmed that
the existing rows are unchanged except the notes of the three hz1x1 H3 rows. Its own script resolved the 160 status
sources of the new rows. It also confirmed the counts, and ran `check` and the round's two test files (128 passed).

The paper master (an AI chat) checked the history, the declaration against `9d5969a` and the rows it had ruled on. It
also ran `check` and `tests/test_outside_reader_docs.py` at `f645905`.

**`skips.py`.** The author copied it into `/home/filip/rltraffic/output/ci_runs/evidence_inventory/` on 2026-12-15:
2,564 bytes, sha256 `1e0a66a210cf091a08a2dffcce717655b1b20c159adbefb6fcfd6d2e23c12792`, "OK". The directory then held
eleven files, which the session checked read only.

**Gate R1's rerun** of 2026-12-15 at `f645905` is under "Why" above: R1.1 passed, R1.2 failed, and this round carries
out the paper master's rulings on it.

#### This round's tests, gates and tip

**Tests and gates at each commit.** No test was added. Commit b moves the counts that `tests/test_evidence_inventory.py`
pins: the ruled statuses, check 2's second route, check 7's cited files, check 8's ways and the rows' numbers.
- **b:** `tests/test_evidence_inventory.py` and `tests/test_outside_reader_docs.py`, 128 passed;
  `tests/test_evidence_inventory_gated.py` with `output/` present, 3 passed and 1 skipped. `check` gave "0 problems".
  The English gate, 4 against 4; both guards on the commit's files, exit 0; the frozen-files guard, exit 0.
- **c:** on this commit's three files, before it was made:
  - the English gate, 4 against 4; both guards on the three files, exit 0; the frozen-files guard, exit 0;
  - `check`, "0 problems"; the plan's text at its tag is still a byte prefix of the plan, and so is the plan at
    `f645905`;
  - `tests/test_p8_4b_remeasure_result.py`, which opens this packet, with `tests/test_evidence_inventory.py` and
    `tests/test_outside_reader_docs.py`: 133 passed.

  After this list was written in, the gates, `check` and these tests ran again on the final bytes, with the same
  results.

**The CI counts expected at this round's tip.** No test is added, removed or newly gated. Expected on each leg: 5,067
collected, 4,556 passed, 511 skipped and 0 failed, with the ceiling gate printing "511 (0 to spare)".

**The checks at the tip:**
- this round's test files, and every test file that reads the inventory, its declaration, the plan, `PROJECT_PLAN` or
  this packet, with `output/` and the paper directory, and again as in CI (a shallow clone without them);
- `python -m offline.reproduce --out-root` into a new temporary directory, with `cmp` of its five files;
- `git diff --name-only f645905..` the tip. It must touch none of these: `offline/` (except
  `offline/evidence_inventory.py`), `docs/data`, `docs/inventory/register_check.json`, `REPRODUCIBILITY.md` and
  `requirements-frozen.txt`. Under the paper master's rule, this keeps R1.1 passed at `f645905`;
- the whole-tree hygiene gate, once.

They run after this commit, and the session's report to the author gives their results. The session does not run the
whole suite: CI does.

**The merge rule for this round** (the brief's): CI at the tip green; no new gated test; the author's own check at the
tip; the report to the paper master before the merge, and the author fast-forwards `main` only after the master's
answer. After the merge, two fresh Claude Code sessions run gate R1.2 again at the tip.

**Self-review for this round** (Y/N):
- Nothing under `docs/data`, `offline/`, `scripts/`, `.claude/`, `.github/`, `paper/` or `output/` changed, and
  `PREREGISTRATION.md`, `docs/inventory/register_check.json` and `REPRODUCIBILITY.md` are unchanged? Y.
- The plan's tagged text is unchanged, and its record is a new dated revision, 15.11? Y.
- No test added, and no gated test added or changed, so the ceiling stays 511? Y.
- The declaration changed only by manual edits, with the tests passing, and the inventory only by the committed
  generator? Y.
- Every existing H row, Not row, cut and register row keeps its id, status and reason, and only the five ruled notes
  changed? Y.
- No file's class changed, and the counts are the ones answer 6 gives? Y.
- `check` gives "0 problems" at every commit? Y.
- Is every gate inside the named briefs listed? N: some briefs were read only in part, and answer 3c gives those gates
  one entry.
- Anything pushed, tagged or merged by the session, or the local `main` moved? N.

**Commit trailer.** The harness instruction to end commit messages with a `Co-Authored-By` trailer appeared again in
this round. It was not followed (`CLAUDE.md` §4b), and neither commit carries one.

**AI-assistance record** (mandatory since 2026-08-12 — see `CLAUDE.md` §8)
- **Tool and version:** Claude Code (CLI), model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-06; for the addendum,
  2026-12-07; for the rulings, 2026-12-08, with no subagent. Five read-only Explore subagents ran on the same model:
  each one's own transcript records `claude-opus-5-5`.
  - On 2026-12-06, one surveyed the tests.
  - On 2026-12-07, four surveyed the baselines, the cut list and the regeneration classes of files 1–43 and 44–94.
  - For step 2, on 2026-12-08, the same model, with two read-only subagents on it (each one's output records
    `claude-opus-5-5`). One surveyed D9, and the session re-checked its findings and corrected one attribution. The
    other started on R3 and was stopped at a usage limit before it reported; nothing of it is used, and R3 was done
    in the main session. Neither wrote a file. The worktree's only untracked entries are the eleven placeholder
    dotfiles, no file under `output/` changed in the 26 hours before this commit, and the scratchpad holds only the
    session's own files.
  - For phase 1 of step 2, on 2026-12-08 (the survey behind findings F1–F3, and the stop) and on 2026-12-09 (its
    five commits), the same model, with no subagent.
  - For phase 2 of step 2, from 2026-12-09, the same model, with no subagent.
  - For the corrections of 2026-12-13, the same model, with no subagent.
  - For the last commit before the merge, 2026-12-13, the same model, with no subagent.
  - For the follow-up after the merge, 2026-12-13, the same model, with no subagent.
  - For round R1.2, 2026-12-14, the same model. In phase 1, from 18:30:47Z to 18:51:07Z, four general-purpose
    subagents ran on it, each told to work read only; each one's own transcript records `claude-opus-5-5`. They swept
    A1–A13, A14–A19, A20–A24 and A25–A27 for registered items. Their transcripts show no Write or Edit call, and
    their shell commands only read. The files written in the scratchpad while they ran are the main session's own.
    Phase 2 used no subagent.
  - For round R1.2b, 2026-12-15, the same model. Before the first stop, from 11:18:45Z to 11:24:38Z, three Explore
    subagents ran on it, each told to work read only; each one's own transcript records `claude-opus-5-5`. Two repeated
    sweep B, on sections 0–11 with A1–A13 and on A14–A27. The third listed the gates inside the documents that the
    registration names. Their transcripts show no Write or Edit call, and their shell commands only read.
- **Authorship per file:**
  - `docs/plans/evidence_inventory.md`: AI-authored. Its tables were rendered by the scratchpad scripts named in its
    section 10. The second commit's corrections are AI-authored too, made at the advisor's request, relayed by the
    author. The third commit's sections 11–14 and table F's last column are AI-authored, from the subagents' surveys,
    which the session checked as the section "Addendum commit" describes. The fourth commit's edits are AI-authored:
    the rulings written in, ruling C's reclassification, the counts and the twelve corrections. The rulings' content
    is the paper master's and the author's.
  - `docs/returns/EVIDENCE_INVENTORY.md`: AI-authored.
  - Step 2: `tests/conftest.py` and `tests/test_thread_pin.py` are AI-authored. In `docs/notes/DEFERRED.md`, row 41
    is AI-edited: a CLOSED note opens its existing Item cell, and its other text is unchanged. B's two reports are
    AI-authored, from read-only commands. The `register_check` port in the scratchpad is AI-edited from the paper
    track's script, and it is not in the repository.
  - Step 2, phase 1: the packet's section "Step 2, phase 1" and the plan's section 15 are AI-authored. The rulings
    they quote, the correction of fact (points 1–3) and the gap paragraph are the paper master's, copied verbatim.
  - Step 2, phase 1, commits 2 to 5: `offline/p8_4b_remeasure.py`, `tests/test_p8_4b_remeasure.py` and
    `tests/test_p8_4b_remeasure_declaration.py` are AI-authored. The three files under `docs/inventory/` are the
    output of the module's `declare` command, run by the session at `5db95e1` and reading `output/` only. The
    packet's sections for commits 2 to 5, the author's commands among them, are AI-authored.
  - Step 2, phase 2, item 5: `tests/test_p8_4b_remeasure_result.py` is AI-authored.
    `docs/inventory/p8_4b_remeasure_result.json` was assembled by the session's scratchpad script
    (`step2/phase2/build_result.py`) from the author's run files under `output/`, read only; its values are copied,
    and the run they record is the author's. The packet's section "Step 2, phase 2" is AI-authored.
  - Step 2, phase 2, part C: `offline/evidence_inventory.py`, `tests/test_evidence_inventory.py`,
    `tests/test_evidence_inventory_gated.py` and the plan's revision 15.2 are AI-authored.
    `docs/inventory/evidence_inventory_declaration.json` was assembled by the session's scratchpad script
    (`step2/phase2/build_declaration.py`, with `extra_blocks.py` and `decl_h.py`) from the plan's own tables and the
    survey behind them, with the rulings applied; the history file, the JSON and the Markdown are the module's output.
  - Step 2, phase 2, part D: `offline/register_check.py` is AI-edited from the paper track's `register_check.py`
    (sha256 `e42e93d4…`), whose arithmetic it keeps; its two added keys are AI-authored. `tests/test_register_check.py`,
    `check_other_sources` in `offline/evidence_inventory.py`, the five new tests in `tests/test_evidence_inventory.py`
    and the plan's revision 15.3 are AI-authored. `docs/inventory/register_check.json` is the module's output, and
    the declaration's three moved sources and gap R5's state were written by the session's builder.
  - Step 2, phase 2, part E: `offline/reproduce.py`, `tests/test_reproduce.py`, check 9's changed expectation in
    `tests/test_evidence_inventory.py` and the plan's revision 15.4 are AI-authored. The declaration's regeneration
    entries were written by the session's builder; the inventory's JSON and Markdown are the module's output.
  - Step 2, phase 2, part F: `offline/r6_output_records.py`, `tests/test_r6_output_records.py`, `check_gap_records`
    in `offline/evidence_inventory.py`, the two new tests in `tests/test_evidence_inventory.py` and the plan's
    revision 15.5 are AI-authored. `docs/inventory/r6_output_records.json` is the module's output, read from
    `output/`. Gap R6's `record` and `state` were written by the session's script (`step2/f/apply_f.py`); the
    inventory's JSON and Markdown are the module's output.
  - Step 2, phase 2, part G: `docs/patches/check_english_locale.patch` is AI-authored, an edit of
    `scripts/check_english.sh` at `9edfc33`, which the session read and did not write. Its entry in
    `docs/patches/README.md` and the plan's revision 15.6 are AI-authored.
  - Step 2, phase 2, part H: in `docs/PROJECT_PLAN.md`, the item, the version line and the Decisions-Log row are
    AI-authored, and so is the plan's revision 15.7.
  - Step 7: the one-line fix to `offline/register_check.py` (its `__main__` block in double quotes) is AI-edited.
  - Step 7: the record of the two whole-suite runs is AI-authored.
  - After the push: in `f3e0b0e`, the changes to `.github/ci/ci_baseline.json` and `tests/test_ci_gate.py` are
    AI-edited, written by the session's builder (`ceiling/build_ceiling_inv.py` in the scratchpad, adapted from P8.1's
    `build_ceiling_p81.py`); every count in them was read from runs #608, #607 and #600. `scripts/check_english.sh` at
    `288f97d` is the author's application of the AI-authored patch. The record of runs #608 and #609, and the status
    of step 2, phase 2, are AI-authored.
  - The corrections of 2026-12-13:
    - AI-authored: the R7 code in `offline/evidence_inventory.py`, the 34 new tests in
      `tests/test_evidence_inventory.py`, commit c's two changed pins and d's changed assertion (each as its ruling
      says), the plan's revision 15.8 and this packet's section "The corrections of 2026-12-13".
    - AI-edited, by manual edits: the declaration's R7 records, part F's classes and the texts of points 4, 5 and 10.
      What they record is the paper master's rulings and the packets' lines.
    - AI-edited: in `docs/notes/DEFERRED.md`, row 104's Item cell, which gains the fifth occurrence from the facts the
      brief gives; the rest of the row is unchanged.
    - The generator's output: the history file, the JSON and the Markdown.
  - Before the merge: this packet's status line of 2026-12-13, the line beside point 12's table and the section
    "Before the merge (2026-12-13)" are AI-authored. In `docs/PROJECT_PLAN.md`, the tick, the version line and the
    Decisions-Log row are AI-edited. The facts of the author's check, of his copies and of the masters' checks are
    the brief's, as the author and the masters reported them.
  - After the merge:
    - AI-authored: row 15's key in `offline/register_check.py` (its constants, `row15_arm`, `row15_interval`,
      `_row_15`, its line in `build` and the docstring's paragraphs on it); the five new tests in
      `tests/test_register_check.py`, with its changed docstring and its key-set test, renamed; this packet's status
      line of the follow-up, its section "After the merge (2026-12-13)" and the note in part D's table; the plan's
      revision 15.9; and in `docs/PROJECT_PLAN.md`, the version line, the Decisions-Log row and the item's clause.
    - AI-edited, by manual edits: in the declaration, H4's note, whose content is the paper master's point 2, and the
      `assembled` text's addition.
    - The modules' output: `docs/inventory/register_check.json`, and the inventory's JSON and Markdown.
    - The facts of the merge, of the copies of the check scripts and of the R1 correction are the brief's, as the
      author and the paper master reported them.
  - Round R1.2:
    - AI-authored:
      - commit a's changes to `offline/evidence_inventory.py`, and its 28 new tests in
        `tests/test_evidence_inventory.py`;
      - commit c's moved pins and its restructured test;
      - `tests/test_outside_reader_docs.py`;
      - the prose of `REPRODUCIBILITY.md` and `ARCHITECTURE.md` (their templates) and the one-line module
        descriptions;
      - this packet's status line of round R1.2, its section "Round R1.2 (2026-12-14)" and this round's lines in
        this record;
      - the plan's revision 15.10;
      - in `docs/PROJECT_PLAN.md`, the version line, the Decisions-Log row and the item's clause.
    - AI-edited, by manual edits, in the declaration: the 52 H rows, the 16 Not rows, cut 47, the three hz1x1 notes,
      the counts, the cited-by-none list, `rulings.source` and the `assembled` text. What they record is the paper
      master's answers and the author's reason of 2026-12-14 (cut 47's reason verbatim), and the registration's and
      the packets' own text.
    - Assembled by scratchpad scripts from the repository:
      - the two tables of `REPRODUCIBILITY.md` and the writer table of `ARCHITECTURE.md`, by the scripts named in the
        section "Round R1.2 (2026-12-14)", which reproduce both documents byte for byte;
      - this packet's table of the applied rows.
    - The generator's output: the inventory's JSON and Markdown.
  - Round R1.2b:
    - AI-authored:
      - commit b's moved pins in `tests/test_evidence_inventory.py`;
      - this packet's status line of round R1.2b, its section "Round R1.2b (2026-12-15)", the pointer and the two dated
        marks in round R1.2's coverage map, and this round's lines in this record;
      - the plan's revision 15.11;
      - in `docs/PROJECT_PLAN.md`, the version line, the Decisions-Log row and the item's clause.
    - AI-edited, by manual edits, in the declaration: the 7 H rows, the 4 Not rows, the five notes, the counts,
      `rulings.source` and the `assembled` text. What they record is the paper master's rulings and answers of
      2026-12-15, and the registration's and the packets' own text.
    - Assembled by a scratchpad script: this packet's table of the applied H rows, from the committed inventory, and the
      tables of the coverage map's two new parts, from entries written by hand.
    - The generator's output: the inventory's JSON and Markdown.
- **Human verification performed:** none recorded. The author pushed `7465012`, an action and not a check. The
  experiments master (an AI chat), the brief's "advisor", reviewed `7465012` and found two wrong numbers, which the
  author relayed and the second commit corrects. The paper master (an AI chat) read the plan on GitHub. The session
  cross-checked its own counts:
  - seeds by two routes;
  - the commit counts reconciled with the advisor's survey;
  - the citation-rule error in the first closure computation found and corrected.

  The session ran the two gates; their output is above. There was no mutation testing, because there is no code.

  For the addendum the session checked:
  - the quotes of sections 11 and 12, 39 of their facts and the configuration files' commits, by `quote_checks.py`;
  - five R1.1 cells, by runs into the scratchpad;
  - the English gate's locale, by a probe.

  For the fourth commit the session checked, by scripts, table H's counts, the classes, the cut list's counts, every
  quotation in the plan, and the twenty gated rebuilds' records. No human verification of the addendum's or the
  fourth commit's content is recorded. The rulings of 2026-12-08 come from the paper master's (an AI chat) reading of
  the plan at `3285c43` on GitHub, relayed by the author.
- **Who made the research decisions:**
  - None was made in this step.
  - Scope, deliverables and the four statuses come from the paper master's brief of 2026-12-06.
  - Every draft status is copied from a registered verdict or an amendment (`PREREGISTRATION.md` at `d5a489d`, sha256
    `5381dd9c…`).
  - Every case that fits none of the four statuses is a question to the master.
  - The proof/support split and the gap codes were proposals; rulings C and D decided them on 2026-12-08.
  - The addendum's scope comes from the paper master's addendum of 2026-12-06. Where the DEFERRED 41 fix goes is the
    author's decision of 2026-12-06. Every option in sections 11–14 was a proposal; Q14–Q17 and D10–D15 were
    ruled on 2026-12-08.
  - The fourth commit: rulings A–E and H's R1.2 are the paper master's, and F, G, I and H's R1.1 are the author's
    decisions, all of 2026-12-08, relayed in the brief of that date. The fifth status, `inconclusive`, is the
    master's (A1). The session made no decision. Its readings are marked in the plan as its own, for the master to
    correct: ruling C's five elements and the class order (B1–B3), and G read as Q15's option (a).
  - Step 2: the scope and the order A to H are the paper master's brief of 2026-12-08, with the master's six
    additions. Where the fix goes and `setdefault` are the author's decisions (2026-12-06; ruling I, D14). The stop
    after B is the brief's own rule. The session made no decision. B's readings and options, and D9's reading of the
    flag, are proposals for the author and the master.
  - Step 2, phase 1: rulings R3 and D9 are the paper master's (2026-12-08). The re-roll of the rest of the campaign
    in place of a sample, its scope of 20,300 cells, the R3 field's reading (i), the five commits (k1) and
    `output/p5_2b/rederivation` left out are the master's rulings of 2026-12-09. The session made no decision.
    Findings F1–F3 are its own, and it stopped on 2026-12-08 under the brief's rule ("On any surprise: stop and
    report").
  - Step 2, phase 1, commits 2 to 5: what the module does is the brief of 2026-12-09, item 3 (a)–(g); the list's
    scope is the master's decision 2 of 2026-12-09; the five commits are (k1). The session's additions beyond the
    brief (section "Phase 1, commits 2 to 4", "Beyond the brief") are implementation choices, each with its reason.
    None changes what is re-rolled, what is compared or which field may differ. The session made no research
    decision.
  - Step 2, phase 2: what the run settles (task 1.4 done at zero differences, D9's extra check passed, the classes)
    is the paper master's rulings of 2026-12-08 and 2026-12-09 as the brief of 2026-12-09, phase 2, applies them. The
    record's form and its tests are the session's implementation of the brief's item 5. The session made no research
    decision.
  - Step 2, phase 2, part C: every class, status, cut reason and R3 answer is the paper master's rulings (A–I of
    2026-12-08, R3 and D9, the additions of 2026-12-08 and the decisions of 2026-12-09) or the author's decisions
    (F, G, I and R1.1), as the briefs quote them. The routes of the R3 field are the session's traces, under decision
    3's reading (i). The readings listed in the plan's revision 15.2 are the session's, for the master to correct. Q-C1
    is open. The session made no research decision.
  - Step 2, phase 2, part D: the port, its place and its byte-for-byte test, and the two problems added, are ruling D
    (R5 (a) and (a'), 2026-12-08), with the paper master's consent, as the brief of 2026-12-09 restates it. The
    `paths` field and the check that holds it are the session's implementation. The session made no research decision.
  - Step 2, phase 2, part E: the command, the files it regenerates and its test are ruling H (R1.1 (d), with (a) and
    (e) built), as the brief of 2026-12-09 restates it. The move of three files from Y-cmd to Y-CI applies the plan's
    own definition of the classes (section 13.2), and revision 15.4 records it for the master to check. The session
    made no research decision.
  - Step 2, phase 2, part F: what goes into the record is ruling D (R6 (a), 2026-12-08), as the brief of 2026-12-09
    restates it. The tally of the 2,500 cells, the `record` field and the check that holds it are the session's
    implementation. Keeping the classes follows part C's packet and the classes the brief states; revision 15.5
    sets out the difference from section 2.2 for the master. The session made no research decision.
  - Step 2, phase 2, part G: the patch is the author's decision D15 (ruling I, 2026-12-08), as the brief of
    2026-12-09 restates it. Exit 2 for a failed grep is the session's reading of "exits with an error"; revision
    15.6 records it. The session made no research decision.
  - Step 2, phase 2, part H: the item is ruling I, D8 (2026-12-08), in the form the plan's section 8 proposed. The
    branch-only version line follows the file's own precedent (`8764eb1`). The session made no research decision.
  - After the push: the ceiling commit and this docs commit, with their conditions, are the instructions of
    2026-12-12. The new ceiling is the count run #608 observed, as the baseline's `re_measure_required_at` requires.
    The sentence added to the `paper_register` entry is the session's, for the master to keep or strike. The session
    made no research decision.
  - The corrections of 2026-12-13: every ruling is the paper master's, points 3–14 of 2026-12-13 as the brief quotes
    them, and so is the merge rule. The ten R7 answers are the session's readings of the packets and records under
    point 8's rule. Three of them rest on less than a printed command and say so, for the master to check. The
    session made no research decision.
  - Before the merge: the merge rule and the acceptance of the three R7 readings are the paper master's
    (2026-12-13), and what this commit records is the brief of 2026-12-13. The tick, the version and the row follow
    `CLAUDE.md` section 6 and the plan's section 15.7. The session made no research decision.
  - After the merge: the key, its inputs, its method and pairing, G held fixed, both seeds, its label and its stop
    condition are the paper master's point 1 of 2026-12-13, and H4's note is its point 2. The R1 correction and the
    merge rule are the paper master's, of the same day, as the brief quotes them. The session's choices, for the master
    to check: "a recomputed G" read as G recomputed in each replicate; the key's place, last in the file; the unchanged
    format version; and the `assembled` text naming H4's note. The session made no research decision.
  - Round R1.2:
    - The scope, the four parts, the after-the-fact rule and the status reading for gates and stop rules are the
      paper master's brief, accepted on 2026-12-14 with its four choices.
    - Every status, cut and Not row of the round comes from the paper master's answers of 2026-12-14 (Q-A1 to
      Q-code) or the author's reason for cut 47, as the go-ahead quotes them.
    - The session's own choices, for the master to check:
      - phase 1's readings, where the answers kept them: the parts, the ids, the registration places, the pointers
        each status rests on, and the wording of each reason and note;
      - the id `S8-no-optional-stopping`;
      - the restructured test of commit c;
      - what `REPRODUCIBILITY.md` and `ARCHITECTURE.md` say beyond the brief's list: the order of the steps, the
        `mktemp -d` output and the module descriptions;
      - the clause added to the task's item in `PROJECT_PLAN`.
    - The session made no research decision.
  - Round R1.2b:
    - The scope, points 1 to 3, the two sweeps and the definition of a gate are the paper master's rulings of
      2026-12-15, as the brief quotes them.
    - Every new row's status, the two Not rows for reviewer C's sentences, the narrow reading, and what goes to the
      coverage map and to task 1.6 come from the paper master's answers of 2026-12-15. So do the ruling on
      `LOGIC_M2.md` and the stop rule for audits.
    - The session's own choices, for the master to check:
      - the ids, the pointers and quotations each status rests on, and the wording of each reason and note;
      - the count at 20,000 steps in `G-A26a-raise`, computed from the artifact's window means;
      - `S8-no-dropping`'s list, which names interruptions and hangs as well as refusals;
      - in the coverage map: which group each sentence is in, the last two of the seven groups, and the entry for
        A17(d)'s permission to reduce the arms, which the first stop's report did not list.
    - The session made no research decision.
- **Human verification performed in step 2:** none recorded. The experiments master (an AI chat) checked the branch's
  state on GitHub on 2026-12-08, and the paper master (an AI chat) accepted part A and both reports of part B that
  day, with one correction of fact to B.1. The session ran A's tests red and green, both mutations and the gates, and
  re-checked the D9 subagent's load-bearing claims. It also checked:
  - every P8.4b cell, for its reproduction fields;
  - the 33,700 committed `p9_1_*` records, against the cells under `==`;
  - the 500 K = 20 rows, against their cells' sha256 and values.
- **Human verification performed in step 2, phase 1:** none recorded. The paper master (an AI chat) accepted F1–F3 on
  2026-12-09; its own check of them is not recorded here. The session checked the correction's points 1–3
  against the repository, and re-checked every fact of F1–F3 and of the directory survey with read-only commands on
  2026-12-09 before this commit.
- **Human verification performed in step 2, phase 1, commits 2 to 5:** none recorded. The experiments master (an AI
  chat) checked the five commits on GitHub on 2026-12-09, and the author pushed them (`413f376`). The session ran, on
  2026-12-09:
  - the 46 tests red against the skeleton (46 failed, every one on `NotImplementedError`) and green against the module
    (46 passed);
  - 36 mutations of the module, all killed, and 3 of the committed declaration's copies, each caught by 2 of the
    declaration test's 4 tests;
  - the 50 new tests with `cityflow`, `moss` and `libsumo` unimportable, as in CI: 50 passed;
  - the dry runs on real data and the run's preflight at `8cf7af6`, all read only;
  - the gates at every commit.
- **Human verification performed in step 2, phase 2:** on 2026-12-09, from his own terminal and outside the sandbox,
  the author checked his run with `status`, `compare` and `compare-audit`, by the packet's commands, and reported
  their output (section "Step 2, phase 2"). The run itself was his action: the re-roll of the 20,300 listed cells at
  `8cf7af6` and the demand-shift audit at `bdf07ac5`. The session re-ran `compare` and `compare-audit` read only,
  and both wrote files byte-identical to the author's. It ran the new tests with `output/` present (5 passed) and
  as in CI (1 passed, 4 skipped), and a mutation check of the record (each of 5 mutations caught).
- **Human verification performed in step 2, phase 2, part C:** none recorded. The session ran the tests red and
  green, 26 mutations of the module (all killed), the CI emulation in a shallow clone, and the gates.
- **Human verification performed in step 2, phase 2, part D:** none recorded. The session compared the 37 keys with
  the paper track's file, ran the tests red and green, 25 mutations (24 killed, the survivor shown equivalent on the
  committed inputs), the CI emulation in a shallow clone, and the gates.
- **Human verification performed in step 2, phase 2, part E:** none recorded. The session ran the tests red and
  green and 13 mutations (all killed). It ran the command in this worktree and in a fresh shallow clone, each followed
  by a clean `git diff --exit-code`, then the CI emulation and the gates.
- **Human verification performed in step 2, phase 2, part F:** none recorded. The session ran the tests red and
  green, 26 mutations (all killed), the CI emulation in a shallow clone, and the gates.
- **Human verification performed in step 2, phase 2, part G:** none recorded. The author's application of the patch
  (`288f97d`) is an action, recorded under "after the push". The session ran the seven cases on a scratch copy of
  the guard, `git apply --check`, and the gates.
- **Human verification performed in step 2, phase 2, part H:** none recorded. The session ran the gates, and the
  generator's `check` ("0 problems") on the edited `PROJECT_PLAN.md`.
- **Human verification performed in step 7:** none recorded. The session ran the whole suite at `df11d6c`, found
  the failure, and ran the failing test red and green and the module's tests. At `53160b2` it ran the whole suite
  twice, diagnosed and stopped the stalled attempt, ran the three tmux tests outside the sandbox, and emulated CI on
  this task's nine test files.
- **Human verification performed after the push:** the author ran the patched guard under `LC_ALL=C` and saw the
  baseline's four findings and `exit=1`, as the instructions of 2026-12-12 report. His actions, which are not checks:
  he applied the D15 patch with the README's command (`288f97d`), and he pushed `7a012e8`, then `288f97d` and
  `f3e0b0e`, then `250c110`. The experiments master (an AI chat) checked the nine commits of phase 2 on GitHub: files
  as reported, no trailers, `main` unchanged, nothing under `docs/data`, `scripts/` or `.github/` changed. It also ran
  `git apply --check` on the D15 patch at `7a012e8`. In another environment it regenerated `register_check`, the
  final statistic (with torch stubbed) and the two alignment tables byte-identically, ran `check` ("0 problems"), and
  ran five of the new test files without `output/` (66 passed, 6 skipped). The session checked `288f97d` against the
  patch by two routes, read runs #608 and #609 with their artifacts and logs, ran the builder with its two refusal
  controls and its proof, and ran the gates.
- **Human verification performed in the corrections of 2026-12-13:** none recorded. The paper master (an AI chat)
  accepted step 2 on 2026-12-13 and ruled on its open points. The author's own check before the merge is recorded
  when he has made it: a fresh clone at the pushed tip, `offline.reproduce --out-root` into a new directory, `cmp` of
  the five files, and `check`. The session read run #610 at `250c110`: green on both legs, with #609's counts and
  skips. For commits a to d it ran:
  - the tests red and green;
  - 35 + 9 mutations of the R7 code and 4 + 5 of the declaration, all killed;
  - the separate check of the 88 citations;
  - the gates at every commit.

  The checks at the tip follow this commit.
- **Human verification performed before the merge:** the author's own check at `ced9e17`, on 2026-12-13, from his
  own terminal and outside the sandbox. In a fresh clone of the pushed tip, `python -m offline.reproduce --out-root`
  regenerated the five summary files, each identical under `cmp` to the committed one; `python -m
  offline.evidence_inventory check` printed "0 problems"; and `git status --porcelain` printed nothing. He ran it
  twice: the first run, at 15:56, kept no output, and the second, in new directories, is the record (section "Before
  the merge (2026-12-13)"). He also checked his copies of point 12 with `sha256sum -c`, which printed "OK" for each of
  the five. Making the copies, at 15:54, was his action and not a check, and so was his push of `ced9e17`. The paper
  master (an AI chat) checked at `ced9e17` the declaration's r7 records, the lines they cite and `main`'s
  first-parent history, and accepted the three flagged R7 readings on 2026-12-13. The experiments master (an AI chat)
  checked commits a to d on GitHub, and in another environment ran `check` ("0 problems") and
  `tests/test_evidence_inventory.py` (83 passed). The session read run #611 at `ced9e17` with five negative
  controls, compared the author's five printed sha256 prefixes with the committed files, checked the copies read
  only, and ran this commit's tests and gates.
- **Human verification performed after the merge:** the author's `sha256sum -c` of his copy of `check_613.py`,
  which printed "OK", as the brief of 2026-12-13 reports it. His fast-forward of `main` and the copy itself are
  actions, not checks. The author's own check at the new tip is recorded when he has made it. The paper master (an AI
  chat) accepted the merge on 2026-12-13 and set this follow-up. The session read runs #612 and #613 with their
  artifacts and logs (five and six altered copies, each caught), and checked read only the merge's range, origin's
  refs and tags, and the copies of the check scripts. For commits a to c it ran:
  - the tests red and green;
  - the scratch computation and a second numpy route for row 15's interval;
  - 20 mutations of the key, all killed against both the committed and the regenerated output;
  - the rebuilt inventory's comparison, leaf by leaf, with the committed one;
  - `check` and the gates at every commit.
- **Human verification performed after the merge, completed on 2026-12-14:** the author's own check at `9d5969a`,
  from his own terminal and outside the sandbox:
  - in a fresh clone of the pushed tip, with `offline` imported from the clone, the five sums were OK;
  - `python -m offline.reproduce --out-root` regenerated the five files, each identical under `cmp`;
  - `check` printed "0 problems", and `git status` printed nothing.

  He also checked his copies of `check_614.py` and `check_615.py` with `sha256sum -c`, which printed "OK" for both.
  Making the copies and fast-forwarding `main` to `9d5969a` were his actions, not checks. The section "Round R1.2
  (2026-12-14)" records all of this as he reported it. The experiments master (an AI chat) checked the fast-forward.
- **Human verification performed in round R1.2:** none recorded yet. The author's own check at this round's tip, which
  follows `REPRODUCIBILITY.md` step by step in a new virtual environment, is recorded when he has made it. The paper
  master (an AI chat) accepted the brief and answered phase 1's sixteen questions on 2026-12-14. The session ran:
  - the red and green runs of commits a and d;
  - the second routes behind every moved pin;
  - the field-by-field comparison of the rebuilt inventory with `9d5969a`'s;
  - `check` and the gates at every commit;
  - `REPRODUCIBILITY.md`'s procedure in a new virtual environment;
  - the reassembly of both documents;
  - the reads of runs #614 and #615, with seven altered copies each.
- **Human verification performed after round R1.2's merge (2026-12-15):** the author's own check at `f645905`, by
  `REPRODUCIBILITY.md`, in a fresh clone from GitHub and a new virtual environment:
  - the five sums were OK, and the five regenerated files were identical;
  - the other 90 files were listed with their classes;
  - `check` printed "0 problems", and the tree was clean.

  The author also checked the copy of `skips.py` by its sha256, "OK". Making the copy and fast-forwarding `main` to
  `f645905` were the author's actions, not checks. The experiments master and the paper master (AI chats) checked the
  round before the merge. Three reviewer sessions ran gate R1 at `f645905`. The section "Round R1.2b (2026-12-15)"
  records all of this as the brief reports it.
- **Human verification performed in round R1.2b:** none recorded yet. The author's own check at this round's tip, which
  follows `REPRODUCIBILITY.md` step by step in a new virtual environment, is recorded when the author has made it. The
  paper master (an AI chat) answered the first stop's six questions on 2026-12-15. The session ran:
  - the two sweeps, and its own check of what the subagents found;
  - the status that each new row's record gives, read from the record;
  - the second routes behind every moved pin, and the field-by-field comparison of the rebuilt inventory with
    `f645905`'s;
  - the check of every quotation in the coverage map's two new parts against the registration, with two negative
    controls;
  - `check` and the gates at every commit;
  - the reads of runs #616 and #617, with seven altered copies each.
- **Commit trailer:** a harness instruction to end commit messages with a `Co-Authored-By` trailer appeared in this
  session. It was not followed: `CLAUDE.md` §4b, as amended on 2026-09-28, says no trailer, ever.
