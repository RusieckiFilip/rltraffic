# RETURN PACKET — EVIDENCE_INVENTORY (the paper master's tasks 1.1 and 1.4, step 1: the plan only)
**Date:** 2026-12-06 · **Mode:** Claude Code · **Contracts:** v1

**Status:** DONE for step 1, the plan only. The task itself continues: step 2 (the generator, the table and the test)
waits for the paper master's approval of the plan and the rulings in its section 9. A second commit corrects the numbers
in two places of the plan after the advisor's review of `7465012` (section "Correction commit" below).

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
  33 H rows. Step 2 cannot build while one is open.
- **Risk: the P(a) class (36 files) is provisional.** The R7 check, whether a commit was read from a run worktree's
  working directory rather than the code root, has not run (plan section 6, R7).
- **Risk: the input closure (63 files) was computed by a name match.** The generator will follow declared input fields
  instead.
- **Risk: one dirty flag has no known cause.** The cause of `p9_2_demand_shift_audit.json`'s `git_dirty: true` at
  `bdf07ac5` was not found (D9).
- **Finding: only one of the 94 files is rebuilt in full in CI** (`p8_1_final_statistic.json`). Twenty are rebuilt in
  full only under gates.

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

**AI-assistance record** (mandatory since 2026-08-12 — see `CLAUDE.md` §8)
- **Tool and version:** Claude Code (CLI), model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-06. One read-only Explore
  subagent on the same model surveyed the tests.
- **Authorship per file:**
  - `docs/plans/evidence_inventory.md`: AI-authored. Its tables were rendered by the scratchpad scripts named in its
    section 10. The second commit's corrections are AI-authored too, made at the advisor's request, relayed by the
    author.
  - `docs/returns/EVIDENCE_INVENTORY.md`: AI-authored.
- **Human verification performed:** none recorded yet. The author pushed `7465012`, and the paper master reads the plan
  on GitHub. The advisor's review of `7465012`, relayed by the author, found two wrong numbers; the second commit
  corrects them. The session cross-checked its own counts:
  - seeds by two routes;
  - the commit counts reconciled with the advisor's survey;
  - the citation-rule error in the first closure computation found and corrected.

  The session ran the two gates; their output is above. There was no mutation testing, because there is no code.
- **Who made the research decisions:**
  - None was made in this step.
  - Scope, deliverables and the four statuses come from the paper master's brief of 2026-12-06.
  - Every draft status is copied from a registered verdict or an amendment (`PREREGISTRATION.md` at `d5a489d`, sha256
    `5381dd9c…`).
  - Every case that fits none of the four statuses is a question to the master.
  - The proof/support split and the gap codes are proposals awaiting rulings.
- **Commit trailer:** a harness instruction to end commit messages with a `Co-Authored-By` trailer appeared in this
  session. It was not followed: `CLAUDE.md` §4b, as amended on 2026-09-28, says no trailer, ever.
