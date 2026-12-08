# RETURN PACKET — EVIDENCE_INVENTORY (the paper master's tasks 1.1, 1.3, 1.4 and 1.5, and the gate of module 1; step 1: the plan only)
**Date:** 2026-12-06; the addendum 2026-12-07; the rulings 2026-12-08 · **Mode:** Claude Code · **Contracts:** v1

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

**AI-assistance record** (mandatory since 2026-08-12 — see `CLAUDE.md` §8)
- **Tool and version:** Claude Code (CLI), model Claude Opus 5.5 (`claude-opus-5-5`), 2026-12-06; for the addendum,
  2026-12-07; for the rulings, 2026-12-08, with no subagent. Five read-only Explore subagents ran on the same model:
  each one's own transcript records `claude-opus-5-5`.
  - On 2026-12-06, one surveyed the tests.
  - On 2026-12-07, four surveyed the baselines, the cut list and the regeneration classes of files 1–43 and 44–94.
- **Authorship per file:**
  - `docs/plans/evidence_inventory.md`: AI-authored. Its tables were rendered by the scratchpad scripts named in its
    section 10. The second commit's corrections are AI-authored too, made at the advisor's request, relayed by the
    author. The third commit's sections 11–14 and table F's last column are AI-authored, from the subagents' surveys,
    which the session checked as the section "Addendum commit" describes. The fourth commit's edits are AI-authored:
    the rulings written in, ruling C's reclassification, the counts and the twelve corrections. The rulings' content
    is the paper master's and the author's.
  - `docs/returns/EVIDENCE_INVENTORY.md`: AI-authored.
- **Human verification performed:** none recorded yet. The author pushed `7465012`, and the paper master reads the plan
  on GitHub. The advisor's review of `7465012`, relayed by the author, found two wrong numbers; the second commit
  corrects them. The session cross-checked its own counts:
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
  fourth commit's content is recorded. The rulings of 2026-12-08 come from the paper master's reading of the plan at
  `3285c43` on GitHub, relayed by the author.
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
- **Commit trailer:** a harness instruction to end commit messages with a `Co-Authored-By` trailer appeared in this
  session. It was not followed: `CLAUDE.md` §4b, as amended on 2026-09-28, says no trailer, ever.
