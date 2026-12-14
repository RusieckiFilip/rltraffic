# The evidence inventory

Format `evidence-inventory/1.0`. Rendered by `python -m offline.evidence_inventory build` from `docs/inventory/evidence_inventory.json` alone; do not edit by hand. The plan is `docs/plans/evidence_inventory.md` at the tag `evidence-inventory-plan` (a7bf4fbf15d9) with its dated revisions.

Rows are keyed by stable ids: H rows by id, results by the register's row id, files by path, cuts by the plan's row number. No row is keyed by a line or by its position. Commit pointers use * for every list index.

## Pinned inputs

| input | path or version | sha256 |
|---|---|---|
| declaration | docs/inventory/evidence_inventory_declaration.json | 1b64a9f2105307c7d57749dfce57dc0f2a7311cd85c900643f79c0378e13c103 |
| history | docs/inventory/evidence_inventory_history.json | 2354909b53d0db9acc97f9c4d6e7e7b377d669ffc873222fe44b18d509938427 |
| registration | PREREGISTRATION.md | 5381dd9c732159c0b588f3d2982d2339862e6f81924e10c05224f646d64a8518 |
| claims register (`LOGIC_M2.md`, read through `RLTRAFFIC_PAPER_DIR`) | 2.21 | 2aa3ef49cff1d7ee777e8ec8d1e9ca11fefa9be8a11c53b53c1f02ed7126c68c |

## Counts

| what | count |
|---|---|
| files under docs/data, by class (task 1.4) | P(d) 1, P(g) 7, P(a) 36, P(a+b) 1, S 33, N 16 |
| H rows, by status (task 1.1) | confirmed 13, refuted 5, inconclusive 6, withdrawn 1, not computed 5 |
| Not rows | 8 |
| register rows (results) | 31; in the repository: 7 |
| rests on creation-clock values of the P8.4b cells | files 11, register rows 17 |
| R7, file by file (the paper master's point 8, 2026-12-13) | candidates 39; checked 10; not checked (class S or N) 29; from another worktree 4 |
| baselines (task 1.3) | 9 |
| cut list (task 1.5), by reason | recorded at the time 34, recorded after the fact (2026-12-08) 10, recorded after the fact (2026-12-14) 0, nothing was owed 1, open, not a cut 1 |

## Table H: hypotheses, predictions, expectations, gates and stop rules (30)

| id | hypothesis | registered in | standing | status | reason | note | files | register rows | status record | cuts |
|---|---|---|---|---|---|---|---|---|---|---|
| E-A19b | - | A19(b): rho degrades monotonically with k on hz1x1 | expectation, exploratory | **not computed** | A24(h): the hz1x1 few-shot curve was not run; no artifact exists. | - | - | - | - | - |
| E-A22 | - | A22(d): the expectation on record is NON-TRIVIAL | expectation | **refuted** | The verdict TRIVIAL against A22(d)'s expectation. | - | p5_2_spatial_footprint.json | 16 | - | - |
| E-A24e-adapt | - | A24(e): the adaptation effect is non-decreasing across 5, 20, 100 | expectation with a refutation-only rule | **inconclusive** | The registered rule can only refute, and it did not refute (ruling A7, 2026-12-08). | - | p7_3c_grid4x4.json | 15 | - | - |
| E-A24e-total | - | A24(e): the total effect is non-decreasing across 0, 5, 20, 100 | expectation, exploratory | **refuted** | The step total 0->5 is refuted. | - | p7_3c_grid4x4.json | 15 | - | - |
| E-A26.1a | - | A26.1(a): equality of the sweep's K = 20 arm with P4's checkpoints is likely | expectation | **confirmed** | 5 of 5 seeds equal, both subjects. | - | p5_3c_train.json | - | - | - |
| E-A26e-mappo1000 | - | A26(e): outcome (ii) expected; refuted iff T2 and T3 both reject | expectation with a refutation-only rule | **inconclusive** | The registered rule can only refute, and it did not refute (ruling A7, 2026-12-08). | Observed outcome (iii); (ii) was expected (ruling A7). | p5_3c_context_sweep.json | 8 | - | - |
| E-A26e-mix50 | - | A26(e): K in {1, 2} materially below K = 20 | expectation, exploratory | **refuted** | Refuted under A26(e)'s rule. | - | p5_3c_context_sweep.json | 8 | - | - |
| F-A6 | - | A6, the forecast that BC lands within delta of the DT on the paired held-out mean | forecast | **confirmed** | The registered forecast held. | - | p4_4_baselines.json | 2 | - | - |
| G-A26c | - | A26(c): the reference gate (the K = 20 rows equal under ==) | gate | **confirmed** | 500 compared, 0 differing. | - | p5_3c_context_sweep.json, p4_k20_att_engine_rows.json | 8 | - | - |
| G-P4.2 | - | section 9, the P4.2 gate | gate | **confirmed** | A7(i): the gate passes under both readings of ATT_best_online; beside, p8_4b_rederivation.json's V1 is PASS under both definitions. | - | p4_gate.json, p8_4b_rederivation.json | 13 | - | - |
| G-P4.4 | - | section 9, the P4.4 gate; A6's decision rule | gate | **confirmed** | A6's decision rule: "matches"; beside, p8_4b_rederivation.json's V2 is within_delta under both definitions. | - | p4_4_baselines.json, p8_4b_rederivation.json | 2 | - | - |
| G-P7.0 | - | section 9, the P7.0 gate | gate (it stays in table H, A5) | **inconclusive** | The gate returned branch C, "unclear", with criteria A2 and A4 not met (ruling A5, 2026-12-08: a gate that returns an unclear result is inconclusive). | - | p7_0_gate.json | - | - | - |
| H1.1 | H1 | section 1, H1, first clause; section 2: Spearman per headline scenario | confirmatory | **not computed** | No artifact under docs/data carries the registered test (rule 2 of the plan's section 4.1). The only Spearman under docs/data is a different statistic: a selection diagnostic in p4_6_grid.json and p4_6_selection_diagnostics.json. A25(e) lists H1 among the families that are tested; it is read as the list of the families whose specification stands, with no new amendment (Q12 (a); A9, 2026-12-08). The cut list records the test as cut, with the author's reason recorded after the fact (cut 9). | - | - | 26 | - | - |
| H1.2 | H1 | section 1, H1, second clause ('stitching') | no registered test | **not computed** | No registered test (ruling A2, 2026-12-08). Described in register rows 5 and 31, descriptively only. | - | p9_1_exposure_parity.json, p9_1_random_fresh.json, p9_1_iql_targets.json, p9_3_hz4x4.json | 5, 31 | - | - |
| H2 | H2 | section 1, H2; section 2 (the 2x2 interaction) | confirmatory, withdrawn | **withdrawn** | A25(a): "H2 is WITHDRAWN FROM THIS PAPER'S CONFIRMATORY SET"; its rows are retained as the specification of the test that was not run. R1.2 accepts the row through this reason (ruling H, 2026-12-08). | - | - | 29 | - | - |
| H3.1-grid | H3 | section 1, H3, clause 1; A20(e) | confirmatory on this scenario | **confirmed** | A20(e) makes clause 1 confirmatory on grid4x4; A24 restates it. | - | p7_3d_grid4x4.json | 10 | - | - |
| H3.1-hz1x1 | H3 | section 1, H3, clause 1; section 2, per paired scenario | confirmatory | **confirmed** | A19(a): clause 1 HOLDS. | - | p7_3a_zero_shot.json (beside: p9_2_sumo_anchors.json) | 9 | - | - |
| H3.2-grid | H3 | section 1, H3, clause 2, on grid4x4 | reported as the inequality it is (A20(e)); not scored | **not computed** | A20(e): "clause 2 is reported as the inequality it is"; the artifact records it as not scored (p7_3d_grid4x4.json, /h3/clauses/2/status). Ruling A3, 2026-12-08; A20(e)'s words and the artifact's "not scored" each carry their own source (the master's addition 4). | A24 says the inequality holds; beside it (A27(f)), p9_2_sumo_anchors.json /h3_summary/cityflow_grid4x4 is HELD under the registered and mpperlink pairs and FAILED under both mp1to1 pairs. | p7_3d_grid4x4.json, p9_2_sumo_anchors.json | 14 | - | - |
| H3.2-hz1x1 | H3 | section 1, H3, clause 2, 'worse than MaxPressure' | registered direction (register row 14) | **refuted** | A19(a): clause 2 REFUTED. | - | p7_3a_zero_shot.json | 14 | - | - |
| H3.3-grid | H3 | section 1, H3, clause 3; A24(d), (f) | exploratory (A24(f)) | **confirmed** | A24(d) criterion (i) MET. | p7_3d_grid4x4.json /h3/clause_3 says "void (A19)"; it was written before A24, which names P7.3c's criterion. | p7_3c_grid4x4.json, p7_3d_grid4x4.json (beside: p9_2_sumo_anchors.json) | 15 | - | - |
| H3.3-hz1x1 | H3 | section 1, H3, clause 3, 'closes substantially by k = 100' | declared VOID (A19(a)) | **not computed** | VOID (A19(a)), deferred and not cancelled: by A24(h) the hz1x1 few-shot curve is registered, deferred and not cancelled (ruling A4, 2026-12-08). | - | p7_3a_zero_shot.json | - | - | - |
| H4 | H4 | section 1, H4; section 2; A26(d) | confirmatory | **refuted** | A26(d) outcome (iii), "H4 FAILS". | The artifact's key (p5_3c_context_sweep.json /confirmatory) and the registration (A26(d)) say "confirmatory", while the paper calls this test a "registered test" (the paper track's labels; its R2 gate note of 2026-12-13); docs/data is frozen, so the artifact keeps its key. | p5_3c_context_sweep.json, p5_3c_train.json, p8_1_context_sweep_cells.json | 8 | - | - |
| P-A27d-P3a | - | A27(d), P3a | prediction | **confirmed** | HELD on both networks. | - | p9_1_random_fresh.json | 19 | - | - |
| P-A27e-1 | - | A27(e), the order contrast bc_top10 < bc (hz1x1, mix_m1000_m500) | prediction | **confirmed** | HELD. | - | p9_1_mixture.json | - | - | - |
| P-A27e-2 | - | A27(e), bc_top10 < iql | prediction | **inconclusive** | NOT RESOLVED, P5.2c's rule under A27(a): the interval spans zero (ruling A8, 2026-12-08). | - | p9_1_mixture.json | - | - | - |
| P-A27e-3 | - | A27(e), iql < dt | prediction | **confirmed** | HELD. | - | p9_1_mixture.json | - | - | - |
| P-A27e-4 | - | A27(e), dt < bc | prediction | **inconclusive** | NOT RESOLVED, P5.2c's rule under A27(a): the interval spans zero (ruling A8, 2026-12-08). | - | p9_1_mixture.json | - | - | - |
| P-A27e-5s | - | A27(e): every arm within 5 s of bc_top10 | prediction | **confirmed** | HELD. | - | p9_1_mixture.json | - | - | - |
| P-A27g-mappo1000 | - | A27(g): the 40,000-step order holds at 100,000 steps (six pairs) | prediction | **inconclusive** | NOT RESOLVED, P5.2c's rule under A27(a): the interval spans zero (dt-bc NOT RESOLVED; five pairs HELD; ruling A8, 2026-12-08). | - | p9_1_budget.json | 22 | - | - |
| P-A27g-mix50 | - | A27(g) on mix50, an exploratory extension | prediction | **confirmed** | HELD. | - | p9_1_budget.json | 22 | - | - |

### Status records outside docs/data, by row (0)


### Not rows (8)

| id | what | source | cuts |
|---|---|---|---|
| A27(d)-P3b | P3b: "no directional expectation" | A27(d) | - |
| A27(h) | the demand shift, exploratory, with no prediction; its registered sentence has a slot with two alternatives, which BRIEF_47 Amendment J filled under A27_DEVIATIONS R6; a slot is not a prediction | A27(h) | - |
| A7(ii) | the branch name baseline_genuinely_better: a branch, not a prediction | A7(ii) | - |
| A8(b) | a secondary with no direction (register row 22) | A8(b) | - |
| E-A17d | A17(d)'s direction, calibrated >= naive and the difference larger on mix50 than on mappo1000, for a contrast A17(d) does not promote; p7_3a_zero_shot.json stores the differences and no verdict (register row 11; ruling A6, 2026-12-08) | A17(d) | - |
| E-A22.1 | influence at two and three hops is expected and reported descriptively, per hop, with no threshold and no verdict (p5_2_spatial_footprint.json; register row 16; ruling A6, 2026-12-08) | A22.1 | - |
| S10-collapse | section 10's outcome row 'MADT collapses on grid4x4', the expected hard case: an expectation without a test or a threshold (register row 6; p9_1_exposure_parity.json, p9_1_random_fresh.json; ruling A6, 2026-12-08) | PREREGISTRATION section 10 | - |
| plan-level | predictions registered in docs/plans/ and not in PREREGISTRATION.md (Q10 (a); A9, 2026-12-08); they stay visible through table R | plan: ### 4.3 Questions for the master | - |

## Table R: the claims register's rows (31)

| row | label | H rows | files | other sources | in the repository | gaps | rests on P8.4b cells |
|---|---|---|---|---|---|---|---|
| 1 | exploratory | - | p8_1_final_statistic.json (P(d)), p9_1_iql_targets.json (P(g)), p9_1_mixture.json (P(g)), p9_1_random_fresh.json (P(g)) | register_check.py, Table R1 | no | R5 | no |
| 2 | registered test | G-P4.4, F-A6 | p4_4_baselines.json (S), p8_1_final_statistic.json (P(d)), p8_4b_rederivation.json (S) | register_check.py, Table R1 | no | R3 R4 R5 | yes |
| 3 | registered test | - | p4_4_baselines.json (S), p8_1_final_statistic.json (P(d)), p8_4b_rederivation.json (S), p9_1_iql_targets.json (P(g)) | register_check.py, Table R1 | no | R3 R4 R5 | yes |
| 4 | exploratory | - | p4_4_baselines.json (S), p4_5_baselines.json (S) | register_check.py, Table R1 | no | R4 R5 | no |
| 5 | exploratory | H1.2 | p8_1_final_statistic.json (P(d)), p9_1_exposure_parity.json (P(g)), p9_1_iql_targets.json (P(g)), p9_1_random_fresh.json (P(g)), p9_3_hz4x4.json (P(a)) | register_check.py | yes | - | yes |
| 6 | exploratory | - | p8_1_final_statistic.json (P(d)), p9_1_exposure_parity.json (P(g)), p9_1_random_fresh.json (P(g)) | register_check.py, Table R2, DTLight PDF (2312.07795v1) | no | R5 | yes |
| 7 | exploratory | - | p9_1_exposure_parity.json (P(g)), p9_1_iql_targets.json (P(g)), p9_3_hz4x4.json (P(a)) | register_check.py, Table R4 | no | R5 | yes |
| 8 | registered test | H4, G-A26c, E-A26e-mappo1000, E-A26e-mix50 | p5_3c_context_sweep.json (P(a)), p8_1_final_statistic.json (P(d)) | none | yes | - | no |
| 9 | registered test (the DT from the best tier) | H3.1-hz1x1 | p7_3a_zero_shot.json (P(a)), p8_1_final_statistic.json (P(d)), p9_1_iql_targets.json (P(g)), p9_2_sumo_anchors.json (P(g)), p9_4_cityflow.json (P(a)), p9_4_zero_shot.json (P(a)) | register_check.py, docs/returns/P9.4.md, Table R7 | no | R5 | no |
| 10 | registered test (the author's decision of 2026-11-17, option (a)) | H3.1-grid | p7_3d_grid4x4.json (P(a)), p8_1_final_statistic.json (P(d)), p9_2_sumo_anchors.json (P(g)) | register_check.py, Table R7 | no | R5 | no |
| 11 | exploratory | - | p7_3a_zero_shot.json (P(a)), p9_4_zero_shot.json (P(a)) | register_check.py, paper-module computation, docs/returns/P9.4.md | yes | - | no |
| 12 | exploratory, added after results | - | p8_1_final_statistic.json (P(d)), p9_1_exposure_parity.json (P(g)), p9_1_iql_targets.json (P(g)) | register_check.py, Table R2 | no | R5 | yes |
| 13 | registered test | G-P4.2 | p4_gate.json (S), p8_1_final_statistic.json (P(d)), p8_4b_rederivation.json (S) | register_check.py, Table R1 | no | R3 R4 R5 | yes |
| 14 | exploratory | H3.2-hz1x1, H3.2-grid | p7_3a_zero_shot.json (P(a)), p7_3d_grid4x4.json (P(a)), p9_2_sumo_anchors.json (P(g)), p9_4_zero_shot.json (P(a)) | register_check.py, Table R7 | no | R5 | no |
| 15 | exploratory | H3.3-grid, E-A24e-total, E-A24e-adapt | p7_3c_grid4x4.json (P(a)), p9_2_sumo_anchors.json (P(g)) | Table R7 | no | R5 | no |
| 16 | exploratory | E-A22 | p5_2_spatial_footprint.json (P(a)), p5_2_statements.json (P(a)), p8_1_final_statistic.json (P(d)) | register_check.py, Table R2 | no | R5 | yes |
| 17 | exploratory | - | p8_1_final_statistic.json (P(d)), p9_1_exposure_parity.json (P(g)) | register_check.json, docs/returns/P5.1-gate2.md, Table R2 | no | R5 | yes |
| 18 | exploratory | - | p5_3b_decomposition.json (P(a)), p5_3b_nortg.json (P(a)), p8_1_final_statistic.json (P(d)), p9_1_iql_targets.json (P(g)), p9_3_hz4x4.json (P(a)) | register_check.json, Table R3 | no | R5 | yes |
| 19 | exploratory, added after results | P-A27d-P3a | p5_3b_nortg.json (P(a)), p9_1_random_fresh.json (P(g)) | Table R5 | no | R5 | yes |
| 20 | exploratory, added after results | - | p8_1_final_statistic.json (P(d)), p9_1_random_fresh.json (P(g)) | register_check.py, Table R5 | no | R5 | yes |
| 21 | exploratory, added after results | - | p8_1_final_statistic.json (P(d)), p8_3_gates.json (S), p9_1_iql_targets.json (P(g)) | register_check.py, Table R6 | no | R4 R5 | yes |
| 22 | registered test (problem 19) | P-A27g-mappo1000, P-A27g-mix50 | p9_1_budget.json (P(g)) | none | yes | - | no |
| 23 | exploratory, added after results | - | p8_1_final_statistic.json (P(d)), p9_3_hz4x4.json (P(a)) | register_check.py, Table R3 | no | R5 | no |
| 24 | exploratory, added after results | - | p9_2_demand_shift.json (P(g)) | register_check.py, Table R8 | no | R5 | no |
| 25 | exploratory (descriptive) | - | p8_2_compute.json (P(a)) | register_check.py | yes | - | no |
| 26 | exploratory (descriptive) | H1.1 | none | Table R1, Table R2, register_check.py | no | R5 | yes |
| 27 | exploratory | - | p5_3b_nortg.json (P(a)), p8_1_final_statistic.json (P(d)) | none | yes | - | yes |
| 28 | not claimed | - | none | Review of 2026-10-03 | no | R3 R4 R5 | yes |
| 29 | not claimed | H2 | p9_2_demand_shift.json (P(g)) | register_check.py | no | R5 | no |
| 30 | exploratory | - | p7_3a_zero_shot.json (P(a)), p7_3b_anchor.json (P(a)), p9_2_sumo_anchors.json (P(g)), p9_4_zero_shot.json (P(a)) | Table R7 | no | R5 | no |
| 31 | exploratory (descriptive) | H1.2 | p8_1_final_statistic.json (P(d)) | register_check.json | yes | - | yes |

### Routes and notes, by row

- **Row 1.** Rests on the P8.4b cells: no; hz1x1 tiers only: P9.1's re-rolls of P4.4, P4.6 and P4.7 (equal under == to their cells) and new P9.1 cells; register_check hz1x1 and hz1x1_leader_with_iql_t did not move; the final statistic's row-1 quantities have no arm on a campaign cell
  - Re-roll: P9.1's re-rolls of the campaign's hz1x1 cells are equal under == to the campaign cells on every field except seconds and seconds_rollout (18,200 compared, 0 differing; output/p9_1_runs/old_cells/hz1x1, at c58afb8).
- **Row 2.** Rests on the P8.4b cells: yes; cites p8_4b_rederivation.json (ruling D (c): only its reproduced contrast block, with the tree note); its other numbers are P4.4's committed results and hz1x1 quantities read from P9.1's re-rolls
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
  - The row cites only p8_4b_rederivation.json's reproduced contrast block, with a note about the tree in the supplement. (D, R3 (c), 2026-12-08; stands (2026-12-09))
- **Row 3.** Rests on the P8.4b cells: yes; as row 2: cites p8_4b_rederivation.json
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
  - The row cites only p8_4b_rederivation.json's reproduced contrast block, with a note about the tree in the supplement. (D, R3 (c), 2026-12-08; stands (2026-12-09))
- **Row 4.** Rests on the P8.4b cells: no; P4.4's and P4.5's committed results (entry clock); register_check best_tier_hz1x1_checks.bc_top10_mechanism did not move
- **Row 5.** Rests on the P8.4b cells: yes; the grid's tiers: register_check gap_to_behaviour_policy (176 of 552 leaves moved) and dt_minus_behaviour (12 of 66), from the grid4x4 loader sets; e.g. the grid best tier's -2.44 s, -1.6 %, and the grid's original random tier in the supplement
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 6.** Rests on the P8.4b cells: yes; register_check grid4x4 (362 of 476 leaves moved) and gap_to_behaviour_policy, from the grid4x4 loader sets
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 7.** Rests on the P8.4b cells: yes; the grid DT's 500 of 500 identical episodes: register_check fixed_time_replay/grid4x4/dt moved (the DT and the fixed-time behaviour records are both grid4x4 loader sets); the hz1x1 and hz4x4 counts did not move
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 8.** Rests on the P8.4b cells: no; its numbers are the context sweep's own cells; its gate's reference is the 500 K = 20 cells, compared, not used as values (B.1)
- **Row 9.** Rests on the P8.4b cells: no; SUMO measurements (p7_3a_zero_shot, p9_4_zero_shot, the SUMO anchors of p9_2_sumo_anchors; rho is computed within SUMO); its CityFlow values come from p9_4_cityflow (new P9.4 runs) and from p9_1_iql_targets' p4_7:dt@mix50, a P9.1 re-roll; transfer_sumo_seconds did not move
  - Re-roll: P9.1's re-rolls of the campaign's hz1x1 cells are equal under == to the campaign cells on every field except seconds and seconds_rollout (18,200 compared, 0 differing; output/p9_1_runs/old_cells/hz1x1, at c58afb8).
- **Row 10.** Rests on the P8.4b cells: no; SUMO measurements (p7_3d_grid4x4, the SUMO anchors and kcf of p9_2_sumo_anchors); rho is computed within SUMO; transfer_sumo_seconds.grid4x4 did not move
- **Row 11.** Rests on the P8.4b cells: no; its only register_check key, transfer_sumo_seconds, did not move (B.1)
- **Row 12.** Rests on the P8.4b cells: yes; grid_dt_minus_bc_* and grid_dt_minus_iql_* moved (6 of 6 each); the final statistic's row-12 quantities have a creation-clock arm on p5_1:dt_nomix@grid4x4_mappo1000 (2 of 2)
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 13.** Rests on the P8.4b cells: yes; cites p8_4b_rederivation.json (ruling D (c))
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
  - The row cites only p8_4b_rederivation.json's reproduced contrast block, with a note about the tree in the supplement. (D, R3 (c), 2026-12-08; stands (2026-12-09))
- **Row 14.** Rests on the P8.4b cells: no; SUMO measurements (p7_3a_zero_shot, p7_3d_grid4x4, p9_4_zero_shot, the h3_summary and pairs of p9_2_sumo_anchors, which are SUMO-side); transfer_sumo_seconds did not move
- **Row 15.** Rests on the P8.4b cells: no; p7_3c_grid4x4's fine-tuning in SUMO and p9_2_sumo_anchors' SUMO side; rho is computed within SUMO
- **Row 16.** Rests on the P8.4b cells: yes; grid4x4.*.dt_spatial_minus_dt moved (12 of 12); p5_2_statements reads the cells through P5.2c's loader; the final statistic's row-16 quantity has creation-clock arms on p5_1:dt_nomix and p5_1:dt_spatial@grid4x4_mappo1000
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 17.** Rests on the P8.4b cells: yes; grid4x4.mappo1000.learners_worse_than_behaviour (28 of 28) and grid_bc_top10_* (6 of 6) moved
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
  - Its numbers come from the packet (docs/returns/P5.1-gate2.md); the register says they are not recomputed because it needs the corpus. (D, R6 (c), 2026-12-08)
- **Row 18.** Rests on the P8.4b cells: yes; its supplement's return-token contrast on the 50 % mixture (-409.14 s creation clock against -194.48 s) is p5_3b_nortg's comparison, whose DT column was read from the hz1x1 dt@mix50 cells (re-rolled by P9.1); p5_3b_decomposition's own episodes reproduce the same cells; its main numbers (hz4x4, p9_3_hz4x4) do not rest on the cells
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 19.** Rests on the P8.4b cells: yes; its supplement's original random tier ('one sequence on 100 of 100 draws, on every seed') is P5.3b's (p9_1_random_fresh p3a_beside: 'P5.3b's old-tier numbers'), identified through p5_3b_nortg's discriminability.random, which equates dt_nortg's own episodes with the dt@random cells on att_engine, 500 of 500; its main numbers (the fresh random tiers, new P9.1 cells) do not
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 20.** Rests on the P8.4b cells: yes; the values it cites for the scope moved: gap_to_behaviour_policy.grid4x4 (176 of 196), v2_8.grid_random_original_iql (21 of 21), v2_8.grid_exposure_effect_matched_minus_registered (24 of 36), v2_8.random_references (21 of 132); its own numbers (hz1x1 fresh random and original random tiers) did not
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 21.** Rests on the P8.4b cells: yes; v2_8.iql_t_minus_iql moved (15 of 66): the supplement's twelve tiers include the grid's tiers, read from the grid4x4 loader sets (the grid's original random tier, +75.19 s); its main six hz1x1 tiers did not move
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 22.** Rests on the P8.4b cells: no; p9_1_budget: the 40,000-step records are P9.1's re-rolls on hz1x1 and the 100,000-step records are new P9.1 cells
  - Re-roll: P9.1's re-rolls of the campaign's hz1x1 cells are equal under == to the campaign cells on every field except seconds and seconds_rollout (18,200 compared, 0 differing; output/p9_1_runs/old_cells/hz1x1, at c58afb8).
- **Row 23.** Rests on the P8.4b cells: no; p9_3_hz4x4 (P9.3's own hz4x4 cells); register_check hz4x4, v2_8.hz4x4_main_table and gap_to_behaviour_policy.hz4x4 did not move; it cites fixed_time_replay for the hz4x4 count, which did not move
- **Row 24.** Rests on the P8.4b cells: no; only demand_shift keys, which did not move (B.1)
- **Row 25.** Rests on the P8.4b cells: no; p8_2_compute's compute measurements and dt_minus_bc_att_engine (hz1x1), which did not move
- **Row 26.** Rests on the P8.4b cells: yes; the values it cites for the scope moved: grid4x4.*.dt_minus_best_matched (12 of 20); its own keys (hz1x1, hz1x1_leader_with_iql_t) did not
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 27.** Rests on the P8.4b cells: yes; it cites p5_3b_nortg's comparisons, whose DT column was read from the cells (mappo1000 re-rolled by the run of 2026-12-09, mix50 by P9.1), and its supplement's -409.14 s; its main final number reads P9.1's re-roll p4_4:madt and P5.3b's own dt_nortg episodes (no)
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 28.** Rests on the P8.4b cells: yes; it cites no file; its numbers come from rows 1-4, 8, 12, 16 and 27 (its Evidence column; the ruling's text of 2026-12-08, repeated on 2026-12-09, names all of them but row 8, which rests on the context sweep's own cells), of which rows 2, 3, 12, 16 and 27 rest on the cells
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)
- **Row 29.** Rests on the P8.4b cells: no; only demand_shift keys, which did not move (B.1)
- **Row 30.** Rests on the P8.4b cells: no; SUMO measurements (p7_3b_anchor, p7_3a_zero_shot, p9_4_zero_shot, the SUMO side of p9_2_sumo_anchors); rho is computed within SUMO
- **Row 31.** Rests on the P8.4b cells: yes; the thesis number p1.grid4x4.mappo1000.dt_nomix.creation (both arms grid4x4 loader sets, all 1,000 records on the list of the re-roll of 2026-12-09) and 14 more of its 80 final quantities
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
  - Tree note (R3.3): the P8.4b campaign recorded no commit, and its summary p8_4b_rederivation.json records a dirty tree read when the summary was written. att_ours was reproduced in every cell under ==, and every one of the 38,500 cells has since been re-rolled on committed code and found equal on every field except seconds and seconds_rollout: 18,200 by P9.1 at c58afb8, and 20,300 by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json). (R3.3, 2026-12-08; worded with the re-roll of 2026-12-09)

## Table F: the tracked files under docs/data (94)

| file | class | writer | commits (resolution) | clean tree | recompute tests | regeneration | rests on P8.4b cells | register rows | H rows |
|---|---|---|---|---|---|---|---|---|---|
| att_ladder_v11.json | N R1 R4 R8 | offline/att_ladder.py | none recorded | none | 0 | N-corpus | no | - | - |
| fixed_time_sweep/README.md | N R1 R4 | the module that defines the file's format constant | none recorded | none | 1 | N-hand | no | - | - |
| p0_baselines/results.json | N R1 R4 | experiments/run.py | none recorded | none | 0 | N-train | no | - | - |
| p0_baselines/summary.csv | N R1 R4 | the module that defines the file's format constant | none recorded | none | 0 | N-train | no | - | - |
| p0_baselines_horizon/PROVENANCE.md | S R4 | offline/rederive_anchors.py | c41db6686152 (ancestor) | none | 0 | N-train | no | - | - |
| p0_baselines_horizon/results.json | S R4 | offline/rederive_anchors.py | c41db6686152 (ancestor) | none | 0 | N-train | no | - | - |
| p0_baselines_horizon/summary.csv | S R1 R4 | offline/rederive_anchors.py | none recorded | none | 0 | N-train | no | - | - |
| p4_3_p4_gate_effect_sizes.json | S R4 | offline/rtg_calibration.py | 1414daa21e7c (ancestor), 6e4526c4bb94 (ancestor), 862706c70d5d (ancestor) | none | 1 | N-prov | no | - | - |
| p4_3_probe.json | S R4 | offline/rtg_calibration.py | 6e4526c4bb94 (ancestor) | none | 3 | N-ckpt | no | - | - |
| p4_3_rtg.json | S R2 R4 | offline/rtg_calibration.py | 20804f581db3 (ancestor), 293514740cc9 (ancestor), 6e4526c4bb94 (ancestor), 7ea97fad69f1 (ancestor), 8b647a402334 (absent), 98e3efb54dec (ancestor), b136c79c16eb (ancestor), b7bcc2f6f9b0 (ancestor) | none | 1 | N-output | no | - | - |
| p4_4_baselines.json | S R4 | offline/offline_baselines.py | 13732f3afc92 (ancestor) | none | 12 | N-output | no | 2, 3, 4 | F-A6, G-P4.4 |
| p4_4_training.json | S R4 | offline/offline_baselines.py | c13aaa983b9d (ancestor) | none | 2 | N-train | no | - | - |
| p4_5_baselines.json | S R4 | offline/offline_baselines.py | b99b096e7d45 (ancestor) | none | 2 | N-output | no | 4 | - |
| p4_5_selection.json | S R4 | offline/offline_baselines.py | b99b096e7d45 (ancestor) | none | 2 | N-train | no | - | - |
| p4_6_declaration.json | S R4 | offline/method_tier_grid.py | 0e1b6eb33837 (ancestor) | none | 0 | N-corpus | no | - | - |
| p4_6_grid.json | S R4 | offline/method_tier_grid.py | 0d3ccce7ceaa (ancestor), 0e1b6eb33837 (ancestor), 13732f3afc92 (ancestor), 1f35ea3d16df (ancestor), 801f28b45b15 (ancestor) | none | 13 | N-output | no | - | - |
| p4_6_selection_diagnostics.json | S R4 | offline/method_tier_grid.py | 0e1b6eb33837 (ancestor) | none | 0 | N-corpus | no | - | - |
| p4_6_training.json | S R4 | offline/method_tier_grid.py | 0d3ccce7ceaa (ancestor) | none | 2 | N-train | no | - | - |
| p4_7_declaration.json | S R4 | offline/method_tier_grid.py | e53626509b90 (ancestor) | none | 0 | N-corpus | no | - | - |
| p4_7_grid.json | S R4 | offline/mixture_tiers.py | 0d3ccce7ceaa (ancestor), 13732f3afc92 (ancestor), 2021cc7ffeb7 (ancestor), 270ce378d29c (ancestor), 801f28b45b15 (ancestor), cee029370188 (ancestor), e53626509b90 (ancestor) | none | 13 | N-output | no | - | - |
| p4_7_selection_diagnostics.json | S R4 | offline/method_tier_grid.py | e53626509b90 (ancestor) | none | 0 | N-corpus | no | - | - |
| p4_7_training.json | S R4 | offline/method_tier_grid.py | cee029370188 (ancestor) | none | 1 | N-train | no | - | - |
| p4_dt_config.json | S R4 | offline/dt_gate.py | b4a2fc6532ef (ancestor) | none | 0 | N-train | no | - | - |
| p4_gate.json | S R4 | offline/dt_gate.py | 862706c70d5d (ancestor) | none | 5 | N-ckpt | no | 13 | G-P4.2 |
| p4_heldout_thresholds.json | S R4 | offline/dt_gate.py | 1414daa21e7c (ancestor) | none | 5 | N-ckpt | no | - | - |
| p4_k20_att_engine_rows.json | S R3 | offline/context_sweep.py | 3f8d0490f880 (ancestor), c507721348e7 (ancestor) | /extraction/code_dirty false; /source/campaign_provenance/code_dirty true | 3 | N-output | yes | - | G-A26c |
| p4_secondary_training_draws.json | S R4 | offline/dt_gate.py | 862706c70d5d (ancestor) | none | 0 | N-ckpt | no | - | - |
| p4_training.json | S R4 | offline/dt_gate.py | b4a2fc6532ef (ancestor) | none | 1 | N-train | no | - | - |
| p5_1_declaration.json | N R1 R4 | offline/spatial_mixing.py | none recorded | none | 0 | N-corpus | no | - | - |
| p5_1_grid.json | N R1 R4 | offline/spatial_mixing.py | none recorded | none | 1 | N-output | no | - | - |
| p5_2_declaration.json | N R1 R4 | offline/tier_sweep.py | none recorded | none | 0 | Y-CI | no | - | - |
| p5_2_declaration_fixedtime.json | N R1 R4 | offline/tier_sweep.py | none recorded | none | 0 | N-corpus | no | - | - |
| p5_2_declaration_mappo1000.json | N R1 R4 | offline/tier_sweep.py | none recorded | none | 0 | N-corpus | no | - | - |
| p5_2_declaration_maxpressure.json | N R1 R4 | offline/tier_sweep.py | none recorded | none | 0 | N-corpus | no | - | - |
| p5_2_declaration_random.json | N R1 R4 | offline/tier_sweep.py | none recorded | none | 0 | N-corpus | no | - | - |
| p5_2_spatial_footprint.json | P(a) | offline/spatial_footprint.py | 886df0f77a1e (ancestor) | /runtime/git_dirty false | 0 | N-ckpt | no | 16 | E-A22 |
| p5_2_statements.json | P(a) | offline/tier_statements.py | 1d6519eb7c05 (ancestor) | /git/dirty false | 3 | N-output | yes | 16 | - |
| p5_2b_iql_correction.json | P(a) | offline/iql_correction.py | 4e849fa47825 (ancestor), 9460800ac138 (ancestor) | /git/dirty false | 2 | N-output | yes | - | - |
| p5_3a_rtg_probe.json | S R4 | offline/rtg_ablation.py | c433eda3401e (ancestor) | none | 2 | N-output | no | - | - |
| p5_3b_decomposition.json | P(a) | offline/nortg_decomposition.py | 570f46050a6a (ancestor) | /runtime/git_dirty false; /runtime/tree/git_dirty false | 0 | N-output | no | 18 | - |
| p5_3b_nortg.json | P(a) | offline/nortg_decomposition.py | 24d717d33091 (ancestor), 46e682cfc200 (ancestor), 82a41286b66a (ancestor), dd9d4ba25500 (ancestor) | /gates/gate_2/tree/git_dirty false; /runtime/git_dirty false | 2 | N-output | yes | 18, 19, 27 | - |
| p5_3c_context_sweep.json | P(a) | offline/context_sweep.py | 9c4603ca960e (ancestor) | /provenance/report_code/code_dirty false | 7 | N-output | no | 8 | E-A26e-mappo1000, E-A26e-mix50, G-A26c, H4 |
| p5_3c_train.json | P(a+b) | offline/context_sweep.py | 1f446f236309 (ancestor), 8327128c41a3 (ancestor) | guard offline/context_sweep.py@8327128c | 1 | N-output | no | - | E-A26.1a, H4 |
| p7_0_gate.json | S R4 | offline/transfer_gate.py | 35ec8d7c231d (ancestor) | none | 3 | N-output | no | - | G-P7.0 |
| p7_1_canonical_order.json | N R1 R4 | offline/backend_alignment.py | none recorded | none | 0 | Y-CI | no | - | - |
| p7_1_conversion_audit.json | N R1 R4 | offline/backend_alignment.py | none recorded | none | 0 | N-local | no | - | - |
| p7_1_metric_freeze.json | N R1 R4 | offline/backend_alignment.py | none recorded | none | 0 | N-output | no | - | - |
| p7_1_paired_scenarios.json | N R1 R4 | offline/backend_alignment.py | none recorded | none | 0 | Y-CI | no | - | - |
| p7_2b_calibration.json | P(a) | offline/transfer_calibration.py | ded56a0e4671 (ancestor), f31973ebb770 (ancestor) | /canary/git_dirty false; /git_dirty false | 4 | N-output | no | - | - |
| p7_3a_zero_shot.json | P(a) | offline/transfer_curve.py | 8bf7eae77322 (ancestor) | /canary/git_dirty false; /cells/*/git_dirty false; /git_dirty false | 10 | N-output | no | 9, 11, 14, 30 | H3.1-hz1x1, H3.2-hz1x1, H3.3-hz1x1 |
| p7_3a_zero_shot_stage1.json | P(a) | offline/transfer_curve.py | 8bf7eae77322 (ancestor) | /canary/git_dirty false; /cells/*/git_dirty false; /git_dirty false | 0 | N-output | no | - | - |
| p7_3b_anchor.json | P(a) | offline/transfer_curve.py | f13358eb14d3 (ancestor) | /canary/git_dirty false; /cells/*/git_dirty false; /git_dirty false | 3 | N-output | no | 30 | - |
| p7_3b_anchor_training.json | P(a) | offline/anchor_training.py | b35216ca7973 (ancestor) | /runtime/git_dirty false | 0 | N-train | no | - | - |
| p7_3c_finetune.json | P(a) | offline/few_shot.py | 42119554ba69 (ancestor) | none | 1 | N-train | no | - | - |
| p7_3c_grid4x4.json | P(a) | offline/transfer_curve.py | bddcb2c30351 (ancestor) | /canary/git_dirty false; /cells/*/git_dirty false; /git_dirty false | 4 | N-output | no | 15 | E-A24e-adapt, E-A24e-total, H3.3-grid |
| p7_3d_calibration.json | P(a) | offline/transfer_calibration.py | 01bb0c5836ea (ancestor) | /git_dirty false | 0 | N-output | no | - | - |
| p7_3d_cap_e.json | P(a) | offline/materialise_draws.py | 73bf6378b7ef (ancestor) | /git_dirty false | 0 | N-local | no | - | - |
| p7_3d_grid4x4.json | P(a) | offline/transfer_curve.py | 10d8fe8172ca (ancestor) | /canary/git_dirty false; /cells/*/git_dirty false; /git_dirty false | 9 | N-output | no | 10, 14 | H3.1-grid, H3.2-grid, H3.3-grid |
| p7_3d_reference_cells.json | P(a) | offline/transfer_curve.py | 747cb2527b70 (ancestor) | /git_dirty false | 1 | N-sim | no | - | - |
| p8_1_context_sweep_cells.json | S | offline/final_statistic.py | 9c4603ca960e (ancestor) | guard offline/context_sweep.py@9c4603ca | 3 | N-output | no | - | H4 |
| p8_1_final_statistic.json | P(d) | offline/final_statistic.py | 0f7e2f94ad52 (ancestor), c39bef099d7b (ancestor) | /provenance/code_dirty false | 4 | Y-CI | yes | 1, 2, 3, 5, 6, 8, 9, 10, 12, 13, 16, 17, 18, 20, 21, 23, 27, 31 | - |
| p8_2_compute.json | P(a) | offline/compute_table.py | 1e26bb7c42f9 (ancestor) | /git/dirty false | 5 | N-output | no | 25 | - |
| p8_3_d4rl_calibration.json | S R4 | calibration/d4rl_adapter.py | 4859641534dc (ancestor) | none | 0 | N-train | no | - | - |
| p8_3_gates.json | S R4 | calibration/d4rl_adapter.py | a03cb7a4bb08 (ancestor) | none | 0 | N-corpus | no | 21 | - |
| p8_4a_admission.json | P(a) | offline/admission_probe.py | 53e995da714e (ancestor), cf569af49966 (ancestor) | /provenance/code_provenance/code_dirty false; /provenance/code_provenance/git_dirty false | 1 | N-output | no | - | - |
| p8_4a_admission_escalated.json | S R3 | offline/admission_probe.py | 53e995da714e (ancestor), cf569af49966 (ancestor) | /provenance/code_provenance/code_dirty false; /provenance/code_provenance/git_dirty true | 1 | N-output | no | - | - |
| p8_4b_g0_reference.json | P(a) | offline/engine_att_reference.py | e4ba53cb1eec (ancestor) | /provenance/code_provenance/code_dirty false; /provenance/code_provenance/git_dirty false | 0 | N-output | no | - | - |
| p8_4b_rederivation.json | S R3 | offline/att_rederivation.py | 3f8d0490f880 (ancestor) | /provenance/code_provenance/code_dirty true; /provenance/code_provenance/git_dirty true | 0 | N-output | yes | 2, 3, 13 | G-P4.2, G-P4.4 |
| p8_4b_rederivation_preflight.json | N R1 R4 | offline/att_rederivation.py | none recorded | none | 0 | N-output | no | - | - |
| p9_1_budget.json | P(g) | offline/corrective_report.py | 140149e (ancestor), 9bda19f66b5c (ancestor), c58afb8 (ancestor), cb61ee7 (ancestor) | /git/dirty false | 2 | N-output | no | 22 | P-A27g-mappo1000, P-A27g-mix50 |
| p9_1_exposure_parity.json | P(g) | offline/corrective_report.py | 140149e (ancestor), 9bda19f66b5c (ancestor), c58afb8 (ancestor), cb61ee7 (ancestor) | /git/dirty false | 2 | N-output | yes | 5, 6, 7, 12, 17 | H1.2 |
| p9_1_iql_targets.json | P(g) | offline/corrective_report.py | 140149e (ancestor), 9bda19f66b5c (ancestor), c58afb8 (ancestor), cb61ee7 (ancestor) | /git/dirty false | 2 | N-output | yes | 1, 3, 5, 7, 9, 12, 18, 21 | H1.2 |
| p9_1_mixture.json | P(g) | offline/corrective_report.py | 140149e (ancestor), 23e18b8f9f90 (ancestor), 9bda19f66b5c (ancestor), c58afb8 (ancestor), cb61ee7 (ancestor) | /declaration/p4_6_format_declaration/runtime/git_dirty false; /git/dirty false | 2 | N-output | no | 1 | P-A27e-1, P-A27e-2, P-A27e-3, P-A27e-4, P-A27e-5s |
| p9_1_random_fresh.json | P(g) | offline/corrective_report.py | 140149e (ancestor), 9bda19f66b5c (ancestor), c58afb8 (ancestor), cb61ee7 (ancestor) | /git/dirty false | 2 | N-output | yes | 1, 5, 6, 19, 20 | H1.2, P-A27d-P3a |
| p9_2_demand_shift.json | P(g) | offline/demand_shift.py | bdf07ac55276 (ancestor), dafa3ebcc120 (ancestor) | /audit/record/git_dirty true; /cells/*/git_dirty false; /git_dirty false; /guard/cells/*/record/git_dirty false; /guard/git_dirty false | 1 | N-output | no | 24, 29 | - |
| p9_2_demand_shift_audit.json | S R3 | offline/demand_shift.py | bdf07ac55276 (ancestor) | /git_dirty true | 0 | N-local | no | - | - |
| p9_2_stage2_iql_t_pins.json | S R4 R8 | named from the packet (R8 (a)) | c58afb8 (ancestor), c58afb881253 (ancestor) | none | 0 | N-output | no | - | - |
| p9_2_sumo_anchors.json | P(g) | offline/sumo_anchor_rescore.py | 03b722cf4d36 (ancestor) | /git_dirty false; /inputs/replica_gate/git_dirty false | 1 | N-output | yes | 9, 10, 14, 15, 30 | H3.1-hz1x1, H3.2-grid, H3.3-grid |
| p9_3_corpus_verify.json | P(a) | offline/hz4x4_ladder.py | 5918dadc0543 (ancestor), d96ba6b90cf5 (ancestor) | /git/dirty false | 0 | N-corpus | no | - | - |
| p9_3_corpus_verify_fixedtime.json | P(a) | offline/hz4x4_ladder.py | 0426a73662fd (ancestor), e3ccce1bbba4 (ancestor) | /git/dirty false | 0 | N-corpus | no | - | - |
| p9_3_corpus_verify_random_fresh.json | P(a) | offline/hz4x4_ladder.py | 7b6b59a805cc (ancestor), c5bf6e3ba171 (ancestor) | /git/dirty false | 0 | N-corpus | no | - | - |
| p9_3_d5_definition_check.json | P(a) | offline/hz4x4_ladder.py | d7dd8c8a4044 (ancestor) | /git/dirty false | 0 | N-sim | no | - | - |
| p9_3_declaration.json | P(a) | offline/hz4x4_ladder.py | 887a65deae8e (ancestor) | /git/dirty false | 0 | N-corpus | no | - | - |
| p9_3_engine_att_gate.json | P(a) | offline/hz4x4_ladder.py | f79ff16c1dda (ancestor) | /git/dirty false | 0 | N-output | no | - | - |
| p9_3_fixed_time_ruling.json | P(a) | offline/hz4x4_ladder.py | db0266472dc3 (ancestor) | /git/dirty false | 1 | N-hand | no | - | - |
| p9_3_fixed_time_sweep.json | P(a) | offline/hz4x4_ladder.py | 307e5cb7fd09 (ancestor) | /git/dirty false | 1 | N-sim | no | - | - |
| p9_3_hz4x4.json | P(a) | offline/hz4x4_ladder.py | 4dcbedc25021 (ancestor), d3d399cb1b6c (ancestor) | /campaign_code/training_records_git/*/dirty false; /git/dirty false; /training/rows/*/git/dirty false | 2 | N-output | no | 5, 7, 18, 23 | H1.2 |
| p9_3_old_cells.json | P(a) | offline/hz4x4_ladder.py | d3d399cb1b6c (ancestor) | /git/dirty false | 1 | N-output | yes | - | - |
| p9_3_preflight.json | P(a) | offline/hz4x4_ladder.py | d2f27c54cd89 (ancestor) | /git/dirty false | 0 | N-train | no | - | - |
| p9_3_teachers.json | P(a) | offline/hz4x4_ladder.py | 87b0406c48a5 (ancestor) | /git/dirty false | 0 | N-output | no | - | - |
| p9_4_cityflow.json | P(a) | offline/p9_4_report.py | b5ef65715780 (ancestor), f2e1a5f62538 (ancestor) | /git_dirty false | 0 | N-output | no | 9 | - |
| p9_4_declaration.json | P(a) | offline/p9_4_report.py | 2872dbd35d52 (ancestor), 3bfb00739aa3 (ancestor), fdf0e2c03b5f (ancestor) | /git/dirty false | 2 | N-corpus | no | - | - |
| p9_4_training.json | P(a) | offline/p9_4_report.py | b5ef65715780 (ancestor), f2e1a5f62538 (ancestor) | /control/code/code_dirty false; /git_dirty false; /runs/*/runtime/git_dirty false | 0 | N-output | no | - | - |
| p9_4_zero_shot.json | P(a) | offline/p9_4_report.py | 3bfb00739aa3 (ancestor), b5ef65715780 (ancestor), f2e1a5f62538 (ancestor), fdf0e2c03b5f (ancestor) | /cells/*/git_dirty false; /git_dirty false | 4 | N-output | no | 9, 11, 14, 30 | - |

### The R3 field's routes, by file (every file whose route reads re-rolled cells)

- `docs/data/p4_k20_att_engine_rows.json`: yes; 500 copies of hz1x1 dt@mappo1000 K = 20 cells; re-rolled by the run of 2026-12-09 (and by gate G-A26c at 9c4603ca on att_engine and att_ours)
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p5_2_statements.json`: yes; grid4x4 values read through P5.2c's loader (tier_statements.load_inputs) from the cells; re-rolled by the run of 2026-12-09
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p5_2b_iql_correction.json`: yes; its 'original' block's att_engine from output/p8_4b_rederivation/cell_grid4x4_iql_at_random_* (re-rolled by the run of 2026-12-09); its corrected block from P5.2b's own run (output/p5_2b/rederivation), not the campaign
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p5_3b_nortg.json`: yes; its DT column (dt@mappo1000, dt@mix50, dt@random on hz1x1) read from the cells (link_to_dt_random: 'the dt@random per-episode rows themselves live only in gitignored output/p8_4b_rederivation/'); dt@mappo1000 re-rolled by the run of 2026-12-09, dt@mix50 and dt@random by P9.1
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p8_1_final_statistic.json`: yes; its quantities with a creation-clock arm on a grid4x4 loader set: row 31 15 of 80, row 12 2 of 2, row 16 1 of 1, the thesis number p1.grid4x4.mappo1000.dt_nomix.creation among them; its hz1x1 quantities read P9.1's re-rolls (no)
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p8_4b_rederivation.json`: yes; computed from the campaign cells (V1-V5 under both definitions); every cell re-rolled (P9.1 18,200 hz1x1; the re-roll of 2026-12-09 20,300), all equal
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p9_1_budget.json`: no; 8 hz1x1 sets, P9.1's re-rolls, and 8 new P9.1 sets
  - Re-roll: P9.1's re-rolls of the campaign's hz1x1 cells are equal under == to the campaign cells on every field except seconds and seconds_rollout (18,200 compared, 0 differing; output/p9_1_runs/old_cells/hz1x1, at c58afb8).
- `docs/data/p9_1_exposure_parity.json`: yes; 27 grid4x4 loader sets (the re-roll of 2026-12-09)
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p9_1_iql_targets.json`: yes; 24 grid4x4 record sets read through P5.2c's loader from the cells (re-rolled by the run of 2026-12-09); its 38 hz1x1 sets are P9.1's re-rolls and its 3 constructed references are built from them (no)
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p9_1_mixture.json`: no; 8 hz1x1 sets, P9.1's re-rolls, and 5 new P9.1 sets: no campaign cell is read
  - Re-roll: P9.1's re-rolls of the campaign's hz1x1 cells are equal under == to the campaign cells on every field except seconds and seconds_rollout (18,200 compared, 0 differing; output/p9_1_runs/old_cells/hz1x1, at c58afb8).
- `docs/data/p9_1_random_fresh.json`: yes; 12 grid4x4 loader sets (the re-roll of 2026-12-09); 5 hz1x1 sets are P9.1's re-rolls (no)
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p9_2_sumo_anchors.json`: yes; its CityFlow grid4x4 anchors (behaviour at maxpressure and fixedtime) are copies of cells (re-rolled by the run of 2026-12-09); reported beside, they enter no transferred-DT rho
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.
- `docs/data/p9_3_old_cells.json`: yes; the seven grid4x4 cells read through P5.2c's loader from the cells (re-rolled by the run of 2026-12-09); its eighteen from P9.1's committed artifacts (no)
  - Re-roll: Re-rolled on committed code and equal under == on every field except seconds and seconds_rollout: every grid4x4 cell, and the hz1x1 cells of ten groups, by the re-roll of 2026-12-09 at 8cf7af6 (code 5db95e1), "20300 compared, 0 differing" (docs/inventory/p8_4b_remeasure_result.json); the other hz1x1 cells by P9.1 at c58afb8, 18,200 compared, 0 differing.

## The P8.4b campaign's cells, described once (ruling R3.1)

The campaign recorded no commit; att_ours was reproduced in every cell under ==; every cell has been re-rolled on committed code and is equal on every field except seconds and seconds_rollout (18,200 by P9.1, 20,300 by the re-roll of 2026-12-09).

| re-roll | commit | cells | compared | differing |
|---|---|---|---|---|
| P9.1 | c58afb881253 | 18200 | every field except seconds and seconds_rollout | 0 |
| the re-roll of 2026-12-09 (step 2 of this task) | 8cf7af66b7ac | 20300 | every field except seconds and seconds_rollout | 0 |

## R7, file by file (the paper master's point 8, 2026-12-13)

checked file by file (the paper master's point 8, 2026-12-13): the ten candidates whose class R7 can lower (the eight P(a) files, p5_3c_train.json at P(a+b) and p7_3c_finetune.json, which point 3 makes P(a) on this check) each carry a record in files, from its packet: four started from another worktree and six did not, and R7 changes no class. The other 29 candidates are S or N, which R7 cannot lower, and read "not checked: class S or N".

| file | class R7 gives | run | from another worktree | working directory | code root | code root's commit | answer |
|---|---|---|---|---|---|---|---|
| p5_2_spatial_footprint.json | P(a) | the artifact's generation by offline/spatial_footprint.py at 886df0f (P5.4, BRIEF_40) | no | /home/filip/rltraffic-p54 | /home/filip/rltraffic-p54 | 886df0f77a1e | the same tree, inferred: the class stays P(a) and is no longer provisional |
| p5_2b_iql_correction.json | P(a) | P5.2b's correction campaign, run 20261007T152900Z, through offline/campaigns/p5_2b_correction.sh at 4e849fa | yes | /home/filip/rltraffic | /home/filip/rltraffic-p52b-run | 4e849fa47825 | another worktree: the code root's commit 4e849fa is recorded beside it, and the run's own record gives P(a), which stays |
| p5_3b_decomposition.json | P(a) | P5.3b-fix's 3,000-episode decomposition, through offline/campaigns/p5_3b_decomp.sh at 570f460 | no | /home/filip/rltraffic-p53b | /home/filip/rltraffic-p53b | 570f46050a6a | the same tree: the class stays P(a) and is no longer provisional |
| p5_3b_nortg.json | P(a) | the regeneration by offline.nortg_campaign report at 82a41286 (P5.3b-fix, section 13.3) | no | /home/filip/rltraffic-p53b | /home/filip/rltraffic-p53b | 82a41286b66a | the same tree, inferred: the class stays P(a) and is no longer provisional |
| p5_3c_context_sweep.json | P(a) | P5.3c's evaluation campaign, start 3 (2026-09-30 23:42 to 2026-10-01 00:50), through offline/campaigns/p5_3c_eval.sh at 9c4603c; its report stage wrote the artifact | yes | /home/filip/rltraffic | /home/filip/rltraffic-p53c-run | 9c4603ca960e | another worktree: the code root's commit 9c4603c is recorded beside it, and the run's own report_code block gives P(a), which stays |
| p5_3c_train.json | P(a+b) | P5.3c's sixty trainings (start 20260929T134954Z), through offline/campaigns/p5_3c_train.sh at 1f446f2 | no | /home/filip/rltraffic-p53c-run | /home/filip/rltraffic-p53c-run | 1f446f236309 | the same tree: the class stays P(a+b) and is no longer provisional |
| p7_3b_anchor_training.json | P(a) | P7.3b's anchor training (five seeds x 40,000 steps), started 2026-09-18T21:10:58+02:00 by output/p7_3b_runs/train_anchor.sh | no | /home/filip/rltraffic-p73b | /home/filip/rltraffic-p73b | b35216ca7973 | the same tree: the class stays P(a) and is no longer provisional |
| p7_3c_finetune.json | P(a) | P7.3c's thirty warm-start fine-tunes, through offline/campaigns/p7_3c_finetune.sh at 4211955 | yes | /home/filip/rltraffic | /home/filip/rltraffic-p73c-run | 42119554ba69 | another worktree: the code root's commit 4211955 is recorded beside it, and the runs' own records give P(a), the class of point 3 |
| p8_4a_admission.json | P(a) | the regeneration of P8.4a's two artifacts after BL-2, with code_provenance added | yes | /home/filip/rltraffic | /home/filip/rltraffic-p84a | cf569af49966 | another worktree: the code root's commit cf569af is recorded beside it, and the run's own code_provenance block gives P(a), which stays |
| p8_4b_g0_reference.json | P(a) | P8.4b's gate 0, the engine-ATT reference at e4ba53c (BRIEF_32) | no | /home/filip/rltraffic-p84b-g0 | /home/filip/rltraffic-p84b-g0 | e4ba53cb1eec | the same tree: the class stays P(a) and is no longer provisional |

- `docs/data/p5_2_spatial_footprint.json`: INFERRED from the packet and the run's own record; no command line or capture of the generating run survives (output/p5_4_runs holds only coord_verify/independent_r_seed101.txt). The packet says the artifact was generated from a clean tree at 886df0f, and the run's runtime block records the working directory's HEAD as 886df0f with git_dirty false. 886df0f is the task branch's feat commit that added offline/spatial_footprint.py and was never main's tip (git rev-list --first-parent main), so the working directory was a tree checked out at that commit: the task's worktree /home/filip/rltraffic-p54, which the brief and the review name. Nothing records a PYTHONPATH that points elsewhere.
  - where the run started: docs/returns/P5.4.md:171 `` generated from a clean tree at `886df0f` ``
  - where the run started: docs/briefs/BRIEF_40_p5.4_spatial_footprint.md:3 `` worktree `/home/filip/rltraffic-p54` ``
  - where the run started: docs/reviews/P5.4.md:49 `` (worktree /home/filip/rltraffic-p54) ``
  - where the run started: docs/data/p5_2_spatial_footprint.json:3972 `` "git_commit": "886df0f77a1eb39a836e232f846ac98cbecfb257" ``
  - where the run started: docs/data/p5_2_spatial_footprint.json:3973 `` "git_dirty": false ``
- `docs/data/p5_2b_iql_correction.json`: The driver changes to the main tree and imports the code from its own worktree. The report's git block (code root, commit, dirty flag) is written by compute_latency._git_provenance, which runs git -C the module's own root, never the process's working directory; the driver's token line, captured at the time, names the same root and commit. The committed file is the run's artifact byte for byte (output/p5_2b/artifacts/p5_2b_correction.json). Its other commit, 9460800, is the original checkpoints' (hyperparameters_of_the_originals), not this run's.
  - where the run started: offline/campaigns/p5_2b_correction.sh@4e849fa47825:57 `` MAIN=/home/filip/rltraffic ``
  - where the run started: offline/campaigns/p5_2b_correction.sh@4e849fa47825:74 `` WORK_TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd) ``
  - where the run started: offline/campaigns/p5_2b_correction.sh@4e849fa47825:111 `` cd "$MAIN" ``
  - where the run started: offline/campaigns/p5_2b_correction.sh@4e849fa47825:116 `` PYTHONPATH=$WORK_TREE "$PY" -P -m offline.iql_correction ``
  - where the run started: docs/data/p5_2b_iql_correction.json:309 `` "code_root": "/home/filip/rltraffic-p52b-run" ``
  - the code root's commit: docs/returns/P5.2b.md:92 `` /home/filip/rltraffic-p52b-run at 4e849fa47825e551c86fa7769497abe44a1554a0 ``
  - the record made at the time: docs/data/p5_2b_iql_correction.json:310 `` "commit": "4e849fa47825e551c86fa7769497abe44a1554a0" ``
  - the record made at the time: docs/data/p5_2b_iql_correction.json:311 `` "dirty": false ``
  - the record made at the time: offline/iql_correction.py@4e849fa47825:1891 `` git=_git_provenance() ``
  - the record made at the time: offline/compute_latency.py@4e849fa47825:198 `` _MODULE_ROOT = Path(__file__).resolve().parent.parent ``
  - the record made at the time: offline/compute_latency.py@4e849fa47825:771 `` ["git", "-C", str(_MODULE_ROOT), *args] ``
  - the record made at the time: output/p5_2b_runs/correction_capture.txt:42 (sha256 0b205123f70e) `` token consumed; run 20261007T152900Z from /home/filip/rltraffic-p52b-run at 4e849fa47825e551c86fa7769497abe44a1554a0 ``
- `docs/data/p5_3b_decomposition.json`: The author started the driver from the worktree, as the pre-flight review prescribes. The driver at the recorded commit 570f460 changes to its WORK_TREE, /home/filip/rltraffic-p53b, and refuses to start unless offline.nortg_decomposition imports from that directory, so the working directory and the code root were one tree, and the run's own record (git_commit 570f460, git_dirty false) reads it.
  - where the run started: docs/returns/P5.3b-fix.md:3 `` **Worktree:** `/home/filip/rltraffic-p53b` ``
  - where the run started: docs/returns/P5.3b-fix.md:443 `` the **author** started the 3,000-episode run in `tmux` ``
  - where the run started: docs/reviews/P5.3b-fix-preflight.md:13 `` Start the driver from the worktree: `cd /home/filip/rltraffic-p53b` ``
  - where the run started: offline/campaigns/p5_3b_decomp.sh@570f46050a6a:69 `` WORK_TREE=/home/filip/rltraffic-p53b ``
  - where the run started: offline/campaigns/p5_3b_decomp.sh@570f46050a6a:97 `` cd "$WORK_TREE" ``
  - where the run started: offline/campaigns/p5_3b_decomp.sh@570f46050a6a:100 `` REFUSING TO START: cannot import offline.nortg_decomposition from $PWD ``
  - where the run started: docs/data/p5_3b_decomposition.json:168246 `` "git_commit": "570f46050a6a6d1beeeae561aa94bb117ba0ad1e" ``
- `docs/data/p5_3b_nortg.json`: INFERRED from the packet and the run's own record; no command line or capture of the regeneration survives. The packet's worktree is /home/filip/rltraffic-p53b, on task/p5.3b-fix-round, and it says the file was regenerated from a clean tree at 82a41286; the run's runtime block records the working directory's HEAD as 82a41286 with git_dirty false. 82a41286 is a commit of that branch and was never main's tip (git rev-list --first-parent main), so the working directory was a tree checked out at it. The decomposition driver's next steps prescribe the regeneration from the now-clean worktree, into <worktree>/docs/data. Nothing records a PYTHONPATH that points elsewhere.
  - where the run started: docs/returns/P5.3b-fix.md:3 `` **Worktree:** `/home/filip/rltraffic-p53b` ``
  - where the run started: docs/returns/P5.3b-fix.md:521 `` Regenerated from a **clean** tree at `82a41286` ``
  - where the run started: offline/campaigns/p5_3b_decomp.sh@570f46050a6a:250 `` 2. From the now-CLEAN tree, regenerate the campaign artifact: ``
  - where the run started: offline/campaigns/p5_3b_decomp.sh@570f46050a6a:252 `` --out-dir <worktree>/docs/data report ``
  - where the run started: docs/data/p5_3b_nortg.json:41071 `` "git_commit": "82a41286b66a94487c927258cb2b614825ad342d" ``
  - where the run started: docs/data/p5_3b_nortg.json:41072 `` "git_dirty": false ``
- `docs/data/p5_3c_context_sweep.json`: The driver changes to the main tree and imports the code from its own worktree: the run worktree that amendment D.3 re-created at 9c4603c, whose path the driver's header prints (the packet quotes it from start 2, which ran in the same worktree). Start 3 ran at 9c4603c, completed, and wrote the report. Its report_code block (code commit, clean flag) is written by context_sweep._code_provenance, which runs git in the module's own directory, never the process's working directory.
  - where the run started: offline/campaigns/p5_3c_eval.sh@9c4603ca960e:89 `` MAIN=/home/filip/rltraffic ``
  - where the run started: offline/campaigns/p5_3c_eval.sh@9c4603ca960e:91 `` WORK_TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) ``
  - where the run started: offline/campaigns/p5_3c_eval.sh@9c4603ca960e:160 `` cd "$MAIN" ``
  - where the run started: offline/campaigns/p5_3c_eval.sh@9c4603ca960e:394 `` PYTHONPATH=$WORK_TREE "$PY" -P -m offline.context_sweep report ``
  - where the run started: docs/returns/P5.3c.md:167 `` the run worktree Amendment D.3 re-created at `9c4603c` ``
  - where the run started: docs/returns/P5.3c.md:174 `` WORK_TREE /home/filip/rltraffic-p53c-run ``
  - the code root's commit: docs/returns/P5.3c.md:183 `` It ran at `9c4603c` ``
  - the code root's commit: docs/returns/P5.3c.md:192 `` commit       9c4603ca960e7338da9b8c5c2a3677a1b0185524 ``
  - the record made at the time: docs/data/p5_3c_context_sweep.json:7107 `` "code_commit": "9c4603ca960e7338da9b8c5c2a3677a1b0185524" ``
  - the record made at the time: docs/data/p5_3c_context_sweep.json:7108 `` "code_dirty": false ``
  - the record made at the time: offline/context_sweep.py@9c4603ca960e:280 `` never the process CWD ``
  - the record made at the time: offline/context_sweep.py@9c4603ca960e:284 `` cwd=str(Path(__file__).resolve().parent), ``
  - the record made at the time: docs/returns/P5.3c.md:220 `` Its `report_code` block (`9c4603c ``
- `docs/data/p5_3c_train.json`: The training driver derives its WORK_TREE from its own location, changes to it and imports the code from it, so the working directory and the code root were one tree. Its header, captured at the time, prints that tree, /home/filip/rltraffic-p53c-run, and the commit 1f446f2 that every run record carries. The file's other commit, 8327128c, is the fenced timing run's record (P5.3c-C2.1), not a training run's.
  - where the run started: offline/campaigns/p5_3c_train.sh@1f446f236309:93 `` WORK_TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) ``
  - where the run started: offline/campaigns/p5_3c_train.sh@1f446f236309:157 `` cd "$WORK_TREE" ``
  - where the run started: offline/campaigns/p5_3c_train.sh@1f446f236309:333 `` PYTHONPATH=$WORK_TREE "$PY" -P -m offline.context_sweep train ``
  - where the run started: output/p5_3c_runs/train_capture.txt:1 (sha256 ca280f358ee9) `` === P5.3c training driver (train): WORK_TREE /home/filip/rltraffic-p53c-run ``
  - where the run started: output/p5_3c_runs/train_capture.txt:8 (sha256 ca280f358ee9) `` commit       1f446f2363092673dc5cf6d3ad95c59ed678276d ``
  - where the run started: docs/returns/P5.3c.md:143 `` | the sixty trainings (start `20260929T134954Z`) | `1f446f2` | ``
  - where the run started: docs/briefs/BRIEF_42_p5.3c_context_length.md:442 `` `WORK_TREE /home/filip/rltraffic-p53c-run` ``
- `docs/data/p7_3b_anchor_training.json`: SETTLED BY RECORDS UNDER output/, which the review names, and not by a packet line. The launcher (last modified 2026-09-18 21:01:38 +02:00, before the run started at 21:10:58) sets WORK_TREE=/home/filip/rltraffic-p73b, exports PYTHONPATH=$WORK_TREE, changes to it, refuses a dirty worktree and prints its commit; the capture holds that commit line and the copy of the artifact into that worktree's docs/data. The packet's run table gives the same start and commit.
  - where the run started: output/p7_3b_runs/train_anchor.sh:36 (sha256 fe30f8a2864e) `` WORK_TREE=/home/filip/rltraffic-p73b ``
  - where the run started: output/p7_3b_runs/train_anchor.sh:46 (sha256 fe30f8a2864e) `` export PYTHONPATH=$WORK_TREE ``
  - where the run started: output/p7_3b_runs/train_anchor.sh:52 (sha256 fe30f8a2864e) `` cd "$WORK_TREE" ``
  - where the run started: output/p7_3b_runs/train_anchor.sh:61 (sha256 fe30f8a2864e) `` REFUSING TO START: the worktree $WORK_TREE is DIRTY ``
  - where the run started: output/p7_3b_runs/train_capture.txt:3 (sha256 83a7e43e29d8) `` === commit b35216ca79737ed945b24655d0e19652708e00ab  started 2026-09-18T21:10:58+02:00 ``
  - where the run started: output/p7_3b_runs/train_capture.txt:25 (sha256 83a7e43e29d8) `` /home/filip/rltraffic-p73b/docs/data/ ``
  - where the run started: docs/returns/P7.3b.md:141 `` 2026-09-18T21:10:58+02:00 | `b35216c` ``
  - where the run started: docs/reviews/P7.3b.md:94 `` /home/filip/rltraffic/output/p7_3b_runs/train_anchor.sh ``
- `docs/data/p7_3c_finetune.json`: The driver changes to the main tree and imports the code from its own worktree. Each run's checkpoint records the code root's commit and dirty flag through few_shot._code_commit and _code_tree_dirty, which run git in the module's own directory, never the process's working directory. The thirty checkpoints' provenance blocks, each with git_commit 4211955 and git_dirty false, are copied into docs/inventory/r6_output_records.json (R6 (a)); the first is cited. offline/few_shot.py is flagged by the r7 block's grep only through a docstring that names runtime_provenance; it does not call it.
  - where the run started: offline/campaigns/p7_3c_finetune.sh@42119554ba69:68 `` MAIN=/home/filip/rltraffic ``
  - where the run started: offline/campaigns/p7_3c_finetune.sh@42119554ba69:70 `` WORK_TREE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P) ``
  - where the run started: offline/campaigns/p7_3c_finetune.sh@42119554ba69:136 `` cd "$MAIN" ``
  - where the run started: offline/campaigns/p7_3c_finetune.sh@42119554ba69:301 `` PYTHONPATH=$WORK_TREE "$PY" -P -m offline.few_shot train ``
  - where the run started: docs/returns/P7.3c.md:1572 `` from the run worktree `/home/filip/rltraffic-p73c-run` ``
  - the code root's commit: docs/returns/P7.3c.md:397 `` the run worktree at `42119554ba69` ``
  - the code root's commit: docs/returns/P7.3c.md:1333 `` all thirty runs are at commit `4211955` ``
  - the record made at the time: docs/inventory/r6_output_records.json:270 `` "git_commit": "42119554ba696f37022752d499acca90c22017cb" ``
  - the record made at the time: docs/inventory/r6_output_records.json:278 `` "git_dirty": false ``
  - the record made at the time: offline/few_shot.py@42119554ba69:305 `` never the process cwd: the driver's cwd is the MAIN tree ``
  - the record made at the time: offline/few_shot.py@42119554ba69:314 `` result = _git("rev-parse", "HEAD") ``
  - the record made at the time: offline/few_shot.py@42119554ba69:320 `` result = _git("status", "--porcelain") ``
- `docs/data/p8_4a_admission.json`: BRIEF_31's amendment A2 sent the working directory to the main tree, so the runtime block's git_commit (53e995d) is the main tree's HEAD, another task's branch (BL-2). The regeneration added code_provenance, which records the working directory and the code root apart, with the code root's commit cf569af and clean flags (offline/admission_probe.py at cf569af); the packet prints that commit and those flags.
  - where the run started: docs/data/p8_4a_admission.json:44564 `` "working_directory": "/home/filip/rltraffic" ``
  - where the run started: docs/data/p8_4a_admission.json:44558 `` "code_root": "/home/filip/rltraffic-p84a" ``
  - where the run started: docs/data/p8_4a_admission.json:44563 `` "pythonpath": "/home/filip/rltraffic-p84a" ``
  - where the run started: offline/admission_probe.py@cf569af49966:1563 `` "working_directory": str( ``
  - where the run started: docs/returns/P8.4a.md:502 `` another task's branch, containing none of this code ``
  - where the run started: docs/reviews/P8.4a.md:52 `` deliberately sent the CWD ``
  - the code root's commit: docs/returns/P8.4a.md:531 `` code_provenance.git_commit cf569af49966  git_dirty False ``
  - the record made at the time: docs/data/p8_4a_admission.json:44557 `` "code_dirty": false ``
  - the record made at the time: docs/data/p8_4a_admission.json:44559 `` "git_commit": "cf569af499668180eda010b92c13c336036b4a36" ``
  - the record made at the time: docs/data/p8_4a_admission.json:44560 `` "git_dirty": false ``
- `docs/data/p8_4b_g0_reference.json`: The run's own code_provenance block records the working directory and the code root as the same tree, /home/filip/rltraffic-p84b-g0, with an empty PYTHONPATH, at e4ba53c with clean flags (offline/admission_probe.py at e4ba53c records the working directory apart from the code root). The plan and the brief put the work in that worktree, not in the main tree.
  - where the run started: docs/data/p8_4b_g0_reference.json:1840 `` "working_directory": "/home/filip/rltraffic-p84b-g0" ``
  - where the run started: docs/data/p8_4b_g0_reference.json:1834 `` "code_root": "/home/filip/rltraffic-p84b-g0" ``
  - where the run started: docs/data/p8_4b_g0_reference.json:1839 `` "pythonpath": "" ``
  - where the run started: offline/admission_probe.py@e4ba53cb1eec:1563 `` "working_directory": str( ``
  - where the run started: docs/returns/P8.4b.md:9 `` `task/p8.4b-g0-engine-att-reference` ``
  - where the run started: docs/plans/p8.4b-g0.md:9 `` **Working tree:** `/home/filip/rltraffic-p84b-g0` ``
  - where the run started: docs/briefs/BRIEF_32_p8.4b_gate0_engine_att_reference.md:417 `` not in the main tree ``
  - where the run started: docs/reviews/P8.4b.md:130 `` The gate artifact is clean: `code_dirty: false` at `e4ba53c`. ``

Not checked, class S or N (29): `p4_3_p4_gate_effect_sizes.json`, `p4_3_probe.json`, `p4_3_rtg.json`, `p4_4_baselines.json`, `p4_4_training.json`, `p4_5_baselines.json`, `p4_5_selection.json`, `p4_6_declaration.json`, `p4_6_grid.json`, `p4_6_selection_diagnostics.json`, `p4_6_training.json`, `p4_7_declaration.json`, `p4_7_selection_diagnostics.json`, `p4_7_training.json`, `p4_dt_config.json`, `p4_gate.json`, `p4_heldout_thresholds.json`, `p4_k20_att_engine_rows.json`, `p4_secondary_training_draws.json`, `p4_training.json`, `p5_1_declaration.json`, `p5_1_grid.json`, `p5_2_declaration.json`, `p5_2_declaration_fixedtime.json`, `p5_2_declaration_mappo1000.json`, `p5_2_declaration_maxpressure.json`, `p5_2_declaration_random.json`, `p5_3a_rtg_probe.json`, `p8_4a_admission_escalated.json`.

## Gaps R1-R8 (section 6, as ruled)

| gap | what | ruling | state |
|---|---|---|---|
| R1 | no commit recorded | D, R1 (a), 2026-12-08: the commit from the packet, as support; nothing is recomputed | the add commit (history file) and the packets that name each file are recorded as support; the classes stay as ruled |
| R2 | a commit not in the repository | D, R2 (a), 2026-12-08: the point is marked as not checkable | - |
| R3 | a dirty tree recorded (5 files, 6 flags at the tag) | D, R3, 2026-12-08, with the rulings R3 and D9 of 2026-12-08 and 2026-12-09: classes are about the moment of a file's own writing ((r2) rejected); p8_4a_admission_escalated.json and p9_2_demand_shift_audit.json (c), as their writers define the flags; p9_2_demand_shift.json P(g); p4_k20_att_engine_rows.json: gate G-A26c reproduced its 500 K = 20 rows under == behind the clean-tree guard; p8_4b_rederivation.json: the cells re-rolled (p84b_measurement) | every action of the ruling has landed: the re-roll and the audit re-run of 2026-12-09 |
| R4 | no clean-tree evidence | D, R4 (a), 2026-12-08: the commit plus the review, as support. The P4-era files were written before the flag existed: dt_gate's git_dirty was added on 2026-08-28 (BRIEF_30 C2) | - |
| R5 | numbers computed outside the repository | D, R5 (a) and (a'), 2026-12-08: register_check.py becomes a module under offline/ and its JSON goes under docs/inventory/, with an ungated byte-for-byte test, problems 22 and 24 added to it (step 2, part D); the results check's tables and FACTS.md: (c), the paper track replaces those references | (a) and (a') landed in step 2, part D (2026-12-09): offline/register_check.py and docs/inventory/register_check.json, problems 22 and 24 under their own keys; the results check's tables R1-R8 and FACTS.md stay (c), for the paper track to replace |
| R6 | a source that exists only under output/ | D, R6 (a), 2026-12-08: the P9.1 commit-capture lines and the records' provenance blocks go into docs/inventory/ (step 2, part F); row 17: (c), with a note that its numbers come from the packet | (a) landed in step 2, part F (2026-12-12): docs/inventory/r6_output_records.json holds the commit-capture lines of the five P9.1 capture files (14 lines, 87 citations), the provenance blocks of p7_3c_finetune.json's 30 checkpoints, and the code commit and dirty flag of the 2,500 cells behind p8_1_context_sweep_cells.json, as a tally; P8.4b's cells are settled by the re-rolls (p84b_measurement); row 17 stays (c). No class moves in this commit: part C's packet says part F raises the question rather than moving a class (revision 15.5). The paper master's point 3 (2026-12-13) answers it with option (ii): the classes are derived again, so the five p9_1_* files take P(g), p7_3c_finetune.json takes P(a) on point 8's R7 check, which it passes, and p9_2_stage2_iql_t_pins.json stays S under R4 and R8; rows 5 and 22, whose only gap was R6, join the rows in the repository (revision 15.8) |
| R7 | a commit read from the working directory rather than the code root | D, R7 (a), 2026-12-08: the code root's commit is recorded beside it, from the packet, as support | checked file by file in the r7 block's files (the paper master's point 8, 2026-12-13): of the ten candidates R7 can lower, four started from another worktree, each with the code root's commit from its packet and the run's own record of it, and six did not; R7 changes no class. The 29 candidates of class S or N are not checked. |
| R8 | writer unidentified | D, R8 (a), 2026-12-08: the writer is named from the packet | named in each file's writer entry |

## Task 1.3: the baselines (9)

| method | configuration files | source | recorded decision | documents |
|---|---|---|---|---|
| DT | agent/DTAgent.py, docs/data/p4_dt_config.json, offline/dt_gate.py | untuned by a recorded decision | "nothing is swept" (`docs/plans/p4.md` sections 3.1–3.2); `docs/returns/P4.4.md` section 4.3 | docs/plans/p4.md 3.1; docs/plans/p4.md 3.2; docs/returns/P4.4.md 4.3 |
| BC | agent/OfflineBaselines.py, offline/a27_arms.py, offline/offline_baselines.py, offline/spatial_mixing.py | untuned by a recorded decision | "the DT's values, unchanged" (`docs/plans/p4.4.md` section 3.1); `docs/returns/P4.4.md` section 4.3 | docs/plans/p4.4.md 3.1; docs/returns/P4.4.md 4.3 |
| %BC, global (bc_top10) | docs/data/p4_4_training.json, offline/offline_baselines.py | untuned by a recorded decision | as BC; the 10 % fraction is registered (`PREREGISTRATION.md` section 7) | PREREGISTRATION.md 7; docs/returns/P4.4.md 4.3 |
| %BC, per intersection (bc_top10_perix) | offline/tier_sweep.py | untuned by a recorded decision | as BC; the arm is declared in BRIEF_27, Amendment C of 2026-08-18 | docs/briefs/BRIEF_27_p5.2_tier_sweep.md Amendment C; docs/PROJECT_PLAN.md 1b |
| IQL, registered (iql) | offline/offline_baselines.py | untuned by a recorded decision | "IQL ships with the published values above, unswept" (`docs/plans/p4.4.md` sections 3.4 and 3.5) | docs/plans/p4.4.md 3.4; docs/plans/p4.4.md 3.5; docs/plans/p8.3.md 1b |
| IQL without target dropout (iql_t) | docs/data/p9_1_iql_targets.json, offline/a27_arms.py | untuned by a recorded decision | as IQL; only the flag differs (A27(c)) | PREREGISTRATION.md 12 |
| MAPPO | agent/MAPPOAgent.py, experiments/configs/p2_1_mappo_nominal_060.json, experiments/configs/p2_1_mappo_nominal_1000.json, experiments/configs/p2_1_mappo_nominal_200.json, experiments/configs/p2_1_mappo_nominal_500.json, experiments/configs/p9_3_mappo_nominal_1000_hz4x4.json, experiments/registry.py | untuned by a recorded decision | "is satisfied by not tuning at all" (`docs/briefs/RUNSPEC_01_p2.1_mappo.md` sections 4 and 8); BRIEF_48 ("No MAPPO hyper-parameter search") | docs/briefs/RUNSPEC_01_p2.1_mappo.md 4; docs/briefs/RUNSPEC_01_p2.1_mappo.md 8; docs/briefs/BRIEF_48_p9.3_a27c_hz4x4.md 2 |
| MaxPressure | algorithms/max_pressure.py | untuned by a recorded decision | "reported as untuned because there is nothing to tune" (`PROJECT_PLAN` section 8, the Decisions Log row of 2026-08-08) | docs/PROJECT_PLAN.md 8 |
| fixed-time | docs/data/p9_3_fixed_time_ruling.json, offline/policies/fixed_time.py, offline/recollect_v11.py | a recorded tuning budget | `docs/data/fixed_time_sweep/README.md`, "Protocol"; `docs/plans/p9.3.md` section 4.3; BRIEF_48, Amendment C | docs/data/fixed_time_sweep/README.md Protocol; docs/plans/p9.3.md 4.3; docs/briefs/BRIEF_48_p9.3_a27c_hz4x4.md Amendment C |

- Fixed-time had a sweep of k and the learners had none, so the registration's section 6.3 equal budget is not met, in the comparator's favour: to the deviations table and to Methods. (the master's addition 2(a), 2026-12-08)
- Fixed-time's green splits are untuned by a recorded decision (DEFERRED 15), option (c). (the master's addition 2(b), 2026-12-08)
- The shared environment settings (delta_time 10, acyclic phases) are the environment's definition, not a method's configuration: outside task 1.3. Methods give them with their source (A17, transfer_gate.COLLECT_SETTINGS). (the master's addition 2(c), 2026-12-08)
- Fixed-time: the deviation from section 6.2 (k tuned on every scenario) and the k of every use (4 in the SUMO anchor, 6 in the demand shift) go to the deviations table and to Methods. Methods also give BRIEF_11 section 8.3(b)'s refused IQL sweep with its reason. (the master's addition F, 2026-12-08)

## Task 1.5: the cut list (46)

| # | scope | item | source | reason | kind | state | deviation from the registration |
|---|---|---|---|---|---|---|---|
| 1 | registered | H2: C2's registered 2×2 shift test, with its mechanism ablations (P6.1–P6.3) | section 2 (H2); section 4 (C2); A25(a); `PROJECT_PLAN` section 10, the cut order of 2026-08-14, cut 1; the author's ruling of 2026-09-28 (Decisions Log) | "C2's 2×2 is weeks of new tooling and training" (A25(a)); "C2's 2×2 (P6.1–P6.3) and P7.4 are OUT OF THIS PAPER" (2026-09-28) | recorded at the time | withdrawn from the confirmatory set; P6 cut | - |
| 2 | registered | the domain-randomised MAPPO arm, and its draw-cycling trainer | section 4 (C2); section 7; A25(a); DEFERRED 5 | "the domain-randomised MAPPO arm and the 2×2 campaign (P6.1–P6.3) were not built" (A25(a)); "Serves C2's 2×2, which is October." (DEFERRED 5) | recorded at the time | not run; **deviation from the registration** (G): section 7 registers it as "non-negotiable" | yes |
| 3 | registered | P7.4, the interface control | section 10; A25(b); `PROJECT_PLAN` section 6, P7.4; the ruling of 2026-09-28 | section 10's second trigger "is UNDECIDED, because only P7.4 could decide it" (A25(b)) | recorded at the time | not run | - |
| 4 | registered | the IPPO and DQN online baselines, which section 7 registers as "non-negotiable" | section 7; `PROJECT_PLAN` section 6, P5.2; BRIEF_27; DEFERRED 6, 7 and 8 | on grid4x4: "IPPO and DQN have never been trained on" (BRIEF_27); DEFERRED 6: "Nice-to-have for September"; 7 and 8: "Journal version"; elsewhere **recorded after the fact** (G): the author's reason of 2026-12-08 | recorded after the fact (2026-12-08) | not run; struck from P5.2; recorded as cut (G); **deviation from the registration** (G) | yes |
| 5 | registered | CQL, which section 7 registers as optional | section 7 | **nothing was owed** (G; Q15 (c)): section 7 registers it as optional; `docs/plans/p4.4.md` lists it out of scope ("spatial mixing (P5.1) · CQL") | nothing was owed | not run; nothing owed (G) | - |
| 6 | registered | the ε-noised MAPPO and DQN(CNN) source policies | section 4 (C1) | **recorded after the fact** (G): the author's reason of 2026-12-08 | recorded after the fact (2026-12-08) | not run (the corpus tiers are random, fixed-time, MaxPressure and MAPPO 60, 200, 500 and 1000); recorded as cut (G) | - |
| 7 | registered | a "converged" MAPPO checkpoint | section 4 (C1); A3; DEFERRED 14 | "the criterion failed at B=1000 and the label buys nothing C1 needs" (DEFERRED 14) | recorded at the time | declined (2026-08-06) | - |
| 8 | registered | the C1 learners on cologne3, a headline scenario of section 4 | section 4 | no run record, and no cut record until **recorded after the fact** (G): the author's reason of 2026-12-08. P5.2 left it out (row 35); P7.0 set it aside under DEFERRED 23 (`p7_0_gate.json#/deferred_23`) | recorded after the fact (2026-12-08) | not run; recorded as cut (G) | - |
| 9 | registered | H1's confirmatory test: Spearman ρ per headline scenario | section 2 (H1); A25(e) lists H1 among "the families that are tested (H1, H3, H4)" | no run record, and no cut record until **recorded after the fact** (G): the author's reason of 2026-12-08 | recorded after the fact (2026-12-08) | not run; recorded as cut (G) (table H: H1.1 `not computed`; Q12 (a), A9) | - |
| 10 | registered | the PressLight-reward robustness appendix | section 3.3 | **recorded after the fact** (G): the author's reason of 2026-12-08 | recorded after the fact (2026-12-08) | not run; recorded as cut (G) | - |
| 11 | registered | the reward safety latch (P2.3), "registered as a reversal rule" | section 3.3; `PROJECT_PLAN` section 6, P2.3 (unticked) | **recorded after the fact** (G): the author's reason of 2026-12-08 | recorded after the fact (2026-12-08) | not run; recorded as cut (G) | - |
| 12 | registered | a CO₂ proxy "where the backend supplies one" | section 3.2 | **recorded after the fact** (G): the author's reason of 2026-12-08 | recorded after the fact (2026-12-08) | not run ("co2" and "emission" appear nowhere in `docs/data` or `offline/`); recorded as cut (G) | - |
| 13 | registered | section 3.1's co-reported counts, and its > 5 % validity condition | section 3.1; A4; A5 | "Contract C8 makes that impossible for any cell involving a MAPPO checkpoint" (A4); "A4 mistook a control outcome for a population size" (A5) | recorded at the time | replaced by `vehicle_count` (A4); the condition withdrawn (A5) | - |
| 14 | registered | the licence audit before the public release claim, and P2.3's dataset-stats notebook | section 11.7; `PROJECT_PLAN` section 6, P2.3 (unticked) and P10.0 | **not a cut** (G): the public release of the data needs it (the paper plan's module 12, P10.0); the GitHub–Zenodo release integration "stays OFF until it is done" (P2.3) | open, not a cut | **open** (G) | - |
| 15 | registered | P2.4, the corpus linter, beyond DEFERRED 59 and 60 | section 5; `PROJECT_PLAN` section 10, the re-cut of 2026-08-30, cut 1 | "The rest is infrastructure, not a result." | recorded at the time | cut | - |
| 16 | registered | the exposure control on hz1x1, and the matched-exposure `bc_top10` there | A27(b); DEFERRED 115 | "it is not re-run here, and the paper states it" (A27(b)); "Not run in A27 (scope; the author's ruling matched the grid only)." (DEFERRED 115) | recorded at the time | not run | - |
| 17 | registered | the mixture pair `mappo1000 + mappo200`, and the R2 overlap mixture | A27(e); DEFERRED 46 | "repeats Q1's tautology at every proportion" (A27(e)) | recorded at the time | replaced by the tier `mix_m1000_m500` | - |
| 18 | registered | changing `departLane` | A27(f); DEFERRED 116 | "it is not changed, and it is named as a limitation" (A27(f)); "changing it would be a configuration change under A15 and is refused for this round" (DEFERRED 116) | recorded at the time | not run | - |
| 19 | registered | `iql_t` at 100,000 steps, a fifth arm | A27(g) | "(a fifth arm would be a new design, not A8(b)'s)" | recorded at the time | not run (A8(b)'s four arms ran) | - |
| 20 | registered | for the demand shift: a probe arm, and a fixed-time re-tune | A27(h) | "no probe arm"; "NOT re-tuned — stated" | recorded at the time | narrowed | - |
| 21 | registered | the spatial DT on hz4x4 | A27(i) | "(already out)"; the reason: **recorded after the fact** (G): the author's reason of 2026-12-08 | recorded after the fact (2026-12-08) | cut | - |
| 22 | registered | the k = 200 anchor on grid4x4 | A24(g)(i) | "Clause 3 does not need it, because its gap is to MaxPressure" | recorded at the time | narrowed: it "stays hz1x1-only" | - |
| 23 | registered | on grid4x4: the `naive` arm, the `random` anchor, `b_max` and Rule A | A24(g)(ii); A21; A20(b) | "the two dropped arms answer other questions that hz1x1 already answered" (A24(g)(ii)) | recorded at the time | narrowed | - |
| 24 | registered | on grid4x4: a second subject, and the spatial DT | A24(g)(iii); A20(a) | "The one-subject decision is forced by the disk, not by taste" (A24(g)(iii)) | recorded at the time | narrowed; not run | - |
| 25 | registered | the hz1x1 few-shot curve: A18(d) with its secondary B, and A19(b)'s expectation | A24(h); `PROJECT_PLAN` section 6, P7.3c, and section 8; `A27_DEVIATIONS` R4 | "it stays registered, deferred and not cancelled, and the paper says whether it ran" (A24(h)); "four days to show that fine-tuning on a weaker teacher hurts is the least valuable item on the list" (P7.3c) | recorded at the time | deferred, not cancelled (the author, 2026-09-18) | - |
| 26 | registered | H3's clause 3 on hz1x1 | A19(a) | "That gap does not exist, so clause 3 is not tested and cannot fail" | recorded at the time | not run, VOID (table H: H3.3-hz1x1, Q3) | - |
| 27 | registered | a SUMO online anchor | A18(b); `PROJECT_PLAN` section 6, P11.8 | "That is 2–3 days of design before the first episode" (A18(b)) | recorded at the time | deferred to P11 | - |
| 28 | registered | cologne1 and cologne3 as C3 targets, with their parity files (4 of the 6 registered pairs survive) | section 4 (C3); A15(f); DEFERRED 74 and 75(c) | "topology-level alignment is design work and the author's call" (A15(f)) | recorded at the time | narrowed; DEFERRED 74 open | - |
| 29 | registered | hangzhou_4x4 gudang as a C3 target | A15(g) | "and no parity file" | recorded at the time | not a target ("audited, NOT a target") | - |
| 30 | registered | natively authored pairs, and the converter-gap measurement | A14; `PROJECT_PLAN` section 6, P11.5 | "No pair in this repository is natively authored in both backends" (A14); "without a natively authored pair the converter gap cannot be separated from the engine gap" (P11.5) | recorded at the time | withdrawn (its premise); narrowed into CAP | - |
| 31 | registered | A11's gate criterion (3) | A12 | "UNSATISFIABLE BY CONSTRUCTION and is REPLACED, before any gate number exists" | recorded at the time | replaced | - |
| 32 | registered | Rule L's comparator source read | A11; `PROJECT_PLAN` section 10 lists it as "NEVER CUT" | **recorded after the fact** (G): the author's reason of 2026-12-08; "the comparator source read of Rule L has not begun" (A11) | recorded after the fact (2026-12-08) | not run; recorded as cut (G); **deviation from the registration** (G): `PROJECT_PLAN` lists it as "NEVER CUT" | yes |
| 33 | registered | P4.5's ten `delta_verdict` re-derivations | A11(d)(2); DEFERRED 66 | "SAFE TO DEFER BECAUSE THE ANSWER IS ALREADY KNOWN" | recorded at the time | deferred | - |
| 34 | planned | P8.1's breadth: the general harness work | `PROJECT_PLAN` section 10, the re-cut of 2026-08-30, cut 2 | "cut no. 2 dropped the general harness work" | recorded at the time | narrowed | - |
| 35 | planned | P5.2 on hz4x4 and on cologne3 | `PROJECT_PLAN` section 6, P5.2; BRIEF_27 | "`hangzhou_4x4` was STRUCK on measurement (no corpus exists)" (P5.2); "on cologne3 the graph IS the identity, so `dt_spatial` and `dt_nomix` are THE SAME" (BRIEF_27) | recorded at the time | narrowed (hz4x4 later ran in P9.3) | - |
| 36 | planned | the Rule R gate on cologne3 | `PROJECT_PLAN` section 6, P8.4b; BRIEF_32 | "only 11 draws are materialised and it is absent from" (BRIEF_32) | recorded at the time | not run: it "remains ungated" | - |
| 37 | planned | P11.1–P11.4, P11.6 and P11.7, the stretch items | `PROJECT_PLAN` section 6, P11 | "Revisit only once P10.2 is submitted." | recorded at the time | deferred | - |
| 38 | planned | the MAPPO horizon re-evaluation on draws 1000–1099 | DEFERRED 3 | "Needs the P8.0 horizon reader wired to `_load_agent`." | recorded at the time | open; due "Before the online MAPPO baseline is *reported*" | - |
| 39 | planned | the cologne3 peak-vehicle re-measurement | DEFERRED 12 | "figure is contradicted by a reproducible measurement" | recorded at the time | open | - |
| 40 | planned | Webster-style green splits | DEFERRED 15 | "Declared limitation; only cycle length is tuned." | recorded at the time | not run | - |
| 41 | planned | a DT architecture sweep | DEFERRED 52 | "Scope if run: `n_head ∈ {1,4,8}` × `n_layer ∈ {3,6}` on one tier" | recorded at the time | open | - |
| 42 | planned | P5.3b's leftovers, MJ-5's seed-level CI among them | DEFERRED 73 | "do them with P10's draft, not before" | recorded at the time | deferred | - |
| 43 | planned | the state-coverage table rebuild | DEFERRED, "Superseded tables to rebuild" | "`fixedtime` diversity was measured on `k=4`, now `k=6/1/3`." | recorded at the time | deferred; no rebuild record found | - |
| 44 | planned | P8.3's absolute normalised score, and the quantisation ceiling | `docs/returns/P8.3.md` | "holds R-D while narrowing the claim to relative comparisons"; "My Gate C design was invalid" | recorded at the time | not run | - |
| 45 | planned | P4.5's size-matched 20-stream arm | `docs/returns/P4.5.md` | only "is not in this task's fence"; the reason: **recorded after the fact** (G): the author's reason of 2026-12-08 | recorded after the fact (2026-12-08) | not run; recorded as cut (G) | - |
| 46 | planned | P7.3b's `random` arm re-roll | `docs/returns/P7.3b.md` | "re-rolled; ρ's denominator is fixed-time and MaxPressure" | recorded at the time | not run | - |

### Cuts that did not fire

- **A27(a)-order.** A27(a)'s cut order (4 -> 7 -> 6) was not applied.
- **2026-08-14-cut-3.** Cut 3 (P7.0) of the cut order of 2026-08-14 did not fire, and P7.0 ran.
- **2026-08-14-cut-2.** Cut 2 (P5.2's breadth) of the cut order of 2026-08-14 did not fire, inferred from P5.2's existing artifacts: its four tier declarations (p5_2_declaration_fixedtime, _mappo1000, _maxpressure and _random) and its results (p5_2_statements.json). No record exists either way (the master's addition 3, 2026-12-08).
- **2026-08-30-cut-3.** Cut 3 (P5.3c) of the re-cut of 2026-08-30 was cut and then run, under A25(c) and A26 (p5_3c_context_sweep.json).
- **point-8-hz4x4.** Point 8 (hz4x4) was dropped at the hard stop and then restored (A27_DEVIATIONS D7, D8); P9.3 ran and merged (p9_3_hz4x4.json).

## The register's status table and the seven disagreements (ruling B)

| hypothesis | the register's status | rows |
|---|---|---|
| H1 | Its registered test (a Spearman correlation per headline scenario) concerns the first clause; it was not computed, and the tiers were never labelled by normalised return (part F, F6 and F8). It is reported as registered and not computed, in the limitations and in part F (question 5, option (a), DEC02). The second clause ("stitching") has no registered test; descriptively it is not supported (row 5). | 5 and 26, descriptive only |
| H2 | Not tested (A25, made before any H2 datum existed). | none; row 24 is not H2 |
| H3 | Better than fixed-time: holds on both scenarios (rows 9 and 10, registered tests). Worse than MaxPressure: refuted on the single intersection, dependent on the MaxPressure variant on the grid. Closing the gap: void on the single intersection (A19), met on the grid against the registered MaxPressure and void against the lane-once one; the single-intersection few-shot curve was not run. The DT trained in the target simulator, the registered end of the transfer curve, is reported beside the zero-shot point (row 30). The DT retrained on the corrected 50 % mixture, exploratory and added after results, gives the same readings as the original subject (rows 9 and 14). | 9, 10, 14, 15, 30 |
| H4 | Refuted (outcome iii). | 8 |

| # | hypothesis | the register | the inventory | ruling |
|---|---|---|---|---|
| D1 | H2 | Not tested (A25, made before any H2 datum existed) | withdrawn (A25(a)) | B, 2026-12-08: the inventory's withdrawn stands; the register's table will read "withdrawn (A25(a)), not tested" |
| D2 | H3 | clause 2 on the grid: dependent on the MaxPressure variant on the grid | H3.2-grid: not computed (A20(e); ruling A3) | B, 2026-12-08: the registered record first; the readings beside it labelled A27(f) |
| D3 | H3 | clause 3 on the grid: met against the registered MaxPressure and void against the lane-once one | H3.3-grid: confirmed (A24(d) criterion (i) MET) | B, 2026-12-08: as D2 |
| D4 | H3 | one combined sentence for H3 | per-clause rows only (A24(f): no whole-H3 verdict) | B, 2026-12-08: as D2; the clauses as registered come first |
| D5 | H1 | second clause: descriptively it is not supported (row 5) | H1.2: not computed (no registered test; ruling A2) | B, 2026-12-08: H1 together with row 31 |
| D6 | H4 | agrees | H4: refuted (A26(d) outcome (iii)) | B, 2026-12-08: no change |
| D7 | H1 | the status table links H1 to rows 5 and 26 | H1.2 to rows 5 and 31; H1.1 to row 26, descriptive only | B, 2026-12-08: the register's table will name H1 together with row 31 |

## CI records

- #599 (46488944336, at 1c0b260): the record that CI ran tests/test_p8_1_recompute.py (the master's addition 6, 2026-12-08), cited as support for P(d)
- #600 (47681144243, at d5a489d526d3): support for P(d), per the session report of 2026-12-06; its evidence was not copied, by the author's decision of 2026-12-06
