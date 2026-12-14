# Architecture

This repository is a research codebase for offline multi-agent reinforcement learning in traffic signal control. It
has two layers. The platform runs signal-control experiments on three traffic simulators behind one API. On top of
it, `offline/` holds the paper's contribution: corpora of signal-control episodes collected from behaviour policies of
graded quality; a Decision Transformer, one model per intersection with an optional spatial mixing layer, trained on
them; offline baselines (behaviour cloning, filtered behaviour cloning and implicit Q-learning); and the experiments
that compare them in CityFlow and carry the trained models to SUMO.

Every number the paper reports comes from a tracked result file under `docs/data/` or from
`docs/inventory/register_check.json`. The evidence inventory, `docs/inventory/evidence_inventory.md`, gives each of
those files its writer, the commit it was produced at, the evidence that the tree was clean, its seeds and draws, and
whether it can be regenerated today; and it gives each registered hypothesis, prediction, expectation, gate and stop
rule of `PREREGISTRATION.md` its status. `REPRODUCIBILITY.md` is the procedure that regenerates the summary result
files from a fresh clone. The test `tests/test_outside_reader_docs.py` keeps this file in step: every path it names
exists, and every file under `docs/data/` sits, once, in the row of the module the inventory names as its writer.

## The platform

| package | what it does |
|---|---|
| `envs/` | CityFlow, SUMO and MOSS behind one environment API. One decision step renders yellow, all-red and green phases whose durations sum to the decision interval; `reset` returns `info` only, and `step` returns the reward first. |
| `utils/` | parses each simulator's road network into backend-neutral topology (`RoadnetInfo`, `IntersectionInfo`). |
| `states/`, `metrics/`, `rewards.py` | named observation blocks, metrics and reward functions, shared by the three backends and resolved by name. |
| `algorithms/` | the MaxPressure and random controllers. |
| `agent/` | the learners: online DQN, IPPO and MAPPO (MAPPO also supplies a behaviour tier of the corpora), and the offline learners in `agent/DTAgent.py` (the Decision Transformer), `agent/SpatialDTAgent.py` (with the spatial mixing layer) and `agent/OfflineBaselines.py` (behaviour cloning and per-intersection IQL). |
| `experiments/` | the JSON-configured environment × agent × seed harness, `experiments/run.py`. |

## The offline pipeline

| stage | modules |
|---|---|
| demand | `offline/flow_randomizer.py` draws seeded demand for CityFlow scenarios, renderable to SUMO; `offline/materialise_draws.py` writes the draws as runnable scenario directories. |
| corpora | `offline/collect.py` runs one collection; `offline/trajectory_logger.py` writes its episodes in the corpus format (version 1.1); `offline/policies/` holds behaviour policies, fixed-time among them. |
| training data | `offline/dataset.py` turns episode files into per-intersection context windows; `offline/joint_windows.py` groups them into joint windows, one decision instant and every intersection. |
| metric | `offline/horizon_metric.py` reads the registered primary metric, the average travel time at the episode horizon (`PREREGISTRATION.md`, A1). |
| CityFlow to SUMO | `offline/transfer_gate.py` (the dynamics-shift gate), `offline/parity.py` (vehicle-parameter parity), `offline/backend_alignment.py` (the movement-keyed adapter), `offline/conversion_audit.py` (the conversion audit protocol) and `offline/aligned_env.py` (the only route by which a SUMO observation reaches a CityFlow-trained model). |
| evidence | `offline/evidence_inventory.py` (the inventory), `offline/register_check.py` (the claims register's numbers), `offline/reproduce.py` (the regeneration that `REPRODUCIBILITY.md` runs), `offline/r6_output_records.py` and `offline/p8_4b_remeasure.py`. Their outputs are under `docs/inventory/`. |

## The result files and their writers

Each row names a module, what it does, and the result files under `docs/data/` whose writer the inventory says it is
(table F of `docs/inventory/evidence_inventory.md`, its writer column). The rows follow the project's tasks.

| writer | what it does | result files under `docs/data/` |
|---|---|---|
| `experiments/run.py` | P0: the platform's harness, run for the baselines | `p0_baselines/results.json` |
| `offline/att_ladder.py` | P2.6: the registered metric per behaviour tier and scenario, from the v1.1 corpus | `att_ladder_v11.json` |
| `offline/dt_gate.py` | P4: trains the Decision Transformer and evaluates the registered P4.2 gate | `p4_dt_config.json`, `p4_gate.json`, `p4_heldout_thresholds.json`, `p4_secondary_training_draws.json`, `p4_training.json` |
| `offline/rtg_calibration.py` | P4.3: probe-calibrated return prompting, ablated in-domain | `p4_3_p4_gate_effect_sizes.json`, `p4_3_probe.json`, `p4_3_rtg.json` |
| `offline/offline_baselines.py` | P4.4 and P4.5: BC, %BC and IQL against the DT, paired | `p4_4_baselines.json`, `p4_4_training.json`, `p4_5_baselines.json`, `p4_5_selection.json` |
| `offline/method_tier_grid.py` | P4.6 and P4.7: four offline methods across the data-quality ladder | `p4_6_declaration.json`, `p4_6_grid.json`, `p4_6_selection_diagnostics.json`, `p4_6_training.json`, `p4_7_declaration.json`, `p4_7_selection_diagnostics.json`, `p4_7_training.json` |
| `offline/mixture_tiers.py` | P4.7: the mixture tiers, the grid's second phase | `p4_7_grid.json` |
| `offline/spatial_mixing.py` | P5.1: the spatial mixing layer on grid4x4 | `p5_1_declaration.json`, `p5_1_grid.json` |
| `offline/tier_sweep.py` | P5.2: the spatial layer across the grid4x4 ladder, and the head-count 2 × 2 | `p5_2_declaration.json`, `p5_2_declaration_fixedtime.json`, `p5_2_declaration_mappo1000.json`, `p5_2_declaration_maxpressure.json`, `p5_2_declaration_random.json` |
| `offline/iql_correction.py` | P5.2b: the IQL random-tier correction, one registered cell re-run | `p5_2b_iql_correction.json` |
| `offline/tier_statements.py` | P5.2c: P5.2's registered statements, scored on every tier | `p5_2_statements.json` |
| `offline/spatial_footprint.py` | P5.4: the spatial layer's footprint in the trained models | `p5_2_spatial_footprint.json` |
| `offline/rtg_ablation.py` | P5.3a: a teacher-forced sensitivity probe of the return prompt | `p5_3a_rtg_probe.json` |
| `offline/nortg_decomposition.py` | P5.3b: the DT without a return prompt, and A13(b)'s three-component decomposition | `p5_3b_decomposition.json`, `p5_3b_nortg.json` |
| `offline/context_sweep.py` | P5.3c: H4's context-length sweep | `p4_k20_att_engine_rows.json`, `p5_3c_context_sweep.json`, `p5_3c_train.json` |
| `offline/transfer_gate.py` | P7.0: the CityFlow-to-SUMO dynamics-shift gate | `p7_0_gate.json` |
| `offline/backend_alignment.py` | P7.1: the adapter's tables, the metric freeze and the conversion audit | `p7_1_canonical_order.json`, `p7_1_conversion_audit.json`, `p7_1_metric_freeze.json`, `p7_1_paired_scenarios.json` |
| `offline/transfer_calibration.py` | P7.2b: the SUMO probe and the cross-domain return-prompt calibration | `p7_2b_calibration.json`, `p7_3d_calibration.json` |
| `offline/transfer_curve.py` | P7.3: the zero-shot transfer and the few-shot curve on SUMO | `p7_3a_zero_shot.json`, `p7_3a_zero_shot_stage1.json`, `p7_3b_anchor.json`, `p7_3c_grid4x4.json`, `p7_3d_grid4x4.json`, `p7_3d_reference_cells.json` |
| `offline/anchor_training.py` | P7.3b: the transfer curve's full-retrain anchor | `p7_3b_anchor_training.json` |
| `offline/few_shot.py` | P7.3c: the warm-start fine-tune on grid4x4 | `p7_3c_finetune.json` |
| `offline/materialise_draws.py` | the draws as scenario directories, and their CAP(E) report | `p7_3d_cap_e.json` |
| `offline/rederive_anchors.py` | P8.0: the sanity anchors, re-derived under the registered metric (A1) | `p0_baselines_horizon/PROVENANCE.md`, `p0_baselines_horizon/results.json`, `p0_baselines_horizon/summary.csv` |
| `offline/final_statistic.py` | P8.1: the final statistic, a hierarchical bootstrap over seeds and draws | `p8_1_context_sweep_cells.json`, `p8_1_final_statistic.json` |
| `offline/compute_table.py` | P8.2: parameters, training cost and decision latency | `p8_2_compute.json` |
| `calibration/d4rl_adapter.py` | P8.3: the external IQL calibration on D4RL | `p8_3_d4rl_calibration.json`, `p8_3_gates.json` |
| `offline/admission_probe.py` | P8.4a: how many vehicles each arm admits into the network | `p8_4a_admission.json`, `p8_4a_admission_escalated.json` |
| `offline/engine_att_reference.py` | P8.4b, Gate 0: an independent reference for CityFlow's average travel time | `p8_4b_g0_reference.json` |
| `offline/att_rederivation.py` | P8.4b: the ATT-based verdicts re-derived under both metric definitions | `p8_4b_rederivation.json`, `p8_4b_rederivation_preflight.json` |
| `offline/corrective_report.py` | P9.1: the corrective round's five artifacts (A27) | `p9_1_budget.json`, `p9_1_exposure_parity.json`, `p9_1_iql_targets.json`, `p9_1_mixture.json`, `p9_1_random_fresh.json` |
| `offline/demand_shift.py` | P9.2: the exploratory demand shift and its flow audit (A27(h)) | `p9_2_demand_shift.json`, `p9_2_demand_shift_audit.json` |
| `offline/sumo_anchor_rescore.py` | P9.2: the aligned reference arms, and every transferred DT re-scored beside the record (A27(f)) | `p9_2_sumo_anchors.json` |
| `offline/hz4x4_ladder.py` | P9.3 (A27, point 8): hangzhou_4x4_gudang's ladder: pre-flight, fixed-time sweep, corpus checks, the A11 gate, declaration and results | `p9_3_corpus_verify.json`, `p9_3_corpus_verify_fixedtime.json`, `p9_3_corpus_verify_random_fresh.json`, `p9_3_d5_definition_check.json`, `p9_3_declaration.json`, `p9_3_engine_att_gate.json`, `p9_3_fixed_time_ruling.json`, `p9_3_fixed_time_sweep.json`, `p9_3_hz4x4.json`, `p9_3_old_cells.json`, `p9_3_preflight.json`, `p9_3_teachers.json` |
| `offline/p9_4_report.py` | P9.4: a second transferred DT, exploratory, added after the results | `p9_4_cityflow.json`, `p9_4_declaration.json`, `p9_4_training.json`, `p9_4_zero_shot.json` |
| no recorded writer | the inventory records no writer module | `fixed_time_sweep/README.md`, `p0_baselines/summary.csv`, `p9_2_stage2_iql_t_pins.json` |
