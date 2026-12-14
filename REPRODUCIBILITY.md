# Reproducing the summary result files

This file is the procedure behind gate R1.1 of the paper plan's module 1 (reproduction): in a fresh clone, one
command regenerates the summary result files from committed records, without training and without running a traffic
simulator, and every regenerated file is byte-identical to the committed one. The paper takes its numbers from two of
them: `docs/data/p8_1_final_statistic.json` (the final statistic, a hierarchical bootstrap over training seeds and
demand draws) and `docs/inventory/register_check.json` (the claims register's numbers, recomputed from `docs/data`).
The other three are the files whose writers regenerate them today from committed files. The procedure then lists
every other result file under `docs/data`, with the reason it is not regenerated, and runs the check that keeps the
evidence inventory, `docs/inventory/evidence_inventory.md`, in step with the repository.

You need Python 3.12, git, a POSIX shell and network access for the installation. You do not need a GPU, a traffic
simulator, the campaigns' raw outputs (episode records and checkpoints, which are not part of the repository) or the
paper's sources. The test `tests/test_outside_reader_docs.py` keeps this file in step with the repository: the sizes
and sums of section 2 with the committed files, the list of section 3 with the inventory, and the package versions
with `requirements-frozen.txt`, the record of the environment that produced the numbers.

## 1. The procedure

Paste the block into a shell. It creates three new things and changes nothing else: the clone `rltraffic-repro`, a
virtual environment beside it, and a temporary directory for the regenerated files. To check a particular commit,
for example the one a paper cites, run `git checkout <commit>` right after `cd rltraffic-repro`; the sizes and sums in
section 2 are those of the files at the commit that holds this version of this file.

```bash
git clone https://github.com/RusieckiFilip/rltraffic.git rltraffic-repro
cd rltraffic-repro
python3.12 -m venv ../rltraffic-repro-venv
. ../rltraffic-repro-venv/bin/activate
python -m pip install numpy==2.5.1 gymnasium==1.3.0
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
python -m offline.reproduce --out-root "$OUT"
for f in docs/data/p8_1_final_statistic.json docs/inventory/register_check.json \
         docs/data/p5_2_declaration.json docs/data/p7_1_canonical_order.json \
         docs/data/p7_1_paired_scenarios.json; do
  cmp "$f" "$OUT/$f" && echo "identical: $f"
done
(cd "$OUT" && sha256sum docs/data/p8_1_final_statistic.json docs/inventory/register_check.json \
                        docs/data/p5_2_declaration.json docs/data/p7_1_canonical_order.json \
                        docs/data/p7_1_paired_scenarios.json)
python -m offline.evidence_inventory check
git status --porcelain
```

The CPU build of torch is enough. `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` pin the numerical libraries to one
thread, as every run of this repository does. What the block prints, in order:

1. From `python -m offline.reproduce --out-root`: one line per file, `regenerated <path> (<bytes> bytes, sha256 <sum>)`,
   with the sizes and sums of section 2; then `never rewritten: docs/data/p7_1_conversion_audit.json` (section 2
   says why); then the 90 files of section 3, each with its regeneration class.
2. From the loop: `identical: <path>` for each of the five files. If a file differs, `cmp` names the first differing
   byte instead.
3. The five sums of section 2. On macOS, use `shasum -a 256` in place of `sha256sum`.
4. From `python -m offline.evidence_inventory check`: `0 problems` (section 4).
5. From `git status --porcelain`: nothing. The clone is unchanged.

In our run on a laptop the command took under a minute and the check under half a minute; the installation, which
downloads torch, takes longer.

The gate's own wording rewrites the files in place: `python -m offline.reproduce` without `--out-root`, then
`git diff --exit-code`, which must print nothing and exit 0. The block above writes elsewhere instead, so that each
comparison is explicit and the clone stays untouched.

## 2. The five regenerated files

| file | bytes | sha256 |
|---|---|---|
| `docs/data/p8_1_final_statistic.json` | 373400 | `0cb157a5de294f97b3252cd38c3c3347e6317f3072b33fad9dea99e199349e9c` |
| `docs/inventory/register_check.json` | 60869 | `21c2916dc8b54a4c986bf7fea29de5975e649498bfa9720ea441bad159bf8af2` |
| `docs/data/p5_2_declaration.json` | 11492 | `b0c195363a9ac90411a95c0256451572495d4362bde8ab9f7911cb2dc451e6c6` |
| `docs/data/p7_1_canonical_order.json` | 67289 | `3b50a3917faba4bd02cc65a6079455f79be88f3253d4047eb5fc7e70525f4e13` |
| `docs/data/p7_1_paired_scenarios.json` | 235631 | `9550cd3f8e0b555ac54a1a94f240605c4e30dde202df20f0f8c2517b622623e4` |

How each is made (the docstring of `offline/reproduce.py` gives the details):

- `docs/data/p8_1_final_statistic.json`: the bootstrap of `offline/final_statistic.py` over the committed records,
  with the plan's seeds and replicate count. Its `provenance` block (the commit the file was computed at, which git
  supplies when the file is written) is copied from the committed file, because the computation does not produce it.
- `docs/inventory/register_check.json`: `offline/register_check.py` over `docs/data`.
- `docs/data/p5_2_declaration.json`: `python -m offline.tier_sweep --out-dir DIR declare-campaign`.
- `docs/data/p7_1_canonical_order.json` and `docs/data/p7_1_paired_scenarios.json`:
  `python -m offline.backend_alignment --repo-root . --out-dir DIR tables`. The same command also writes
  `docs/data/p7_1_conversion_audit.json`, which `offline.reproduce` never rewrites: in a fresh clone that audit loses
  its grid4x4 pair, because the RESCO candidates it reads are not in the repository (class N-local in section 3).

On every push, CI runs `tests/test_reproduce.py`, which runs the same command into a temporary directory and compares
the bytes, and `tests/test_p8_1_recompute.py`, which rebuilds the final statistic.

## 3. The 90 files the command does not regenerate

Each file's regeneration class and reason are the inventory's (`docs/inventory/evidence_inventory.md`, table F), and
`python -m offline.reproduce` prints the same list with the same classes. Section 13.2 of
`docs/plans/evidence_inventory.md` defines the classes. Those that occur here:

- `N-output`: needs the campaigns' records under `output/`, which are not in the repository.
- `N-corpus`: needs a corpus that is not committed (`datasets_v11`, or the D4RL file); no training.
- `N-train`: needs training.
- `N-ckpt`: needs checkpoints that are not committed, four of them with a CityFlow run; no training.
- `N-local`: needs gitignored inputs outside `output/` (`scenarios/draws`, the RESCO grid4x4 clone).
- `N-sim`: needs simulator runs, without training.
- `N-hand`: written by hand, or a recorded ruling.
- `N-prov`: committed inputs, no simulator and no training; the values reproduce, but the writer's write-time
  provenance (commit, machine, dirty flag) changes the bytes.

Whether each file was produced on committed code, and at which commit, is the inventory's table F (its classes P(d)
to N); its table H gives, for every registered hypothesis, prediction, expectation, gate and stop rule, its status
and the files it rests on.

| file | class | reason |
|---|---|---|
| `docs/data/att_ladder_v11.json` | `N-corpus` | `att_ladder --json-out ...` reads the corpus episodes (not committed) |
| `docs/data/fixed_time_sweep/README.md` | `N-hand` | hand-written; no packet names its author |
| `docs/data/p0_baselines/results.json` | `N-train` | `experiments/run.py experiments/configs/p0_baselines.json` trains MAPPO (CityFlow); copied by hand |
| `docs/data/p0_baselines/summary.csv` | `N-train` | the same run; a pure function of the committed `results.json` exists (`experiments/report.py`), no command |
| `docs/data/p0_baselines_horizon/PROVENANCE.md` | `N-train` | `rederive_anchors` trains MAPPO; `_provenance_md` could build it from `results.json`, no command; embeds a time |
| `docs/data/p0_baselines_horizon/results.json` | `N-train` | `rederive_anchors` trains MAPPO (CityFlow); embeds `generated_utc` and `git_hash` |
| `docs/data/p0_baselines_horizon/summary.csv` | `N-train` | `rederive_anchors`; `_summary_csv` could build it from `results.json`, no command |
| `docs/data/p4_3_p4_gate_effect_sizes.json` | `N-prov` | `rtg_calibration --manifest X effect-sizes` from committed `p4_gate`, thresholds; values equal; `runtime` and the input paths differ (run 2026-12-07) |
| `docs/data/p4_3_probe.json` | `N-ckpt` | `rtg_calibration probe` needs `output/p4_dt/` checkpoints, the corpus manifest, draws; CityFlow |
| `docs/data/p4_3_rtg.json` | `N-output` | `rtg_calibration report` reads `output/p4_3/eval_*.json` |
| `docs/data/p4_4_baselines.json` | `N-output` | `offline_baselines report` reads `output/p4_4/` gate and evaluation files |
| `docs/data/p4_4_training.json` | `N-train` | `offline_baselines train`, then `compose` |
| `docs/data/p4_5_baselines.json` | `N-output` | `offline_baselines report-selection` reads `output/p4_4/` files |
| `docs/data/p4_5_selection.json` | `N-train` | `offline_baselines train --selection-arm ...` |
| `docs/data/p4_6_declaration.json` | `N-corpus` | `method_tier_grid declare` reads the corpus |
| `docs/data/p4_6_grid.json` | `N-output` | `method_tier_grid report` reads `output/p4_6/` gate and evaluation files |
| `docs/data/p4_6_selection_diagnostics.json` | `N-corpus` | `method_tier_grid diagnostics` reads the corpus |
| `docs/data/p4_6_training.json` | `N-train` | `method_tier_grid train --tier T` |
| `docs/data/p4_7_declaration.json` | `N-corpus` | `method_tier_grid --artifact-prefix p4_7 declare` (arguments inferred; no packet records them) |
| `docs/data/p4_7_grid.json` | `N-output` | `mixture_tiers report` reads `output/p4_7/` files |
| `docs/data/p4_7_selection_diagnostics.json` | `N-corpus` | `method_tier_grid --artifact-prefix p4_7 diagnostics` |
| `docs/data/p4_7_training.json` | `N-train` | `method_tier_grid --artifact-prefix p4_7 train --tier mixNN` |
| `docs/data/p4_dt_config.json` | `N-train` | `dt_gate train` (the config is read back from the trained checkpoint) |
| `docs/data/p4_gate.json` | `N-ckpt` | `dt_gate evaluate` needs `output/p4_dt/` checkpoints, the manifest, draws; CityFlow |
| `docs/data/p4_heldout_thresholds.json` | `N-ckpt` | `dt_gate baselines` needs MAPPO checkpoints; MaxPressure and MAPPO on CityFlow |
| `docs/data/p4_k20_att_engine_rows.json` | `N-output` | `context_sweep extract-reference-rows` reads `output/p8_4b_rederivation/` cells |
| `docs/data/p4_secondary_training_draws.json` | `N-ckpt` | `dt_gate evaluate --draws training` needs `output/p4_dt/` checkpoints; CityFlow |
| `docs/data/p4_training.json` | `N-train` | `dt_gate train` |
| `docs/data/p5_1_declaration.json` | `N-corpus` | `spatial_mixing declare` reads the corpus |
| `docs/data/p5_1_grid.json` | `N-output` | `spatial_mixing report` reads `output/p5_1/eval_*.json` |
| `docs/data/p5_2_declaration_fixedtime.json` | `N-corpus` | `tier_sweep --tier fixedtime declare` reads the corpus |
| `docs/data/p5_2_declaration_mappo1000.json` | `N-corpus` | `tier_sweep --tier mappo1000 declare` reads the corpus |
| `docs/data/p5_2_declaration_maxpressure.json` | `N-corpus` | `tier_sweep --tier maxpressure declare` reads the corpus |
| `docs/data/p5_2_declaration_random.json` | `N-corpus` | `tier_sweep --tier random declare` reads the corpus |
| `docs/data/p5_2_spatial_footprint.json` | `N-ckpt` | `spatial_footprint` needs `output/p5_2/` checkpoints and cells, the corpus; no simulator |
| `docs/data/p5_2_statements.json` | `N-output` | `tier_statements build` reads `output/`; its byte test (`test_tier_statements`) is gated on `output/` |
| `docs/data/p5_2b_iql_correction.json` | `N-output` | `iql_correction report` reads `output/` and the corpus; its byte test is gated on both |
| `docs/data/p5_3a_rtg_probe.json` | `N-output` | `rtg_ablation report` reads `output/p5_3a/` |
| `docs/data/p5_3b_decomposition.json` | `N-output` | `nortg_decomposition report` reads `output/p5_3b_decomp/` chunks |
| `docs/data/p5_3b_nortg.json` | `N-output` | `nortg_campaign report` reads `output/p5_3b/` files |
| `docs/data/p5_3c_context_sweep.json` | `N-output` | `context_sweep report` reads `output/p5_3c/cells`, the corpus, draws; its byte test is gated on `output/` |
| `docs/data/p5_3c_train.json` | `N-output` | `context_sweep record` reads the training records under `output/p5_3c_training`, and the corpus |
| `docs/data/p7_0_gate.json` | `N-output` | `transfer_gate --skip-collect` reads `output/p7_0` (SUMO and CityFlow episodes); embeds its commit |
| `docs/data/p7_1_conversion_audit.json` | `N-local` | the same `tables` command needs the gitignored RESCO candidates (`--candidates-root`); without them the grid4x4 pair drops (run 2026-12-07); the R1.1 command, `python -m offline.reproduce` (part E), discards the copy that command writes, so it never rewrites it |
| `docs/data/p7_1_metric_freeze.json` | `N-output` | `sumo_att_reference report` reads `output/p7_1/freeze_*.json` (SUMO and CityFlow runs) |
| `docs/data/p7_2b_calibration.json` | `N-output` | `transfer_calibration report`; its byte test is gated on `output/p7_2b` and copies the provenance |
| `docs/data/p7_3a_zero_shot.json` | `N-output` | `transfer_curve report`; its byte test is gated on `output/p7_3a` (SUMO cells, checkpoints, draws) |
| `docs/data/p7_3a_zero_shot_stage1.json` | `N-output` | `transfer_curve report --stage confirmatory` reads `output/p7_3a` chunks; no test |
| `docs/data/p7_3b_anchor.json` | `N-output` | `transfer_curve report --stage anchor`; its byte test is gated on `output/` and substitutes the provenance |
| `docs/data/p7_3b_anchor_training.json` | `N-train` | `anchor_training` trains five seeds on SUMO corpora |
| `docs/data/p7_3c_finetune.json` | `N-train` | `few_shot record` reads 30 fine-tune checkpoints and run records; the committed file is a copy |
| `docs/data/p7_3c_grid4x4.json` | `N-output` | `transfer_curve report --stage p7_3c`; its byte test is gated on `output/p7_3c/cells` |
| `docs/data/p7_3d_calibration.json` | `N-output` | no command (a library function only); `output/p7_3d/calibration` chunks and `output/p5_2` checkpoints |
| `docs/data/p7_3d_cap_e.json` | `N-local` | `materialise_draws --report-cap-e` needs the gitignored `scenarios/draws` and the RESCO clone; no simulator |
| `docs/data/p7_3d_grid4x4.json` | `N-output` | `transfer_curve report --stage grid4x4_confirmatory`; its byte test is gated on `output/` |
| `docs/data/p7_3d_reference_cells.json` | `N-sim` | no command (a library function after the reference-cell rolls); SUMO and CityFlow episodes; wall-clock seconds |
| `docs/data/p8_1_context_sweep_cells.json` | `N-output` | `final_statistic row8-cells` reads `output/p5_3c/cells`; its byte test is gated on `output/` |
| `docs/data/p8_2_compute.json` | `N-output` | `compute_table build` reads a latency run, checkpoints, the corpus; its byte test is gated on `output/` |
| `docs/data/p8_3_d4rl_calibration.json` | `N-train` | `calibration.d4rl_run train` trains BC, BC-top10 and IQL on the D4RL hdf5 (not committed) |
| `docs/data/p8_3_gates.json` | `N-corpus` | `calibration.d4rl_run gates` reads the D4RL hdf5 (not committed); MuJoCo steps, no training |
| `docs/data/p8_4a_admission.json` | `N-output` | `admission_probe report` reads `output/p8_4a` cells |
| `docs/data/p8_4a_admission_escalated.json` | `N-output` | `admission_probe report --escalated` reads `output/p8_4a` cells |
| `docs/data/p8_4b_g0_reference.json` | `N-output` | `engine_att_reference report` reads `output/p8_4b_g0` episodes |
| `docs/data/p8_4b_rederivation.json` | `N-output` | no command (a library function only; the CLI has `preflight`, `run`, `status`); 38,500 cells in `output/` |
| `docs/data/p8_4b_rederivation_preflight.json` | `N-output` | `att_rederivation preflight` reads `output/`, checkpoints, the corpus; wall-clock seconds |
| `docs/data/p9_1_budget.json` | `N-output` | `corrective_report report` reads `output/p9_1_runs`, the corpus, draws; its byte test is gated on `output/` |
| `docs/data/p9_1_exposure_parity.json` | `N-output` | `corrective_report report`, as for the budget; byte test gated on `output/` |
| `docs/data/p9_1_iql_targets.json` | `N-output` | `corrective_report report`, as for the budget; byte test gated on `output/` |
| `docs/data/p9_1_mixture.json` | `N-output` | `corrective_report report`, as for the budget; byte test gated on `output/` |
| `docs/data/p9_1_random_fresh.json` | `N-output` | `corrective_report report`, as for the budget; byte test gated on `output/` |
| `docs/data/p9_2_demand_shift.json` | `N-output` | `demand_shift report` reads `output/p9_2/demand_shift`; its byte test is gated on `output/` |
| `docs/data/p9_2_demand_shift_audit.json` | `N-local` | `demand_shift audit` reads the gitignored `scenarios/draws`; no simulator |
| `docs/data/p9_2_stage2_iql_t_pins.json` | `N-output` | written by an uncommitted scratch script from `output/p9_1_runs`; no module defines its format |
| `docs/data/p9_2_sumo_anchors.json` | `N-output` | `sumo_anchor_rescore report`; its byte test is gated on `output/p9_2/anchors` |
| `docs/data/p9_3_corpus_verify.json` | `N-corpus` | `hz4x4_ladder collect verify` reads the corpus, draws, teacher checkpoints; no training |
| `docs/data/p9_3_corpus_verify_fixedtime.json` | `N-corpus` | `hz4x4_ladder collect verify --tiers fixedtime`; as above |
| `docs/data/p9_3_corpus_verify_random_fresh.json` | `N-corpus` | `hz4x4_ladder collect verify --tiers random_fresh`; as above |
| `docs/data/p9_3_d5_definition_check.json` | `N-sim` | `hz4x4_ladder d5-check` runs CityFlow fixed-time episodes on draws; wall-clock seconds |
| `docs/data/p9_3_declaration.json` | `N-corpus` | `hz4x4_ladder declare` reads the corpus; no training |
| `docs/data/p9_3_engine_att_gate.json` | `N-output` | `hz4x4_ladder gate` reads `output/p9_3/gate_work`, checkpoints |
| `docs/data/p9_3_fixed_time_ruling.json` | `N-hand` | `hz4x4_ladder record-ruling --k 2` records the author's ruling; `BRIEF_48` has changed since |
| `docs/data/p9_3_fixed_time_sweep.json` | `N-sim` | `hz4x4_ladder k-sweep` runs CityFlow fixed-time episodes on draws; wall-clock seconds |
| `docs/data/p9_3_hz4x4.json` | `N-output` | `hz4x4_report report`; its test, gated on `output/` and history, compares parsed JSON, not bytes |
| `docs/data/p9_3_old_cells.json` | `N-output` | `hz4x4_report old-cells`; value comparison only, gated on `output/` |
| `docs/data/p9_3_preflight.json` | `N-train` | `hz4x4_ladder preflight` runs MAPPO training episodes for timing; wall-clock timings |
| `docs/data/p9_3_teachers.json` | `N-output` | `hz4x4_ladder teachers` reads `output/p9_3_runs/.../results.json` |
| `docs/data/p9_4_cityflow.json` | `N-output` | `p9_4_mix50_fresh report` reads the `output/p9_4` CityFlow records; no rebuild test |
| `docs/data/p9_4_declaration.json` | `N-corpus` | `p9_4_mix50_fresh declare` reads the corpus; a copy; its test, gated on the corpus, compares parsed JSON |
| `docs/data/p9_4_training.json` | `N-output` | `p9_4_mix50_fresh report` reads the `output/p9_4` training records |
| `docs/data/p9_4_zero_shot.json` | `N-output` | `p9_4_mix50_fresh report` reads 1,000 SUMO cells in `output/p9_4` |

## 4. The inventory's check

`python -m offline.evidence_inventory check` rebuilds the inventory from its declaration
(`docs/inventory/evidence_inventory_declaration.json`) and the repository, and checks it:

- the committed JSON and Markdown equal a fresh build, byte for byte;
- every status's source resolves: a field of a `docs/data` file, a quotation from a tracked document, or a record
  under `docs/inventory/`;
- every quotation the cut list and the rows cite is found where they cite it;
- the counts equal those the rulings fix;
- every registered hypothesis, prediction, expectation, gate and stop rule has a results file, a quoted record or a
  reasoned status.

It prints the number of problems it finds: `0 problems` at this commit. The checks that need the full git history, the
campaigns' raw outputs or the paper's sources are separate tests (`tests/test_evidence_inventory_gated.py`). They skip
where those are absent, as in a fresh clone.
