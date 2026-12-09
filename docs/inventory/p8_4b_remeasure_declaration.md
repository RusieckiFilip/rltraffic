# P8.4b's campaign re-rolled on committed code: the declaration

Rendered from `docs/inventory/p8_4b_remeasure_declaration.json` (format `p8.4b-remeasure-declaration/1.0`) by
`offline.p8_4b_remeasure.render_markdown`; the JSON is the record.

- **What:** P8.4b's campaign re-rolled on committed code: every cell of output/p8_4b_rederivation/ except those P9.1 re-rolled (the paper master's ruling of 2026-12-09, decision 2).
- **Rulings:** the paper master's rulings of 2026-12-08 (R3, D9) and 2026-12-09, in docs/returns/EVIDENCE_INVENTORY.md (section 'Step 2, phase 1') and docs/plans/evidence_inventory.md section 15.
- **Rule:** every cell_*.json of the campaign directory, except a cell that P9.1's manifest declares, whose file P9.1's directory holds under the same name, equal to the campaign cell on every field except seconds and seconds_rollout, under ==.
- **Code commit of the run:** `5db95e1e9ccbd37ad21048a60da3f85a0b14410e`. The run's tree may differ from it only under `docs/`.
- **Work directory:** `/home/filip/rltraffic/output/p8_4b_remeasure`; captures and the stop file: `/home/filip/rltraffic/output/p8_4b_remeasure_captures`.
- **Engine seed:** 1000, the campaign manifest's.

## The list

`docs/inventory/p8_4b_remeasure_list.txt`: 20300 cells, one line each (<cell file name> <sha256 of the old cell>, sorted with sorted(), each line ending in a newline).
Digest (sha256 of the file's bytes): `786116bcf9fabbb3e628e5b1f60cdc7d6c28e970e4a4e0d50649e6b9bbcbedc6`.

| scenario | cells |
|---|---|
| grid4x4 | 15700 |
| hz1x1 | 4600 |

| scenario | arm | cells |
|---|---|---|
| grid4x4 | `bc@fixedtime` | 500 |
| grid4x4 | `bc@grid4x4_mappo1000` | 500 |
| grid4x4 | `bc@maxpressure` | 500 |
| grid4x4 | `bc@random` | 500 |
| grid4x4 | `bc_top10@fixedtime` | 500 |
| grid4x4 | `bc_top10@grid4x4_mappo1000` | 500 |
| grid4x4 | `bc_top10@maxpressure` | 500 |
| grid4x4 | `bc_top10@random` | 500 |
| grid4x4 | `bc_top10_perix@fixedtime` | 500 |
| grid4x4 | `bc_top10_perix@mappo1000` | 500 |
| grid4x4 | `bc_top10_perix@maxpressure` | 500 |
| grid4x4 | `bc_top10_perix@random` | 500 |
| grid4x4 | `behaviour@fixedtime` | 500 |
| grid4x4 | `behaviour@grid4x4_mappo1000` | 500 |
| grid4x4 | `behaviour@maxpressure` | 500 |
| grid4x4 | `dt_nomix@fixedtime` | 500 |
| grid4x4 | `dt_nomix@grid4x4_mappo1000` | 500 |
| grid4x4 | `dt_nomix@mappo1000` | 100 |
| grid4x4 | `dt_nomix@maxpressure` | 500 |
| grid4x4 | `dt_nomix@random` | 500 |
| grid4x4 | `dt_nomix_h4@mappo1000` | 500 |
| grid4x4 | `dt_spatial@fixedtime` | 500 |
| grid4x4 | `dt_spatial@grid4x4_mappo1000` | 500 |
| grid4x4 | `dt_spatial@mappo1000` | 100 |
| grid4x4 | `dt_spatial@maxpressure` | 500 |
| grid4x4 | `dt_spatial@random` | 500 |
| grid4x4 | `dt_spatial_h4@mappo1000` | 500 |
| grid4x4 | `iql@fixedtime` | 500 |
| grid4x4 | `iql@grid4x4_mappo1000` | 500 |
| grid4x4 | `iql@maxpressure` | 500 |
| grid4x4 | `iql@random` | 500 |
| grid4x4 | `random@grid4x4_mappo1000` | 500 |
| grid4x4 | `random@mappo1000` | 500 |
| hz1x1 | `bc@mappo1000` | 500 |
| hz1x1 | `bc_any_20` | 500 |
| hz1x1 | `bc_best2_20` | 500 |
| hz1x1 | `bc_best2_all` | 500 |
| hz1x1 | `bc_top10@mappo1000` | 500 |
| hz1x1 | `bc_worst2_20` | 500 |
| hz1x1 | `dt@mappo1000` | 500 |
| hz1x1 | `iql@mappo1000` | 500 |
| hz1x1 | `mappo500` | 500 |
| hz1x1 | `maxpressure` | 100 |

## Check (a): the cells P9.1 re-rolled

38500 campaign cells; P9.1's manifest declares 18200; 18200 left out, each with an equal re-roll; 20300 listed; 0 exceptions.

## Check (b): the thesis number

Quantity `p1.grid4x4.mappo1000.dt_nomix.creation` (register row 31): -1.59 % [-2.62, -0.96], the gap + `p5_1:dt_nomix@grid4x4_mappo1000` - `p5_1:behaviour@grid4x4_mappo1000` on att_engine at the creation clock; controller `p9_1:p5_1:behaviour@grid4x4_mappo1000|creation`.
1000 records; 1000 map to a campaign cell (1000 distinct); 1000 equal on att_ours and att_engine under ==; 1000 on the list; 0 without a cell.

## The committed index

20300 listed cells checked; 20300 equal; 0 unequal. the session's addition: the committed index the run reads (att_rederivation.committed_att_index at the code root) against each listed old cell's committed_att_ours, under ==.

## The comparison

for every listed cell, the old file's sha256 equals the declared one; then every field of the new record against the old cell's, recursively, under ==; a missing or failed new record is a difference. Not compared: seconds, seconds_rollout. Declared exceptions: none.

## Expected time

- One process: 20300 cells, 13.29 h by the rates, 19.48 h by the old cells' recorded seconds; 203 factory builds.
- 5 processes: longest shard 2.66 h by the rates, 3.91 h by the recorded seconds; 1015 factory builds in all.
- Policy loads: every learned arm's factory loads its checkpoint inside factory(env), which probe_episode calls once per episode, so every load is inside an old cell's recorded seconds (att_rederivation.build_cell_factory, method_tier_grid._dt_factory, offline_baselines._baseline_factory, dt_gate._mappo_factory); a factory build (one per (scenario, arm, seed) per process, outside the recorded seconds) is counted, and its time was not recorded anywhere.
- The campaign's own wall time, quoted from docs/returns/P8.4b.md, section 4c, disclosure 3, and section 5: "Clean 5-way is 1.973 cells/s; the campaign took ≈3.2 h; and the pre-flight's original 4.07 h estimate was roughly right."
- The campaign's 38500 cells at the quoted rate take 5.42 h; its own five shards' recorded seconds sum to 5.73 h, 5.80 h, 5.80 h, 5.75 h, 5.77 h.

## D9: the demand-shift audit re-run

At `bdf07ac5527670c74e127e89ce063a8e0138e934` in `/home/filip/rltraffic-p92-audit-rerun`; compared with `docs/data/p9_2_demand_shift_audit.json` (sha256 `202b7357dea842f13bca92b70503103a2c5257d6cfcae7bdcd3735a33e10732a`). Only `/git_dirty` and `/files/*/config` may differ.

```
test ! -e /home/filip/rltraffic-p92-audit-rerun && test ! -e /home/filip/rltraffic/output/p9_2_audit_rerun && test ! -e /tmp/p9_2_audit_rerun_scratch && echo 'all three absent'
git -C /home/filip/rltraffic worktree add --detach /home/filip/rltraffic-p92-audit-rerun bdf07ac5527670c74e127e89ce063a8e0138e934
mkdir /home/filip/rltraffic/output/p9_2_audit_rerun
cd /home/filip/rltraffic-p92-audit-rerun
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RLTRAFFIC_CORPUS_V11=/home/filip/rltraffic/datasets_v11 RLTRAFFIC_CORPUS=/home/filip/rltraffic/datasets
git status --porcelain | tee /home/filip/rltraffic/output/p9_2_audit_rerun/git_status_porcelain.txt
git rev-parse HEAD | tee /home/filip/rltraffic/output/p9_2_audit_rerun/git_rev_parse_head.txt
{ /home/filip/rltraffic/.venv/bin/python -m offline.demand_shift audit --out /home/filip/rltraffic/output/p9_2_audit_rerun/p9_2_demand_shift_audit.json --scratch /tmp/p9_2_audit_rerun_scratch; echo "exit=$?"; } 2>&1 | tee /home/filip/rltraffic/output/p9_2_audit_rerun/audit_output.txt
cd /home/filip/rltraffic-p84b-remeasure
{ /home/filip/rltraffic/.venv/bin/python -m offline.p8_4b_remeasure compare-audit --new /home/filip/rltraffic/output/p9_2_audit_rerun/p9_2_demand_shift_audit.json --out /home/filip/rltraffic/output/p9_2_audit_rerun/compare_audit.json; echo "exit=$?"; } 2>&1 | tee /home/filip/rltraffic/output/p9_2_audit_rerun/compare_audit_output.txt
```
