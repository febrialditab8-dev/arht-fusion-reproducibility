# Results index

All archived CSVs are original bytes, not reconstructed from manuscript tables. Percentage values below are rounded from the recorded fractional metrics. Distinguish legacy fixed operating point from ranked AP; neither is a full COCO benchmark. Intermediate R1/R2 evidence is not the final experiment. R22 split summary is provisional; R23 is the final split.

## Final campus test, three-seed means

| Arm | Legacy F1 (%) | Legacy AP50–95 (%) | Ranked AP50–95 (%) |
|---|---:|---:|---:|
| E1 | 80.36 | 55.76 | 58.67 |
| E2 | 71.55 | 51.74 | 53.56 |
| E3 | 78.26 | 53.33 | 55.92 |
| E4 | 78.26 | 53.33 | 55.92 |
| E5 | 78.19 | 53.57 | 56.07 |
| E6 | 80.64 | 52.92 | 56.20 |

Sources: `R41_test_aggregate.csv`, `R42A_comparison_aggregate.csv`, overall rows. Ranked controls C1/C2/C3 AP50–95 = 49.92/45.52/54.95%. Use per-seed and group tables for exact values and SD. E1–E5 and C1–C3 were evaluated before E6 was planned.

## External transfer, three-seed means

| Arm | Legacy recall (%) | Legacy F1 (%) | Legacy AP50–95 (%) | Ranked AP50–95 (%) |
|---|---:|---:|---:|---:|
| E1 | 26.16 | 40.56 | 12.58 | 16.81 |
| E5 | 27.45 | 42.13 | 13.09 | 17.07 |
| E6 | 25.15 | 39.56 | 12.65 | 17.61 |

Source: `R42B_aggregate.csv`. E5 recovery: 3,854 of 220,362 missed observations (1.75%); net +254 FP. Of those recoveries, 359 are low visibility and 3,732 are large scale. These are repeated annotation observations, not unique people. Low-visibility recall remains about 3.04%; do not claim robust severe-occlusion or small-object recovery. Results are from the adopted custom evaluator, not the official CrowdHuman leaderboard.

## Table-to-file mapping

All filenames below are under `results/` unless specified.

| Evidence | Source |
|---|---|
| Source-group split and label counts | `R23_split_summary.csv` |
| Detector training summaries | `R31_training_summary.csv`, `R42A_training_summary.csv` |
| Pair extraction and ARHT validation | `R32_pair_summary.csv`, `R33_input_audit.csv`, `R33_validation_summary.csv` |
| Fixed/adaptive regression | `R34A_regression_summary.csv`, `R5_localization.csv` |
| Validation and controlled ablation | `R34B_validation_metrics.csv`, `R34B_validation_aggregate.csv`, `R34B_budget_sensitivity.csv`, `R34B_paired_deltas.csv` |
| Campus test all arms, controls, group and seed | `R41_test_metrics.csv`, `R41_test_aggregate.csv`, `R41_paired_deltas.csv`, `R41_budget_sensitivity.csv` |
| Modern detector comparator | `R42A_comparison_metrics.csv`, `R42A_comparison_aggregate.csv`, `R42A_paired_aggregate.csv` |
| External results and visibility/scale | `R42B_metrics.csv`, `R42B_aggregate.csv`, `R42B_strata.csv`, `R42B_strata_aggregate.csv`, `R42B_recovery.csv` |
| Frozen FPPI transfer | `R41_fppi_operating_points.csv`, `R42A_test_fppi_operating_points.csv`, `R42B_frozen_operating_points.csv` |
| Post-hoc common FPPI ceilings | `R60_campus_aggregate.csv`, `R60_campus_paired_aggregate.csv`, `R60_crowdhuman_aggregate.csv`; regenerate with the provided replay script. |
| Campus oracle and false-positive diagnosis | `R5_recovery_summary.csv`, `R5_first_blocker.csv`, `R5_localization.csv`, `R51_fp_geometry_summary.csv`, `R51_pair_geometry_by_group.csv` |
| Compute | `R52_latency_summary.csv`, `R52_paired_overhead.csv`, `R52_repeat_summary.csv`, `protocols/R52_model_cost.json` |

The archive omits per-image traces and raw timing observations for release review. These remain necessary for independently replaying some diagnostics and the raw latency aggregation; they are not reproduced by the R6.0 script. See upstream inventory for exact expected hashes where available.
