# Reproduction guide

## Three reproduction levels

1. **Available now:** byte checks of repository and upstream included artifacts; saved-curve R6.0 replay; CPU synthetic tests. No restricted assets needed.
2. **Frozen replay with original assets:** obtain private checkpoints, scalers, test and external data and required sidecars/caches. Audit hashes, use original locked environment and notebook preflights.
3. **Training from scratch:** obtain campus original/annotation exports and development data under authorization. Generate new outputs with a new run root. New artifacts may differ even with same seed; later hard-coded hash gates refer to the original run and require a separately documented new chain, not a silent bypass. This package has not executed a new full training/inference run.

## Environment

Original Colab records include Python 3.13.16, PyTorch 2.14.1+cu130, Ultralytics 8.4.224, CUDA 13.0, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, OpenCV 4.14.0 (external/latency). Actual GPU varies by stage; consult each JSON rather than assuming one device. R3.3 also uses scikit-learn; dataset preparation uses PIL, imagehash, YAML and notebook tools. These are reference versions, not a universal installation recipe. In Colab check availability and install Ultralytics before importing torch; if installation changes dependencies, restart session. Preserve the original runtime when possible. If the exact environment is unavailable, record the deviation and do not claim byte-identical model reproduction.

## Notebook execution order

Open original notebooks under `notebooks/`. They retain historical base paths, Indonesian comments, approval gates, and source fingerprints. Use copies for execution; do not overwrite original artifacts.

| Stage | Notebook filename suffix / action |
|---|---|
| R1 | `R1_Technical_Audit_Colab` — historical technical audit; depends on old original notebooks and old run artifacts not included. |
| R2 | `R2_Source_Group_Regrouping_VSCode_v1_1`, `R2_1_EXIF_Capture_Session_VSCode`, `R2_2_Capture_Session_Verification_VSCode`, `R2_3_NoAug_Association_Reconstruction_VSCode` — audited source grouping and association review; human verification required. |
| R3.1 | `ARHT_R31_Development_Package_VSCode` then `R3_1_YOLO11n_Retraining_Colab_A100` — development-only ZIP, train seeds 0/1/2, validate only. |
| R3.2 | `ARHT_R32_Development_Associations_VSCode`, `R3_2_Predicted_Pairs_Colab` — predicted-pair extraction and train-only scaler. |
| R3.3 | `R3_3_ARHTNet_MultiSeed_Colab` — train seeds 42/43/44, validation loss checkpoint selection. |
| R3.4 | `R3_4A_Validation_Cache_Colab`, `R3_4B_Controlled_Ablation_Colab` — common cache, controls, calibration and explicit freeze. |
| R4.1 | `ARHT_R41_Test_Package_VSCode`, `R4_1_Frozen_Test_Colab` — access test only after freeze; evaluate E1–E5 and C1–C3. |
| R4.2A | `R4_2A_YOLO26n_Comparator_Colab`, `R4_2A_E6_Frozen_Test_Colab` — additional comparator; development then freeze then test. |
| R4.2B | `R4_2B_CrowdHuman_External_Transfer_Colab` — preflight, six frozen detector jobs, CPU evaluation. |
| R5/R5.1 | `R5_Oracle_Recoverability_VSCode`, `R5_1_Fusion_Geometry_Audit_VSCode` — replay sealed R4.1 caches; diagnostic only. |
| R5.2 | `R5_2_Latency_Colab` — preflight, RAM load, paired GPU timing, manifest. |
| R6.0 | `python scripts/reproduce_r60.py --out reproduced_r60` — reproduce saved-curve analysis. |

The upstream manifests record original expected hashes. Approval SHA-256 values reflect historical decisions, not new consent. Keep test isolated during development. Do not approve a new dataset split or a mismatching run simply because prior approval exists. R2 source regrouping depends on manual source/scene review; it is not an automatic independence guarantee.

## R4.2B Cell 1 operational correction

A PyTorch duplicate `prims` registration occurred during original Colab use and was resolved by restarting and initializing dependencies before importing torch. The archived notebook is the original source; the runtime correction does not alter evaluation. For a fresh runtime, install the required Ultralytics version before importing torch, restart after installation, then mount Drive and rerun Cell 1–7. Keep `RUN_INFERENCE=False` until preflight passes. Run Cell 8 for six jobs and Cell 9 only after all caches pass verification. See `docs/R42B_CELL1_SAFE.py` for the operational replacement cell (not part of the original frozen function fingerprints).
