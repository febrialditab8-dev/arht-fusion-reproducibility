# Method and evaluation contract

## Model

Input 13 features: normalized center displacements, log width/height/area ratios, normalized vertical gap, horizontal overlap, center distance, union aspect and image area fraction, head/torso confidences, product. Exact formulas: `src/fusion.py:relation_features`; raw values clipped to ±20, then standardized with the training-only scaler. ARHT-Net shared 13→64→32 (Linear, LayerNorm, ReLU, dropout 0.2/0.1), relation branch 32→16→1, box branch 32→16→4. Total 4,309 parameters. Learned offsets decode relative to union width/height, clip to image limits and reject invalid boxes. See `src/training_objective.py`: BCE + λ(SmoothL1 + (1−CIoU) + 0.1 invalid penalty), λ=1, regression only for positive pairs with person targets. Unknown pairs excluded from supervision, including unknown relation labels; positive orphan pairs may train relation but lack box targets. Full training and association rules are in R3.2/R3.3 notebooks.

## Experiment arms

| Arm | Procedure |
|---|---|
| E1 | Direct YOLO11n person predictions |
| E2 | Legacy geometric gate and fixed expansion; no one-to-one assignment |
| E3 | Learned relation threshold, greedy matching, fixed expansion |
| E4 | Learned relation threshold, Hungarian matching, fixed expansion |
| E5 | Learned relation threshold, Hungarian matching, learned box |
| E6 | Direct YOLO26n, explicitly NMS one-to-many; different upstream pretraining and losses |
| C1 | Confidence-only score sqrt(head_conf*torso_conf) |
| C2 | 0.5*geometry_gate + 0.5*confidence-only |
| C3 | Relation probability * confidence-only |

Controls C1–C3 use common pair pool, exact pre-suppression budget K=min(H,T,B), B=3 primary (1/5 sensitivity), fixed boxes, same suppression and no fusion score floor. Equal selected budget is not equal final retained count. E2 uses mean part confidence ≥0.30, person duplicate IoU 0.25, fusion NMS 0.40. Fixed box expands union x left/right 20%, top 5%, bottom 45%. E3–E5 share validation-selected relation 0.92, learned fusion score 0.75, duplicate IoU 0.05, fusion NMS 0.40. Pair parts ≥0.25, common detector floor 0.001, NMS 0.45, max detections 300; legacy direct person floor 0.25, ranked floor 0.001. Hungarian allows unmatched assignments; maximizes relation probability above threshold. Actual source code is authoritative for tie behavior and filters.

## Evaluation

Campus evaluator is person-only score-ranked greedy one-to-one IoU matching and 101-point interpolated AP at IoU 0.50:0.05:0.95. No official COCO crowd/ignore evaluator; AP is pipeline-restricted. F1 and FPPI legacy at IoU 0.50. Seed SD is sample SD, not generalization confidence interval. Frozen thresholds are validation-derived; R6.0 is a **post-hoc descriptive recall at common FPPI ceilings**, not a new deployment configuration. The actual achieved test FPPI may differ from the validation target in frozen transfer.

CrowdHuman: clipped fbox after stretch to 640×640, valid unmatched GT first, ignore regions by detection IoA ≥0.50; custom AP/MR. Visibility proxy = clipped visible/full area capped at 1; bins <0.5, [0.5,0.8), ≥0.8; scale by stretched full-box height <64, [64,128), ≥128 pixels. Recall per stratum from overall matching. No official leaderboard claim. Detection cap on crowded scenes remains fixed. Repeated annotations across seeds are observations, not independent persons.

## Compute

YOLO11n and YOLO26n matched fine-tuning budgets, seeds 0/1/2, pretrained official weights, 640 resolution, batch 16, up to 100 epochs patience 20, optimizer auto→AdamW 0.001429, effective weight decay 0.0005. ARHT seeds 42/43/44 paired by detector seed; batch 256, max100 patience15, AdamW LR 0.001, weight decay 0.0001. Refer to protocols for full hyperparameters. R5.2 uses one primary model pair, 287 images × three randomized repeats per method, 20 warmups per method, FP32 batch1, synchronized GPU stages, excludes disk/decode. Serial FPS is 1000/mean ms, not streaming throughput.
