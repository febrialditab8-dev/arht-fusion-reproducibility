# Data and model access

## Campus dataset

The grouped export has 1,129 images (head=4,826, torso=4,062, person=2,980). Class IDs: 0=head, 1=person, 2=torso. Original photo families were regrouped by session: S01–S04 training, S06 validation, S05/S07 retrospective test. 95 unmatched original photos were excluded. The seal and split summary are in `protocols/R23_dataset_seal.json` and `results/R23_split_summary.csv`. No raw images, association CSV/state, EXIF records or image-level provenance are redistributed here. Institutional permission and consent must be established before any raw dataset release; access procedure/contact still needs to be supplied by the authors. Do not claim a public dataset link exists.

## Original Drive layout and private assets

See `provenance/required_assets.csv` for exact relative paths and SHA-256 values of the 3 YOLO11n checkpoints, 3 YOLO26n checkpoints, 3 ARHT inference bundles, 3 feature scalers, development/association/test ZIPs, and two CrowdHuman files. The original notebook default root is `/content/drive/MyDrive/hibah_bima/penelitian`. Local VS Code notebooks use `D:\HIBAH BIMA\DATASET`. Adapt only base paths when reproducing, not thresholds or checks. Historical effective JSON files retain original path strings for byte-level provenance. The inventory lists expected hashes, not copies of the assets.

Campus development ZIP contains training/validation bytes only; keep test ZIP separate until validation freeze. Original trained models, training logs, prediction and pair caches, GT JSON, and some per-image diagnostics are not in this package. `provenance/upstream_artifact_inventory.csv` explicitly lists recorded but omitted/unavailable upstream artifacts. Some original notebook inputs (including package hash sidecars, run completion markers, data manifests and association states) must be restored from the authorized research archive; the required-assets list is a **core asset check**, not an exhaustive full-pipeline preflight. Run each notebook's own preflight before enabling execution. New retraining may not reproduce exact old checkpoint hashes; use a separate experiment root, record new manifests, and never bypass original lock assertions.

## CrowdHuman

Obtain the full official validation split and annotation file under the original terms at https://www.crowdhuman.org/download.html. The acquired mirror was `https://huggingface.co/datasets/sshao0516/CrowdHuman`; matching published SHA-256 values are in `protocols/R42B_dataset_preflight.json`. Mirror uploader identity was not independently authenticated; verify bytes against the frozen protocol. No images, ODGT, external GT, or per-image detection cache is distributed. Do not reinterpret visible-body boxes as torso annotations. The summary results and aggregate curves are supplied as research-derived data for author review, subject to confirmation of publication rights.

## Check core assets privately

From the extracted repo (CPU Colab or local), run:

```bash
python scripts/check_assets.py --base "/content/drive/MyDrive/hibah_bima/penelitian" --out /content/R61_asset_audit.csv
```

For Colab first mount Drive. This is a read-only byte audit; a missing file or mismatch returns an error and must not be ignored. Share only the small audit CSV with the research team, not dataset or checkpoint bytes, until release rights are confirmed. Only load trusted model weights. No automatic upload occurs.
