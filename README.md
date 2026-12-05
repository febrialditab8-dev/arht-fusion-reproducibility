# ARHT-Fusion: conditional head–torso pedestrian recovery

Research reproducibility companion for the revised ARHT-Fusion manuscript. **R6.1 release candidate — not a published release.**

ARHT-Fusion adds learned head–torso association and adaptive person-box localization to a three-class detector. This repository records both positive component-level evidence and negative end-to-end findings. No result is selected on the basis of the best test seed.

## Start here

```bash
python scripts/verify_repo.py
python -m pip install -r requirements-cpu.txt
python scripts/reproduce_r60.py --out reproduced_r60
# Install a compatible CPU PyTorch build first, then:
python tests/smoke.py
```

The first command verifies the distributed files and recorded protocol digests. The second analysis command regenerates seven R6.0 tables from the saved detection curves and checks numerical parity with the archived results. It needs neither images nor checkpoints nor GPU. The smoke test checks the original function fingerprints and synthetic cases. It does not validate real-image accuracy.

## Repository contents

| Directory | Contents |
|---|---|
| `notebooks/` | Original revision notebooks, output-free, including dataset preparation, training, calibration, test, diagnostics and timing. |
| `src/` | Verbatim function definitions extracted from the frozen notebooks, with standalone imports/constants. |
| `tests/` | CPU synthetic tests and three frozen source fingerprints. |
| `protocols/` | Original manifests, frozen configurations, training settings and model cost. |
| `results/` | Saved aggregate and seed-level results, FPPI points and selected audit summaries. |
| `curves/` | Three gzip-compressed original aggregate test-curve CSVs; decompressed bytes are checked against the original manifests. |
| `scripts/` | Integrity checks, R6.0 replay, and read-only private-asset check. |
| `provenance/` | Required model/data asset hashes; upstream manifest inventory distinguishes included from absent assets. |

See [reproduction guide](docs/REPRODUCTION.md), [methods and evaluation](docs/METHODS.md), [release checklist](docs/RELEASE_CHECKLIST.md), [data and access](docs/DATA_ACCESS.md), and [results index](docs/RESULTS.md).

## Scope and limitations

The campus dataset was retrospectively regrouped by capture session (632 train, 210 validation, 287 test images); the old test had already been examined. This is **not a prospective untouched test**. Three seeds share images, with only two test source groups. Controlled learned scoring improves over the specified confidence and geometry controls, but full fusion does not consistently outperform direct detection. External transfer uses the CrowdHuman validation split without additional training or threshold tuning, with a custom clipped full-body, ignore-aware evaluator (not official leaderboard scores). Upstream pretraining overlap has not been ruled out. Latency uses one model pair on a Tesla T4, batch 1 FP32, RAM-resident inputs and synchronized reference code.

## Data, weights, licensing

No campus images, individual annotations, per-image predictions, raw GT traces, or weights are included. Full image-to-metric reproduction requires separately authorized access to the assets and the original staged directories; consult `docs/DATA_ACCESS.md`. Hashes do not constitute access or permission. The notebook source and summary tables are a candidate for author review; no license has been selected or granted by this package. Confirm author/institution rights, third-party terms, and the appropriate license before public release. CrowdHuman images must be obtained through the dataset provider under its terms.

## Citation

Cite the revised ARHT-Fusion paper once bibliographic details and persistent repository URL are finalized. No DOI or publication claim is made here.
