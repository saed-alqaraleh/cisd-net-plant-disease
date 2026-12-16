# Changelog

## v1.1.0 — Task-coordinate preservation numerical extension

- Preserve original 99 records, source and statistics.
- Add 66 partly overlapping fits, 63 distortion profiles, 14,259 image–fit measurements, 36 effective-weight summaries and 84 exploratory intervals.
- Add three deterministic kNN runs and nine single-batch RanPAC fits with six exploratory intervals outside the original Holm family.
- Add standalone verification, controls and Figures 2–3; update current manuscript mapping and citation.
- Archive v1.1.0 on Zenodo under [DOI: 10.5281/zenodo.25290450](https://doi.org/10.5281/zenodo.25290450); retain the version-specific DOIs of earlier releases. The DOI documentation update on `main` leaves the original tag unchanged.

## v1.0.1 — Reproducibility and documentation update

- Added original table/figure regeneration script and frozen statistical reference JSON.
- Introduced GitHub Actions checks for numerical consistency against the archived reference.
- Corrected optimizer naming to Adam with coupled L2 on classifier W only (training unchanged).
- Clarified FieldPlant export-file-stem disjointness and disclosed perceptual near-duplicates.
- Replaced population with sample SD in the public results table.
- Documented Cayley transform attribution and exact swap, probe, and GeM semantics.
- Aligned the public title and sole-author citation metadata with the article.
- Added a manuscript-to-code map and an automated source-only check of primary claims.
- Distinguished maximum cross-block overlap (article Table 2) from mean-over-seeds summaries.

## v1.0.0 — Initial research software release

- CISD-Net model and training code for frozen DINOv2 and ConvNeXt-Tiny features.
- Reproduction manifests for PlantDoc P1/P2 and FieldPlant FP (partitions disjoint by export file stem).
- Frozen full-precision predictions for 99 evaluations across three seeds.
- CPU numerical and SHA-256 verification, including exact conformal-set replay.
- Explicit distinction between numerical evidence replay and end-to-end image/model regeneration.
- Original source code under MIT; eligible author-generated research records under CC BY 4.0.

Raw source images, pretrained model weights, trained checkpoints and the
optional embedding cache are not included in the source distribution.
