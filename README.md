# CISD-Net: Joint Orthogonal Subspace Learning for Exact Task-Coordinate Preservation in Field Plant Disease Recognition

**Reproducible frozen-backbone experiments for plant disease recognition under background clutter**

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25290450.svg)](https://doi.org/10.5281/zenodo.25290450) [![Verify frozen numerical evidence](https://github.com/saed-alqaraleh/cisd-net-plant-disease/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/cisd-net-plant-disease/actions/workflows/verify.yml) [![Verify numerical extension](https://github.com/saed-alqaraleh/cisd-net-plant-disease/actions/workflows/verify-extension.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/cisd-net-plant-disease/actions/workflows/verify-extension.yml)

**Latest release: [v1.1.0](https://github.com/saed-alqaraleh/cisd-net-plant-disease/releases/tag/v1.1.0) · Version-specific DOI: [10.5281/zenodo.25290450](https://doi.org/10.5281/zenodo.25290450).**

**Task-coordinate preservation and numerical extension.** The original 99 records remain unchanged. The extension contains 66 distinct fits (partly overlapping the original 99; do not add the counts), 63 held-out distortion profiles, 14,259 image–fit measurements, 36 effective-weight summaries and 84 exploratory paired intervals. Three deterministic DINOv2 weighted nearest-neighbor runs and nine single-batch RanPAC fits provide six additional exploratory accuracy intervals (Table 7); neither these nor the 84 intervals enter the original Holm family. See [extension/README.md](extension/README.md) and the journal supplement for Tables S1–S4. The extension verifies archived predictions and measurements without images, checkpoints or GPU; independent raw-image extraction and 66-head refitting require the original verified feature cache or appropriate external inputs.

**Historical v1.0.1 archive only:** [10.5281/zenodo.24303980](https://doi.org/10.5281/zenodo.24303980).

CISD-Net is a research head trained on four 224×224 visual views extracted
from PlantDoc and FieldPlant images. It combines a joint block-Cayley Stiefel
parameterization for orthogonal pathology/background subspaces, a
differentiable counterfactual pairing invariance objective, and
validation-selected clutter-modulated split-conformal prediction sets.

This research software includes 99 frozen evaluations (3 protocols ×
11 configurations × 3 seeds), full-precision prediction records, split
manifests and a self-contained offline verification workflow. The numerical
replay uses only repository files. Raw plant images, pretrained backbone
weights, trained model checkpoints and the optional embedding cache are
not distributed in the source repository. The annotated leaf box is required
for crop and masked views at inference; detector error was not evaluated.

## Quick start: reproduce the archived numerical evidence

```bash
python -m pip install -r requirements-verify.txt
python scripts/verify_reproduction.py
```

This verifies SHA-256 of the tracked release, all 99 full-precision
prediction records and 99/99 conformal set agreement, reproduces all
computable benchmark metrics and 3-seed aggregates, and checks FieldPlant
export-file-stem separation. Requires no GPU, raw images or external data paths.
For the paper's regenerated numerical tables and data figures, additionally run:

```bash
python -m pip install -r requirements-analysis.txt
python analysis/recompute_v3.py
python analysis/verify_reference.py
python scripts/audit_manuscript_alignment.py
```

The two original regenerated numerical plots correspond to manuscript **Figures 4–5**;
the output file names retain their original `fig2_` and `fig3_` prefixes.
See [the manuscript-to-code map](docs/PAPER_REPRODUCIBILITY_MAP.md) and
[REPRODUCIBILITY.md](REPRODUCIBILITY.md) for exact output files and limitations.

## Extension replay

```bash
python -m pip install -r extension/requirements.txt
(cd extension && sha256sum -c SHA256SUMS)
python extension/audit_public.py
python extension/verify.py
python extension/references.py
mkdir -p outputs/extension-figures outputs/extension-checks
(cd outputs/extension-figures && python ../../extension/figures.py)
(cd outputs/extension-checks && python ../../extension/controls.py)
```

The original analysis generates Figures 4–5; the extension generates Figures 2–3. Figure 1 is not fully reconstructed by the public scripts. See the [current manuscript map](docs/PAPER_REPRODUCIBILITY_MAP.md).

## Experimental design

| Component | Fixed design |
| --- | --- |
| Frozen backbone 1 | `vit_base_patch14_dinov2.lvd142m` (DINOv2-B/14, 768-d) |
| Frozen backbone 2 | `convnext_tiny.fb_in1k` (ConvNeXt-Tiny, 768-d) |
| Used spatial views | F/resize, C/resize, M/resize, F/letterbox |
| View generation | 224×224, 10% enlarged leaf crop, RGB mask (124,116,104) |
| Protocols | P1 PlantDoc official-test preserved, P2 PlantDoc stratified, FP FieldPlant (partitions disjoint by export file stem) |
| Split audit | FieldPlant partitions are disjoint by export file stem (`stem_group`); this does not exclude perceptual near-duplicates |
| Seeds and initialization | 42, 108, 2026; random basis initialization; uniform `[0.25]×4` view gates |
| Orthogonal subspace dimensions | `(dP,dB)=(64,16)` for 768-d; `(128,32)` for 1536-d |
| Training | 40 full-batch Adam steps (coupled L2 on W only), three LRs (0.0015/0.0040/0.0250), cosine decay (15% floor) |
| Fixed conformal alpha | 0.05; calibration-only threshold, validation-only gamma selection |
| Source view count | 3,721 target images; 22,326 generated view records; 4 used for features |

FieldPlant partitions are disjoint by export file stem, but this is not
perceptual-duplicate disjointness. The perceptual-hash audit found
**35 near-duplicate pairs, including 19 across partitions, touching
10 test images**. The FieldPlant conclusions were unchanged after excluding
those 10 test images (see `analysis/numbers_v3.json` and the corresponding manuscript analysis);
independent re-execution of this sensitivity audit requires the optional
earlier manifest containing perceptual hashes, not included here.

The score `clutter_raw` is measured from L2-normalized frozen DINOv2
full-resize versus masked-resize embeddings. It is not a manually annotated
background score.

## Benchmark cohorts

| Protocol | Source | Classes | Train | Validation | Calibration | Test |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| P1 | PlantDoc, official test preserved | 24 | 1,492 | 245 | 245 | 203 |
| P2 | PlantDoc, class-stratified split | 24 | 1,528 | 219 | 219 | 219 |
| FP | FieldPlant, disjoint by export file stem | 5 | 761 | 129 | 126 | 257 |

The historical manifest column names `label_19` and `label_6` are
schema identifiers, **not** the number of evaluation classes. The actual
unique label counts are 24 and five. P1 and P2 draw from the same PlantDoc
cohort, so they are not independent external benchmarks.

## Implementation details and attribution

The pathology and background bases form two column blocks of one orthonormal
Stiefel frame. The closed-form construction is **the Stiefel Cayley transform
of Jauch, Hoff and Dunson (2020, *Bernoulli*, 26(2):1560–1586,
[doi:10.3150/19-BEJ1176](https://doi.org/10.3150/19-BEJ1176))**;
we do not claim the transform itself as a new mathematical invention.
Across 36 runs using this joint Cayley frame, the archived maximum
cross-block overlap is 2.0220069661553594e-15 (**below 2.1e-15**).
Orthogonality of basis directions does not imply statistical independence.

The background swap **moves** each image's background coordinates towards
another image rather than replacing them:
`h_swap = h + s * (delta_z_B @ U_B.T)`, with `s = 0.5`.
The pathology/background clutter probes independently minimise their own
squared errors, each with an L2 probe-weight term of 1e-3. The **frame**
parameters descend on the opposing quantity `L_B - L_P`; the probes do not
minimise this adversarial frame objective.

The four-view **GeM** baseline shifts each image's embeddings into the
positive domain by subtracting its minimum entry minus `1e-3`, pools
using exponent `2.25`, and adds the shift back. Classifier weight `W` receives
coupled L2 regularization in the loss/gradient; the Adam update does not use
decoupled weight decay.

## Primary results

Among the original 11 configurations, the best overall P1 model by Top-1 and Macro-F1 is **single-stream CISD-Net**,
with 75.21 ± 0.28% Top-1 and 64.05% high-clutter Q4 Top-1. It does **not**
have the best overall Top-1 on P2 (cosine-prototype does) or FieldPlant
(dual-stream concat does). This distinction is preserved in the full table.

### Geometry and statistical dependence — manuscript Table 2

Here **cross-block overlap** is the **maximum** `||U_P^T U_B||_F`
over the three selected seed checkpoints. HSIC is the mean over seeds,
displayed in units of `10^-3`, as in the manuscript.

| Configuration | Overlap P1 | Overlap P2 | Overlap FP | HSIC P1 (×10⁻³) | HSIC P2 (×10⁻³) | HSIC FP (×10⁻³) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Subspace, unconstrained | 1.82 | 3.16 | 3.62 | 5.3 | 7.3 | 22.4 |
| Subspace, decoupled QR | 2.08 | 2.47 | 1.83 | 19.4 | 19.5 | 24.8 |
| Subspace, soft penalty | 0.21 | 0.44 | 0.33 | 2.5 | 4.0 | 5.9 |
| Cayley, no swap | 1.7e-15 | 1.8e-15 | 1.5e-15 | 6.4 | 4.7 | 8.8 |
| Cayley, no probe | 1.3e-15 | 1.2e-15 | 1.3e-15 | 3.8 | 3.3 | 7.6 |
| CISD-Net-S | 1.7e-15 | 1.7e-15 | 1.5e-15 | 5.9 | 6.1 | 8.9 |
| CISD-Net-D | 1.9e-15 | 1.8e-15 | 2.0e-15 | 3.5 | 2.7 | 7.1 |

### Full numerical summary

The 33-row table below retains additional archived metrics.
Its cross-block overlap column gives the **mean over seeds**, not the
maximum used in manuscript Table 2; HSIC values are in **raw units**,
not multiplied by 1,000. Entries of 0 for baselines without subspaces
are ledger placeholders (geometry is not applicable).
The following numbers are mean ± sample SD (ddof=1) over three seeds (42, 108, 2026),
from the archived prediction records (not the ledger's population-SD fields). Q1 and Q4 are mean accuracies by recorded
clutter quartiles. HSIC/orthogonality values are archived scalar
measurements (not inferable from the prediction NPZs alone).

| Protocol | Configuration | Top-1 % | Macro-F1 % | Q1 % | Q4 % | LAC size (coverage) | Mod size (coverage) | AURCC % | Mean cross-block overlap | Raw HSIC |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P1 | `erm_cls` | 73.89 ± 0.00 | 72.75 ± 0.00 | 78.43 | 60.78 | 3.48 (97.5%) | 3.48 (97.5%) | 9.32 | 0 | 0.0000 |
| P1 | `gem_linear_baseline` | 74.38 ± 0.00 | 73.07 ± 0.00 | 80.39 | 56.86 | 2.59 (96.1%) | 2.59 (96.1%) | 8.37 | 0 | 0.0000 |
| P1 | `cosine_proto_baseline` | 72.41 ± 0.00 | 70.08 ± 0.00 | 80.39 | 56.86 | 2.23 (94.6%) | 2.23 (94.6%) | 9.40 | 0 | 0.0000 |
| P1 | `dualstream_concat_ctrl` | 70.94 ± 0.00 | 69.27 ± 0.00 | 70.59 | 56.86 | 3.19 (95.6%) | 3.19 (95.6%) | 10.37 | 0 | 0.0000 |
| P1 | `ablation_unconstrained` | 70.94 ± 0.85 | 69.18 ± 0.58 | 75.82 | 56.86 | 4.07 (95.2%) | 4.07 (95.2%) | 10.90 | 1.41 | 0.0053 |
| P1 | `ablation_soft_ortho` | 74.71 ± 0.28 | 73.42 ± 0.69 | 79.08 | 59.48 | 2.78 (95.9%) | 2.78 (95.9%) | 9.37 | 0.15 | 0.0025 |
| P1 | `ablation_qr_decoupled_v1` | 73.23 ± 0.57 | 71.83 ± 0.77 | 75.16 | 60.78 | 3.88 (96.9%) | 3.88 (96.9%) | 9.89 | 1.58 | 0.0194 |
| P1 | `ablation_stiefel_no_cpi` | 74.06 ± 1.14 | 73.03 ± 1.54 | 78.43 | 62.75 | 3.05 (95.9%) | 3.08 (96.2%) | 9.80 | 1.44e-15 | 0.0064 |
| P1 | `ablation_stiefel_no_adv` | 73.40 ± 2.26 | 71.88 ± 2.22 | 75.82 | 62.75 | 3.44 (96.4%) | 3.44 (96.4%) | 9.09 | 1.2e-15 | 0.0038 |
| P1 | `cisd_net_single` | 75.21 ± 0.28 | 74.19 ± 0.22 | 79.08 | 64.05 | 2.87 (95.9%) | 2.87 (95.9%) | 9.27 | 1.55e-15 | 0.0059 |
| P1 | `cisd_net_dualstream` | 70.77 ± 2.05 | 69.75 ± 2.29 | 71.90 | 56.86 | 5.09 (97.2%) | 5.09 (97.2%) | 12.73 | 1.76e-15 | 0.0035 |
| P2 | `erm_cls` | 74.89 ± 0.00 | 75.31 ± 0.00 | 83.64 | 78.18 | 2.14 (90.9%) | 2.14 (90.9%) | 9.37 | 0 | 0.0000 |
| P2 | `gem_linear_baseline` | 76.71 ± 0.00 | 76.51 ± 0.00 | 81.82 | 80.00 | 2.37 (93.6%) | 2.37 (93.6%) | 9.02 | 0 | 0.0000 |
| P2 | `cosine_proto_baseline` | 77.63 ± 0.00 | 77.17 ± 0.00 | 87.27 | 78.18 | 1.96 (94.1%) | 1.96 (94.1%) | 7.89 | 0 | 0.0000 |
| P2 | `dualstream_concat_ctrl` | 75.34 ± 0.00 | 75.77 ± 0.00 | 81.82 | 78.18 | 2.52 (91.3%) | 2.52 (91.3%) | 10.66 | 0 | 0.0000 |
| P2 | `ablation_unconstrained` | 75.65 ± 0.53 | 74.85 ± 1.10 | 83.64 | 80.61 | 3.55 (95.1%) | 3.55 (95.1%) | 9.41 | 1.87 | 0.0073 |
| P2 | `ablation_soft_ortho` | 76.26 ± 1.37 | 76.00 ± 1.41 | 84.24 | 80.61 | 2.58 (93.3%) | 2.58 (93.3%) | 8.86 | 0.314 | 0.0040 |
| P2 | `ablation_qr_decoupled_v1` | 74.28 ± 3.04 | 73.97 ± 3.24 | 84.85 | 76.36 | 3.43 (94.4%) | 3.43 (94.4%) | 9.41 | 2.04 | 0.0195 |
| P2 | `ablation_stiefel_no_cpi` | 75.34 ± 0.79 | 74.80 ± 0.98 | 84.24 | 80.61 | 2.61 (93.3%) | 2.61 (93.3%) | 9.24 | 1.55e-15 | 0.0047 |
| P2 | `ablation_stiefel_no_adv` | 75.49 ± 0.26 | 75.19 ± 0.08 | 81.21 | 81.21 | 2.75 (93.0%) | 2.75 (93.0%) | 9.32 | 1.2e-15 | 0.0033 |
| P2 | `cisd_net_single` | 75.80 ± 0.79 | 75.25 ± 0.84 | 84.24 | 81.82 | 3.04 (93.9%) | 3.04 (93.9%) | 9.10 | 1.37e-15 | 0.0061 |
| P2 | `cisd_net_dualstream` | 70.32 ± 0.79 | 71.04 ± 0.67 | 78.79 | 72.73 | 2.43 (91.2%) | 2.43 (91.2%) | 12.04 | 1.77e-15 | 0.0027 |
| FP | `erm_cls` | 93.77 ± 0.00 | 82.04 ± 0.00 | 92.19 | 93.85 | 1.00 (93.8%) | 1.00 (93.8%) | 0.88 | 0 | 0.0000 |
| FP | `gem_linear_baseline` | 95.33 ± 0.00 | 85.68 ± 0.00 | 92.19 | 96.92 | 1.01 (95.3%) | 1.01 (95.3%) | 0.60 | 0 | 0.0000 |
| FP | `cosine_proto_baseline` | 85.60 ± 0.00 | 72.50 ± 0.00 | 84.38 | 78.46 | 1.54 (94.6%) | 1.40 (92.6%) | 5.27 | 0 | 0.0000 |
| FP | `dualstream_concat_ctrl` | 95.72 ± 0.00 | 88.17 ± 0.00 | 93.75 | 98.46 | 1.00 (95.7%) | 1.00 (95.7%) | 1.34 | 0 | 0.0000 |
| FP | `ablation_unconstrained` | 93.39 ± 0.39 | 78.66 ± 2.19 | 92.71 | 94.87 | 1.00 (93.4%) | 1.00 (93.4%) | 3.33 | 2.57 | 0.0224 |
| FP | `ablation_soft_ortho` | 92.74 ± 0.45 | 77.67 ± 1.31 | 90.10 | 93.85 | 1.01 (93.3%) | 1.01 (93.3%) | 2.35 | 0.29 | 0.0059 |
| FP | `ablation_qr_decoupled_v1` | 91.83 ± 1.40 | 77.45 ± 4.92 | 90.10 | 93.33 | 1.13 (94.2%) | 1.13 (94.2%) | 3.87 | 1.73 | 0.0248 |
| FP | `ablation_stiefel_no_cpi` | 93.77 ± 1.03 | 84.95 ± 3.19 | 91.15 | 93.85 | 1.04 (94.7%) | 1.04 (94.7%) | 1.45 | 1.4e-15 | 0.0088 |
| FP | `ablation_stiefel_no_adv` | 93.13 ± 1.12 | 83.17 ± 2.72 | 89.58 | 93.33 | 1.03 (93.6%) | 1.03 (93.6%) | 1.60 | 1.3e-15 | 0.0076 |
| FP | `cisd_net_single` | 93.39 ± 0.67 | 82.69 ± 2.60 | 89.58 | 93.33 | 1.02 (93.9%) | 1.02 (93.9%) | 1.49 | 1.4e-15 | 0.0089 |
| FP | `cisd_net_dualstream` | 93.39 ± 0.00 | 82.35 ± 1.13 | 90.10 | 96.92 | 1.03 (94.4%) | 1.03 (94.4%) | 2.41 | 1.92e-15 | 0.0071 |

## Repository contents

| Path | Contents |
| --- | --- |
| `src/cisd_net.py` | Model, Cayley parameterization, CPI objective, conformal computations |
| `src/train_and_evaluate.py` | Original verified v3 run functions with sanitized local CLI |
| `src/prepare_views.py` | Original 10%-crop and mask/letterbox view generation |
| `scripts/verify_reproduction.py` | Integrity + 99-run CPU numerical replay |
| `scripts/audit_manuscript_alignment.py` | Checks title, author, protocol counts, geometry and headline statistical results |
| `analysis/recompute_v3.py` | Recreates six LaTeX tables and two numerical plots from frozen evidence |
| `analysis/verify_reference.py` | Compares regenerated statistics with the original reference |
| `docs/PAPER_REPRODUCIBILITY_MAP.md` | Maps the manuscript's tables and figures to source files |
| `scripts/compute_bootstrap_ci.py` | Optional explicitly defined paired bootstrap |
| `scripts/stage_local_inputs.py` | Stage frozen source metadata under local `data/` |
| `manifests/` | Two final split manifests, mapping decisions, source traceability records |
| `predictions_full_precision/` | All 99 original full-precision per-run `.npz` archives |
| `results/` | Frozen 99-run ledger and available NVIDIA L4 profiling evidence |
| `extension/` | Additional implementation, numerical evidence, controls, paired comparisons and figure regeneration |
| `docs/` | Data/model provenance and numerical verification scope |

## Evidence boundaries and licensing

This release **does not** redistribute PlantDoc/FieldPlant photos or
pretrained weights, and does not include the 99 trained checkpoint NPZs.
Numerical validation from prediction archives and full model retraining are
distinct reproduction tiers. Original software is under MIT; original
author-generated records are under CC BY 4.0 to the extent they are
licensable, excluding upstream third-party rights. See [LICENSE](LICENSE),
[LICENSE-DATA](LICENSE-DATA) and [docs/DATA_AND_MODELS.md](docs/DATA_AND_MODELS.md).

## Citation

Please cite the version-specific software archive when using this release:

Saed Alqaraleh (2026). *CISD-Net: Joint Orthogonal Subspace Learning for Exact Task-Coordinate Preservation in Field Plant Disease Recognition* (v1.1.0). Zenodo. [10.5281/zenodo.25290450](https://doi.org/10.5281/zenodo.25290450).

```bibtex
@software{alqaraleh_cisdnet_2026,
  author  = {Alqaraleh, Saed},
  title   = {CISD-Net: Joint Orthogonal Subspace Learning for Exact Task-Coordinate Preservation in Field Plant Disease Recognition},
  year    = {2026},
  version = {1.1.0},
  doi     = {10.5281/zenodo.25290450},
  url     = {https://doi.org/10.5281/zenodo.25290450}
}
```

See [CITATION.cff](CITATION.cff) for machine-readable citation metadata. The DOI identifies the software archive, not the journal article.

**Release history:** [v1.0.1](https://github.com/saed-alqaraleh/cisd-net-plant-disease/releases/tag/v1.0.1) — [10.5281/zenodo.24303980](https://doi.org/10.5281/zenodo.24303980); [v1.0.0](https://github.com/saed-alqaraleh/cisd-net-plant-disease/releases/tag/v1.0.0) — [10.5281/zenodo.24263471](https://doi.org/10.5281/zenodo.24263471). Each DOI identifies its own archived version. The DOI metadata added to `main` after publication does not alter the tagged v1.1.0 archive.
