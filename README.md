# CISD-Net: Joint Orthogonal Subspace Learning for Exact Task-Coordinate Preservation in Field Plant Disease Recognition

[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25290450.svg)](https://doi.org/10.5281/zenodo.25290450) [![Verify frozen numerical evidence](https://github.com/saed-alqaraleh/cisd-net-plant-disease/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/cisd-net-plant-disease/actions/workflows/verify.yml) [![Verify numerical extension](https://github.com/saed-alqaraleh/cisd-net-plant-disease/actions/workflows/verify-extension.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/cisd-net-plant-disease/actions/workflows/verify-extension.yml)

**Exact preservation of learned task coordinates under nuisance attenuation.**

CISD-Net (Counterfactual-Invariant Subspace Decomposition Network) brings together joint orthogonal subspace learning, adaptive multi-view integration and uncertainty-aware recognition. Its central contribution is a precise answer to a fundamental question in representation learning: **when can a recognition head attenuate nuisance directions without changing its designated task coordinates?**

The framework establishes a necessary and sufficient preservation criterion, derives the directional classifier penalty induced by attenuation, and evaluates coordinate distortion on held-out field photographs and weight allocation in fitted classifiers. Experiments on PlantDoc and FieldPlant link the mathematical guarantees to measurable distortion, classifier-weight allocation, predictive accuracy, selective risk and conformal prediction sets.

**Research software:** [v1.1.0](https://github.com/saed-alqaraleh/cisd-net-plant-disease/releases/tag/v1.1.0) · **Permanent archive:** [10.5281/zenodo.25290450](https://doi.org/10.5281/zenodo.25290450)

[Research highlights](#research-highlights) · [Method](#method-at-a-glance) · [Quick start](#quick-start-reproduce-the-archived-numerical-evidence) · [Benchmark results](#benchmark-results) · [Citation](#citation)

## Research highlights

### Exact preservation, from theory to measurement

- **Complete preservation criterion.** Coordinate distortion separates into a within-task reconstruction term and a cross-block interference term. For positive reconstruction and subtraction coefficients and a full-column-rank combined basis, preservation for every input holds exactly when the task basis is orthonormal and orthogonal to the nuisance basis.
- **Direct geometric validation.** Joint Cayley and joint QR constructions preserve the task readout to numerical precision. The comparison with blockwise QR and soft orthogonality penalties reveals why a small cross-block overlap alone is insufficient.
- **Directional regularization.** For a fixed gate and joint frame with positive gains, the transformation retains the linear hypothesis class while imposing an explicit direction-dependent squared-weight penalty. The attenuation study quantifies how the fitted classifier reallocates its effective weights.
- **Matched predictive comparisons.** The same frozen representations, supplied leaf boxes and protocol partitions support comparisons with alternative basis constructions, learned gating, pooling, weighted nearest neighbors and a single-batch RanPAC readout.

### Quantitative findings

| Scientific question | Observed result |
| --- | --- |
| Does joint orthogonalization preserve the task readout? | Held-out input-normalized RMS distortion: **(1.27–1.93) × 10⁻¹⁶** for CISD-Net-S and **(1.13–1.30) × 10⁻¹⁶** for joint QR, versus **0.0339–0.1381** for blockwise QR. |
| How closely do the selected Cayley frames satisfy orthogonality? | Maximum archived cross-block overlap below **2.1 × 10⁻¹⁵** across all 36 Cayley fits in the main comparison. |
| How does attenuation affect fitted classifier weights? | Mean squared effective background-weight share decreases from **0.5000% → 0.2055% → 0.0254%** as the directional penalty multiplier rises from 6.25 to 16 to 100; all nine matched protocol–seed series follow the same ordering. |
| Does preservation accompany improved recognition? | On the retained official PlantDoc split (P1), CISD-Net-S achieves **75.21 ± 0.28%** accuracy and a **+4.27 percentage-point** gain over the free-form subspace head (95% CI 1.15–7.39; Holm-adjusted p = 0.032). |
| How do prediction sets change? | On P1, mean set size decreases from **4.07 to 2.87 labels** against free-form learning at the 95% nominal coverage target, with observed coverage of 95.2% and 95.9%, respectively. |
| What changes at identical accuracy? | On FieldPlant, CISD-Net-S and the free-form head both achieve 93.39% accuracy, while AURCC decreases from **3.33% to 1.49%**. |

The geometry guarantees apply to the learned coordinate readout at a fixed pooled input. The attenuation sweep changes both the directional penalty and the perturbation strength relative to the background gain; the measured weight allocation reflects their combined influence. The predictive results complement that guarantee rather than imply universal accuracy superiority. The full benchmark results, including reference classifiers that perform better on individual protocols, are provided below.

## Method at a glance

A photograph and its supplied leaf box produce four complementary views: full image, leaf crop, masked image and letterbox. A learned softmax gate integrates frozen DINOv2 features (optionally concatenated with ConvNeXt-Tiny features). The recognition head learns a joint orthonormal frame with protected and attenuated blocks, then rescales the protected, background and residual components with gains 1.00, 0.25 and 0.60 in the main setting.

```mermaid
flowchart TD
    A["Photograph + supplied leaf box"] --> B["Four complementary views"]
    B --> C["Frozen visual encoders"]
    C --> D["Learned view gate · pooled feature f"]
    D --> E["Joint orthogonal subspace frame"]
    E --> F["Task · gain 1.00"]
    E --> G["Background · gain 0.25"]
    E --> H["Residual · gain 0.60"]
    F --> I["Rescaled feature h"]
    G --> I
    H --> I
    I --> J["Linear classifier"]
    J --> K["Temperature scaling · conformal prediction sets"]
    E -.-> L["Training: paired feature perturbations and clutter probes"]
```

The protected coordinate identity follows from the joint constraint. The paired background perturbation and masking-response probes guide the learned orientation; the validation-selected temperature and separate calibration partition support uncertainty-aware predictions.

For the established mathematical parameterization, attribution, training objectives and exact implementation conventions, see [mathematical attribution and implementation details](REPRODUCIBILITY.md#mathematical-attribution-and-implementation-details).

## Quick start: reproduce the archived numerical evidence

The public package supports CPU-only numerical replay without raw benchmark photographs, pretrained weights, fitted checkpoints or a feature cache. Use separate Python environments with the pinned dependency files (Python 3.11 for the original workflow; Python 3.13 for the extension).

```bash
git clone https://github.com/saed-alqaraleh/cisd-net-plant-disease.git
cd cisd-net-plant-disease
```

### 1. Original benchmark and statistical replay

```bash
python -m pip install -r requirements-verify.txt -r requirements-analysis.txt
python scripts/verify_reproduction.py
python analysis/recompute_v3.py
python analysis/verify_reference.py
python scripts/audit_manuscript_alignment.py
```

The replay verifies the repository checksum manifest, all 99 archived prediction records and exact conformal-set agreement. It regenerates the original recognition metrics, seed aggregates, paired contrasts and numerical plots corresponding to manuscript **Figures 4–5**. The historical plot filenames are retained.

### 2. Extended geometry and reference comparisons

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

This workflow replays the archived extension results, regenerates the numerical figures corresponding to manuscript Figures 2–3, and executes gradient and initialization controls. The public plotting scripts reproduce the numerical content; manuscript-specific visual formatting and Figure 1 as a complete composite are not independently regenerated by these commands.

See [extension replay and optional refits](extension/README.md), the [manuscript-to-code map](docs/PAPER_REPRODUCIBILITY_MAP.md) and [reproducibility instructions](REPRODUCIBILITY.md) for exact outputs, dependencies and feature-cache prerequisites.

## Published research evidence

| Evidence | Coverage |
| --- | --- |
| Original benchmark | 99 prediction records across 3 protocols, 11 configurations and 3 seed records |
| Numerical extension | 66 distinct fits, partly overlapping the original comparison |
| Direct geometric analysis | 63 distortion profiles and 14,259 image–fit measurements |
| Classifier-weight analysis | 36 effective-weight summaries |
| Extended statistical comparisons | 84 exploratory paired intervals |
| Additional frozen-feature references | 3 deterministic weighted-neighbor runs, 9 single-batch RanPAC fits and 6 exploratory paired intervals |

The original and extension fit inventories overlap and are not additive. The extension intervals and the six additional reference intervals are exploratory and separate from the original Holm-adjusted family. Full-precision evidence is available in [extension/evidence](extension/evidence/), [predictions_full_precision](predictions_full_precision/) and [results](results/).

The v1.1.0 release passed all 30 prepublication checks, and both repository verification workflows are publicly recorded in [GitHub Actions](https://github.com/saed-alqaraleh/cisd-net-plant-disease/actions).

## Benchmark results

The comparison covers two PlantDoc partitions and one FieldPlant partition. Among the 11 original configurations, CISD-Net-S achieves the highest P1 overall accuracy and macro-F1 (75.21% and 74.19%) and the highest Q4 accuracy on both PlantDoc protocols. The expanded frozen-feature comparisons provide complementary evidence about predictive performance independently of the preservation guarantee.

| Protocol | CISD-Net-S | Weighted nearest neighbors | Single-batch RanPAC |
| --- | ---: | ---: | ---: |
| P1 | **75.21%** | 66.01% | 75.04% |
| P2 | 75.80% | 72.15% | **81.43%** |
| FP | 93.39% | 96.11% | **96.37%** |

The table reports top-1 accuracy for the three selected heads only. The additional classifiers use matched four-view frozen DINOv2 inputs and their own fitting rules. See the [six paired reference comparisons](extension/evidence/reference_summary.csv) and [extension metric summaries](extension/evidence/metrics_summary.csv) for complete results. The original comparison also includes cosine prototypes, GeM and dual-stream concatenation.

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

## Detailed numerical results

The following tables retain the complete original geometry and recognition summaries for transparent comparison with the archived main study.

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

## Reproducibility scope and data access

The supplied leaf box is part of the evaluation protocol for crop and masked views; detector error is not evaluated. Joint orthogonality establishes coordinate preservation rather than statistical independence or semantic identification of disease and nuisance factors.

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

The repository distinguishes numerical evidence replay from independent model refitting and raw-image feature extraction. The optional original frozen embedding cache and historical perceptual-hash manifest are not redistributed. Refits require the verified cache and its recorded ordering; newly extracted features must be validated before being described as reproducing the archived fits.

PlantDoc and FieldPlant images and pretrained backbone weights are obtained from their respective original sources under applicable access and licensing terms. Trained checkpoints are not redistributed. See [data and model provenance](docs/DATA_AND_MODELS.md) and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for access requirements and replication tiers.

Original software is distributed under [MIT](LICENSE); eligible author-generated research records are distributed under [CC BY 4.0](LICENSE-DATA), subject to upstream third-party rights.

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
