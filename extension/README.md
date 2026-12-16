# CISD-Net v1.1.0 numerical extension

**CISD-Net: Joint Orthogonal Subspace Learning for Exact Task-Coordinate Preservation in Field Plant Disease Recognition**

Saed Alqaraleh, Mutah University, Jordan

saed.alqaraleh@mutah.edu.jo

Pattern Analysis and Applications

See the journal supplement for Tables S1–S4 (the submission PDF is not distributed here). The data files retain unrounded values. P1 and P2 use the retained PlantDoc official test and stratified partitions, respectively. FP denotes the FieldPlant grouped partition.

## Numerical replay

From the extension directory run the following commands in a Python environment with NumPy and pandas. Matplotlib is needed only for figures. The numerical analyses used Python 3.13.5, NumPy 2.3.5 and pandas 2.2.3.

```sh
sha256sum -c SHA256SUMS
python audit_public.py
python verify.py
python references.py
mkdir -p ../outputs/extension-figures
(cd ../outputs/extension-figures && python ../../extension/figures.py)
```

The checksum command is optional on systems without sha256sum. The verification script requires no network, images, models or GPU. It recalculates least-ambiguous prediction sets from calibration scores with the singleton fallback, five metrics per fit and all 84 exploratory paired intervals. It also aggregates the archived image measurements, checks the directional calculation for Fig. 1c and verifies the effective weight fractions and their ordering. The plotting script writes Fig2.pdf and Fig3.pdf to the working directory.

## Units and comparisons

- evidence/fits.csv indexes 66 distinct fits with calibration and test prediction arrays in evidence/predictions. The image identifiers are Unicode strings. The P1 gate repeat served as a determinism check and contributes no additional estimate. The original 99 records and the 66 rows here overlap. Counts must not be added.
- evidence/metrics_summary.csv reports sample standard deviations across three seeded fits. A blank standard deviation denotes a deterministic gate. Accuracy, macro-F1, coverage and area under the risk–coverage curve (AURCC) are proportions in this file. Set sizes are label counts.
- evidence/paired_bootstrap.csv gives CISD-Net-S minus each comparator, in percentage points or labels. Resampling uses common image indices across heads and seeds, with NumPy default_rng seeds 64201, 64202 and 64203 for P1, P2 and FP. Accuracy uses 20,000 draws. Coverage, cardinality and AURCC use the first 2,000. Ties in confidence retain resampled order. These exploratory percentile intervals condition on fitted models and thresholds. For the three shared ablation controls these are fresh bootstrap draws, so endpoints can vary slightly from the main study. The main study retains its original intervals and Holm family.
- evidence/distortion_per_image.csv contains 14,259 image–fit observations across 63 fitted subspace models. The identity error is the norm of the vector residual in Eq. (6). The total, within and cross columns describe norms, with normalized columns divided by the pooled input norm. evidence/distortion_per_fit.csv gives geometric diagnostics, RMS values and quantiles. AURCC and distortion are smaller for lower risk and smaller coordinate change, respectively.
- evidence/effective_weight_fractions.csv records the three squared effective weight shares before temperature scaling and the absolute error in Eq. (8). The 36 fits here consist of 27 single-stream Cayley fits across three gains and nine joint QR fits. This set differs from the 36 main-study Cayley fits in Table 2.
- evidence/tests.csv, evidence/initialization_audit.csv and evidence/qr_all_frame_objectives_gradient.csv contain numerical gradient and matched-initialization checks.

- evidence/reference_predictions.csv contains hard test predictions for three deterministic DINOv2 weighted nearest-neighbor runs (seed 0 is a placeholder) and nine single-batch RanPAC fits. evidence/reference_summary.csv gives the six exploratory comparisons in Table 7. Accuracy and macro-F1 use percentages. The paired differences and intervals use percentage points. The command python references.py checks ordering, true labels and all summary entries against the per-image results. The weighted vote follows the DINOv2 evaluation rule. The random feature readout follows McDonnell et al. (NeurIPS 2023) with batch fitting and a separate validation set. Neither classifier contributes calibrated confidence or conformal results.
- evidence/PlantDoc.csv and evidence/FP.csv map cached target identifiers to labels and partitions.

## Model implementation and replication scope

For optional refits use Linux and the preserved v1.0.1 source in the repository root beside extension. From the repository root run the following commands. Set CACHE to a locally prepared four-view feature archive. Both refit output directories must be new. Install the original repository training dependencies and the extension replay dependencies as appropriate.

```sh
mkdir -p outputs/extension-checks
(cd outputs/extension-checks && python ../../extension/controls.py)
CACHE=/path/to/real_4view_backbone_embeddings_v3.npz
python extension/train.py --cache "$CACHE" --output outputs/refits --workers 4
python extension/references.py --cache "$CACHE" --output outputs/readouts
```

The first command checks the gradients and initialization. The second Python command fits 66 heads, compares the stored calibration and test outputs, and checks the regenerated geometry against the supplied tables. It uses process-based parallelism with fork. The third fits the two extra reference classifiers. Compare outputs/readouts/reference_summary.csv with extension/evidence/reference_summary.csv. Keep the generated checkpoints and cache local.

These commands were tested using the existing four-view archive with SHA-256 736424459e298317ffb1f94838d45e7daad0ecb71f99d6f44ca54ad96c036205. The cache is excluded. Re-extraction requires separately obtained images and pretrained weights. The refit checks assume the archived features, identifiers and ordering. Numerical differences from fresh GPU extraction may affect model selection. Use the numerical replay above to audit results independently of feature extraction.

### Cache ordering and prerequisites

The legacy raw-image path is documented in the root REPRODUCIBILITY.md (historical v1.0.1 workflow). The extension accepts an existing cache only. The legacy loader rejects an existing cache if its SHA-256 differs from the original hash above; freshly extracted features are not automatically interchangeable. The cache contains 3,721 targets in the order of manifests/provenance/targets.csv, and the extension selects the retained cohort rows by target_idx, checks target_id and clutter_score, and asserts train/validation/calibration/test counts. Raw-image extraction was not independently rerun for this update. A different cache must not be described as reproducing the verified refits.
