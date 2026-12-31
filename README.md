# Stem Rings and Whorl Peaks

Yihao WANG · FOR-wood v2

This repository estimates stem diameters and the heights of branch whorls from individual laser scans. Both models use only the public training labels and the supplied point clouds. There are no external model weights, synthetic training examples, or test labels.

## Reproduce

Download the original, unmodified [FOR-wood v2 archive](https://doi.org/10.5281/zenodo.24083541). Use a clean Python 3.14 environment. The reference environment is CPython 3.14.6 on Windows x64. The two estimators run concurrently on CPU. The worker count is per estimator.

```sh
python -m pip install -r requirements.txt
python -B test_format.py
python -B run.py /path/to/ST_WhorlDetection_StemEstimation_v2.zip --workers 2
```

The last command verifies the archive against the checksum published on Zenodo, extracts features, runs validation, fits both estimators, and writes `FOR-wood.zip`. It never sends data or results. The two CSV files at the root of the output ZIP are `stem_references.csv` with columns `TreeID,Z,D` and `branch_references.csv` with columns `TreeID,Z,whorl_number`. All distances are in metres. Local caches, validation reports and CSV files remain outside the output ZIP. Use a fresh checkout when changing the feature extraction code.

For a training-only check, append `--preview` to the command. This also supports a partial training archive preserving the original folder layout, both training label tables and at least five complete trees from the same source. The preview skips submission packaging.

## Stem diameter

A first pass follows the densest part of the trunk through overlapping cross sections. Robust circle fits provide a geometric radius, angular coverage and residual shape. A second pass uses neighbouring stem sections to estimate taper and reject branch returns. Further features summarize the central mass and radial distribution at multiple heights and scales.

Each diameter candidate is evaluated in four folds grouped by tree. This compares the initial geometric estimate and regression alternatives with smoothed profiles and additional radial features. At each source, the candidate with the lowest pooled validation error is refit for the final predictions. The value in diam/evaluation.json reflects model selection on training trees. The hidden benchmark is scored separately.

## Branch whorls

The detector follows the central stem and aggregates point counts, angular coverage and radial structure in 2 cm height bins. A shared gradient boosting model is combined with source-specific estimators for aerial scans from Norway and ground-based scans from Sweden. Within training, three folds of whole trees are used to calibrate the estimates and choose the peak threshold and spacing. Norwegian trees from one plot stay together in this calibration split. The method compares the detector with a regular spacing model fitted on training labels to account for sparse returns.

The outer validation step holds back the final fifth of the sorted IDs in each source before model fitting and calibration. The file whorl/validation.json reports precision, recall and F1 computed with a one-to-one height match within 5 cm. Official Skill uses the organizers' baseline and hidden labels. The final fit uses all training trees.

## Data credit

Philiph Lundberg, Stefano Puliti, Jiri Pyörälä and coauthors, [FOR-wood v2](https://doi.org/10.5281/zenodo.24083541), 2026. Data and derived prediction tables are covered by [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The predictions are algorithmic estimates derived from the released scans. This source package excludes the dataset and predictions.

[Official challenge and evaluation](https://www.codabench.org/competitions/18295/)

## Automated verification

The optional manual workflow runs the same training and verification on a standard Ubuntu runner. It downloads the published scans from Zenodo, checks the archive, and reports validation by tree. To retrieve the predictions privately, supply the base64 representation of a public PEM recipient certificate when dispatching the workflow. Only a CMS-encrypted output bundle is retained, for one day. Do not provide private keys. Without a certificate the job only reports validation.

## Section diagnostics

Run python -B sections.py forest.zip --workers 2 to validate a compact representation of the point clouds. This checks a second centreline fit, radial counts, angular occupancy, projected branch heights, and cross-section statistics on each tree. The features are computed without reference labels. The local file profiles.npz contains the derived arrays and train/test flags for comparing estimators. The workflow also verifies the archive round trip and includes the section diagnostics in the encrypted output. No coordinates or reference labels are published.
