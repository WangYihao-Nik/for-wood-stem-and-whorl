# Stem Rings and Whorl Peaks

Yihao WANG · FOR-wood v2

This repository estimates stem diameters and the heights of branch whorls from individual laser scans. Both models use only the public training labels and the supplied point clouds. There are no external model weights, synthetic training examples, or test labels.

## Reproduce

Download the original, unmodified [FOR-wood v2 archive](https://doi.org/10.5281/zenodo.24083541). Use a clean Python 3.14 environment. The reference environment is CPython 3.14.6 on Windows x64. The two workers run on CPU.

```sh
python -m pip install -r requirements.txt
python -B test_format.py
python -B run.py /path/to/ST_WhorlDetection_StemEstimation_v2.zip --workers 2
```

The last command verifies the archive against the checksum published on Zenodo, extracts features, runs validation, fits both estimators, and writes `FOR-wood.zip`. It never sends data or results. The two CSV files at the root of the output ZIP are `stem_references.csv` with columns `TreeID,Z,D` and `branch_references.csv` with columns `TreeID,Z,whorl_number`. All distances are in metres. Local caches, validation reports and CSV files remain outside the output ZIP. Use a fresh checkout when changing the feature extraction code.

For a training-only check, append `--preview` to the command. This also supports a partial training archive preserving the original folder layout, both training label tables and at least five complete trees from the same source. The preview skips submission packaging.

## Stem diameter

The estimator finds the densest low stem region and follows it upward in 25 cm steps. Circles from random triples are scored by radial support, angular coverage and consistency with the previous section. A robust fit reduces the influence of branches. A second pass follows the smoothed centreline. A weighted taper model fills low-confidence sections.

Four-fold cross-validation groups rows by tree. Candidate profiles include the geometric fit, a correction for widening near the crown, Extra Trees, histogram gradient boosting and a blend. Selection minimizes pooled root mean squared diameter error at 0.6 m, 1.3 m and successive whole metres from 2 m within the labelled height range. Missing diameter cells are skipped. The selected estimator is fitted to the training data before inference. The local selection metric in `diam/evaluation.json` is a model-selection estimate.

## Whorl heights

The detector measures point counts, radial offsets and angular coverage in 2 cm height bins around the estimated stem. Gradient boosting learns a smooth proximity target from the training whorls. The model selects local maxima using thresholds and minimum spacing calibrated on trees held out within each data source. The source is inferred from the public tree naming convention. Fixed random seeds govern sampling and fitting.

The separate validation pass reserves the final fifth of sorted tree IDs within each source for assessment, then tunes parameters on a different subset. It writes `whorl/validation.json` with per-tree precision, recall and F1 using one-to-one matches within 5 cm. The official Skill score depends on the organizer's baseline and hidden labels. The final run recalibrates on the training set and predicts heights for every test tree.

## Data credit

Philiph Lundberg, Stefano Puliti, Jiri Pyörälä and coauthors, [FOR-wood v2](https://doi.org/10.5281/zenodo.24083541), 2026. Data and derived prediction tables are covered by [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The predictions are algorithmic estimates derived from the released scans. This source package excludes the dataset and predictions.

[Official challenge and evaluation](https://www.codabench.org/competitions/18295/)

## Automated verification

The optional manual workflow runs the same training and verification on a standard Ubuntu runner. It downloads the published scans from Zenodo, checks the archive, and reports validation by tree. To retrieve the predictions privately, supply the base64 representation of a public PEM recipient certificate when dispatching the workflow. Only a CMS-encrypted output bundle is retained, for one day. Do not provide private keys. Without a certificate the job only reports validation.
