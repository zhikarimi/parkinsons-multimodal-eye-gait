# Multimodal Parkinson's Disease Classification Using Eye and Gait Video Features

## Overview

This repository provides a Python pipeline (`src/pd_multimodal_pipeline.py`) for multimodal classification of Parkinson's disease (PD) using video recordings of eye movements and gait. The script indexes paired eye and gait video files, extracts deep visual embeddings with a pretrained `ResNet50` network alongside motion statistics from dense optical flow, fuses representations into a unified feature vector, and evaluates multiple classifiers using subject-grouped cross-validation (`StratifiedGroupKFold`)[cite: 70].

## Abstract

Motor and non-motor impairments in Parkinson's disease affect both locomotion and oculomotor behavior[cite: 58]. This project implements an experimental pipeline that extracts frame-sampled `ResNet50` feature averages and Farnebäck optical flow summary statistics from paired eye and gait videos, concatenates them into a 4,104-dimensional feature representation, and benchmarks five supervised learning models (`RandomForestClassifier`, `XGBClassifier`, `ExtraTreesClassifier`, `SVC`, and `MLPClassifier`) under subject-grouped cross-validation to prevent subject leakage across train and test splits[cite: 70].

## Research Background

Clinical assessments such as Hoehn and Yahr (H&Y) staging and UPDRS motor examination rely on observable motor signs and rater judgment[cite: 58]. Non-invasive video-based analysis of gait and eye fixation/motion patterns has been studied as a way to quantify movement characteristics without attaching wearable sensors or invasive electrodes[cite: 58].

## Original Research Paper

* **Title:** A multimodal Parkinson quantification by fusing eye and gait motion patterns, using covariance descriptors, from non-invasive computer vision
* **Authors:** John Archila, Antoine Manzanera, Fabio Martínez
* **Year:** 2022
* **Journal:** *Computer Methods and Programs in Biomedicine*, Vol. 215, Article 106607
* **DOI:** `10.1016/j.cmpb.2021.106607`
* **Link:** [https://doi.org/10.1016/j.cmpb.2021.106607](https://doi.org/10.1016/j.cmpb.2021.106607)
* **Relation to This Project:** This repository adapts the multimodal eye-and-gait concept from Archila et al. (2022) into a tabular feature-concatenation and scikit-learn/XGBoost cross-validation pipeline. Unlike the reference paper—which constructs frame-level spatial covariance matrices on a Riemannian manifold, computes Riemannian/geometric means, and applies early or late fusion via Random Forest—this implementation averages sampled `ResNet50` embeddings and four Farnebäck optical flow summary metrics per video, concatenates them directly (early feature concatenation), and evaluates five classifiers[cite: 56, 57, 61, 70].

## Dataset Description

* **Dataset Name:** Not specified by a formal public dataset name in the code or execution logs; the pipeline expects two directories containing `.mp4` files: eye videos (`DATAEyes`) and gait videos (`DATAGait`).
* **Source & Official Link:** Not specified in the code or execution logs. (In Archila et al., 2022, experiments were conducted with 13 control subjects and 13 PD patients under ethics approval from Universidad Industrial de Santander.)
* **Data & Filename Convention:** Files are matched by `(label, subject, trial)` parsed from filenames following `label_subject_trial_version.mp4`.
* **Sample, Feature, and Class Counts:** In the recorded execution log (`Results.docx`), 52 eye video files and 26 gait video files were discovered, yielding 26 matched samples across 13 subjects with class distribution `{0: 13, 1: 13}` and 4,104 combined features per sample.
* **Usage:** Raw video files and generated `.pkl`/`.csv` artifacts are excluded via `.gitignore`. Prepare your local eye and gait `.mp4` folders and update `BASE_DIR`, `EYES_DIR`, `GAIT_DIR`, and `OUTPUT_DIR` in `src/pd_multimodal_pipeline.py` before running[cite: 62, 70, 73].

## Project Objectives

* Automatically pair eye and gait `.mp4` recordings by label, subject ID, and trial ID
* Extract deep visual features (`ResNet50`) and optical flow motion statistics (`Farnebäck`) from eye and gait videos
* Evaluate multiple machine learning classifiers using `StratifiedGroupKFold` grouped by `subject_id`
* Provide data quality checks, dimensionality reduction visualizations (PCA / t-SNE), feature importance summaries, and a label-shuffling sanity check[cite: 70]

## Methodology

1. **Metadata Construction (`create_metadata_from_files`):** Scans `.mp4` files in the eye and gait directories, parses `label`, `subject`, `trial`, and optional `version`, pairs up to two eye versions (`path_eye_1`, `path_eye_2`) with matching `path_gait`, and sorts records by `["label", "subject_id", "trial_id"]`.
2. **Deep Feature Extraction (`build_resnet50_feature_model`, `extract_deep_features_from_video`):** Samples every 10th frame (`sample_every=10`, up to `max_frames=300`), resizes frames to `(224, 224)`, converts `BGR` to `RGB`, applies `ResNet50` `preprocess_input`, passes frames through `ResNet50(weights="imagenet", include_top=False, pooling="avg")`, and averages feature vectors across sampled frames (2,048 dimensions). For eye videos, `eye_deep_1` and `eye_deep_2` are averaged elementwise.
3. **Kinematic Feature Extraction (`FeatureExtractor.extract_kinematic_features_from_video`):** Samples every 10th frame (`sample_every=10`), resizes to `(224, 224)`, converts to grayscale, computes dense optical flow via `cv2.calcOpticalFlowFarneback`, converts flow vectors to polar magnitude and angle (`cv2.cartToPolar`), and averages per-frame `[mean(mag), std(mag), mean(ang), std(ang)]` across valid frames (4 dimensions; averaged across two eye versions for `eye_kinematic_features`).
4. **Early Feature Concatenation (`build_combined_dataset`):** Concatenates `[eye_deep (2048), eye_kinematic (4), gait_deep (2048), gait_kinematic (4)]` into a 4,104-element `float32` feature vector `X`, with `y` (`int32`) and `groups` (`subject_id`).
5. **Grouped Cross-Validation & Sanity Check (`run_cross_validation`):** Runs repeated `StratifiedGroupKFold` (`n_splits=5`, `n_repeats=5` in the recorded run, with `use_oversample=False` and `master_seed=2024`, incrementing seed per repeat) with `groups=subject_id`. Also includes a label-shuffling test (`n_splits=5`, `n_repeats=3`) using `sklearn.utils.shuffle(y, random_state=0)`[cite: 70, 73].

## Model Architecture / Algorithms

* **Feature Extractor:** `ResNet50` (`weights="imagenet"`, `include_top=False`, `input_shape=(224, 224, 3)`, `pooling="avg"`, `trainable=False`)
* **RandomForest:** `RandomForestClassifier(n_estimators=500, criterion="entropy", class_weight="balanced", random_state=master_seed)`
* **XGBoost:** `XGBClassifier(n_estimators=500, learning_rate=0.1, max_depth=6, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=master_seed)` with `scale_pos_weight` dynamically adjusted per training fold for binary targets
* **ExtraTrees:** `ExtraTreesClassifier(n_estimators=500, criterion="entropy", class_weight="balanced", random_state=master_seed)`
* **SVM:** `Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=master_seed))])`
* **MLP:** `Pipeline([("scaler", StandardScaler()), ("mlp", MLPClassifier(hidden_layer_sizes=(256, 128, 64), activation="relu", solver="adam", alpha=0.001, learning_rate="adaptive", max_iter=1000, early_stopping=True, validation_fraction=0.1, random_state=master_seed))])`[cite: 70]

## Project Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
└── src/
    └── pd_multimodal_pipeline.py
```

## Requirements and Dependencies

See `requirements.txt` (`numpy`, `pandas`, `opencv-python-headless`, `scikit-learn`, `xgboost`, `imbalanced-learn`, `matplotlib`, `seaborn`, `tqdm`, `tensorflow`). Note that `src/pd_multimodal_pipeline.py` was originally authored for Google Colab (`google.colab.drive.mount`) and includes `!pip install ...` lines at the top[cite: 70].

## Installation

```bash
python -m venv .venv
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

1. Place your eye `.mp4` files and gait `.mp4` files in separate directories following `label_subject_trial_version.mp4`.
2. In `src/pd_multimodal_pipeline.py`, update `BASE_DIR`, `EYES_DIR`, `GAIT_DIR`, and `OUTPUT_DIR` for your local or cloud environment, and remove or comment out Colab-specific lines (`!pip ...` and `from google.colab import drive`) if running outside Google Colab[cite: 70].

## Execution Instructions

```bash
python src/pd_multimodal_pipeline.py
```

## Experimental Setup

In the recorded run (`Results.docx`):
* **Dataset:** 26 paired samples (13 subjects, class counts `{0: 13, 1: 13}`), 4,104 features per sample, 0 `NaN`/`Inf` values, and 0 zero-variance features
* **Cross-Validation:** `StratifiedGroupKFold` with `n_splits=5`, `n_repeats=5` (125 total model-fold evaluations across 5 models), `master_seed=2024` (seeds `2024`–`2028`), `use_oversample=False`
* **Null Test:** `StratifiedGroupKFold` with `n_splits=5`, `n_repeats=3` (75 evaluations) on `shuffle(y, random_state=0)`[cite: 70, 73]

## Results and Evaluation Metrics

Computed metrics in `ModelTrainer.compute_metrics` are `accuracy`, `precision` (weighted), `recall` (weighted), `f1` (weighted), `mcc` (`matthews_corrcoef`), `specificity` (`tn / (tn + fp)` for labels `[0, 1]`), and `auc` (binary ROC-AUC)[cite: 70].

From the recorded console summary in `Results.docx` (26 samples, 13 subjects, 5x5 `StratifiedGroupKFold`)[cite: 73]:

| Model | Accuracy | Precision | Recall | F1 | MCC | Specificity | AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RandomForest | 0.9667 | 0.9750 | 0.9667 | 0.9657 | 0.9414 | 0.9333 | 0.9778 |
| ExtraTrees | 0.9667 | 0.9750 | 0.9667 | 0.9657 | 0.9414 | 0.9333 | 0.9778 |
| MLP | 0.9667 | 0.9750 | 0.9667 | 0.9657 | 0.9414 | 0.9333 | 0.9778 |
| SVM | 0.9167 | 0.9417 | 0.9167 | 0.9124 | 0.8569 | 0.8333 | 0.9778 |
| XGBoost | 0.6833 | 0.7000 | 0.6833 | 0.6743 | 0.3821 | 0.7000 | 0.8444 |

*Reported standard deviations in the console summary:* RandomForest reports `0.9657 ± 0.0700` (F1), `0.9667 ± 0.0680` (Accuracy), `0.9414 ± 0.1196` (MCC), and `0.9778 ± 0.0454` (AUC). (Note: 95% confidence intervals are not explicitly printed in `Results.docx`; per-fold CSV files were not included in the provided inputs.)[cite: 73]

*Label-shuffling sanity check (`Results.docx`, 5-fold x 3 repeats):* Mean accuracy and F1 were `0.6222` / `0.6216` (ExtraTrees), `0.6222` / `0.6253` (MLP), `0.6000` / `0.5890` (SVM), `0.5722` / `0.5568` (RandomForest), and `0.5667` / `0.5722` (XGBoost)[cite: 73].

## Reproducibility

Fixed `master_seed=2024` across repeats (`seed = master_seed + rep`), deterministic frame sampling (`sample_every=10`, `max_frames=300`), and `StratifiedGroupKFold` grouped by `subject_id` support reproducibility when given the same video files and package versions. However, `features_cache.pkl` was loaded from cache in the recorded run, and `MLPClassifier` uses `early_stopping=True` and multi-threaded/parallel execution (`n_jobs=-1`), which can introduce minor run-to-run variation[cite: 70, 73].

## Limitations

* **Small Sample and Subject Count:** The recorded dataset contains 26 samples from 13 subjects (`{0: 13, 1: 13}`), which limits statistical power and generalization to broader populations[cite: 73].
* **High Feature-to-Sample Ratio:** With 4,104 features and 26 samples (`157.8` features per sample), overfitting risk is high; `add_feature_selection_pipeline()` is defined as an example helper in the script but is not wired into `run_cross_validation()`[cite: 70, 73].
* **Elevated Shuffled-Label Scores:** In the label-shuffled sanity check (`Results.docx`), mean accuracy and F1 ranged from `0.5667` to `0.6253` rather than staying tightly around `0.50`, reflecting small-sample variance across folds[cite: 73].
* **Environment Coupling:** Hardcoded `/content/drive/...` paths and Colab commands require editing for local execution[cite: 70].

## Future Work

* Validate on larger, multi-center clinical cohorts with documented disease severity labels[cite: 58, 67].
* Integrate inside-fold feature selection or dimensionality reduction directly into `run_cross_validation()` so feature selection never touches test data[cite: 70].
* Compare direct feature concatenation against Riemannian covariance descriptors as formulated in Archila et al. (2022)[cite: 57, 61, 70].

## References

1. Archila, J., Manzanera, A., & Martínez, F. (2022). A multimodal Parkinson quantification by fusing eye and gait motion patterns, using covariance descriptors, from non-invasive computer vision. *Computer Methods and Programs in Biomedicine*, 215, 106607. [https://doi.org/10.1016/j.cmpb.2021.106607](https://doi.org/10.1016/j.cmpb.2021.106607)[cite: 56, 57]

## Citation

If you reference this repository or its pipeline, please cite both the underlying research article and this repository:

```bibtex
@article{archila2022multimodal,
  title   = {A multimodal Parkinson quantification by fusing eye and gait motion patterns, using covariance descriptors, from non-invasive computer vision},
  author  = {Archila, John and Manzanera, Antoine and Mart{\'i}nez, Fabio},
  journal = {Computer Methods and Programs in Biomedicine},
  volume  = {215},
  pages   = {106607},
  year    = {2022},
  doi     = {10.1016/j.cmpb.2021.106607}
}
```

## License

No license file was included in the provided project files. Add a `LICENSE` file (such as MIT) if you intend to specify open-source reuse terms.