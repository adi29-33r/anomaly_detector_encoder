# Deep Autoencoder-Based Unsupervised Anomaly Detection

Phase 1 provides the initial project structure and AI4I 2020 dataset exploration.

## Setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python phase1_explore.py
```

## Phase 2: Preprocessing

```powershell
python phase2_preprocess.py
python -m unittest tests/test_phase2_preprocessing.py
```

Phase 2 splits normal observations into normal-only training, normal-only validation,
and a held-out test set that combines normal observations with failure observations.
The StandardScaler is fitted only on the normal training data and is then reused for
validation and test observations. No failure labels are included in the feature set.

## Phase 3: Deep Autoencoder Training

```powershell
python train_model.py
python -m unittest tests/test_phase3_autoencoder.py
```

The 95th percentile is the initial configurable threshold. The training script also
prints 95th, 97th, and 99th percentile thresholds calculated only from normal
validation reconstruction errors. Test labels are not used for training or threshold
selection.

## Phase 4: Prediction and Evaluation

```powershell
python predict.py
python -m unittest tests/test_phase4_evaluation.py
```

This phase loads the trained autoencoder and threshold, evaluates the test set,
trains and evaluates an Isolation Forest baseline, and exports:

- `data/reports/anomaly_predictions.csv`
- `reports/model_comparison.csv`
- `reports/model_comparison.json`
- Phase 4 comparison and distribution graphs

## Phase 5: Streamlit Dashboard

```powershell
.venv\Scripts\Activate.ps1
streamlit run frontend/app.py
```

The dashboard reloads the saved model, scaler, threshold, test predictions, and
evaluation metrics. New CSV uploads must contain the five sensor feature columns.
They are scaled using the saved training scaler and classified using the saved
autoencoder and reconstruction threshold. Dashboard loading does not retrain the
model or create a separate anomaly detector.

## Phase 6: University Documentation

- [Project report](/D:/2COLLEGE%202027/PROJECTS'2023--/anomaly_detector_encoder/docs/PROJECT_REPORT.md)
- [Presentation and viva outline](/D:/2COLLEGE%202027/PROJECTS'2023--/anomaly_detector_encoder/docs/PRESENTATION_OUTLINE.md)
- [Execution guide](/D:/2COLLEGE%202027/PROJECTS'2023--/anomaly_detector_encoder/docs/EXECUTION_GUIDE.md)

## Improved Dashboard and Threshold Analysis

```powershell
python threshold_experiment.py
streamlit run frontend/app.py
```

The dashboard includes overview charts, model metrics and confusion matrices,
observation filtering, sensor monitoring, CSV upload prediction, and downloads.
Threshold candidates are derived only from normal validation reconstruction
errors. Test-set metrics are diagnostic and are never used to select the saved
threshold.
