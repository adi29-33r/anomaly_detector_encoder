import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "data"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from load_data import SENSOR_FEATURES
from predict import load_autoencoder, load_threshold, predict_autoencoder


@st.cache_resource
def load_saved_assets():
    model_path = PROJECT_ROOT / "models" / "autoencoder.pth"
    scaler_path = PROJECT_ROOT / "models" / "scaler.pkl"
    threshold_path = PROJECT_ROOT / "models" / "threshold.json"
    predictions_path = PROJECT_ROOT / "data" / "reports" / "anomaly_predictions.csv"

    missing_files = [
        path
        for path in (model_path, scaler_path, threshold_path)
        if not path.exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Run python phase2_preprocess.py, python train_model.py, "
            "and python predict.py before starting the dashboard."
        )

    model, device = load_autoencoder(model_path)
    scaler = joblib.load(scaler_path)
    threshold = load_threshold(threshold_path)

    predictions_df = (
        pd.read_csv(predictions_path)
        if predictions_path.exists()
        else pd.DataFrame()
    )
    return model, device, scaler, threshold, predictions_df


def predict_uploaded_csv(
    uploaded_df: pd.DataFrame,
    model,
    device,
    scaler,
    threshold: float,
) -> pd.DataFrame:
    missing_features = [
        feature for feature in SENSOR_FEATURES if feature not in uploaded_df.columns
    ]
    if missing_features:
        raise ValueError(
            "The uploaded CSV is missing required sensor features: "
            + ", ".join(missing_features)
        )

    feature_df = uploaded_df[SENSOR_FEATURES].copy()
    if feature_df.isna().any().any():
        raise ValueError(
            "The uploaded CSV contains missing sensor values. "
            "Please remove or fill them before prediction."
        )

    try:
        feature_values = feature_df.astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "All sensor feature columns must contain numeric values."
        ) from error

    scaled_features = scaler.transform(feature_values)
    predictions, reconstruction_errors = predict_autoencoder(
        model,
        scaled_features,
        threshold,
        device,
    )

    result = uploaded_df.copy()
    result["Reconstruction error"] = reconstruction_errors
    result["Anomaly threshold"] = threshold
    result["Predicted class"] = np.where(
        predictions == 1,
        "Anomaly",
        "Normal",
    )
    return result


st.set_page_config(
    page_title="Industrial Anomaly Detection",
    page_icon="⚙️",
    layout="wide",
)

st.title("Deep Autoencoder-Based Industrial Anomaly Detection")
st.write(
    "This dashboard uses the saved PyTorch autoencoder, the normal-training-fitted "
    "StandardScaler, and the saved reconstruction-error threshold. "
    "It is trained on AI4I 2020 normal operating observations."
)

try:
    model, device, scaler, threshold, predictions_df = load_saved_assets()
except (FileNotFoundError, OSError) as error:
    st.error(str(error))
    st.stop()

comparison_path = PROJECT_ROOT / "reports" / "model_comparison.json"
if comparison_path.exists():
    comparison_metrics = json.loads(
        comparison_path.read_text(encoding="utf-8")
    )
else:
    comparison_metrics = {}

total_observations = (
    len(predictions_df) if not predictions_df.empty else 0
)
if not predictions_df.empty:
    predicted_classes = predictions_df["Predicted class"]
    anomaly_count = int((predicted_classes == "Anomaly").sum())
    normal_count = int((predicted_classes == "Normal").sum())
    anomaly_percentage = 100.0 * anomaly_count / total_observations
else:
    anomaly_count = 0
    normal_count = 0
    anomaly_percentage = 0.0

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Model Performance",
        "Observation Details",
        "Sensor Monitoring",
        "Predict New Data",
    ],
)

st.sidebar.markdown("---")
st.sidebar.info(
    f"Saved anomaly threshold: **{threshold:.6f}**\n\n"
    "An observation is anomalous when reconstruction error is greater "
    "than this threshold."
)

if page == "Overview":
    st.subheader("Dataset and Test Results")
    metric_columns = st.columns(4)
    metric_columns[0].metric("Test observations", total_observations)
    metric_columns[1].metric("Normal detected", normal_count)
    metric_columns[2].metric("Anomalies detected", anomaly_count)
    metric_columns[3].metric("Anomaly percentage", f"{anomaly_percentage:.2f}%")

    st.subheader("Reconstruction Error and Threshold")
    if not predictions_df.empty:
        error_columns = st.columns(2)
        with error_columns[0]:
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=predictions_df["Reconstruction error"],
                nbinsx=50,
                name="Test observations",
                marker_color="#4C78A8",
                opacity=0.75,
            ))
            fig.add_vline(
                x=threshold,
                line_width=3,
                line_dash="dash",
                line_color="#D62728",
                annotation_text=f"Threshold {threshold:.6f}",
                annotation_position="top",
            )
            fig.update_layout(
                title="All Test Reconstruction Errors",
                xaxis_title="Mean squared reconstruction error",
                yaxis_title="Observation count",
                bargap=0.05,
            )
            st.plotly_chart(fig, width="stretch")

        with error_columns[1]:
            if "Actual failure label" in predictions_df.columns:
                label_text = predictions_df["Actual failure label"].map(
                    {0: "Normal", 1: "Actual Failure"}
                )
                distribution = pd.DataFrame({
                    "Reconstruction error": predictions_df["Reconstruction error"],
                    "Actual class": label_text,
                })
                fig = px.histogram(
                    distribution,
                    x="Reconstruction error",
                    color="Actual class",
                    barmode="overlay",
                    nbins=50,
                    opacity=0.65,
                    color_discrete_map={
                        "Normal": "#2CA02C",
                        "Actual Failure": "#D62728",
                    },
                )
                fig.add_vline(
                    x=threshold,
                    line_width=3,
                    line_dash="dash",
                    line_color="#000000",
                )
                fig.update_layout(
                    title="Normal and Actual Failure Distributions",
                    xaxis_title="Mean squared reconstruction error",
                    yaxis_title="Observation count",
                )
                st.plotly_chart(fig, width="stretch")

    st.subheader("Training and Validation Loss")
    history_path = PROJECT_ROOT / "reports" / "training_history.json"
    if history_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        loss_df = pd.DataFrame({
            "Epoch": np.arange(1, len(history["train_losses"]) + 1),
            "Training loss": history["train_losses"],
            "Validation loss": history["validation_losses"],
        })
        fig = px.line(
            loss_df,
            x="Epoch",
            y=["Training loss", "Validation loss"],
            title="Deep Autoencoder Loss",
        )
        st.plotly_chart(fig, width="stretch")

elif page == "Model Performance":
    st.subheader("Model Performance")
    if comparison_metrics:
        comparison_rows = []
        for model_name, metrics in comparison_metrics.items():
            comparison_rows.append({
                "Model": model_name.replace("_", " ").title(),
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1-score": metrics["f1_score"],
                "ROC-AUC": metrics["roc_auc"],
                "False Positive Rate": metrics["false_positive_rate"],
            })
        comparison_df = pd.DataFrame(comparison_rows)
        st.dataframe(comparison_df, width="stretch")

        comparison_long = comparison_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
            var_name="Metric",
            value_name="Score",
        )
        fig = px.bar(
            comparison_long,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            range_y=[0, 1],
            text_auto=".3f",
        )
        fig.update_layout(title="Deep Autoencoder vs Isolation Forest")
        st.plotly_chart(fig, width="stretch")

        for model_name, metrics in comparison_metrics.items():
            matrix = np.array(metrics["confusion_matrix"])
            fig = px.imshow(
                matrix,
                text_auto=True,
                color_continuous_scale="Blues",
                x=["Predicted Normal", "Predicted Failure"],
                y=["Actual Normal", "Actual Failure"],
                labels={"x": "Predicted", "y": "Actual", "color": "Count"},
            )
            fig.update_layout(
                title=f"{model_name.replace('_', ' ').title()} Confusion Matrix"
            )
            st.plotly_chart(fig, width="stretch")

    threshold_path = PROJECT_ROOT / "reports" / "threshold_comparison.csv"
    if threshold_path.exists():
        st.subheader("Validation-Derived Threshold Experiment")
        threshold_df = pd.read_csv(threshold_path)
        st.dataframe(threshold_df, width="stretch")
        st.caption(
            "These candidate thresholds are derived only from normal validation "
            "reconstruction errors. Test metrics are diagnostic; test labels were "
            "not used to choose the saved threshold."
        )
    else:
        st.warning(
            "Run python threshold_experiment.py to generate threshold comparison results."
        )

elif page == "Observation Details":
    st.subheader("Observation-Level Anomaly Details")
    if not predictions_df.empty:
        filter_columns = st.columns(3)
        with filter_columns[0]:
            selected_class = st.multiselect(
                "Predicted class",
                ["Normal", "Anomaly"],
                default=["Normal", "Anomaly"],
            )
        with filter_columns[1]:
            minimum_error = float(predictions_df["Reconstruction error"].min())
            maximum_error = float(predictions_df["Reconstruction error"].max())
            error_range = st.slider(
                "Reconstruction error range",
                minimum_error,
                maximum_error,
                (minimum_error, maximum_error),
            )
        with filter_columns[2]:
            selected_actual = "All"
            if "Actual failure label" in predictions_df.columns:
                selected_actual = st.selectbox(
                    "Actual label",
                    ["All", "Normal", "Actual Failure"],
                )

        filtered = predictions_df[
            predictions_df["Predicted class"].isin(selected_class)
            & predictions_df["Reconstruction error"].between(*error_range)
        ].copy()
        if "Actual failure label" in filtered.columns and selected_actual != "All":
            filtered = filtered[
                filtered["Actual failure label"].map(
                    {0: "Normal", 1: "Actual Failure"}
                ) == selected_actual
            ]

        st.dataframe(filtered, width="stretch")
        st.download_button(
            "Download filtered observations",
            filtered.to_csv(index=False).encode("utf-8"),
            "filtered_anomaly_predictions.csv",
            "text/csv",
        )
    else:
        st.warning("Run python predict.py to generate saved test predictions.")

elif page == "Sensor Monitoring":
    st.subheader("Machine Sensor Monitoring")
    st.dataframe(
        pd.DataFrame({
            "Sensor feature": SENSOR_FEATURES,
            "Unit": ["Kelvin", "Kelvin", "RPM", "Newton-metres", "Minutes"],
        }),
        width="stretch",
    )
    if not predictions_df.empty:
        selected_observation = st.number_input(
            "Observation row",
            min_value=0,
            max_value=len(predictions_df) - 1,
            value=0,
            step=1,
        )
        observation = predictions_df.iloc[int(selected_observation)]
        sensor_values = pd.DataFrame({
            "Sensor": SENSOR_FEATURES,
            "Reading": [observation[feature] for feature in SENSOR_FEATURES],
        })
        st.dataframe(sensor_values, width="stretch")
        st.metric(
            "Reconstruction error",
            f"{observation['Reconstruction error']:.6f}",
        )
        st.metric(
            "Predicted class",
            observation["Predicted class"],
        )
        st.caption(
            f"Threshold {threshold:.6f}: higher reconstruction error means "
            "the observation is less similar to the normal training pattern."
        )

elif page == "Predict New Data":
    st.subheader("Predict a New CSV")
    uploaded_file = st.file_uploader(
        "Upload a CSV containing the five required sensor feature columns",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            uploaded_results = predict_uploaded_csv(
                uploaded_df,
                model,
                device,
                scaler,
                threshold,
            )
            st.success(
                f"Predicted {len(uploaded_results)} observations using the saved model."
            )
            st.dataframe(uploaded_results, width="stretch")

            upload_csv = uploaded_results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download uploaded-data predictions",
                data=upload_csv,
                file_name="uploaded_anomaly_predictions.csv",
                mime="text/csv",
            )
        except (ValueError, KeyError) as error:
            st.error(str(error))
