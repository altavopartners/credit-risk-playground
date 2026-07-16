"""Credit Risk Playground

Educational Streamlit application demonstrating:
- Dynamic probability-of-default scoring
- Local model explainability with SHAP
- Partial dependence analysis
- Portfolio drift and stress simulation

The data and model are synthetic and must not be used for real credit decisions.
"""

from __future__ import annotations

import warnings
from io import BytesIO
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

APP_TITLE = "Credit Risk Playground"
DEFAULT_APPROVAL_THRESHOLD = 0.20
RANDOM_SEED = 42

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🏦",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F9F9F9;
    }

    .stButton > button {
        background-color: #8A1538;
        color: white;
        border: none;
        font-weight: bold;
    }

    .stButton > button:hover {
        background-color: #A61C4A;
        color: white;
    }

    h1, h2, h3 {
        color: #8A1538;
    }

    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E0E0E0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def generate_synthetic_data(
    n_samples: int = 5_000,
    shock: bool = False,
) -> pd.DataFrame:
    """Generate a reproducible synthetic retail-credit portfolio.

    The intercept is calibrated so that the normal scenario contains both
    non-default and default observations. This is essential because a binary
    classifier cannot produce a class-1 probability when it has only seen
    class 0 during training.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    income = rng.lognormal(mean=10.5, sigma=0.5, size=n_samples)
    loan_amount = rng.uniform(5_000, 50_000, size=n_samples)
    credit_score = np.clip(rng.normal(650, 100, size=n_samples), 300, 850)
    employment_length = rng.exponential(scale=5, size=n_samples)
    dti = rng.beta(2, 5, size=n_samples)
    region = rng.choice(
        ["Region A", "Region B", "Region C"],
        size=n_samples,
        p=[0.40, 0.35, 0.25],
    )

    if shock:
        income = income * 0.80
        dti = np.clip(dti * 1.15, 0, 1)
        credit_score = np.clip(credit_score - 50, 300, 850)

    # Educational synthetic relationship only.
    log_odds = (
        3.0
        - 0.5 * np.log(income)
        + 0.00005 * loan_amount
        - 0.005 * credit_score
        + 5.0 * dti
    )

    default_probability = 1.0 / (1.0 + np.exp(-log_odds))
    default = rng.binomial(1, default_probability)

    return pd.DataFrame(
        {
            "income": income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "employment_length": employment_length,
            "dti": dti,
            "region": region,
            "default": default,
        }
    )


@st.cache_resource
def train_model(df: pd.DataFrame) -> tuple[Pipeline, list[str]]:
    """Train the demonstration Random Forest pipeline."""
    feature_names = [
        column for column in df.columns if column not in {"default", "region"}
    ]

    X = df[feature_names]
    y = df["default"]

    observed_classes = sorted(y.unique().tolist())
    if observed_classes != [0, 1]:
        raise ValueError(
            "The synthetic training dataset must contain both classes 0 and 1. "
            f"Observed classes: {observed_classes}."
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100,
                    max_depth=5,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X, y)
    return pipeline, feature_names


def get_default_class_index(pipeline: Pipeline) -> int:
    """Return the probability-column index corresponding to default class 1."""
    classifier = pipeline.named_steps["classifier"]
    classes = np.asarray(classifier.classes_)
    matches = np.flatnonzero(classes == 1)

    if len(matches) != 1:
        raise ValueError(
            "The trained classifier does not contain exactly one default class "
            "labelled 1."
        )

    return int(matches[0])


def predict_default_probability(
    pipeline: Pipeline,
    input_data: pd.DataFrame,
) -> np.ndarray:
    """Return probability estimates for default class 1."""
    default_class_index = get_default_class_index(pipeline)
    probabilities = pipeline.predict_proba(input_data)
    return probabilities[:, default_class_index]


def get_shap_explanation(
    pipeline: Pipeline,
    feature_names: Sequence[str],
    input_data: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """Calculate SHAP values for default class 1.

    The helper supports both the older list-based SHAP return format and the
    newer ndarray multi-output format.
    """
    del feature_names  # Retained in the signature for clarity and future use.

    classifier = pipeline.named_steps["classifier"]
    scaler = pipeline.named_steps["preprocessor"]
    default_class_index = get_default_class_index(pipeline)

    scaled_input = scaler.transform(input_data)
    explainer = shap.TreeExplainer(classifier)
    raw_values = explainer.shap_values(scaled_input)

    if isinstance(raw_values, list):
        shap_values_default = np.asarray(raw_values[default_class_index])
    else:
        raw_array = np.asarray(raw_values)

        if raw_array.ndim == 3:
            # Shape: samples x features x model outputs/classes.
            shap_values_default = raw_array[:, :, default_class_index]
        elif raw_array.ndim == 2:
            shap_values_default = raw_array
        else:
            raise ValueError(
                "Unsupported SHAP value shape: "
                f"{raw_array.shape}."
            )

    raw_expected_value = np.asarray(explainer.expected_value)
    if raw_expected_value.ndim == 0:
        expected_value_default = float(raw_expected_value)
    else:
        expected_value_default = float(
            raw_expected_value.reshape(-1)[default_class_index]
        )

    return shap_values_default, expected_value_default


def calculate_psi(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    buckets: int = 10,
) -> float:
    """Calculate Population Stability Index using equal-width buckets."""
    expected_array = np.asarray(expected, dtype=float)
    actual_array = np.asarray(actual, dtype=float)

    lower_bound = min(expected_array.min(), actual_array.min())
    upper_bound = max(expected_array.max(), actual_array.max())

    if np.isclose(lower_bound, upper_bound):
        return 0.0

    breaks = np.linspace(lower_bound, upper_bound, buckets + 1)
    expected_percentages = (
        np.histogram(expected_array, bins=breaks)[0] / len(expected_array)
    )
    actual_percentages = (
        np.histogram(actual_array, bins=breaks)[0] / len(actual_array)
    )

    epsilon = 1e-6
    expected_percentages = np.clip(expected_percentages, epsilon, None)
    actual_percentages = np.clip(actual_percentages, epsilon, None)

    psi_components = (
        actual_percentages - expected_percentages
    ) * np.log(actual_percentages / expected_percentages)

    return float(np.sum(psi_components))


def create_shap_figure(
    feature_names: Sequence[str],
    input_row: pd.DataFrame,
    shap_values: np.ndarray,
    expected_value: float,
) -> plt.Figure:
    """Create a SHAP waterfall figure without using an unsupported ax argument."""
    figure, axis = plt.subplots()
    plt.sca(axis)

    explanation = shap.Explanation(
        values=np.asarray(shap_values)[0],
        base_values=expected_value,
        data=input_row.iloc[0].to_numpy(),
        feature_names=list(feature_names),
    )

    shap.plots.waterfall(explanation, show=False)
    figure.tight_layout()
    return figure


def generate_pdf_report(
    feature_names: Sequence[str],
    input_row: pd.DataFrame,
    probability_of_default: float,
    shap_values: np.ndarray,
    expected_value: float,
) -> bytes:
    """Generate a one-page PDF explainability report."""
    pdf_buffer = BytesIO()
    pdf = canvas.Canvas(pdf_buffer, pagesize=letter)
    page_width, page_height = letter

    pdf.setTitle("Credit Risk Explainability Report")
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, page_height - 50, "Credit Risk Explainability Report")

    pdf.setFont("Helvetica", 11)
    pdf.drawString(
        50,
        page_height - 78,
        f"Probability of Default (PD): {probability_of_default * 100:.2f}%",
    )

    decision = (
        "Approved"
        if probability_of_default < DEFAULT_APPROVAL_THRESHOLD
        else "Declined"
    )
    pdf.drawString(
        50,
        page_height - 98,
        f"Demonstration decision at 20% threshold: {decision}",
    )

    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(50, page_height - 126, "Applicant profile")

    pdf.setFont("Helvetica", 10)
    y_position = page_height - 146
    for feature_name, value in zip(feature_names, input_row.iloc[0]):
        if feature_name == "dti":
            displayed_value = f"{float(value) * 100:.1f}%"
        elif feature_name in {"income", "loan_amount"}:
            displayed_value = f"{float(value):,.0f}"
        else:
            displayed_value = f"{float(value):.1f}"

        pdf.drawString(
            70,
            y_position,
            f"{feature_name}: {displayed_value}",
        )
        y_position -= 17

    shap_figure = create_shap_figure(
        feature_names=feature_names,
        input_row=input_row,
        shap_values=shap_values,
        expected_value=expected_value,
    )

    image_buffer = BytesIO()
    shap_figure.savefig(
        image_buffer,
        format="png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(shap_figure)
    image_buffer.seek(0)

    pdf.drawImage(
        ImageReader(image_buffer),
        50,
        70,
        width=510,
        height=330,
        preserveAspectRatio=True,
        anchor="c",
        mask="auto",
    )

    pdf.setFont("Helvetica-Oblique", 8)
    pdf.drawString(
        50,
        45,
        "Educational synthetic model — not for production credit decisions.",
    )

    pdf.showPage()
    pdf.save()
    pdf_buffer.seek(0)
    return pdf_buffer.getvalue()


def build_borrower_input(
    income: float,
    loan_amount: float,
    credit_score: float,
    employment_length: float,
    dti_percentage: float,
) -> pd.DataFrame:
    """Build a model-ready one-row borrower DataFrame."""
    return pd.DataFrame(
        {
            "income": [income],
            "loan_amount": [loan_amount],
            "credit_score": [credit_score],
            "employment_length": [employment_length],
            "dti": [dti_percentage / 100.0],
        }
    )


def render_dynamic_scoring(
    pipeline: Pipeline,
) -> None:
    st.header("📊 Dynamic Loan Scoring")
    st.write(
        "Adjust the borrower profile to calculate the synthetic Probability "
        "of Default (PD) in real time."
    )

    widget_defaults = {
        "income_slider": 80_000,
        "credit_score_slider": 650,
        "loan_amount_slider": 30_000,
        "dti_slider": 30.0,
        "employment_length_slider": 5,
    }

    for key, value in widget_defaults.items():
        st.session_state.setdefault(key, value)

    if st.button("🔄 Reset to Default Profile"):
        for key, value in widget_defaults.items():
            st.session_state[key] = value

    column_1, column_2 = st.columns(2)

    with column_1:
        income = st.slider(
            "Annual Income ($)",
            20_000,
            200_000,
            step=1_000,
            key="income_slider",
        )
        credit_score = st.slider(
            "Credit Score",
            300,
            850,
            step=10,
            key="credit_score_slider",
        )

    with column_2:
        loan_amount = st.slider(
            "Loan Amount ($)",
            5_000,
            100_000,
            step=1_000,
            key="loan_amount_slider",
        )
        dti_percentage = st.slider(
            "Debt-to-Income Ratio (%)",
            0.0,
            100.0,
            step=1.0,
            key="dti_slider",
        )

    employment_length = st.slider(
        "Employment Length (Years)",
        0,
        30,
        step=1,
        key="employment_length_slider",
    )

    input_data = build_borrower_input(
        income=income,
        loan_amount=loan_amount,
        credit_score=credit_score,
        employment_length=employment_length,
        dti_percentage=dti_percentage,
    )

    probability_of_default = float(
        predict_default_probability(pipeline, input_data)[0]
    )

    st.subheader("Prediction Result")
    metric_column_1, metric_column_2 = st.columns(2)

    with metric_column_1:
        st.metric(
            "Probability of Default (PD)",
            f"{probability_of_default * 100:.2f}%",
        )
        st.progress(float(np.clip(probability_of_default, 0.0, 1.0)))

    with metric_column_2:
        decision = (
            "Approved ✅"
            if probability_of_default < DEFAULT_APPROVAL_THRESHOLD
            else "Declined ❌"
        )
        st.metric("Demonstration Decision", decision)

    st.caption(
        "The 20% decision threshold is an educational parameter, not a bank "
        "credit policy."
    )


def render_explainability(
    pipeline: Pipeline,
    feature_names: Sequence[str],
    normal_portfolio: pd.DataFrame,
) -> None:
    st.header("🔍 Explainability & Feature Impact")
    st.write(
        "Inspect why the synthetic model produced a given score using SHAP "
        "and a Partial Dependence Plot."
    )

    xai_defaults = {
        "inc_xai_slider": 80_000,
        "cs_xai_slider": 650,
        "la_xai_slider": 30_000,
        "dti_xai_slider": 30.0,
        "el_xai_slider": 5,
    }

    for key, value in xai_defaults.items():
        st.session_state.setdefault(key, value)

    if st.button("🔄 Reset to Default Profile", key="xai_reset"):
        for key, value in xai_defaults.items():
            st.session_state[key] = value

    st.subheader("Borrower Profile")
    column_1, column_2 = st.columns(2)

    with column_1:
        income = st.slider(
            "Annual Income ($)",
            20_000,
            200_000,
            step=1_000,
            key="inc_xai_slider",
        )
        credit_score = st.slider(
            "Credit Score",
            300,
            850,
            step=10,
            key="cs_xai_slider",
        )

    with column_2:
        loan_amount = st.slider(
            "Loan Amount ($)",
            5_000,
            100_000,
            step=1_000,
            key="la_xai_slider",
        )
        dti_percentage = st.slider(
            "Debt-to-Income Ratio (%)",
            0.0,
            100.0,
            step=1.0,
            key="dti_xai_slider",
        )

    employment_length = st.slider(
        "Employment Length (Years)",
        0,
        30,
        step=1,
        key="el_xai_slider",
    )

    input_data = build_borrower_input(
        income=income,
        loan_amount=loan_amount,
        credit_score=credit_score,
        employment_length=employment_length,
        dti_percentage=dti_percentage,
    )

    probability_of_default = float(
        predict_default_probability(pipeline, input_data)[0]
    )
    shap_values, expected_value = get_shap_explanation(
        pipeline,
        feature_names,
        input_data,
    )

    st.metric(
        "Probability of Default (PD)",
        f"{probability_of_default * 100:.2f}%",
    )

    st.subheader("SHAP Waterfall Plot")
    st.write(
        "The chart shows how each feature moves the model output away from "
        "its base value for this borrower."
    )

    shap_figure = create_shap_figure(
        feature_names=feature_names,
        input_row=input_data,
        shap_values=shap_values,
        expected_value=expected_value,
    )
    st.pyplot(shap_figure, clear_figure=True)
    plt.close(shap_figure)

    pdf_data = generate_pdf_report(
        feature_names=feature_names,
        input_row=input_data,
        probability_of_default=probability_of_default,
        shap_values=shap_values,
        expected_value=expected_value,
    )

    st.download_button(
        label="📄 Download Explainability Report (PDF)",
        data=pdf_data,
        file_name="credit_risk_explainability_report.pdf",
        mime="application/pdf",
    )

    st.subheader("Partial Dependence Plot (PDP)")
    st.write(
        "This chart estimates the average marginal relationship between one "
        "selected feature and the model prediction."
    )

    selected_feature = st.selectbox(
        "Select Feature for PDP:",
        options=list(feature_names),
    )

    pdp_figure, pdp_axis = plt.subplots()
    PartialDependenceDisplay.from_estimator(
        pipeline,
        normal_portfolio[list(feature_names)],
        [selected_feature],
        ax=pdp_axis,
        kind="average",
    )
    pdp_figure.tight_layout()
    st.pyplot(pdp_figure, clear_figure=True)
    plt.close(pdp_figure)


def render_drift_simulation(
    pipeline: Pipeline,
    normal_portfolio: pd.DataFrame,
    feature_names: Sequence[str],
) -> None:
    st.header("🌪️ Portfolio Drift & Stress Testing")
    st.write(
        "Simulate an economic shock and observe how the synthetic portfolio "
        "risk profile changes."
    )

    if not st.button("Simulate Economic Crisis 📉", type="primary"):
        st.info(
            "Click the button above to simulate an economic shock and analyze "
            "portfolio drift."
        )
        return

    shock_portfolio = generate_synthetic_data(n_samples=5_000, shock=True)

    X_normal = normal_portfolio[list(feature_names)]
    X_shock = shock_portfolio[list(feature_names)]

    probability_normal = predict_default_probability(pipeline, X_normal)
    probability_shock = predict_default_probability(pipeline, X_shock)

    approval_normal = (
        probability_normal < DEFAULT_APPROVAL_THRESHOLD
    ).mean() * 100
    approval_shock = (
        probability_shock < DEFAULT_APPROVAL_THRESHOLD
    ).mean() * 100

    psi_income = calculate_psi(
        normal_portfolio["income"],
        shock_portfolio["income"],
    )

    normal_evaluation = normal_portfolio.copy()
    shock_evaluation = shock_portfolio.copy()
    normal_evaluation["approved"] = (
        probability_normal < DEFAULT_APPROVAL_THRESHOLD
    )
    shock_evaluation["approved"] = (
        probability_shock < DEFAULT_APPROVAL_THRESHOLD
    )

    approval_by_region_normal = (
        normal_evaluation.groupby("region")["approved"].mean() * 100
    )
    approval_by_region_shock = (
        shock_evaluation.groupby("region")["approved"].mean() * 100
    )

    st.subheader("Portfolio Impact Summary")
    metric_column_1, metric_column_2, metric_column_3 = st.columns(3)

    with metric_column_1:
        st.metric("Normal Approval Rate", f"{approval_normal:.1f}%")

    with metric_column_2:
        st.metric(
            "Crisis Approval Rate",
            f"{approval_shock:.1f}%",
            delta=f"{approval_shock - approval_normal:.1f} pp",
        )

    mean_pd_normal = probability_normal.mean() * 100
    mean_pd_shock = probability_shock.mean() * 100

    with metric_column_3:
        st.metric(
            "Average Portfolio PD",
            f"{mean_pd_shock:.1f}%",
            delta=f"{mean_pd_shock - mean_pd_normal:.1f} pp",
            delta_color="inverse",
        )

    st.metric(
        "Population Stability Index (PSI) on Income",
        f"{psi_income:.3f}",
    )

    if psi_income > 0.25:
        st.warning(
            "PSI > 0.25: the simulated distribution shift is significant "
            "and would warrant model review or recalibration."
        )
    elif psi_income > 0.10:
        st.warning(
            "PSI is between 0.10 and 0.25: the simulated distribution shift "
            "should be investigated."
        )
    else:
        st.success("PSI < 0.10: limited simulated distribution shift.")

    st.subheader("Probability of Default Distribution Shift")
    distribution_figure = go.Figure()
    distribution_figure.add_trace(
        go.Histogram(
            x=probability_normal,
            name="Normal Economy",
            opacity=0.75,
            marker_color="#8A1538",
        )
    )
    distribution_figure.add_trace(
        go.Histogram(
            x=probability_shock,
            name="Economic Crisis",
            opacity=0.75,
            marker_color="#C5A059",
        )
    )
    distribution_figure.update_layout(
        barmode="overlay",
        title="Shift in Probability of Default Distribution",
        xaxis_title="Probability of Default",
        yaxis_title="Number of Loans",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(distribution_figure, use_container_width=True)

    st.subheader("Fairness Analysis: Approval Rate by Region")
    fairness_data = pd.DataFrame(
        {
            "Region": approval_by_region_normal.index,
            "Normal Economy (%)": approval_by_region_normal.values,
            "Economic Crisis (%)": approval_by_region_shock.reindex(
                approval_by_region_normal.index
            ).values,
        }
    ).melt(
        id_vars="Region",
        var_name="Scenario",
        value_name="Approval Rate (%)",
    )

    fairness_figure = px.bar(
        fairness_data,
        x="Region",
        y="Approval Rate (%)",
        color="Scenario",
        barmode="group",
        color_discrete_map={
            "Normal Economy (%)": "#8A1538",
            "Economic Crisis (%)": "#C5A059",
        },
    )
    fairness_figure.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fairness_figure, use_container_width=True)


def main() -> None:
    st.title("🏦 Credit Risk Playground")
    st.markdown("### *Interactive AI Credit Risk Assessment & Explainability*")
    st.caption(
        "Educational application using synthetic data. It does not provide a "
        "real lending decision or validated risk estimate."
    )
    st.divider()

    section = st.sidebar.selectbox(
        "Select Module:",
        ["Dynamic Scoring", "Explainability (XAI)", "Drift Simulation"],
    )

    normal_portfolio = generate_synthetic_data(n_samples=5_000, shock=False)
    pipeline, feature_names = train_model(normal_portfolio)

    if section == "Dynamic Scoring":
        render_dynamic_scoring(pipeline)
    elif section == "Explainability (XAI)":
        render_explainability(
            pipeline=pipeline,
            feature_names=feature_names,
            normal_portfolio=normal_portfolio,
        )
    else:
        render_drift_simulation(
            pipeline=pipeline,
            normal_portfolio=normal_portfolio,
            feature_names=feature_names,
        )


if __name__ == "__main__":
    main()
