"""Credit Risk Playground

Educational Streamlit application demonstrating:
- Dynamic probability-of-default scoring
- Transparent local explainability
- One-way feature sensitivity analysis
- Portfolio drift and stress simulation

The data, coefficients, probabilities and decisions are synthetic.
They must not be used for real lending or regulatory purposes.
"""

from __future__ import annotations

import warnings
from io import BytesIO
from typing import Callable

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

warnings.filterwarnings("ignore")

APP_TITLE = "Credit Risk Playground"
RANDOM_SEED = 42
DEFAULT_APPROVAL_THRESHOLD = 0.20

# ---------------------------------------------------------------------
# Synthetic scorecard calibration
# ---------------------------------------------------------------------
# The scorecard is expressed on the log-odds scale:
#
# logit(PD) = intercept
#             + credit-score contribution
#             + DTI contribution
#             + loan-to-income contribution
#             + employment contribution
#
# Coefficients are deliberately calibrated for intuitive training behaviour:
# - better credit score reduces PD;
# - higher DTI increases PD;
# - higher loan-to-income increases PD;
# - longer employment reduces PD.
#
# At the reference profile:
# income=80,000; loan=30,000; score=650; DTI=30%; employment=5 years
# the resulting synthetic PD is approximately 5%.
SCORECARD_INTERCEPT = -2.95

REFERENCE_VALUES = {
    "credit_score": 650.0,
    "dti": 0.30,
    "loan_to_income": 0.375,
    "employment_length": 5.0,
}

SCORECARD_COEFFICIENTS = {
    # Contribution for each 100-point deterioration from score 650.
    "credit_score": 1.25,
    # Contribution for each 15 percentage-point increase above 30% DTI.
    "dti": 1.35,
    # Contribution for each 25 percentage-point increase above 37.5% LTI.
    "loan_to_income": 1.10,
    # Contribution for each five-year reduction below five years.
    "employment_length": 0.45,
}

DISPLAY_NAMES = {
    "credit_score": "Credit score",
    "dti": "Debt-to-income ratio",
    "loan_to_income": "Loan-to-income ratio",
    "employment_length": "Employment length",
}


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

    .risk-box {
        background: #FFFFFF;
        border-left: 5px solid #C5A059;
        border-radius: 8px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0 1rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def logistic(value: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic function."""
    values = np.asarray(value, dtype=float)
    values = np.clip(values, -35.0, 35.0)
    result = 1.0 / (1.0 + np.exp(-values))
    if result.ndim == 0:
        return float(result)
    return result


def build_model_features(
    income: np.ndarray | pd.Series | float,
    loan_amount: np.ndarray | pd.Series | float,
    credit_score: np.ndarray | pd.Series | float,
    employment_length: np.ndarray | pd.Series | float,
    dti: np.ndarray | pd.Series | float,
) -> pd.DataFrame:
    """Build the four economically meaningful scorecard features."""
    income_array = np.asarray(income, dtype=float)
    loan_array = np.asarray(loan_amount, dtype=float)
    score_array = np.asarray(credit_score, dtype=float)
    employment_array = np.asarray(employment_length, dtype=float)
    dti_array = np.asarray(dti, dtype=float)

    loan_to_income = np.divide(
        loan_array,
        income_array,
        out=np.zeros_like(loan_array, dtype=float),
        where=income_array > 0,
    )

    return pd.DataFrame(
        {
            "credit_score": np.atleast_1d(score_array),
            "dti": np.atleast_1d(dti_array),
            "loan_to_income": np.atleast_1d(loan_to_income),
            "employment_length": np.atleast_1d(employment_array),
        }
    )


def calculate_log_odds_contributions(
    model_features: pd.DataFrame,
) -> pd.DataFrame:
    """Return transparent feature contributions on the log-odds scale."""
    contributions = pd.DataFrame(index=model_features.index)

    contributions["credit_score"] = SCORECARD_COEFFICIENTS[
        "credit_score"
    ] * (
        (REFERENCE_VALUES["credit_score"] - model_features["credit_score"])
        / 100.0
    )

    contributions["dti"] = SCORECARD_COEFFICIENTS["dti"] * (
        (model_features["dti"] - REFERENCE_VALUES["dti"]) / 0.15
    )

    contributions["loan_to_income"] = SCORECARD_COEFFICIENTS[
        "loan_to_income"
    ] * (
        (
            model_features["loan_to_income"]
            - REFERENCE_VALUES["loan_to_income"]
        )
        / 0.25
    )

    contributions["employment_length"] = SCORECARD_COEFFICIENTS[
        "employment_length"
    ] * (
        (
            REFERENCE_VALUES["employment_length"]
            - model_features["employment_length"]
        )
        / 5.0
    )

    return contributions


def predict_default_probability(
    raw_features: pd.DataFrame,
) -> np.ndarray:
    """Calculate synthetic PD from the transparent scorecard."""
    model_features = build_model_features(
        income=raw_features["income"],
        loan_amount=raw_features["loan_amount"],
        credit_score=raw_features["credit_score"],
        employment_length=raw_features["employment_length"],
        dti=raw_features["dti"],
    )

    contributions = calculate_log_odds_contributions(model_features)
    log_odds = SCORECARD_INTERCEPT + contributions.sum(axis=1)
    return np.asarray(logistic(log_odds), dtype=float)


def risk_band(probability: float) -> str:
    """Return a simple educational risk band."""
    if probability < 0.03:
        return "Low"
    if probability < 0.08:
        return "Moderate"
    if probability < 0.15:
        return "Elevated"
    if probability < 0.25:
        return "High"
    return "Very high"


def build_borrower_input(
    income: float,
    loan_amount: float,
    credit_score: float,
    employment_length: float,
    dti_percentage: float,
) -> pd.DataFrame:
    """Build a one-row borrower input."""
    return pd.DataFrame(
        {
            "income": [float(income)],
            "loan_amount": [float(loan_amount)],
            "credit_score": [float(credit_score)],
            "employment_length": [float(employment_length)],
            "dti": [float(dti_percentage) / 100.0],
        }
    )


@st.cache_data
def generate_synthetic_portfolio(
    n_samples: int = 10_000,
    shock: bool = False,
) -> pd.DataFrame:
    """Generate a reproducible synthetic retail-credit portfolio."""
    rng = np.random.default_rng(RANDOM_SEED + int(shock))

    income = np.clip(
        rng.lognormal(mean=np.log(72_000), sigma=0.45, size=n_samples),
        20_000,
        220_000,
    )
    loan_amount = np.clip(
        rng.lognormal(mean=np.log(27_000), sigma=0.55, size=n_samples),
        5_000,
        120_000,
    )
    credit_score = np.clip(
        rng.normal(665, 78, size=n_samples),
        300,
        850,
    )
    employment_length = np.clip(
        rng.gamma(shape=2.2, scale=3.0, size=n_samples),
        0,
        30,
    )
    dti = np.clip(
        rng.beta(2.4, 4.5, size=n_samples),
        0.03,
        0.90,
    )
    region = rng.choice(
        ["Region A", "Region B", "Region C"],
        size=n_samples,
        p=[0.40, 0.35, 0.25],
    )

    if shock:
        income *= 0.82
        credit_score = np.clip(credit_score - 45, 300, 850)
        dti = np.clip(dti + 0.10, 0.03, 0.95)
        loan_amount *= 1.02

    portfolio = pd.DataFrame(
        {
            "income": income,
            "loan_amount": loan_amount,
            "credit_score": credit_score,
            "employment_length": employment_length,
            "dti": dti,
            "region": region,
        }
    )
    portfolio["pd"] = predict_default_probability(portfolio)
    portfolio["approved"] = portfolio["pd"] < DEFAULT_APPROVAL_THRESHOLD
    portfolio["loan_to_income"] = (
        portfolio["loan_amount"] / portfolio["income"]
    )
    return portfolio


def calculate_psi(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    buckets: int = 10,
) -> float:
    """Calculate Population Stability Index using quantile-based buckets."""
    expected_values = np.asarray(expected, dtype=float)
    actual_values = np.asarray(actual, dtype=float)

    quantiles = np.linspace(0.0, 1.0, buckets + 1)
    breaks = np.unique(np.quantile(expected_values, quantiles))

    if len(breaks) < 3:
        return 0.0

    breaks[0] = -np.inf
    breaks[-1] = np.inf

    expected_counts = np.histogram(expected_values, bins=breaks)[0]
    actual_counts = np.histogram(actual_values, bins=breaks)[0]

    epsilon = 1e-6
    expected_pct = np.clip(expected_counts / len(expected_values), epsilon, None)
    actual_pct = np.clip(actual_counts / len(actual_values), epsilon, None)

    return float(
        np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    )


def create_contribution_figure(
    borrower: pd.DataFrame,
) -> tuple[plt.Figure, pd.DataFrame, float]:
    """Create a SHAP-style waterfall chart from scorecard contributions."""
    model_features = build_model_features(
        income=borrower["income"],
        loan_amount=borrower["loan_amount"],
        credit_score=borrower["credit_score"],
        employment_length=borrower["employment_length"],
        dti=borrower["dti"],
    )
    contributions = calculate_log_odds_contributions(model_features)

    values = contributions.iloc[0].to_numpy(dtype=float)
    display_data = np.array(
        [
            f'{model_features.iloc[0]["credit_score"]:.0f}',
            f'{model_features.iloc[0]["dti"] * 100:.1f}%',
            f'{model_features.iloc[0]["loan_to_income"] * 100:.1f}%',
            f'{model_features.iloc[0]["employment_length"]:.1f} years',
        ],
        dtype=object,
    )
    feature_names = [
        DISPLAY_NAMES[column] for column in contributions.columns
    ]

    explanation = shap.Explanation(
        values=values,
        base_values=SCORECARD_INTERCEPT,
        data=display_data,
        feature_names=feature_names,
    )

    figure = plt.figure()
    shap.plots.waterfall(explanation, show=False, max_display=10)
    figure = plt.gcf()
    figure.tight_layout()

    pd_value = float(
        logistic(SCORECARD_INTERCEPT + contributions.sum(axis=1).iloc[0])
    )
    return figure, contributions, pd_value


def format_borrower_profile(borrower: pd.DataFrame) -> list[tuple[str, str]]:
    """Return a formatted borrower profile for PDF output."""
    row = borrower.iloc[0]
    lti = row["loan_amount"] / row["income"]

    return [
        ("Annual income", f"${row['income']:,.0f}"),
        ("Loan amount", f"${row['loan_amount']:,.0f}"),
        ("Credit score", f"{row['credit_score']:.0f}"),
        ("Debt-to-income ratio", f"{row['dti'] * 100:.1f}%"),
        ("Loan-to-income ratio", f"{lti * 100:.1f}%"),
        ("Employment length", f"{row['employment_length']:.1f} years"),
    ]


def generate_pdf_report(
    borrower: pd.DataFrame,
    probability: float,
    contributions: pd.DataFrame,
) -> bytes:
    """Generate a one-page synthetic credit explainability report."""
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    page_width, page_height = letter

    pdf.setTitle("Credit Risk Explainability Report")
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, page_height - 48, "Credit Risk Explainability Report")

    pdf.setFont("Helvetica", 11)
    pdf.drawString(
        50,
        page_height - 76,
        f"Synthetic Probability of Default: {probability * 100:.2f}%",
    )
    pdf.drawString(
        50,
        page_height - 94,
        f"Educational risk band: {risk_band(probability)}",
    )
    pdf.drawString(
        50,
        page_height - 112,
        "Demonstration decision: "
        + (
            "Approved"
            if probability < DEFAULT_APPROVAL_THRESHOLD
            else "Declined"
        ),
    )

    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(50, page_height - 142, "Borrower profile")

    pdf.setFont("Helvetica", 10)
    y = page_height - 160
    for label, value in format_borrower_profile(borrower):
        pdf.drawString(70, y, f"{label}: {value}")
        y -= 16

    contribution_figure, _, _ = create_contribution_figure(borrower)
    image_buffer = BytesIO()
    contribution_figure.savefig(
        image_buffer,
        format="png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(contribution_figure)
    image_buffer.seek(0)

    pdf.drawImage(
        ImageReader(image_buffer),
        45,
        72,
        width=520,
        height=340,
        preserveAspectRatio=True,
        anchor="c",
        mask="auto",
    )

    pdf.setFont("Helvetica-Oblique", 8)
    pdf.drawString(
        50,
        45,
        "Synthetic educational scorecard. Not for actual credit decisions.",
    )

    pdf.showPage()
    pdf.save()
    buffer.seek(0)
    return buffer.getvalue()


def borrower_widgets(prefix: str = "") -> pd.DataFrame:
    """Render borrower input widgets and return the current input."""
    keys = {
        "income": f"{prefix}income_slider",
        "loan": f"{prefix}loan_amount_slider",
        "score": f"{prefix}credit_score_slider",
        "dti": f"{prefix}dti_slider",
        "employment": f"{prefix}employment_length_slider",
    }

    defaults = {
        keys["income"]: 80_000,
        keys["loan"]: 30_000,
        keys["score"]: 650,
        keys["dti"]: 30.0,
        keys["employment"]: 5,
    }

    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    if st.button(
        "🔄 Reset to Default Profile",
        key=f"{prefix}reset_button",
    ):
        for key, value in defaults.items():
            st.session_state[key] = value

    left, right = st.columns(2)

    with left:
        income = st.slider(
            "Annual Income ($)",
            20_000,
            200_000,
            step=1_000,
            key=keys["income"],
        )
        credit_score = st.slider(
            "Credit Score",
            300,
            850,
            step=10,
            key=keys["score"],
        )

    with right:
        loan_amount = st.slider(
            "Loan Amount ($)",
            5_000,
            100_000,
            step=1_000,
            key=keys["loan"],
        )
        dti_percentage = st.slider(
            "Debt-to-Income Ratio (%)",
            0.0,
            90.0,
            step=1.0,
            key=keys["dti"],
        )

    employment_length = st.slider(
        "Employment Length (Years)",
        0,
        30,
        step=1,
        key=keys["employment"],
    )

    return build_borrower_input(
        income=income,
        loan_amount=loan_amount,
        credit_score=credit_score,
        employment_length=employment_length,
        dti_percentage=dti_percentage,
    )


def render_dynamic_scoring() -> None:
    """Render the dynamic scorecard module."""
    st.header("📊 Dynamic Loan Scoring")
    st.write(
        "Adjust the borrower profile to calculate a transparent synthetic "
        "Probability of Default (PD) in real time."
    )

    borrower = borrower_widgets()
    probability = float(predict_default_probability(borrower)[0])
    lti = borrower.iloc[0]["loan_amount"] / borrower.iloc[0]["income"]

    st.subheader("Prediction Result")
    left, right = st.columns(2)

    with left:
        st.metric(
            "Probability of Default (PD)",
            f"{probability * 100:.2f}%",
        )
        st.progress(float(np.clip(probability, 0.0, 1.0)))
        st.caption(f"Educational risk band: **{risk_band(probability)}**")

    with right:
        decision = (
            "Approved ✅"
            if probability < DEFAULT_APPROVAL_THRESHOLD
            else "Declined ❌"
        )
        st.metric("Demonstration Decision", decision)
        st.caption(
            f"Loan-to-income ratio: **{lti * 100:.1f}%**"
        )

    st.caption(
        "The 20% decision threshold and all model coefficients are "
        "educational parameters, not a bank credit policy."
    )


def render_explainability() -> None:
    """Render transparent local explanation and sensitivity analysis."""
    st.header("🔍 Explainability & Feature Sensitivity")
    st.write(
        "Inspect how each risk driver changes the borrower's log-odds and "
        "test the model's directional behaviour."
    )

    borrower = borrower_widgets(prefix="xai_")
    probability = float(predict_default_probability(borrower)[0])

    figure, contributions, _ = create_contribution_figure(borrower)

    st.subheader("Local Contribution Waterfall")
    st.write(
        "Positive contributions increase risk; negative contributions reduce "
        "risk relative to the reference borrower."
    )
    st.pyplot(figure)
    plt.close(figure)

    contribution_table = contributions.T.reset_index()
    contribution_table.columns = ["Risk driver", "Log-odds contribution"]
    contribution_table["Risk driver"] = contribution_table[
        "Risk driver"
    ].map(DISPLAY_NAMES)
    contribution_table["Direction"] = np.where(
        contribution_table["Log-odds contribution"] > 0,
        "Increases risk",
        np.where(
            contribution_table["Log-odds contribution"] < 0,
            "Reduces risk",
            "Neutral",
        ),
    )

    st.dataframe(
        contribution_table,
        use_container_width=True,
        hide_index=True,
    )

    pdf_data = generate_pdf_report(
        borrower=borrower,
        probability=probability,
        contributions=contributions,
    )
    st.download_button(
        label="📄 Download Explainability Report (PDF)",
        data=pdf_data,
        file_name="credit_risk_explainability_report.pdf",
        mime="application/pdf",
    )

    st.subheader("One-Way Sensitivity Analysis")
    feature_choice = st.selectbox(
        "Select a feature",
        [
            "Annual Income",
            "Loan Amount",
            "Credit Score",
            "Debt-to-Income Ratio",
            "Employment Length",
        ],
    )

    row = borrower.iloc[0].copy()

    sensitivity_specs: dict[
        str,
        tuple[np.ndarray, Callable[[float], pd.DataFrame], str],
    ] = {
        "Annual Income": (
            np.linspace(20_000, 200_000, 80),
            lambda value: build_borrower_input(
                value,
                row["loan_amount"],
                row["credit_score"],
                row["employment_length"],
                row["dti"] * 100,
            ),
            "Annual income ($)",
        ),
        "Loan Amount": (
            np.linspace(5_000, 100_000, 80),
            lambda value: build_borrower_input(
                row["income"],
                value,
                row["credit_score"],
                row["employment_length"],
                row["dti"] * 100,
            ),
            "Loan amount ($)",
        ),
        "Credit Score": (
            np.linspace(300, 850, 80),
            lambda value: build_borrower_input(
                row["income"],
                row["loan_amount"],
                value,
                row["employment_length"],
                row["dti"] * 100,
            ),
            "Credit score",
        ),
        "Debt-to-Income Ratio": (
            np.linspace(0, 90, 80),
            lambda value: build_borrower_input(
                row["income"],
                row["loan_amount"],
                row["credit_score"],
                row["employment_length"],
                value,
            ),
            "Debt-to-income ratio (%)",
        ),
        "Employment Length": (
            np.linspace(0, 30, 80),
            lambda value: build_borrower_input(
                row["income"],
                row["loan_amount"],
                row["credit_score"],
                value,
                row["dti"] * 100,
            ),
            "Employment length (years)",
        ),
    }

    values, builder, x_label = sensitivity_specs[feature_choice]
    probabilities = np.array(
        [
            predict_default_probability(builder(float(value)))[0]
            for value in values
        ]
    )

    sensitivity_df = pd.DataFrame(
        {
            x_label: values,
            "Probability of Default (%)": probabilities * 100,
        }
    )
    sensitivity_figure = px.line(
        sensitivity_df,
        x=x_label,
        y="Probability of Default (%)",
        title=f"PD sensitivity to {feature_choice}",
    )
    sensitivity_figure.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(sensitivity_figure, use_container_width=True)


def render_drift_simulation() -> None:
    """Render normal-versus-stress portfolio comparison."""
    st.header("🌪️ Portfolio Drift & Stress Testing")
    st.write(
        "Apply a synthetic macroeconomic shock and observe the resulting "
        "portfolio-level change in risk."
    )

    if not st.button("Simulate Economic Crisis 📉", type="primary"):
        st.info(
            "Click the button above to generate and compare the normal and "
            "stressed synthetic portfolios."
        )
        return

    normal = generate_synthetic_portfolio(shock=False)
    stressed = generate_synthetic_portfolio(shock=True)

    approval_normal = normal["approved"].mean() * 100
    approval_stressed = stressed["approved"].mean() * 100
    mean_pd_normal = normal["pd"].mean() * 100
    mean_pd_stressed = stressed["pd"].mean() * 100

    psi_income = calculate_psi(normal["income"], stressed["income"])
    psi_score = calculate_psi(
        normal["credit_score"],
        stressed["credit_score"],
    )

    st.subheader("Portfolio Impact Summary")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Normal Approval Rate", f"{approval_normal:.1f}%")

    with col2:
        st.metric(
            "Stressed Approval Rate",
            f"{approval_stressed:.1f}%",
            delta=f"{approval_stressed - approval_normal:.1f} pp",
        )

    with col3:
        st.metric("Normal Average PD", f"{mean_pd_normal:.1f}%")

    with col4:
        st.metric(
            "Stressed Average PD",
            f"{mean_pd_stressed:.1f}%",
            delta=f"{mean_pd_stressed - mean_pd_normal:.1f} pp",
            delta_color="inverse",
        )

    psi_col1, psi_col2 = st.columns(2)
    with psi_col1:
        st.metric("PSI — Income", f"{psi_income:.3f}")
    with psi_col2:
        st.metric("PSI — Credit Score", f"{psi_score:.3f}")

    if max(psi_income, psi_score) > 0.25:
        st.warning(
            "At least one PSI exceeds 0.25, indicating a material synthetic "
            "population shift."
        )

    st.subheader("Probability of Default Distribution Shift")
    distribution_figure = go.Figure()
    distribution_figure.add_trace(
        go.Histogram(
            x=normal["pd"],
            name="Normal economy",
            opacity=0.70,
            nbinsx=40,
        )
    )
    distribution_figure.add_trace(
        go.Histogram(
            x=stressed["pd"],
            name="Economic stress",
            opacity=0.70,
            nbinsx=40,
        )
    )
    distribution_figure.update_layout(
        barmode="overlay",
        xaxis_title="Probability of Default",
        yaxis_title="Number of borrowers",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(distribution_figure, use_container_width=True)

    st.subheader("Approval Rate by Region")
    regional = pd.DataFrame(
        {
            "Region": sorted(normal["region"].unique()),
            "Normal economy (%)": (
                normal.groupby("region")["approved"].mean() * 100
            ).sort_index().values,
            "Economic stress (%)": (
                stressed.groupby("region")["approved"].mean() * 100
            ).sort_index().values,
        }
    ).melt(
        id_vars="Region",
        var_name="Scenario",
        value_name="Approval Rate (%)",
    )

    regional_figure = px.bar(
        regional,
        x="Region",
        y="Approval Rate (%)",
        color="Scenario",
        barmode="group",
    )
    regional_figure.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(regional_figure, use_container_width=True)


def render_model_governance() -> None:
    """Render model limitations and governance notes."""
    st.header("🛡️ Model Governance Notes")
    st.markdown(
        """
        This application uses a **transparent synthetic logistic scorecard**,
        not a validated bank model.

        **Key controls demonstrated**

        - Economically intuitive directional relationships.
        - Explicit reference borrower and documented coefficients.
        - Separation between risk estimation and decision threshold.
        - Local contribution analysis.
        - Portfolio stress testing and Population Stability Index.
        - Clear educational-use limitations.

        **Controls required before any real use**

        - Representative historical data and data-quality controls.
        - Development/validation sample separation.
        - Discrimination, calibration and stability testing.
        - Fairness and prohibited-variable review.
        - Independent model validation.
        - Governance approvals, documentation and monitoring.
        - Human review and applicable regulatory compliance.
        """
    )


def run_directional_self_checks() -> None:
    """Fail fast if a future code change breaks expected model direction."""
    base = build_borrower_input(80_000, 30_000, 650, 5, 30)

    checks = {
        "higher income must reduce PD": (
            build_borrower_input(120_000, 30_000, 650, 5, 30),
            "lower",
        ),
        "higher loan amount must increase PD": (
            build_borrower_input(80_000, 60_000, 650, 5, 30),
            "higher",
        ),
        "higher credit score must reduce PD": (
            build_borrower_input(80_000, 30_000, 750, 5, 30),
            "lower",
        ),
        "higher DTI must increase PD": (
            build_borrower_input(80_000, 30_000, 650, 5, 50),
            "higher",
        ),
        "longer employment must reduce PD": (
            build_borrower_input(80_000, 30_000, 650, 15, 30),
            "lower",
        ),
    }

    base_pd = float(predict_default_probability(base)[0])

    for message, (scenario, expected_direction) in checks.items():
        scenario_pd = float(predict_default_probability(scenario)[0])
        passed = (
            scenario_pd < base_pd
            if expected_direction == "lower"
            else scenario_pd > base_pd
        )
        if not passed:
            raise RuntimeError(f"Directional model check failed: {message}")


def main() -> None:
    """Run the Streamlit application."""
    run_directional_self_checks()

    st.title("🏦 Credit Risk Playground")
    st.markdown(
        "### *Transparent synthetic credit scoring, explainability and drift*"
    )
    st.info(
        "Training application only. All data, coefficients, PDs and decisions "
        "are synthetic and must not be used for real lending."
    )
    st.divider()

    module = st.sidebar.selectbox(
        "Select Module:",
        [
            "Dynamic Scoring",
            "Explainability (XAI)",
            "Drift Simulation",
            "Model Governance",
        ],
    )

    if module == "Dynamic Scoring":
        render_dynamic_scoring()
    elif module == "Explainability (XAI)":
        render_explainability()
    elif module == "Drift Simulation":
        render_drift_simulation()
    else:
        render_model_governance()


if __name__ == "__main__":
    main()
