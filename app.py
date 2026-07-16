# Import necessary libraries for the application
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.inspection import PartialDependenceDisplay
import shap
import matplotlib.pyplot as plt
import warnings
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

warnings.filterwarnings('ignore')

# Set the configuration for the Streamlit page
st.set_page_config(page_title="Credit Risk Playground", page_icon="🏦", layout="wide")

# Inject custom CSS for corporate styling (QNB theme: Maroon and Gold)
st.markdown("""
    <style>
    .stApp { background-color: #F9F9F9; }
    .stButton>button { background-color: #8A1538; color: white; border: none; font-weight: bold; }
    .stButton>button:hover { background-color: #A61C4A; color: white; }
    h1, h2, h3 { color: #8A1538; }
    .metric-container { background-color: #FFFFFF; padding: 20px; border-radius: 10px; border-left: 5px solid #C5A059; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
    [data-testid=stSidebar] { background-color: #FFFFFF; border-right: 1px solid #E0E0E0; }
    </style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# 1. Synthetic Data Generation (in-memory, no external files)
# ----------------------------------------------------------------------
@st.cache_data
def generate_synthetic_data(n_samples=5000, shock=False):
    np.random.seed(42)
    income = np.random.lognormal(mean=10.5, sigma=0.5, size=n_samples)
    loan_amount = np.random.uniform(5000, 50000, n_samples)
    credit_score = np.clip(np.random.normal(650, 100, n_samples), 300, 850)
    employment_length = np.random.exponential(scale=5, size=n_samples)
    dti = np.random.beta(2, 5, n_samples)
    region = np.random.choice(['Region A', 'Region B', 'Region C'],
                              size=n_samples, p=[0.4, 0.35, 0.25])

    if shock:
        income = income * 0.8
        dti = np.clip(dti * 1.15, 0, 1)
        credit_score = np.clip(credit_score - 50, 300, 850)

    log_odds = (-5
                - 0.5 * np.log(income)
                + 0.00005 * loan_amount
                - 0.005 * credit_score
                + 5 * dti)
    default_prob = 1 / (1 + np.exp(-log_odds))
    default = np.random.binomial(1, default_prob)

    df = pd.DataFrame({
        'income': income,
        'loan_amount': loan_amount,
        'credit_score': credit_score,
        'employment_length': employment_length,
        'dti': dti,
        'region': region,
        'default': default
    })
    return df

# ----------------------------------------------------------------------
# 2. Model Training (Random Forest pipeline)
# ----------------------------------------------------------------------
@st.cache_resource
def train_model(df):
    feature_cols = [col for col in df.columns if col not in ['default', 'region']]
    X = df[feature_cols]
    y = df['default']

    preprocessor = StandardScaler()
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
        class_weight='balanced'
    )
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])
    pipeline.fit(X, y)
    return pipeline, feature_cols

# ----------------------------------------------------------------------
# 3. SHAP Explanation Helper
# ----------------------------------------------------------------------
def get_shap_explanation(pipeline, feature_names, input_data):
    rf_model = pipeline.named_steps['classifier']
    scaler = pipeline.named_steps['preprocessor']
    X_scaled = scaler.transform(input_data)

    explainer = shap.TreeExplainer(rf_model)
    shap_values = explainer.shap_values(X_scaled)
    shap_values_pos = shap_values[1]
    return shap_values_pos, explainer.expected_value[1]

# ----------------------------------------------------------------------
# 4. PSI Calculation (with epsilon smoothing)
# ----------------------------------------------------------------------
def calculate_psi(expected, actual, buckets=10):
    breaks = np.linspace(
        min(expected.min(), actual.min()),
        max(expected.max(), actual.max()),
        buckets + 1
    )
    expected_percents = np.histogram(expected, breaks)[0] / len(expected)
    actual_percents = np.histogram(actual, breaks)[0] / len(actual)

    psi = 0.0
    for e, a in zip(expected_percents, actual_percents):
        # Add epsilon to avoid log(0) and preserve distribution sum
        e = max(e, 1e-6)
        a = max(a, 1e-6)
        psi += (a - e) * np.log(a / e)
    return psi

# ----------------------------------------------------------------------
# 5. PDF Report Generation for Explainability
# ----------------------------------------------------------------------
def generate_pdf_report(feature_names, input_row, prob_default, shap_values, expected_value):
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    width, height = letter

    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Credit Risk Explainability Report")
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, f"Probability of Default (PD): {prob_default*100:.2f}%")

    c.drawString(50, height - 110, "Applicant Profile:")
    y = height - 130
    for name, val in zip(feature_names, input_row.iloc[0]):
        c.drawString(70, y, f"{name}: {val}")
        y -= 20

    fig, ax = plt.subplots()
    shap_exp = shap.Explanation(
        values=shap_values[0],
        base_values=expected_value,
        data=input_row.iloc[0].values,
        feature_names=feature_names
    )
    shap.plots.waterfall(shap_exp, show=False, ax=ax)
    img_buf = BytesIO()
    fig.savefig(img_buf, format='png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    img_buf.seek(0)

    img = ImageReader(img_buf)
    c.drawImage(img, 50, y - 300, width=500, preserveAspectRatio=True, mask='auto')

    c.showPage()
    c.save()
    buf.seek(0)
    return buf.getvalue()

# ----------------------------------------------------------------------
# 6. Main Streamlit Application
# ----------------------------------------------------------------------
def main():
    st.title("🏦 Credit Risk Playground")
    st.markdown("### *Interactive AI Credit Risk Assessment & Explainability*")
    st.divider()

    section = st.sidebar.selectbox(
        "Select Module:",
        ["Dynamic Scoring", "Explainability (XAI)", "Drift Simulation"]
    )

    df_normal = generate_synthetic_data(n_samples=5000, shock=False)
    pipeline, feature_names = train_model(df_normal)

    # ============================================================
    # SECTION 1: DYNAMIC SCORING
    # ============================================================
    if section == "Dynamic Scoring":
        st.header("📊 Dynamic Loan Scoring")
        st.write("Adjust the borrower's profile below to calculate the Probability of Default (PD) in real-time.")

        # Default values mapped to widget keys (canonical Streamlit reset)
        widget_defaults = {
            'income_slider': 80000,
            'credit_score_slider': 650,
            'loan_amount_slider': 30000,
            'dti_slider': 30.0,
            'employment_length_slider': 5
        }

        # Initialize session state keys once
        for k, v in widget_defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

        # Reset button – modifies widget keys directly
        if st.button("🔄 Reset to Default Profile"):
            for k, v in widget_defaults.items():
                st.session_state[k] = v

        col1, col2 = st.columns(2)
        with col1:
            income = st.slider("Annual Income ($)", 20000, 200000, step=1000, key='income_slider')
            credit_score = st.slider("Credit Score", 300, 850, step=10, key='credit_score_slider')
        with col2:
            loan_amount = st.slider("Loan Amount ($)", 5000, 100000, step=1000, key='loan_amount_slider')
            dti_raw = st.slider("Debt-to-Income Ratio (%)", 0.0, 100.0, step=1.0, key='dti_slider')
            dti = dti_raw / 100.0

        employment_length = st.slider("Employment Length (Years)", 0, 30, step=1, key='employment_length_slider')

        # Build input DataFrame
        input_data = pd.DataFrame({
            'income': [income],
            'loan_amount': [loan_amount],
            'credit_score': [credit_score],
            'employment_length': [employment_length],
            'dti': [dti]
        })

        prob_default = pipeline.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("Probability of Default (PD)", f"{prob_default*100:.2f}%")
            st.progress(prob_default)
        with col_m2:
            decision = "Approved ✅" if prob_default < 0.20 else "Declined ❌"
            st.metric("Automated Decision", decision)

    # ============================================================
    # SECTION 2: EXPLAINABILITY (XAI)
    # ============================================================
    elif section == "Explainability (XAI)":
        st.header("🔍 Explainability & Feature Impact")
        st.write("Understand *why* the model made a specific prediction using SHAP and Partial Dependence Plots.")

        # Separate widget keys for XAI sliders
        xai_defaults = {
            'inc_xai_slider': 80000,
            'cs_xai_slider': 650,
            'la_xai_slider': 30000,
            'dti_xai_slider': 30.0,
            'el_xai_slider': 5
        }

        for k, v in xai_defaults.items():
            if k not in st.session_state:
                st.session_state[k] = v

        if st.button("🔄 Reset to Default Profile", key="xai_reset"):
            for k, v in xai_defaults.items():
                st.session_state[k] = v

        st.subheader("Borrower Profile")
        col1, col2 = st.columns(2)
        with col1:
            income_xai = st.slider("Annual Income ($)", 20000, 200000, step=1000, key='inc_xai_slider')
            credit_score_xai = st.slider("Credit Score", 300, 850, step=10, key='cs_xai_slider')
        with col2:
            loan_amount_xai = st.slider("Loan Amount ($)", 5000, 100000, step=1000, key='la_xai_slider')
            dti_raw_xai = st.slider("Debt-to-Income Ratio (%)", 0.0, 100.0, step=1.0, key='dti_xai_slider')
            dti_xai = dti_raw_xai / 100.0

        employment_length_xai = st.slider("Employment Length (Years)", 0, 30, step=1, key='el_xai_slider')

        input_data_xai = pd.DataFrame({
            'income': [income_xai],
            'loan_amount': [loan_amount_xai],
            'credit_score': [credit_score_xai],
            'employment_length': [employment_length_xai],
            'dti': [dti_xai]
        })

        prob_default_xai = pipeline.predict_proba(input_data_xai)[0][1]

        # SHAP explanation
        shap_vals, expected_value = get_shap_explanation(pipeline, feature_names, input_data_xai)

        st.subheader("SHAP Waterfall Plot")
        st.write("This chart shows how each feature pushes the prediction away from the base value.")
        fig_shap, ax = plt.subplots()
        shap_exp = shap.Explanation(
            values=shap_vals[0],
            base_values=expected_value,
            data=input_data_xai.iloc[0].values,
            feature_names=feature_names
        )
        shap.plots.waterfall(shap_exp, show=False, ax=ax)
        st.pyplot(fig_shap)
        plt.clf()

        # PDF download
        pdf_data = generate_pdf_report(
            feature_names,
            input_data_xai,
            prob_default_xai,
            shap_vals,
            expected_value
        )
        st.download_button(
            label="📄 Download Explainability Report (PDF)",
            data=pdf_data,
            file_name="credit_risk_explainability_report.pdf",
            mime="application/pdf"
        )

        # Partial Dependence Plot
        st.subheader("Partial Dependence Plot (PDP)")
        st.write("Visualize the marginal effect of a single feature on the predicted probability.")
        pdp_feature = st.selectbox("Select Feature for PDP:", options=feature_names)
        fig_pdp, ax_pdp = plt.subplots()
        PartialDependenceDisplay.from_estimator(
            pipeline,
            df_normal.drop(columns=['default', 'region']),
            [pdp_feature],
            ax=ax_pdp,
            kind='average'
        )
        st.pyplot(fig_pdp)
        plt.clf()

    # ============================================================
    # SECTION 3: DRIFT SIMULATION
    # ============================================================
    elif section == "Drift Simulation":
        st.header("🌪️ Portfolio Drift & Stress Testing")
        st.write("Simulate an economic shock and observe how the portfolio's risk profile changes.")

        if st.button("Simulate Economic Crisis 📉", type="primary"):
            df_shock = generate_synthetic_data(n_samples=5000, shock=True)

            X_normal = df_normal.drop(columns=['default', 'region'])
            X_shock = df_shock.drop(columns=['default', 'region'])

            prob_normal = pipeline.predict_proba(X_normal)[:, 1]
            prob_shock = pipeline.predict_proba(X_shock)[:, 1]

            threshold = 0.20

            approval_normal = (prob_normal < threshold).mean() * 100
            approval_shock = (prob_shock < threshold).mean() * 100

            # PSI (using epsilon-safe version)
            psi_income = calculate_psi(df_normal['income'], df_shock['income'])

            # Fairness
            df_normal_eval = df_normal.copy()
            df_shock_eval = df_shock.copy()
            df_normal_eval['approved'] = prob_normal < threshold
            df_shock_eval['approved'] = prob_shock < threshold

            approval_by_region_normal = df_normal_eval.groupby('region')['approved'].mean() * 100
            approval_by_region_shock = df_shock_eval.groupby('region')['approved'].mean() * 100

            st.subheader("Portfolio Impact Summary")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Normal Approval Rate", f"{approval_normal:.1f}%")
            with col2:
                delta_approval = approval_shock - approval_normal
                st.metric("Crisis Approval Rate", f"{approval_shock:.1f}%",
                          delta=f"{delta_approval:.1f}%")
            with col3:
                mean_pd_normal = prob_normal.mean() * 100
                mean_pd_shock = prob_shock.mean() * 100
                st.metric("Avg. Portfolio PD", f"{mean_pd_shock:.1f}%",
                          delta=f"{mean_pd_shock - mean_pd_normal:.1f}%")

            st.metric("Population Stability Index (PSI) on Income", f"{psi_income:.3f}")
            if psi_income > 0.25:
                st.warning("PSI > 0.25: Model drift may be significant. Consider recalibration.")

            # PD distribution shift
            st.subheader("Probability of Default Distribution Shift")
            fig_dist = go.Figure()
            fig_dist.add_trace(go.Histogram(
                x=prob_normal, name="Normal Economy",
                opacity=0.75, marker_color='#8A1538'
            ))
            fig_dist.add_trace(go.Histogram(
                x=prob_shock, name="Economic Crisis",
                opacity=0.75, marker_color='#C5A059'
            ))
            fig_dist.update_layout(
                barmode='overlay',
                title="Shift in Probability of Default Distribution",
                xaxis_title="Probability of Default",
                yaxis_title="Number of Loans",
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)'
            )
            st.plotly_chart(fig_dist, use_container_width=True)

            # Fairness comparison
            st.subheader("Fairness Analysis: Approval Rate by Region")
            fairness_df = pd.DataFrame({
                'Region': approval_by_region_normal.index,
                'Normal Economy (%)': approval_by_region_normal.values,
                'Economic Crisis (%)': approval_by_region_shock.values
            }).melt(id_vars='Region', var_name='Scenario', value_name='Approval Rate (%)')

            fig_fair = px.bar(
                fairness_df,
                x='Region', y='Approval Rate (%)',
                color='Scenario', barmode='group',
                color_discrete_map={
                    'Normal Economy (%)': '#8A1538',
                    'Economic Crisis (%)': '#C5A059'
                }
            )
            fig_fair.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_fair, use_container_width=True)

        else:
            st.info("Click the button above to simulate an economic shock and analyze the portfolio drift.")

if __name__ == "__main__":
    main()