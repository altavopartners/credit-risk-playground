from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent

GENERATION_SUMMARY_PATH = (
    ROOT
    / "reports"
    / "generation_summary.json"
)

VALIDATION_REPORT_PATH = (
    ROOT
    / "reports"
    / "synthetic_population_validation.csv"
)

ANCHOR_FEATURES_PATH = (
    ROOT
    / "data"
    / "generated"
    / "anchor_case_features.csv"
)

POPULATION_SAMPLE_PATH = (
    ROOT
    / "data"
    / "generated"
    / "synthetic_population_sample.csv"
)


st.set_page_config(
    page_title="Credit Risk Playground V2",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_generation_summary() -> dict:
    if not GENERATION_SUMMARY_PATH.exists():
        return {}

    return json.loads(
        GENERATION_SUMMARY_PATH.read_text(
            encoding="utf-8"
        )
    )


@st.cache_data
def load_validation_report() -> pd.DataFrame:
    if not VALIDATION_REPORT_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(
        VALIDATION_REPORT_PATH
    )


@st.cache_data
def load_anchor_features() -> pd.DataFrame:
    if not ANCHOR_FEATURES_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(
        ANCHOR_FEATURES_PATH
    )


@st.cache_data
def load_population_sample() -> pd.DataFrame:
    if not POPULATION_SAMPLE_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(
        POPULATION_SAMPLE_PATH
    )


def render_header() -> None:
    st.title(
        "Credit Risk Playground V2"
    )

    st.caption(
        "Synthetic educational environment for credit-risk "
        "data, modelling and governance."
    )

    st.warning(
        "Training and demonstration use only. "
        "Not for real lending decisions."
    )


def render_overview(
    summary: dict,
    validation: pd.DataFrame,
) -> None:
    st.header(
        "Portfolio overview"
    )

    rows = summary.get(
        "rows",
        0,
    )

    borrowers = summary.get(
        "borrowers",
        0,
    )

    default_rate = summary.get(
        "default_rate",
        0.0,
    )

    validation_pass = summary.get(
        "validation_pass",
        False,
    )

    metric_1, metric_2, metric_3, metric_4 = (
        st.columns(4)
    )

    metric_1.metric(
        "Quarterly observations",
        f"{rows:,}",
    )

    metric_2.metric(
        "Borrowers",
        f"{borrowers:,}",
    )

    metric_3.metric(
        "12-month default rate",
        f"{default_rate:.1%}",
    )

    metric_4.metric(
        "Validation status",
        "PASS" if validation_pass else "FAIL",
    )

    if validation.empty:
        st.info(
            "No validation report is available. "
            "Run `python generate_population.py`."
        )
        return

    result_counts = (
        validation["result"]
        .value_counts()
        .rename_axis("result")
        .reset_index(name="controls")
    )

    chart_column, table_column = st.columns(
        [1, 2]
    )

    with chart_column:
        st.subheader(
            "Validation controls"
        )

        st.bar_chart(
            result_counts.set_index(
                "result"
            )
        )

    with table_column:
        st.subheader(
            "Validation report"
        )

        st.dataframe(
            validation,
            use_container_width=True,
            hide_index=True,
        )


def render_anchor_cases(
    anchors: pd.DataFrame,
) -> None:
    st.header(
        "Anchor cases"
    )

    if anchors.empty:
        st.info(
            "No anchor-case feature file is available."
        )
        return

    borrower_ids = sorted(
        anchors["borrower_id"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_borrower = st.selectbox(
        "Select an anchor borrower",
        borrower_ids,
    )

    selected = anchors.loc[
        anchors["borrower_id"].astype(str)
        == selected_borrower
    ]

    st.dataframe(
        selected,
        use_container_width=True,
        hide_index=True,
    )

    display_columns = [
        column
        for column in [
            "company_age_years",
            "relationship_years",
            "months_credit_history",
            "facility_amount_qar_m",
            "facility_to_revenue_pct",
            "secured_flag",
            "historical_delinquency_flag",
            "previous_restructuring_flag",
            "sector_risk_score",
            "data_completeness_score",
            "thin_file_flag",
        ]
        if column in selected.columns
    ]

    if display_columns:
        st.subheader(
            "Selected borrower indicators"
        )

        indicator_frame = (
            selected[
                display_columns
            ]
            .transpose()
            .reset_index()
        )

        indicator_frame.columns = [
            "indicator",
            "value",
        ]

        st.dataframe(
            indicator_frame,
            use_container_width=True,
            hide_index=True,
        )


def render_population_sample(
    population: pd.DataFrame,
) -> None:
    st.header(
        "Synthetic population sample"
    )

    if population.empty:
        st.info(
            "No population sample is available."
        )
        return

    sector_column = (
        "sector"
        if "sector" in population.columns
        else None
    )

    filtered = population.copy()

    if sector_column is not None:
        sectors = sorted(
            population[
                sector_column
            ]
            .dropna()
            .astype(str)
            .unique()
        )

        selected_sectors = st.multiselect(
            "Filter by sector",
            sectors,
            default=sectors,
        )

        if selected_sectors:
            filtered = filtered.loc[
                filtered[
                    sector_column
                ].astype(str).isin(
                    selected_sectors
                )
            ]

    st.caption(
        f"Displaying {len(filtered):,} rows."
    )

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True,
    )


def main() -> None:
    render_header()

    summary = load_generation_summary()
    validation = load_validation_report()
    anchors = load_anchor_features()
    population = load_population_sample()

    page = st.sidebar.radio(
        "Navigation",
        [
            "Portfolio overview",
            "Anchor cases",
            "Population sample",
            "About",
        ],
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "Foundation branch: foundation-v2"
    )

    if page == "Portfolio overview":
        render_overview(
            summary,
            validation,
        )

    elif page == "Anchor cases":
        render_anchor_cases(
            anchors
        )

    elif page == "Population sample":
        render_population_sample(
            population
        )

    else:
        st.header(
            "About"
        )

        st.markdown(
            """
            This application is the user-interface shell for the
            Credit Risk Playground V2 modelling foundation.

            **Current scope**

            - synthetic borrower population;
            - frozen anchor cases;
            - feature engineering;
            - data-quality validation;
            - reproducible model-development datasets.

            **Not yet implemented**

            - benchmark logistic PD model;
            - challenger model;
            - calibration and risk bands;
            - SHAP explainability;
            - scenario simulation;
            - model monitoring.
            """
        )


if __name__ == "__main__":
    main()