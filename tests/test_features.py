from pathlib import Path

import pandas as pd

from crp.data_loader import load_canonical_data
from crp.feature_engineering import (
    build_latest_borrower_features,
)
from crp.static_variables import (
    ANCHOR_STATIC_VARIABLES,
)


ROOT = Path(__file__).resolve().parents[1]

PATH = (
    ROOT
    / "data"
    / "canonical"
    / "CRP_Canonical_Data_Contract_v1_0.xlsx"
)


def load_enriched_anchor_observations() -> pd.DataFrame:
    """
    Load canonical quarterly observations and attach the frozen
    borrower-level static variables.
    """
    data = load_canonical_data(
        PATH
    )

    static_frame = pd.DataFrame.from_dict(
        ANCHOR_STATIC_VARIABLES,
        orient="index",
    )

    static_frame.index.name = "borrower_id"
    static_frame = static_frame.reset_index()

    return data.quarterly_observations.merge(
        static_frame,
        on="borrower_id",
        how="left",
        validate="many_to_one",
    )


def test_anchor_features():
    quarterly = load_enriched_anchor_observations()

    features = build_latest_borrower_features(
        quarterly
    )

    assert len(features) == 12
    assert features["borrower_id"].is_unique

    assert (
        features[
            "effective_collateral_coverage_pct"
        ]
        <= features[
            "nominal_collateral_coverage_pct"
        ]
    ).all()

    assert features[
        "company_age_years"
    ].notna().all()

    assert features[
        "facility_to_revenue_pct"
    ].notna().all()

    assert features[
        "thin_file_flag"
    ].notna().all()


def test_fairness_pair_economic_features_equal():
    quarterly = load_enriched_anchor_observations()

    features = (
        build_latest_borrower_features(
            quarterly
        )
        .set_index("borrower_id")
    )

    borrower_a = features.loc[
        "FAIR-001"
    ]

    borrower_b = features.loc[
        "FAIR-002"
    ]

    numeric_columns = [
        column
        for column in features.columns
        if pd.api.types.is_numeric_dtype(
            features[column]
        )
    ]

    for column in numeric_columns:
        assert abs(
            float(
                borrower_a[column]
            )
            - float(
                borrower_b[column]
            )
        ) < 1e-12, column