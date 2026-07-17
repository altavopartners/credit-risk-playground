from pathlib import Path

from crp.data_loader import load_canonical_data
from crp.feature_engineering import (
    build_latest_borrower_features,
)
from crp.static_variables import (
    ANCHOR_STATIC_VARIABLES,
    STATIC_VARIABLE_NAMES,
)


ROOT = Path(__file__).resolve().parents[1]

CANONICAL_PATH = (
    ROOT
    / "data"
    / "canonical"
    / "CRP_Canonical_Data_Contract_v1_0.xlsx"
)


def test_all_anchor_cases_have_static_variables():
    data = load_canonical_data(
        CANONICAL_PATH
    )

    borrower_ids = set(
        data.borrower_master["borrower_id"]
    )

    assert borrower_ids == set(
        ANCHOR_STATIC_VARIABLES
    )

    for borrower_id, values in (
        ANCHOR_STATIC_VARIABLES.items()
    ):
        assert set(STATIC_VARIABLE_NAMES).issubset(
            values
        ), borrower_id


def test_anchor_static_relationships_are_valid():
    for borrower_id, values in (
        ANCHOR_STATIC_VARIABLES.items()
    ):
        assert (
            values["relationship_years"]
            <= values["company_age_years"]
        ), borrower_id

        assert (
            values["months_credit_history"]
            <= values["company_age_years"] * 12
        ), borrower_id

        assert (
            0
            <= values["data_completeness_score"]
            <= 1
        ), borrower_id


def test_orion_static_variables_are_identical():
    assert (
        ANCHOR_STATIC_VARIABLES["FAIR-001"]
        == ANCHOR_STATIC_VARIABLES["FAIR-002"]
    )


def test_nexagrid_is_thin_file():
    nexagrid = ANCHOR_STATIC_VARIABLES[
        "TEC-008"
    ]

    assert (
        nexagrid["months_credit_history"]
        < 36
    )

    assert nexagrid["secured_flag"] == 0