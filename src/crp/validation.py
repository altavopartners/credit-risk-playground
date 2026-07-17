from __future__ import annotations

import pandas as pd


STATIC_COLUMNS = [
    "company_age_years",
    "relationship_years",
    "months_credit_history",
    "facility_amount_qar_m",
    "historical_delinquency_flag",
    "previous_restructuring_flag",
    "secured_flag",
    "sector_risk_score",
    "data_completeness_score",
]


def _append_check(
    checks: list[dict[str, object]],
    *,
    name: str,
    observed: int | float,
    expected: object,
    passed: bool,
) -> None:
    checks.append(
        {
            "check": name,
            "result": "PASS" if passed else "FAIL",
            "observed": observed,
            "expected": expected,
        }
    )


def validate_quarterly_observations(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Validate borrower-period data and return an auditable check table."""
    required_columns = {
        "borrower_id",
        "period_index",
        "effective_collateral_coverage_pct",
        "nominal_collateral_coverage_pct",
        *STATIC_COLUMNS,
    }

    missing_columns = sorted(required_columns.difference(df.columns))
    if missing_columns:
        raise ValueError(
            "Quarterly observations are missing required validation columns: "
            f"{missing_columns}"
        )

    checks: list[dict[str, object]] = []

    collateral_violations = int(
        (
            df["effective_collateral_coverage_pct"]
            > df["nominal_collateral_coverage_pct"] + 1e-12
        ).sum()
    )
    _append_check(
        checks,
        name="effective_collateral_not_above_nominal",
        observed=collateral_violations,
        expected=0,
        passed=collateral_violations == 0,
    )

    ranges = {
        "revenue_growth_pct": (-0.8, 1.5),
        "ebitda_margin_pct": (-0.5, 0.6),
        "net_debt_ebitda_x": (0.0, 15.0),
        "dscr_x": (0.1, 5.0),
        "receivables_over_90d_pct": (0.0, 1.0),
        "revolver_utilisation_pct": (0.0, 1.3),
        "covenant_headroom_pct": (-1.0, 2.0),
        "nominal_collateral_coverage_pct": (0.0, 3.0),
        "effective_collateral_coverage_pct": (0.0, 3.0),
        "company_age_years": (1.0, 45.0),
        "relationship_years": (0.0, 45.0),
        "months_credit_history": (3.0, 540.0),
        "facility_amount_qar_m": (0.5, 250.0),
        "historical_delinquency_flag": (0.0, 1.0),
        "previous_restructuring_flag": (0.0, 1.0),
        "secured_flag": (0.0, 1.0),
        "sector_risk_score": (0.0, 1.0),
        "data_completeness_score": (0.0, 1.0),
    }

    for column, (lower, upper) in ranges.items():
        if column not in df.columns:
            raise ValueError(
                f"Quarterly observations are missing range-check column: {column}"
            )

        violations = int(
            (
                df[column].isna()
                | ~df[column].between(lower, upper, inclusive="both")
            ).sum()
        )
        _append_check(
            checks,
            name=f"range_{column}",
            observed=violations,
            expected=0,
            passed=violations == 0,
        )

    minimum_periods = int(
        df.groupby("borrower_id")["period_index"].nunique().min()
    )
    _append_check(
        checks,
        name="minimum_three_periods",
        observed=minimum_periods,
        expected=">=3",
        passed=minimum_periods >= 3,
    )

    relationship_violations = int(
        (df["relationship_years"] > df["company_age_years"]).sum()
    )
    _append_check(
        checks,
        name="relationship_not_above_company_age",
        observed=relationship_violations,
        expected=0,
        passed=relationship_violations == 0,
    )

    credit_history_violations = int(
        (
            df["months_credit_history"]
            > df["company_age_years"] * 12
        ).sum()
    )
    _append_check(
        checks,
        name="credit_history_not_above_company_age",
        observed=credit_history_violations,
        expected=0,
        passed=credit_history_violations == 0,
    )

    unsecured_collateral_violations = int(
        (
            (df["secured_flag"] == 0)
            & (
                (df["nominal_collateral_coverage_pct"] > 1e-12)
                | (df["effective_collateral_coverage_pct"] > 1e-12)
            )
        ).sum()
    )
    _append_check(
        checks,
        name="unsecured_has_zero_collateral",
        observed=unsecured_collateral_violations,
        expected=0,
        passed=unsecured_collateral_violations == 0,
    )

    inconsistent_static_pairs = 0
    for column in STATIC_COLUMNS:
        inconsistent_static_pairs += int(
            (
                df.groupby("borrower_id")[column]
                .nunique(dropna=False)
                > 1
            ).sum()
        )

    _append_check(
        checks,
        name="static_variables_constant_by_borrower",
        observed=inconsistent_static_pairs,
        expected=0,
        passed=inconsistent_static_pairs == 0,
    )

    duplicate_period_rows = int(
        df.duplicated(
            subset=["borrower_id", "period_index"],
            keep=False,
        ).sum()
    )
    _append_check(
        checks,
        name="unique_borrower_period_rows",
        observed=duplicate_period_rows,
        expected=0,
        passed=duplicate_period_rows == 0,
    )

    return pd.DataFrame(checks)