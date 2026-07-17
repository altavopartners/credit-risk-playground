from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "borrower_id",
    "period_index",
    "revenue_qar_m",
    "revenue_growth_pct",
    "ebitda_margin_pct",
    "net_debt_ebitda_x",
    "dscr_x",
    "interest_coverage_x",
    "current_ratio_x",
    "working_capital_days",
    "receivables_over_90d_pct",
    "account_inflow_change_3m_pct",
    "revolver_utilisation_pct",
    "days_over_limit_3m",
    "supplier_payment_delays_3m",
    "missed_instalments_12m",
    "covenant_headroom_pct",
    "balance_volatility_pct",
    "inflow_stability_score",
    "transaction_concentration_pct",
    "nominal_collateral_coverage_pct",
    "effective_collateral_coverage_pct",
    "company_age_years",
    "relationship_years",
    "months_credit_history",
    "facility_amount_qar_m",
    "historical_delinquency_flag",
    "previous_restructuring_flag",
    "secured_flag",
    "sector_risk_score",
    "data_completeness_score",
}


def _linear_slope(
    values: pd.Series,
    periods: pd.Series,
) -> float:
    """
    Calculate a linear slope when at least three valid observations exist.
    """
    mask = values.notna() & periods.notna()

    if mask.sum() < 3:
        return np.nan

    return float(
        np.polyfit(
            periods[mask].astype(float).to_numpy(),
            values[mask].astype(float).to_numpy(),
            1,
        )[0]
    )


def build_latest_borrower_features(
    quarterly: pd.DataFrame,
    latest_period_index: int = 4,
) -> pd.DataFrame:
    """
    Build one feature row per borrower at the selected latest period.

    The input must already have each borrower's latest observation aligned
    to latest_period_index when histories have variable lengths.
    """
    missing = REQUIRED_COLUMNS.difference(
        quarterly.columns
    )

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    ordered = quarterly.sort_values(
        [
            "borrower_id",
            "period_index",
        ]
    ).copy()

    latest = ordered.loc[
        ordered["period_index"] == latest_period_index
    ].copy()

    latest = latest.set_index(
        "borrower_id"
    )

    grouped = ordered.groupby(
        "borrower_id",
        sort=False,
    )

    temporal = pd.DataFrame(
        index=latest.index
    )

    temporal["revenue_slope_4q"] = grouped.apply(
        lambda group: _linear_slope(
            group["revenue_growth_pct"],
            group["period_index"],
        ),
        include_groups=False,
    )

    temporal["dscr_slope_4q"] = grouped.apply(
        lambda group: _linear_slope(
            group["dscr_x"],
            group["period_index"],
        ),
        include_groups=False,
    )

    temporal["headroom_compression_4q"] = grouped.apply(
        lambda group: float(
            group.sort_values(
                "period_index"
            )["covenant_headroom_pct"].iloc[0]
            - group.sort_values(
                "period_index"
            )["covenant_headroom_pct"].iloc[-1]
        ),
        include_groups=False,
    )

    def utilisation_acceleration(
        group: pd.DataFrame,
    ) -> float:
        values = (
            group.sort_values(
                "period_index"
            )["revolver_utilisation_pct"]
            .dropna()
            .to_numpy()
        )

        if len(values) < 3:
            return np.nan

        differences = np.diff(values)

        return float(
            differences[-1]
            - differences[-2]
        )

    temporal["utilisation_acceleration"] = (
        grouped.apply(
            utilisation_acceleration,
            include_groups=False,
        )
    )

    features = latest.join(
        temporal
    )

    features["collateral_quality_gap"] = (
        features[
            "nominal_collateral_coverage_pct"
        ]
        - features[
            "effective_collateral_coverage_pct"
        ]
    )

    features["negative_ebitda_flag"] = (
        features["ebitda_margin_pct"] <= 0
    ).astype(int)

    # Facility amount relative to the latest reported revenue.
    features["facility_to_revenue_pct"] = (
        features["facility_amount_qar_m"]
        / features["revenue_qar_m"].replace(
            0,
            np.nan,
        )
    ).clip(
        lower=0,
        upper=3,
    )

    features["credit_history_years"] = (
        features["months_credit_history"]
        / 12.0
    )

    features["thin_file_flag"] = (
        features["months_credit_history"] < 36
    ).astype(int)

    features["relationship_depth_ratio"] = (
        features["relationship_years"]
        / features["company_age_years"].replace(
            0,
            np.nan,
        )
    ).clip(
        lower=0,
        upper=1,
    )

    features["data_completeness_band"] = pd.cut(
        features["data_completeness_score"],
        bins=[
            0.0,
            0.60,
            0.80,
            0.90,
            1.0,
        ],
        labels=[
            "Low",
            "Moderate",
            "Good",
            "High",
        ],
        include_lowest=True,
    ).astype(str)

    components = pd.DataFrame(
        index=features.index
    )

    components["inflow"] = (
        -features[
            "account_inflow_change_3m_pct"
        ]
    ).clip(
        lower=0
    ) / 0.50

    components["utilisation"] = (
        features[
            "revolver_utilisation_pct"
        ]
        - 0.60
    ).clip(
        lower=0
    ) / 0.50

    components["over_limit"] = (
        features["days_over_limit_3m"]
        .clip(lower=0)
        / 20
    )

    components["supplier_delays"] = (
        features[
            "supplier_payment_delays_3m"
        ]
        .clip(lower=0)
        / 8
    )

    components["headroom"] = (
        -features["covenant_headroom_pct"]
    ).clip(
        lower=0
    ) / 0.20

    components["volatility"] = (
        features["balance_volatility_pct"]
        - 0.25
    ).clip(
        lower=0
    ) / 0.75

    features[
        "behavioural_deterioration_score"
    ] = (
        components
        .mean(axis=1)
        .clip(0, 1)
        * 100
    )

    return features.reset_index()