from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crp.static_variables import SECTOR_RISK_SCORES


SECTORS = [
    "Industrial distribution",
    "Manufacturing",
    "Construction and contracting",
    "Retail and wholesale",
    "Transport and logistics",
    "Hospitality and tourism",
    "Technology and digital services",
    "Healthcare",
    "Food and agriculture",
    "Professional services",
]

SEGMENTS = [
    "Strong established corporate",
    "Stable established SME",
    "Borderline SME",
    "High-growth leveraged business",
    "Thin-file young business",
    "Deteriorating borrower",
    "Distressed or watchlist borrower",
]

TRAJECTORIES = [
    "Stable",
    "Improving",
    "Slow deterioration",
    "Rapid deterioration",
    "Volatile",
    "Recovery",
]


@dataclass(frozen=True)
class PopulationConfig:
    n_borrowers: int = 5000
    min_periods: int = 3
    max_periods: int = 8
    seed: int = 20260717
    target_default_rate: float = 0.09


def _clip(value, low, high):
    return np.minimum(np.maximum(value, low), high)


def _sigmoid(value):
    return 1 / (1 + np.exp(-value))


def generate_population(
    config: PopulationConfig = PopulationConfig(),
) -> pd.DataFrame:
    rng = np.random.default_rng(config.seed)

    sector_probs = np.array(
        [0.12, 0.12, 0.12, 0.12, 0.10, 0.08, 0.08, 0.08, 0.08, 0.10]
    )
    segment_probs = np.array([0.10, 0.20, 0.20, 0.10, 0.10, 0.18, 0.12])
    trajectory_probs = np.array([0.30, 0.12, 0.22, 0.12, 0.14, 0.10])

    rows: list[dict[str, object]] = []
    borrower_scores: list[tuple[str, float, float]] = []

    for number in range(config.n_borrowers):
        borrower_id = f"SYN-{number + 1:06d}"
        sector = str(rng.choice(SECTORS, p=sector_probs))
        segment = str(rng.choice(SEGMENTS, p=segment_probs))
        trajectory = str(rng.choice(TRAJECTORIES, p=trajectory_probs))
        n_periods = int(
            rng.integers(config.min_periods, config.max_periods + 1)
        )

        company_age_mean = 5 if segment == "Thin-file young business" else 13
        company_age_years = int(
            _clip(round(rng.normal(company_age_mean, 6)), 1, 45)
        )

        relationship_years = int(
            _clip(
                round(
                    rng.normal(
                        min(company_age_years * 0.45, 7),
                        3,
                    )
                ),
                0,
                company_age_years,
            )
        )

        credit_history_upper = max(3, company_age_years * 12)
        months_credit_history = int(
            _clip(
                round(
                    rng.normal(
                        max(relationship_years * 12, company_age_years * 6),
                        18,
                    )
                ),
                3,
                credit_history_upper,
            )
        )

        if segment == "Thin-file young business":
            months_credit_history = int(
                _clip(
                    months_credit_history,
                    3,
                    min(35, credit_history_upper),
                )
            )

        secured_probability = {
            "Strong established corporate": 0.85,
            "Stable established SME": 0.75,
            "Borderline SME": 0.78,
            "High-growth leveraged business": 0.65,
            "Thin-file young business": 0.25,
            "Deteriorating borrower": 0.80,
            "Distressed or watchlist borrower": 0.85,
        }[segment]
        secured_flag = int(rng.random() < secured_probability)

        historical_delinquency_probability = {
            "Strong established corporate": 0.02,
            "Stable established SME": 0.04,
            "Borderline SME": 0.10,
            "High-growth leveraged business": 0.08,
            "Thin-file young business": 0.03,
            "Deteriorating borrower": 0.22,
            "Distressed or watchlist borrower": 0.42,
        }[segment]
        historical_delinquency_flag = int(
            rng.random() < historical_delinquency_probability
        )

        restructuring_probability = {
            "Strong established corporate": 0.01,
            "Stable established SME": 0.02,
            "Borderline SME": 0.05,
            "High-growth leveraged business": 0.04,
            "Thin-file young business": 0.01,
            "Deteriorating borrower": 0.10,
            "Distressed or watchlist borrower": 0.28,
        }[segment]
        previous_restructuring_flag = int(
            rng.random() < restructuring_probability
        )

        sector_risk_score = float(SECTOR_RISK_SCORES[sector])

        data_completeness_base = {
            "Strong established corporate": 0.95,
            "Stable established SME": 0.88,
            "Borderline SME": 0.82,
            "High-growth leveraged business": 0.78,
            "Thin-file young business": 0.65,
            "Deteriorating borrower": 0.76,
            "Distressed or watchlist borrower": 0.70,
        }[segment]
        data_completeness_score = float(
            _clip(
                rng.normal(data_completeness_base, 0.07),
                0.35,
                1.00,
            )
        )

        segment_risk = {
            "Strong established corporate": -1.35,
            "Stable established SME": -0.75,
            "Borderline SME": 0.00,
            "High-growth leveraged business": 0.20,
            "Thin-file young business": 0.15,
            "Deteriorating borrower": 0.85,
            "Distressed or watchlist borrower": 1.55,
        }[segment]

        sector_shift = {
            "Healthcare": -0.20,
            "Professional services": -0.10,
            "Manufacturing": -0.05,
            "Industrial distribution": 0.05,
            "Food and agriculture": 0.10,
            "Technology and digital services": 0.10,
            "Transport and logistics": 0.15,
            "Retail and wholesale": 0.20,
            "Construction and contracting": 0.30,
            "Hospitality and tourism": 0.35,
        }[sector]

        latent = segment_risk + sector_shift + rng.normal(0, 0.35)

        revenue = float(_clip(np.exp(rng.normal(4.1, 0.8)), 5, 1200))

        facility_to_revenue_base = {
            "Strong established corporate": 0.12,
            "Stable established SME": 0.18,
            "Borderline SME": 0.25,
            "High-growth leveraged business": 0.32,
            "Thin-file young business": 0.22,
            "Deteriorating borrower": 0.30,
            "Distressed or watchlist borrower": 0.38,
        }[segment]
        facility_amount_qar_m = float(
            _clip(
                revenue * rng.normal(facility_to_revenue_base, 0.07),
                0.5,
                250.0,
            )
        )

        revenue_growth = float(
            _clip(rng.normal(0.06 - 0.035 * latent, 0.12), -0.45, 0.65)
        )
        ebitda_margin = float(
            _clip(rng.normal(0.14 - 0.025 * latent, 0.06), -0.15, 0.40)
        )
        leverage = float(_clip(rng.normal(2.5 + 0.75 * latent, 1.0), 0, 10))
        dscr = float(_clip(rng.normal(1.55 - 0.22 * latent, 0.28), 0.35, 4))
        interest_cov = float(
            _clip(rng.normal(4.5 - 0.8 * latent, 1.4), 0.3, 12)
        )
        current_ratio = float(
            _clip(rng.normal(1.35 - 0.08 * latent, 0.22), 0.45, 3.5)
        )
        cash_ratio = float(
            _clip(rng.normal(0.28 - 0.04 * latent, 0.12), 0.02, 1.5)
        )
        wc_days = float(_clip(rng.normal(90 + 18 * latent, 35), -10, 260))
        ageing = float(_clip(rng.normal(0.10 + 0.055 * latent, 0.07), 0, 0.75))
        inflow_change = float(
            _clip(rng.normal(0.04 - 0.07 * latent, 0.12), -0.65, 0.60)
        )
        utilisation = float(
            _clip(rng.normal(0.52 + 0.10 * latent, 0.16), 0, 1.25)
        )
        over_limit = int(
            _clip(rng.poisson(max(0.1, 0.6 + 1.3 * max(latent, 0))), 0, 60)
        )
        supplier_delays = int(
            _clip(rng.poisson(max(0.05, 0.4 + 0.8 * max(latent, 0))), 0, 15)
        )
        missed = int(
            _clip(rng.poisson(max(0.01, 0.06 + 0.22 * max(latent, 0))), 0, 6)
        )
        headroom = float(
            _clip(rng.normal(0.25 - 0.09 * latent, 0.12), -0.35, 0.90)
        )
        volatility = float(
            _clip(rng.normal(0.22 + 0.08 * latent, 0.12), 0.02, 1)
        )
        inflow_stability = float(_clip(rng.normal(82 - 10 * latent, 10), 0, 100))
        inquiries = int(
            _clip(rng.poisson(max(0.1, 0.7 + 0.6 * max(latent, 0))), 0, 12)
        )
        concentration = float(
            _clip(rng.normal(0.35 + 0.05 * latent, 0.13), 0.05, 0.95)
        )
        nominal_collateral = float(
            _clip(rng.normal(1.00 - 0.04 * latent, 0.28), 0, 1.80)
        )
        quality_gap = float(
            _clip(rng.normal(0.10 + 0.04 * latent + 0.25 * ageing, 0.05), 0, 0.55)
        )
        effective_collateral = float(
            _clip(nominal_collateral - quality_gap, 0, nominal_collateral)
        )
        eligible_receivables = float(
            _clip(0.92 - 0.55 * ageing + rng.normal(0, 0.04), 0.20, 0.98)
        )
        obsolescence = float(
            _clip(rng.normal(0.03 + 0.08 * max(latent, 0), 0.025), 0, 0.30)
        )

        drift = {
            "Stable": 0.00,
            "Improving": -0.10,
            "Slow deterioration": 0.10,
            "Rapid deterioration": 0.22,
            "Volatile": 0.03,
            "Recovery": -0.08,
        }[trajectory]

        borrower_rows: list[dict[str, object]] = []

        for period_index in range(n_periods):
            progress = period_index / max(n_periods - 1, 1)
            local_drift = drift * progress

            if trajectory == "Volatile":
                local_drift += rng.normal(0, 0.10)

            if trajectory == "Recovery":
                local_drift += 0.28 * (1 - progress)

            row: dict[str, object] = {
                "borrower_id": borrower_id,
                "period_index": period_index,
                "sector": sector,
                "borrower_segment": segment,
                "trajectory": trajectory,
                "company_age_years": company_age_years,
                "relationship_years": relationship_years,
                "months_credit_history": months_credit_history,
                "facility_amount_qar_m": facility_amount_qar_m,
                "historical_delinquency_flag": historical_delinquency_flag,
                "previous_restructuring_flag": previous_restructuring_flag,
                "secured_flag": secured_flag,
                "sector_risk_score": sector_risk_score,
                "data_completeness_score": data_completeness_score,
                "revenue_qar_m": float(
                    _clip(revenue * (1 + revenue_growth * 0.25 * period_index), 1, 2500)
                ),
                "revenue_growth_pct": float(
                    _clip(
                        revenue_growth - 0.18 * local_drift + rng.normal(0, 0.025),
                        -0.8,
                        1.5,
                    )
                ),
                "ebitda_margin_pct": float(
                    _clip(
                        ebitda_margin - 0.07 * local_drift + rng.normal(0, 0.01),
                        -0.5,
                        0.6,
                    )
                ),
                "net_debt_ebitda_x": float(
                    _clip(leverage + 1.15 * local_drift + rng.normal(0, 0.12), 0, 15)
                ),
                "dscr_x": float(
                    _clip(dscr - 0.60 * local_drift + rng.normal(0, 0.05), 0.1, 5)
                ),
                "interest_coverage_x": float(
                    _clip(
                        interest_cov - 1.5 * local_drift + rng.normal(0, 0.15),
                        0.1,
                        20,
                    )
                ),
                "current_ratio_x": float(
                    _clip(
                        current_ratio - 0.22 * local_drift + rng.normal(0, 0.03),
                        0.1,
                        5,
                    )
                ),
                "cash_ratio_x": float(
                    _clip(cash_ratio - 0.14 * local_drift + rng.normal(0, 0.02), 0, 3)
                ),
                "working_capital_days": float(
                    _clip(wc_days + 40 * local_drift + rng.normal(0, 4), -30, 400)
                ),
                "receivables_over_90d_pct": float(
                    _clip(ageing + 0.18 * local_drift + rng.normal(0, 0.015), 0, 1)
                ),
                "account_inflow_change_3m_pct": float(
                    _clip(
                        inflow_change - 0.28 * local_drift + rng.normal(0, 0.035),
                        -0.9,
                        2,
                    )
                ),
                "revolver_utilisation_pct": float(
                    _clip(
                        utilisation + 0.34 * local_drift + rng.normal(0, 0.03),
                        0,
                        1.3,
                    )
                ),
                "days_over_limit_3m": int(
                    _clip(
                        round(over_limit + 10 * max(local_drift, 0) + rng.normal(0, 1)),
                        0,
                        92,
                    )
                ),
                "supplier_payment_delays_3m": int(
                    _clip(
                        round(
                            supplier_delays
                            + 5 * max(local_drift, 0)
                            + rng.normal(0, 0.7)
                        ),
                        0,
                        30,
                    )
                ),
                "missed_instalments_12m": int(
                    _clip(
                        round(missed + 2 * max(local_drift, 0) + rng.normal(0, 0.3)),
                        0,
                        12,
                    )
                ),
                "covenant_headroom_pct": float(
                    _clip(headroom - 0.35 * local_drift + rng.normal(0, 0.02), -1, 2)
                ),
                "balance_volatility_pct": float(
                    _clip(
                        volatility
                        + 0.28 * max(local_drift, 0)
                        + rng.normal(0, 0.025),
                        0,
                        2,
                    )
                ),
                "inflow_stability_score": float(
                    _clip(inflow_stability - 28 * local_drift + rng.normal(0, 2), 0, 100)
                ),
                "recent_credit_inquiries": int(
                    _clip(
                        round(
                            inquiries
                            + 2.5 * max(local_drift, 0)
                            + rng.normal(0, 0.5)
                        ),
                        0,
                        12,
                    )
                ),
                "transaction_concentration_pct": float(
                    _clip(
                        concentration
                        + 0.10 * max(local_drift, 0)
                        + rng.normal(0, 0.015),
                        0,
                        1,
                    )
                ),
                "nominal_collateral_coverage_pct": float(
                    _clip(nominal_collateral + rng.normal(0, 0.02), 0, 3)
                ),
                "effective_collateral_coverage_pct": float(
                    _clip(
                        effective_collateral
                        - 0.18 * max(local_drift, 0)
                        + rng.normal(0, 0.02),
                        0,
                        3,
                    )
                ),
                "eligible_receivables_share_pct": float(
                    _clip(
                        eligible_receivables
                        - 0.15 * max(local_drift, 0)
                        + rng.normal(0, 0.015),
                        0,
                        1,
                    )
                ),
                "inventory_obsolescence_provision_pct": float(
                    _clip(
                        obsolescence
                        + 0.10 * max(local_drift, 0)
                        + rng.normal(0, 0.01),
                        0,
                        1,
                    )
                ),
            }

            if secured_flag == 0:
                row["nominal_collateral_coverage_pct"] = 0.0
                row["effective_collateral_coverage_pct"] = 0.0

            row["effective_collateral_coverage_pct"] = min(
                float(row["effective_collateral_coverage_pct"]),
                float(row["nominal_collateral_coverage_pct"]),
            )

            borrower_rows.append(row)

        latest = borrower_rows[-1]
        latest_facility_to_revenue = facility_amount_qar_m / max(
            float(latest["revenue_qar_m"]),
            1e-9,
        )
        thin_file_flag = int(months_credit_history < 36)

        logit = (
            -3.2
            + 0.35 * float(latest["net_debt_ebitda_x"])
            - 1.00 * float(latest["dscr_x"])
            - 1.20 * float(latest["revenue_growth_pct"])
            + 1.15 * float(latest["receivables_over_90d_pct"])
            + 1.30 * float(latest["revolver_utilisation_pct"])
            - 1.10 * float(latest["covenant_headroom_pct"])
            - 0.85 * float(latest["account_inflow_change_3m_pct"])
            + 0.025 * float(latest["days_over_limit_3m"])
            + 0.08 * float(latest["supplier_payment_delays_3m"])
            + 0.22 * float(latest["missed_instalments_12m"])
            + 0.75 * float(latest["balance_volatility_pct"])
            - 0.65 * float(latest["effective_collateral_coverage_pct"])
            + 0.55 * latent
            + 0.60 * latest_facility_to_revenue
            + 0.40 * historical_delinquency_flag
            + 0.55 * previous_restructuring_flag
            + 0.20 * thin_file_flag
            + 0.35 * sector_risk_score
            - 0.35 * data_completeness_score
        )

        raw_pd = float(_sigmoid(logit))
        borrower_scores.append((borrower_id, raw_pd, float(rng.random())))
        rows.extend(borrower_rows)

    population = pd.DataFrame(rows)
    outcomes = pd.DataFrame(
        borrower_scores,
        columns=["borrower_id", "raw_pd", "u"],
    )

    outcomes["score"] = outcomes["raw_pd"] + 0.08 * (1 - outcomes["u"])
    cutoff = outcomes["score"].quantile(1 - config.target_default_rate)
    outcomes["default_12m"] = (outcomes["score"] >= cutoff).astype(int)

    return population.merge(
        outcomes[["borrower_id", "raw_pd", "default_12m"]],
        on="borrower_id",
        how="left",
    )