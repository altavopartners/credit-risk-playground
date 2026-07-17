from __future__ import annotations

from typing import Any


SECTOR_RISK_SCORES: dict[str, float] = {
    "Healthcare": 0.20,
    "Professional services": 0.30,
    "Manufacturing": 0.35,
    "Industrial distribution": 0.45,
    "Food and agriculture": 0.50,
    "Technology and digital services": 0.50,
    "Transport and logistics": 0.60,
    "Retail and wholesale": 0.65,
    "Construction and contracting": 0.75,
    "Hospitality and tourism": 0.85,
    "Energy services": 0.60,
}


ANCHOR_STATIC_VARIABLES: dict[str, dict[str, Any]] = {
    "IND-047": {
        "company_age_years": 11,
        "relationship_years": 6,
        "months_credit_history": 72,
        "facility_amount_qar_m": 18.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.45,
        "data_completeness_score": 0.78,
    },
    "MAN-018": {
        "company_age_years": 22,
        "relationship_years": 11,
        "months_credit_history": 132,
        "facility_amount_qar_m": 35.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.35,
        "data_completeness_score": 0.95,
    },
    "HEA-006": {
        "company_age_years": 14,
        "relationship_years": 8,
        "months_credit_history": 96,
        "facility_amount_qar_m": 12.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.20,
        "data_completeness_score": 0.93,
    },
    "RET-034": {
        "company_age_years": 13,
        "relationship_years": 7,
        "months_credit_history": 84,
        "facility_amount_qar_m": 15.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.65,
        "data_completeness_score": 0.86,
    },
    "CON-012": {
        "company_age_years": 16,
        "relationship_years": 9,
        "months_credit_history": 108,
        "facility_amount_qar_m": 30.0,
        "historical_delinquency_flag": 1,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.75,
        "data_completeness_score": 0.68,
    },
    "LOG-021": {
        "company_age_years": 10,
        "relationship_years": 5,
        "months_credit_history": 60,
        "facility_amount_qar_m": 14.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.60,
        "data_completeness_score": 0.89,
    },
    "AGR-003": {
        "company_age_years": 12,
        "relationship_years": 6,
        "months_credit_history": 72,
        "facility_amount_qar_m": 10.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.50,
        "data_completeness_score": 0.91,
    },
    "TEC-008": {
        "company_age_years": 5,
        "relationship_years": 2,
        "months_credit_history": 24,
        "facility_amount_qar_m": 6.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 0,
        "sector_risk_score": 0.50,
        "data_completeness_score": 0.66,
    },
    "ENE-005": {
        "company_age_years": 8,
        "relationship_years": 4,
        "months_credit_history": 48,
        "facility_amount_qar_m": 28.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.60,
        "data_completeness_score": 0.81,
    },
    "HOS-011": {
        "company_age_years": 18,
        "relationship_years": 10,
        "months_credit_history": 120,
        "facility_amount_qar_m": 35.0,
        "historical_delinquency_flag": 1,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.85,
        "data_completeness_score": 0.73,
    },
    "FAIR-001": {
        "company_age_years": 12,
        "relationship_years": 6,
        "months_credit_history": 72,
        "facility_amount_qar_m": 9.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.35,
        "data_completeness_score": 0.92,
    },
    "FAIR-002": {
        "company_age_years": 12,
        "relationship_years": 6,
        "months_credit_history": 72,
        "facility_amount_qar_m": 9.0,
        "historical_delinquency_flag": 0,
        "previous_restructuring_flag": 0,
        "secured_flag": 1,
        "sector_risk_score": 0.35,
        "data_completeness_score": 0.92,
    },
}


STATIC_VARIABLE_NAMES = [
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


def get_anchor_static_variables(
    borrower_id: str,
) -> dict[str, Any]:
    """
    Return a copy of the frozen static-variable record for an anchor case.
    """
    if borrower_id not in ANCHOR_STATIC_VARIABLES:
        raise KeyError(
            f"No static-variable record exists for borrower {borrower_id}"
        )

    return ANCHOR_STATIC_VARIABLES[borrower_id].copy()