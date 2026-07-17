from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import pandas as pd
from sklearn.model_selection import train_test_split

from crp.feature_engineering import build_latest_borrower_features


BENCHMARK_FEATURES = [
    "revenue_growth_pct",
    "ebitda_margin_pct",
    "net_debt_ebitda_x",
    "dscr_x",
    "interest_coverage_x",
    "current_ratio_x",
    "working_capital_days",
    "receivables_over_90d_pct",
    "revolver_utilisation_pct",
    "missed_instalments_12m",
    "covenant_headroom_pct",
    "nominal_collateral_coverage_pct",
    "company_age_years",
    "relationship_years",
    "months_credit_history",
    "facility_amount_qar_m",
    "facility_to_revenue_pct",
    "historical_delinquency_flag",
    "previous_restructuring_flag",
    "secured_flag",
    "sector_risk_score",
    "data_completeness_score",
    "thin_file_flag",
    "relationship_depth_ratio",
]

AI_FEATURES = BENCHMARK_FEATURES + [
    "account_inflow_change_3m_pct",
    "days_over_limit_3m",
    "supplier_payment_delays_3m",
    "balance_volatility_pct",
    "inflow_stability_score",
    "transaction_concentration_pct",
    "effective_collateral_coverage_pct",
    "revenue_slope_4q",
    "dscr_slope_4q",
    "utilisation_acceleration",
    "headroom_compression_4q",
    "collateral_quality_gap",
    "behavioural_deterioration_score",
    "negative_ebitda_flag",
]

LEAKAGE_FIELDS = {
    "default_12m",
    "raw_pd",
    "borrower_id",
    "borrower_segment",
    "trajectory",
    "period_index",
}


@dataclass(frozen=True)
class ModelDataset:
    features: pd.DataFrame
    target: pd.Series
    borrower_ids: pd.Series
    sectors: pd.Series
    benchmark_features: list[str]
    ai_features: list[str]


@dataclass(frozen=True)
class DatasetSplits:
    train_ids: list[str]
    validation_ids: list[str]
    test_ids: list[str]


def load_population(path: str | Path) -> pd.DataFrame:
    """
    Load the compressed synthetic borrower-period population.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Synthetic population not found: {path}"
        )

    return pd.read_csv(
        path,
        compression="gzip",
    )


def build_model_dataset(
    population: pd.DataFrame,
) -> ModelDataset:
    """
    Convert borrower-period histories into one model-ready row per borrower.

    Each borrower's own latest available observation is normalised to
    period_index = 4 before the shared feature-engineering function runs.
    This supports synthetic histories containing between 3 and 8 periods.
    """
    required = {
        "borrower_id",
        "default_12m",
        "sector",
        "period_index",
    }

    missing = required.difference(population.columns)

    if missing:
        raise ValueError(
            "Population is missing required fields: "
            f"{sorted(missing)}"
        )

    population_for_features = population.copy()

    # The synthetic population contains variable-length histories.
    # Normalise each borrower's latest available period to index 4.
    #
    # Examples:
    #   0, 1, 2       -> 2, 3, 4
    #   0, 1, 2, 3    -> 1, 2, 3, 4
    #   0, 1, ..., 7  -> -3, -2, ..., 4
    #
    # The time spacing remains unchanged, so temporal slopes are preserved.
    latest_period_by_borrower = (
        population_for_features
        .groupby("borrower_id")["period_index"]
        .transform("max")
    )

    population_for_features["period_index"] = (
        population_for_features["period_index"]
        - latest_period_by_borrower
        + 4
    )

    features = build_latest_borrower_features(
        population_for_features
    )

    outcomes = (
        population[
            [
                "borrower_id",
                "default_12m",
                "sector",
            ]
        ]
        .drop_duplicates(
            subset=["borrower_id"]
        )
        .copy()
    )

    merged = features.merge(
        outcomes,
        on="borrower_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_outcome"),
    )

    if len(merged) != population["borrower_id"].nunique():
        raise ValueError(
            "The model dataset does not contain exactly one row "
            "for every synthetic borrower. "
            f"Expected {population['borrower_id'].nunique()}, "
            f"received {len(merged)}."
        )

    missing_benchmark = set(
        BENCHMARK_FEATURES
    ).difference(merged.columns)

    missing_ai = set(
        AI_FEATURES
    ).difference(merged.columns)

    if missing_benchmark or missing_ai:
        raise ValueError(
            "Missing modelling features. "
            f"Benchmark: {sorted(missing_benchmark)}; "
            f"AI: {sorted(missing_ai)}"
        )

    all_features = sorted(
        set(
            BENCHMARK_FEATURES
            + AI_FEATURES
        )
    )

    feature_frame = merged[
        all_features
    ].copy()

    leakage_found = LEAKAGE_FIELDS.intersection(
        feature_frame.columns
    )

    if leakage_found:
        raise ValueError(
            "Leakage fields found in model feature matrix: "
            f"{sorted(leakage_found)}"
        )

    return ModelDataset(
        features=feature_frame.reset_index(drop=True),
        target=merged[
            "default_12m"
        ].astype(int).reset_index(drop=True),
        borrower_ids=merged[
            "borrower_id"
        ].astype(str).reset_index(drop=True),
        sectors=merged[
            "sector"
        ].astype(str).reset_index(drop=True),
        benchmark_features=BENCHMARK_FEATURES.copy(),
        ai_features=AI_FEATURES.copy(),
    )


def create_splits(
    dataset: ModelDataset,
    *,
    random_state: int = 20260717,
) -> DatasetSplits:
    """
    Create deterministic stratified 60/20/20 borrower splits.
    """
    ids = dataset.borrower_ids
    target = dataset.target

    train_ids, temporary_ids, _, temporary_target = (
        train_test_split(
            ids,
            target,
            test_size=0.40,
            random_state=random_state,
            stratify=target,
        )
    )

    validation_ids, test_ids = train_test_split(
        temporary_ids,
        test_size=0.50,
        random_state=random_state,
        stratify=temporary_target,
    )

    return DatasetSplits(
        train_ids=train_ids.tolist(),
        validation_ids=validation_ids.tolist(),
        test_ids=test_ids.tolist(),
    )


def persist_splits(
    splits: DatasetSplits,
    output_path: str | Path,
) -> None:
    """
    Persist borrower split membership as JSON.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "train_ids": splits.train_ids,
        "validation_ids": splits.validation_ids,
        "test_ids": splits.test_ids,
    }

    output_path.write_text(
        json.dumps(
            payload,
            indent=2,
        ),
        encoding="utf-8",
    )


def split_dataset(
    dataset: ModelDataset,
    splits: DatasetSplits,
) -> dict[
    str,
    tuple[pd.DataFrame, pd.Series],
]:
    """
    Return train, validation and test feature/target pairs.
    """
    id_to_index = pd.Series(
        dataset.features.index,
        index=dataset.borrower_ids,
    )

    def select(
        ids: list[str],
    ) -> tuple[
        pd.DataFrame,
        pd.Series,
    ]:
        missing_ids = set(ids).difference(
            id_to_index.index
        )

        if missing_ids:
            raise ValueError(
                "Split contains unknown borrower IDs: "
                f"{sorted(missing_ids)[:10]}"
            )

        indices = id_to_index.loc[
            ids
        ].to_numpy()

        return (
            dataset.features
            .loc[indices]
            .reset_index(drop=True),
            dataset.target
            .loc[indices]
            .reset_index(drop=True),
        )

    return {
        "train": select(
            splits.train_ids
        ),
        "validation": select(
            splits.validation_ids
        ),
        "test": select(
            splits.test_ids
        ),
    }