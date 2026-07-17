from __future__ import annotations

from pathlib import Path
import json

import pandas as pd

from crp.data_loader import load_canonical_data
from crp.feature_engineering import (
    build_latest_borrower_features,
)
from crp.static_variables import (
    ANCHOR_STATIC_VARIABLES,
)
from crp.synthetic_population import (
    PopulationConfig,
    generate_population,
)
from crp.validation import (
    validate_quarterly_observations,
)


ROOT = Path(__file__).resolve().parent

CANONICAL = (
    ROOT
    / "data"
    / "canonical"
    / "CRP_Canonical_Data_Contract_v1_0.xlsx"
)

OUT = ROOT / "data" / "generated"
REPORTS = ROOT / "reports"


def attach_anchor_static_variables(
    quarterly: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add frozen borrower-level static variables to every quarterly
    observation belonging to an anchor case.
    """
    static_frame = pd.DataFrame.from_dict(
        ANCHOR_STATIC_VARIABLES,
        orient="index",
    )

    static_frame.index.name = "borrower_id"
    static_frame = static_frame.reset_index()

    enriched = quarterly.merge(
        static_frame,
        on="borrower_id",
        how="left",
        validate="many_to_one",
    )

    missing_static = enriched[
        list(
            next(
                iter(
                    ANCHOR_STATIC_VARIABLES.values()
                )
            ).keys()
        )
    ].isna().any(axis=1)

    if missing_static.any():
        missing_borrowers = sorted(
            enriched.loc[
                missing_static,
                "borrower_id",
            ].unique()
        )

        raise ValueError(
            "Static variables are missing for anchor borrowers: "
            f"{missing_borrowers}"
        )

    return enriched


def main() -> None:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Build anchor-case features with their frozen static variables.
    canonical = load_canonical_data(
        CANONICAL
    )

    anchor_quarterly = attach_anchor_static_variables(
        canonical.quarterly_observations
    )

    anchor_features = build_latest_borrower_features(
        anchor_quarterly
    )

    anchor_features.to_csv(
        OUT / "anchor_case_features.csv",
        index=False,
    )

    # Regenerate the complete synthetic population using the amended schema.
    config = PopulationConfig()

    population = generate_population(
        config
    )

    population.to_csv(
        OUT / "synthetic_population.csv.gz",
        index=False,
        compression="gzip",
    )

    population.head(1000).to_csv(
        OUT / "synthetic_population_sample.csv",
        index=False,
    )

    validation = validate_quarterly_observations(
        population
    )

    validation.to_csv(
        REPORTS
        / "synthetic_population_validation.csv",
        index=False,
    )

    unique_borrowers = population.drop_duplicates(
        "borrower_id"
    )

    summary = {
        "rows": int(
            len(population)
        ),
        "borrowers": int(
            population["borrower_id"].nunique()
        ),
        "default_rate": float(
            unique_borrowers["default_12m"].mean()
        ),
        "periods_min": int(
            population
            .groupby("borrower_id")["period_index"]
            .nunique()
            .min()
        ),
        "periods_max": int(
            population
            .groupby("borrower_id")["period_index"]
            .nunique()
            .max()
        ),
        "validation_pass": bool(
            (
                validation["result"]
                == "PASS"
            ).all()
        ),
        "seed": config.seed,
    }

    (
        REPORTS
        / "generation_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()