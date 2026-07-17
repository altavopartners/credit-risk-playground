from pathlib import Path

from crp.model_dataset import (
    AI_FEATURES,
    BENCHMARK_FEATURES,
    LEAKAGE_FIELDS,
    build_model_dataset,
    create_splits,
    load_population,
    persist_splits,
    split_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
POPULATION_PATH = (
    ROOT
    / "data"
    / "generated"
    / "synthetic_population.csv.gz"
)


def test_model_dataset_has_one_row_per_borrower():
    population = load_population(POPULATION_PATH)
    dataset = build_model_dataset(population)

    assert len(dataset.features) == 5000
    assert dataset.borrower_ids.nunique() == 5000
    assert len(dataset.target) == 5000


def test_feature_sets_are_complete_and_leakage_free():
    population = load_population(POPULATION_PATH)
    dataset = build_model_dataset(population)

    assert set(BENCHMARK_FEATURES).issubset(
        dataset.features.columns
    )

    assert set(AI_FEATURES).issubset(
        dataset.features.columns
    )

    assert not LEAKAGE_FIELDS.intersection(
        dataset.features.columns
    )


def test_splits_are_disjoint_and_complete():
    population = load_population(POPULATION_PATH)
    dataset = build_model_dataset(population)
    splits = create_splits(dataset)

    train = set(splits.train_ids)
    validation = set(splits.validation_ids)
    test = set(splits.test_ids)

    assert not train.intersection(validation)
    assert not train.intersection(test)
    assert not validation.intersection(test)

    assert len(train | validation | test) == 5000

    assert len(train) == 3000
    assert len(validation) == 1000
    assert len(test) == 1000


def test_default_rates_are_comparable_across_splits():
    population = load_population(POPULATION_PATH)
    dataset = build_model_dataset(population)
    splits = create_splits(dataset)
    split_data = split_dataset(dataset, splits)

    rates = {
        name: y.mean()
        for name, (_, y) in split_data.items()
    }

    assert max(rates.values()) - min(rates.values()) < 0.01


def test_anchor_cases_are_not_in_synthetic_population():
    population = load_population(POPULATION_PATH)

    anchor_ids = {
        "IND-047",
        "MAN-018",
        "HEA-006",
        "RET-034",
        "CON-012",
        "LOG-021",
        "AGR-003",
        "TEC-008",
        "ENE-005",
        "HOS-011",
        "FAIR-001",
        "FAIR-002",
    }

    assert not anchor_ids.intersection(
        set(population["borrower_id"])
    )


def test_splits_can_be_persisted(tmp_path):
    population = load_population(POPULATION_PATH)
    dataset = build_model_dataset(population)
    splits = create_splits(dataset)

    output = tmp_path / "splits.json"

    persist_splits(splits, output)

    assert output.exists()
    assert output.stat().st_size > 0