from crp.synthetic_population import PopulationConfig, generate_population
from crp.validation import validate_quarterly_observations

def test_population_generation_and_validation():
    df = generate_population(PopulationConfig(n_borrowers=200, seed=42, target_default_rate=.10))
    assert df["borrower_id"].nunique() == 200
    assert len(df) >= 600
    rate = df.drop_duplicates("borrower_id")["default_12m"].mean()
    assert .07 <= rate <= .13
    validation = validate_quarterly_observations(df)
    assert (validation["result"] == "PASS").all(), validation.to_dict("records")
