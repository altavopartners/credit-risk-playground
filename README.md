# Credit Risk Playground V2 — Foundation Package

This package implements the first executable build phase:

- canonical data loading;
- versioned feature engineering;
- synthetic background population generation;
- automated data validation;
- reproducible outputs and tests.

## Scope

Synthetic educational environment only. Not for real lending decisions.

## Run locally

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -e ".[dev]"
python generate_population.py
pytest
```

## Main outputs

- `data/generated/anchor_case_features.csv`
- `data/generated/synthetic_population.csv.gz`
- `data/generated/synthetic_population_sample.csv`
- `reports/synthetic_population_validation.csv`
- `reports/generation_summary.json`
- `reports/pytest_output.txt`

## Next phase

Train and validate:

1. constrained logistic benchmark;
2. calibrated gradient-boosting challenger;
3. frozen-case regression controls;
4. fairness and out-of-distribution controls.
