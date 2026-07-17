from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import pandas as pd

@dataclass(frozen=True)
class CanonicalData:
    borrower_master: pd.DataFrame
    quarterly_observations: pd.DataFrame
    model_expectations: pd.DataFrame
    scenario_records: pd.DataFrame
    data_dictionary: pd.DataFrame
    validation_rules: pd.DataFrame
    regression_matrix: pd.DataFrame

def _read_sheet(path: Path, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name, header=3)
    return df.dropna(how="all").reset_index(drop=True)

def load_canonical_data(path: str | Path) -> CanonicalData:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Canonical workbook not found: {path}")
    return CanonicalData(
        borrower_master=_read_sheet(path, "Borrower_Master"),
        quarterly_observations=_read_sheet(path, "Quarterly_Observations"),
        model_expectations=_read_sheet(path, "Model_Expectations"),
        scenario_records=_read_sheet(path, "Scenario_Records"),
        data_dictionary=_read_sheet(path, "Data_Dictionary"),
        validation_rules=_read_sheet(path, "Validation_Rules"),
        regression_matrix=_read_sheet(path, "Regression_Matrix"),
    )
