from pathlib import Path
from crp.data_loader import load_canonical_data

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "canonical" / "CRP_Canonical_Data_Contract_v1_0.xlsx"

def test_canonical_counts():
    data = load_canonical_data(PATH)
    assert len(data.borrower_master) == 12
    assert len(data.quarterly_observations) == 60
    assert len(data.scenario_records) == 60
    assert len(data.model_expectations) == 12
