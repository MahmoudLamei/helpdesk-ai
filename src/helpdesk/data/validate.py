"""Validate raw tickets: stop the pipeline if the data is not what we expect."""

import json
from pathlib import Path

import pandas as pd
import pandera.pandas as pa

RAW_PATH = Path("data/raw/tickets.parquet")
REPORT_PATH = Path("data/validation/report.json")
N_CATEGORIES = 11
N_INTENTS = 27
MIN_ROWS = 20_000

SCHEMA = pa.DataFrameSchema(
    {
        "instruction": pa.Column(str, pa.Check.str_length(min_value=1), nullable=False),
        "category": pa.Column(
            str, pa.Check(lambda s: s.nunique() == N_CATEGORIES, error="wrong category count")
        ),
        "intent": pa.Column(
            str, pa.Check(lambda s: s.nunique() == N_INTENTS, error="wrong intent count")
        ),
    },
    checks=pa.Check(lambda df: len(df) >= MIN_ROWS, error="too few rows"),
)


def validate(raw_path: Path = RAW_PATH, report_path: Path = REPORT_PATH) -> Path:
    df = pd.read_parquet(raw_path)
    SCHEMA.validate(df, lazy=True)
    report = {"rows": len(df), "intents": df["intent"].nunique()}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Validation passed: {report}")
    return report_path


if __name__ == "__main__":
    validate()
