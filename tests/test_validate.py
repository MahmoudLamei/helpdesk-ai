"""Tests for the raw data schema."""

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from helpdesk.data.validate import MIN_ROWS, N_CATEGORIES, N_INTENTS, SCHEMA


@pytest.fixture
def good_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "instruction": ["help me with my order"] * MIN_ROWS,
            "category": [f"CATEGORY_{i % N_CATEGORIES}" for i in range(MIN_ROWS)],
            "intent": [f"intent_{i % N_INTENTS}" for i in range(MIN_ROWS)],
        }
    )


def test_good_data_passes(good_df):
    SCHEMA.validate(good_df, lazy=True)


def test_empty_message_fails(good_df):
    good_df.loc[0, "instruction"] = ""
    with pytest.raises(SchemaErrors, match="str_length"):
        SCHEMA.validate(good_df, lazy=True)


def test_missing_message_fails(good_df):
    good_df.loc[0, "instruction"] = None
    with pytest.raises(SchemaErrors, match="not_nullable"):
        SCHEMA.validate(good_df, lazy=True)


def test_misspelled_category_fails(good_df):
    good_df.loc[0, "category"] = "CATEGRY_0"
    with pytest.raises(SchemaErrors, match="wrong category count"):
        SCHEMA.validate(good_df, lazy=True)


def test_misspelled_intent_fails(good_df):
    good_df.loc[0, "intent"] = "intnt_0"
    with pytest.raises(SchemaErrors, match="wrong intent count"):
        SCHEMA.validate(good_df, lazy=True)


def test_too_few_rows_fails(good_df):
    with pytest.raises(SchemaErrors, match="too few rows"):
        SCHEMA.validate(good_df.head(1000), lazy=True)
