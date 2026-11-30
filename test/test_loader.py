import numpy as np
import pandas as pd

from loader import clean_label, filter_dataset


def test_clean_label():
    label = np.array([["Center"]])
    assert clean_label(label) == "Center"


def test_empty_label():
    label = np.array([])
    assert clean_label(label) is None


def test_filter_dataset():
    df = pd.DataFrame({
        "failureType": [
            np.array([["Center"]]),
            np.array([["Edge-Ring"]]),
            np.array([["Scratch"]]),
            np.array([["Donut"]]),
            np.array([["Random"]]),
            np.array([["none"]]),
            np.array([])
        ]
    })

    result = filter_dataset(df)

    assert len(result) == 4
    assert set(result["clean_label"]) == {
        "Center", "Edge-Ring", "Scratch", "Donut"
    }

    # Check that the original DataFrame is unchanged
    assert "clean_label" not in df.columns