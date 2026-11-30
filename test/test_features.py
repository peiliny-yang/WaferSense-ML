import numpy as np
import pytest

from features import (
    calculate_defect_rate,
    get_defect_coordinates,
    get_wafer_center,
    calculate_mean_defect_distance,
    calculate_wafer_radius,
    calculate_normalized_distance,
    calculate_defect_distance_std,
    calculate_defect_linearity,
    extract_features
)


def create_sample_wafer():
    # Create a sample wafer with one center defect
    return np.array([
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 1, 2, 1, 1],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0]
    ])


def test_defect_rate():
    wafer = create_sample_wafer()
    assert calculate_defect_rate(wafer) == pytest.approx(100 / 13)


def test_defect_coordinates():
    wafer = create_sample_wafer()
    assert np.array_equal(
        get_defect_coordinates(wafer),
        np.array([[2, 2]])
    )


def test_wafer_center():
    wafer = create_sample_wafer()
    assert get_wafer_center(wafer) == (2.0, 2.0)


def test_mean_defect_distance():
    wafer = create_sample_wafer()
    assert calculate_mean_defect_distance(wafer) == 0.0


def test_wafer_radius():
    wafer = create_sample_wafer()
    assert calculate_wafer_radius(wafer) == 2.0


def test_normalized_distance():
    wafer = create_sample_wafer()

    # Move the defect to the edge
    wafer[2, 2] = 1
    wafer[0, 2] = 2

    assert calculate_normalized_distance(wafer) == 1.0


def test_distance_std():
    wafer = create_sample_wafer()

    # Add another defect at the edge
    wafer[0, 2] = 2

    assert calculate_defect_distance_std(wafer) == pytest.approx(0.5)


def test_defect_linearity():
    wafer = create_sample_wafer()

    # Create a straight line of defects
    wafer[2, 1] = 2
    wafer[2, 3] = 2

    assert calculate_defect_linearity(wafer) == pytest.approx(1.0)


def test_extract_features():
    wafer = create_sample_wafer()
    result = extract_features(wafer)

    assert len(result) == 4
    assert result["defect_rate"] == pytest.approx(100 / 13)
    assert result["normalized_distance"] == 0.0
    assert result["standard_deviation"] == 0.0
    assert result["defect_linearity"] == 0.0


def test_empty_wafer():
    wafer = np.zeros((5, 5))

    assert calculate_defect_rate(wafer) == 0.0
    assert calculate_wafer_radius(wafer) == 0.0
    assert calculate_mean_defect_distance(wafer) == 0.0
    assert calculate_normalized_distance(wafer) == 0.0
    assert calculate_defect_distance_std(wafer) == 0.0
    assert calculate_defect_linearity(wafer) == 0.0