import numpy as np

from robustness import add_noise


def create_sample_wafer():
    return np.array([
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 1, 2, 1, 1],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0]
    ])


def test_zero_noise():
    wafer = create_sample_wafer()
    rng = np.random.default_rng(42)

    noisy = add_noise(wafer, 0, rng)

    assert np.array_equal(wafer, noisy)


def test_noise_shape():
    wafer = create_sample_wafer()
    rng = np.random.default_rng(42)

    noisy = add_noise(wafer, 0.15, rng)

    assert noisy.shape == wafer.shape


def test_noise_background():
    wafer = create_sample_wafer()
    rng = np.random.default_rng(42)

    noisy = add_noise(wafer, 0.15, rng)

    assert np.array_equal(wafer == 0, noisy == 0)


def test_noise_changes():
    wafer = create_sample_wafer()
    rng = np.random.default_rng(42)

    noisy = add_noise(wafer, 0.15, rng)

    expected = int(np.count_nonzero(wafer) * 0.15)
    actual = np.count_nonzero(wafer != noisy)

    assert actual == expected


def test_original_unchanged():
    wafer = create_sample_wafer()
    original = wafer.copy()
    rng = np.random.default_rng(42)

    add_noise(wafer, 0.15, rng)

    assert np.array_equal(wafer, original)


def test_noise_reproducibility():
    wafer = create_sample_wafer()

    noisy1 = add_noise(
        wafer, 0.15, np.random.default_rng(42)
    )

    noisy2 = add_noise(
        wafer, 0.15, np.random.default_rng(42)
    )

    assert np.array_equal(noisy1, noisy2)