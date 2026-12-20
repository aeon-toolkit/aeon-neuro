"""Tests for the BoVWTransformer."""

import sys

import numpy as np
import pytest
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.testing.estimator_checking import check_estimator

from aeon_neuro.transformations.collection import BoVWTransformer


def _data(n_cases=6, n_channels=1, n_timepoints=40):
    X, _ = make_example_3d_numpy(
        n_cases=n_cases,
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        random_state=0,
    )
    return X


def test_bovw_estimator_checks():
    """Test BoVWTransformer passes the aeon estimator checks."""
    check_estimator(BoVWTransformer, raise_exceptions=True)


def test_bovw_output_shape():
    """Test output is (n_cases, n_words) for univariate input."""
    X = _data()
    Xt = BoVWTransformer(
        n_words=5, window_size=8, descriptor="raw", random_state=0
    ).fit_transform(X)

    assert Xt.shape == (6, 5)


def test_bovw_multichannel_raises():
    """The transformer accepts one channel per case."""
    with pytest.raises(ValueError, match="multivariate"):
        BoVWTransformer(n_words=3, window_size=8, descriptor="raw").fit(
            _data(n_channels=2)
        )


def test_bovw_normalised_histograms_sum_to_one():
    """Test normalised histograms sum to one per case."""
    X = _data()
    Xt = BoVWTransformer(
        n_words=5, window_size=8, descriptor="raw", random_state=0
    ).fit_transform(X)

    np.testing.assert_allclose(Xt.sum(axis=1), 1.0)
    assert np.all(Xt >= 0)


@pytest.mark.parametrize("stride", [1, 3])
@pytest.mark.parametrize("max_windows", [None, 10])
def test_bovw_counts_sum_to_n_windows(stride, max_windows):
    """Test unnormalised histograms count every window once."""
    X = _data(n_timepoints=40)
    bovw = BoVWTransformer(
        n_words=5,
        window_size=8,
        stride=stride,
        descriptor="raw",
        normalise=False,
        random_state=0,
        max_windows=max_windows,
    )
    Xt = bovw.fit_transform(X)

    n_windows = len(range(0, 40 - 8 + 1, stride))
    expected = len(X) * n_windows if max_windows is None else max_windows
    assert len(bovw.kmeans_.labels_) == expected
    np.testing.assert_array_equal(Xt.sum(axis=1), n_windows)


def test_bovw_invariant_to_offset_and_scale():
    """Test z-normalised windows ignore per-case offset and scale."""
    X = _data()
    bovw = BoVWTransformer(n_words=5, window_size=8, descriptor="raw", random_state=0)
    bovw.fit(X)

    np.testing.assert_allclose(bovw.transform(X), bovw.transform(2 * X + 9))


@pytest.mark.parametrize(
    "fit_dtype, transform_dtype", [(np.float32, np.float64), (np.float64, np.float32)]
)
def test_bovw_mixed_precision(fit_dtype, transform_dtype):
    """Changing precision between fit and transform preserves codeword counts."""
    X = _data().astype(np.float32)
    bovw = BoVWTransformer(n_words=5, window_size=8, descriptor="raw", random_state=0)
    bovw.fit(X.astype(fit_dtype))
    np.testing.assert_array_equal(
        bovw.transform(X.astype(transform_dtype)), bovw.transform(X.astype(fit_dtype))
    )


def test_bovw_flat_series_is_finite():
    """Test constant windows do not produce NaNs."""
    X = _data()
    X[0] = 5.0
    Xt = BoVWTransformer(
        n_words=3, window_size=8, descriptor="raw", random_state=0
    ).fit_transform(X)

    assert np.all(np.isfinite(Xt))


def test_bovw_random_state_is_reproducible():
    """The same seed reproduces the sample and the fitted codebook."""
    X = _data()
    kwargs = dict(
        n_words=5, window_size=8, descriptor="raw", random_state=1, max_windows=20
    )

    np.testing.assert_array_equal(
        BoVWTransformer(**kwargs).fit(X).kmeans_.cluster_centers_,
        BoVWTransformer(**kwargs).fit(X).kmeans_.cluster_centers_,
    )


def test_bovw_samples_strided_windows_before_extraction(monkeypatch):
    """Capped fit builds only sampled windows, each aligned to the stride."""
    X = _data(n_cases=4, n_timepoints=17)
    bovw = BoVWTransformer(
        n_words=5,
        window_size=6,
        stride=4,
        descriptor="raw",
        max_windows=5,
        random_state=1,
    )

    def fail_if_all_windows(self, X):
        pytest.fail("Capped fit should only extract the sampled windows.")

    monkeypatch.setattr(BoVWTransformer, "_windows", fail_if_all_windows)
    bovw.fit(X)
    # With one centre per sampled window, every centre must match a distinct
    # normalised slice from a case at one of the three valid start positions.
    windows = np.array([case[0, i : i + 6] for case in X for i in (0, 4, 8)])
    windows = (windows - windows.mean(axis=1, keepdims=True)) / windows.std(
        axis=1, keepdims=True
    )
    matches = np.isclose(bovw.kmeans_.cluster_centers_[:, None], windows).all(axis=2)
    np.testing.assert_array_equal(matches.sum(axis=1), 1)
    assert matches.sum(axis=0).max() == 1


def test_bovw_dwt_descriptor():
    """Test the DWT descriptor retains only the approximation coefficients."""
    pytest.importorskip("pywt")
    X = _data(n_timepoints=64)
    bovw = BoVWTransformer(
        n_words=4, window_size=16, descriptor="dwt", wavelet="db3", random_state=0
    )
    Xt = bovw.fit_transform(X)

    assert Xt.shape == (6, 4)
    np.testing.assert_allclose(Xt.sum(axis=1), 1.0)
    # db3 single level: (16 + 5) // 2 = 10 coefficients per channel
    assert bovw.kmeans_.cluster_centers_.shape[1] == 10


def test_bovw_dwt_without_pywavelets_raises(monkeypatch):
    """Test a clear ImportError when PyWavelets is missing."""
    monkeypatch.setitem(sys.modules, "pywt", None)
    with pytest.raises(ImportError, match="PyWavelets"):
        BoVWTransformer(n_words=3, window_size=8, descriptor="dwt").fit(_data())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_words": 0},
        {"n_words": True},
        {"window_size": -1},
        {"window_size": True},
        {"stride": 1.5},
        {"stride": True},
        {"max_windows": True},
        {"max_windows": 0},
        {"max_windows": 1.5},
        {"descriptor": "fft"},
    ],
)
def test_bovw_invalid_params_raise(kwargs):
    """Test invalid parameters raise a ValueError on fit."""
    params = dict(n_words=3, window_size=8, descriptor="raw") | kwargs
    with pytest.raises(ValueError):
        BoVWTransformer(**params).fit(_data())


def test_bovw_window_longer_than_series_raises():
    """Test window_size longer than the series raises a ValueError."""
    with pytest.raises(ValueError, match="window_size"):
        BoVWTransformer(n_words=3, window_size=50, descriptor="raw").fit(
            _data(n_timepoints=40)
        )


@pytest.mark.parametrize("n_cases, max_windows", [(3, None), (5, 6)])
def test_bovw_codebook_size_depends_on_training_windows(n_cases, max_windows):
    """The codebook cannot exceed the available or sampled window count."""
    X = _data(n_cases=n_cases, n_timepoints=15)
    params = dict(
        window_size=8,
        stride=4,
        descriptor="raw",
        random_state=0,
        max_windows=max_windows,
    )
    assert BoVWTransformer(n_words=6, **params).fit_transform(X).shape == (n_cases, 6)
    with pytest.raises(ValueError, match=r"n_words.*7.*6 training windows"):
        BoVWTransformer(n_words=7, **params).fit(X)
