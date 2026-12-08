"""Tests for the BandPowerSeries transformer."""

import numpy as np
import pytest
from scipy.signal import get_window

from aeon_neuro.transformations.collection.channel_creation import BandPowerSeries


def _make_data(n_cases=3, n_channels=2, n_timepoints=512):
    rng = np.random.default_rng(0)
    return rng.standard_normal((n_cases, n_channels, n_timepoints))


def test_shape_and_channel_order():
    """Output is (n_cases, 5 * n_channels, n_windows), ordered by band."""
    X = _make_data(n_channels=3)
    bp = BandPowerSeries(sfreq=128, window_length=1.0, step=0.25)
    Xt = bp.fit_transform(X)

    assert Xt.shape == (3, 15, 1 + (512 - 128) // 32)
    assert [b[0] for b in bp.bands_] == ["delta", "theta", "alpha", "beta", "gamma"]
    assert bp.channel_names_[:4] == ["delta_0", "delta_1", "delta_2", "theta_0"]
    assert bp.channel_names_[-1] == "gamma_2"


def test_matches_direct_periodogram():
    """Each value is the Hann periodogram summed over the band's bins."""
    sfreq, win, step = 100.0, 100, 20
    X = _make_data(n_cases=2, n_channels=2, n_timepoints=300)
    bands = [("a", 4.0, 8.0), ("b", 8.0, 13.0)]
    Xt = BandPowerSeries(
        sfreq=sfreq, window_length=1.0, step=0.2, bands=bands, log=False
    ).fit_transform(X)

    w = get_window("hann", win)
    freqs = np.fft.rfftfreq(win, 1 / sfreq)
    i, c, t = 1, 1, 3
    seg = X[i, c, t * step : t * step + win]
    seg = (seg - seg.mean()) * w
    psd = np.abs(np.fft.rfft(seg)) ** 2 / (sfreq * (w**2).sum())
    psd[1:-1] *= 2  # one-sided; the last bin is Nyquist for an even window
    for b, (_, lo, hi) in enumerate(bands):
        mask = (freqs >= lo) & (freqs < hi)
        expected = psd[mask].sum() * sfreq / win
        np.testing.assert_allclose(Xt[i, b * 2 + c, t], expected, rtol=1e-10)


def test_sine_power_lands_in_its_band():
    """A 10 Hz sine has nearly all its power in alpha, about A^2 / 2 in total."""
    sfreq = 256.0
    t = np.arange(4 * int(sfreq)) / sfreq
    X = (2.0 * np.sin(2 * np.pi * 10 * t))[None, None, :]
    bp = BandPowerSeries(sfreq=sfreq, window_length=1.0, step=0.5, log=False)
    Xt = bp.fit_transform(X)[0, :, :]

    alpha = Xt[2]
    assert np.all(alpha > 0.99 * Xt.sum(axis=0))
    np.testing.assert_allclose(alpha, 2.0, rtol=0.01)


def test_log_is_log_of_power():
    """log=True is the natural log of log=False."""
    X = _make_data()
    raw = BandPowerSeries(sfreq=128, log=False).fit_transform(X)
    logged = BandPowerSeries(sfreq=128).fit_transform(X)
    np.testing.assert_allclose(logged, np.log(raw))


def test_flat_channel_is_finite():
    """A constant channel gives finite log power."""
    X = _make_data()
    X[:, 0] = 3.0
    assert np.all(np.isfinite(BandPowerSeries(sfreq=128).fit_transform(X)))


def test_bands_cut_at_nyquist():
    """At 100 Hz gamma is cut to 30-50 Hz and includes the Nyquist bin."""
    X = _make_data(n_timepoints=300)
    bp = BandPowerSeries(sfreq=100).fit(X)
    assert bp.bands_[-1] == ("gamma", 30.0, 50.0)
    assert bp._masks[-1][-1]


def test_one_window_when_window_equals_series():
    """A window as long as the series gives one timepoint."""
    X = _make_data(n_timepoints=128)
    assert BandPowerSeries(sfreq=128).fit_transform(X).shape == (3, 10, 1)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "sfreq is required"),
        ({"sfreq": -1}, "sfreq must be"),
        ({"sfreq": 128, "step": 0}, "step must be"),
        ({"sfreq": 128, "window_length": 10.0}, "longer than the series"),
        ({"sfreq": 128, "bands": [("x", 70.0, 80.0)]}, "Nyquist"),
        ({"sfreq": 128, "bands": [("x", 8.0, 4.0)]}, "low < high"),
        ({"sfreq": 128, "bands": []}, "at least one band"),
        ({"sfreq": 128, "window_length": 0.1}, "no frequency bin"),
    ],
)
def test_errors(kwargs, match):
    """Bad parameters raise a ValueError naming the problem."""
    with pytest.raises(ValueError, match=match):
        BandPowerSeries(**kwargs).fit(_make_data())


def test_aeon_estimator_checks():
    """BandPowerSeries passes aeon's estimator checks."""
    from aeon.testing.estimator_checking import check_estimator

    check_estimator(BandPowerSeries, raise_exceptions=True)
