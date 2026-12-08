"""Sliding-window band power series of each channel."""

from __future__ import annotations

__all__ = ["BandPowerSeries"]

from numbers import Real

import numpy as np
from aeon.transformations.collection import BaseCollectionTransformer
from scipy.signal import spectrogram

DEFAULT_BANDS = (
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 13.0),
    ("beta", 13.0, 30.0),
    ("gamma", 30.0, 60.0),
)


class BandPowerSeries(BaseCollectionTransformer):
    """Power in each frequency band of each channel, over a sliding window.

    Each channel becomes one time series per band: the power of that channel in
    the band, estimated in a window that slides along the series. With the five
    standard EEG bands (delta, theta, alpha, beta and gamma) a case with
    ``n_channels`` channels becomes ``5 * n_channels`` band power series, one
    value per window position. The output stays a collection of time series, so
    any channel selector or time series classifier can follow it.

    In each window the power spectral density is estimated with a Hann-tapered
    periodogram (``scipy.signal.spectrogram``, mean removed), and the power in a
    band is the density summed over the frequency bins in ``[low, high)`` times
    the bin width.

    The output channels are ordered by band: all channels in the first band,
    then all channels in the second band, and so on. ``channel_names_`` gives
    the name of each output channel.

    Parameters
    ----------
    sfreq : float or None, default=None
        Sampling frequency of the input in Hz. Required: None raises an error in
        ``fit``, so a wrong rate is never assumed.
    window_length : float, default=1.0
        Length of the sliding window in seconds. It sets the frequency
        resolution, ``1 / window_length`` Hz: every band must contain at least
        one frequency bin, so a window shorter than ``1 / (high - low)`` seconds
        for the narrowest band raises an error.
    step : float, default=0.1
        Step between consecutive windows in seconds. The output has
        ``1 + (n_timepoints - window) // step`` timepoints, with ``window`` and
        ``step`` converted to samples (rounded, at least one sample).
    bands : list of (str, float, float) or None, default=None
        Bands as ``(name, low, high)`` in Hz, covering ``[low, high)``. None uses
        delta 0.5-4, theta 4-8, alpha 8-13, beta 13-30 and gamma 30-60 Hz. A band
        that reaches the Nyquist frequency, ``sfreq / 2``, is cut there and
        includes the Nyquist bin; a band starting at or above it raises an error.
    log : bool, default=True
        If True, return the natural logarithm of the band power, floored at the
        smallest positive float64 so a flat channel stays finite.

    Attributes
    ----------
    bands_ : list of (str, float, float)
        The bands used, after cutting at the Nyquist frequency.
    channel_names_ : list of str
        Output channel names, ``"<band>_<input channel index>"``, in output order.

    See Also
    --------
    aeon_neuro.transformations.series.BandPowerSeriesTransformer :
        Relative band power of a single series, averaged over its channels.

    Examples
    --------
    >>> import numpy as np
    >>> from aeon_neuro.transformations.collection.channel_creation import (
    ...     BandPowerSeries,
    ... )
    >>> X = np.random.default_rng(0).standard_normal((4, 3, 512))
    >>> bp = BandPowerSeries(sfreq=128, window_length=1.0, step=0.5)
    >>> bp.fit_transform(X).shape
    (4, 15, 7)
    >>> bp.channel_names_[:4]
    ['delta_0', 'delta_1', 'delta_2', 'theta_0']
    """

    _tags = {
        "X_inner_type": "numpy3D",
        "capability:multivariate": True,
        "output_data_type": "Collection",
        "fit_is_empty": False,
    }

    def __init__(
        self,
        sfreq: float | None = None,
        window_length: float = 1.0,
        step: float = 0.1,
        bands=None,
        log: bool = True,
    ):
        self.sfreq = sfreq
        self.window_length = window_length
        self.step = step
        self.bands = bands
        self.log = log
        super().__init__()

    def _fit(self, X, y=None):
        """Check the parameters against the data and name the output channels."""
        if self.sfreq is None:
            raise ValueError("sfreq is required, the sampling frequency in Hz")
        if not isinstance(self.sfreq, Real) or self.sfreq <= 0:
            raise ValueError(f"sfreq must be a positive number, got {self.sfreq}")
        for name in ("window_length", "step"):
            value = getattr(self, name)
            if not isinstance(value, Real) or value <= 0:
                raise ValueError(f"{name} must be a positive number, got {value}")

        self._window = max(1, int(round(self.window_length * self.sfreq)))
        self._step = max(1, int(round(self.step * self.sfreq)))
        if self._window > X.shape[2]:
            raise ValueError(
                f"window_length of {self.window_length} s is {self._window} samples, "
                f"longer than the series ({X.shape[2]} samples)"
            )

        nyquist = self.sfreq / 2
        freqs = np.fft.rfftfreq(self._window, d=1.0 / self.sfreq)
        bands = DEFAULT_BANDS if self.bands is None else self.bands
        if len(bands) == 0:
            raise ValueError("bands must contain at least one band")

        self.bands_ = []
        self._masks = []
        for band in bands:
            if len(band) != 3:
                raise ValueError(f"each band must be (name, low, high), got {band}")
            name, low, high = band
            if not 0 <= low < high:
                raise ValueError(f"band {name} needs 0 <= low < high, got {band}")
            if low >= nyquist:
                raise ValueError(
                    f"band {name} starts at {low} Hz, at or above the Nyquist "
                    f"frequency {nyquist} Hz"
                )
            if high >= nyquist:
                high = nyquist
                mask = freqs >= low
            else:
                mask = (freqs >= low) & (freqs < high)
            if not mask.any():
                raise ValueError(
                    f"band {name} ({low}-{high} Hz) contains no frequency bin at "
                    f"a resolution of {self.sfreq / self._window:g} Hz; use a "
                    f"longer window_length"
                )
            self.bands_.append((name, float(low), float(high)))
            self._masks.append(mask)

        self.channel_names_ = [
            f"{name}_{c}" for name, _, _ in self.bands_ for c in range(X.shape[1])
        ]
        return self

    def _transform(self, X, y=None):
        """Return the band power series, (n_cases, n_bands * n_channels, n_windows).

        Parameters
        ----------
        X : np.ndarray of shape (n_cases, n_channels, n_timepoints)
            Collection of EEG trials.
        y : None
            Ignored for interface compatibility.

        Returns
        -------
        np.ndarray of shape (n_cases, n_bands * n_channels, n_windows)
        """
        n_cases, n_channels, n_timepoints = X.shape
        n_bands = len(self._masks)
        n_windows = 1 + (n_timepoints - self._window) // self._step
        df = self.sfreq / self._window
        Xt = np.empty((n_cases, n_bands * n_channels, n_windows))
        # One case at a time: the full spectrogram of a long collection would not
        # fit in memory.
        for i in range(n_cases):
            _, _, psd = spectrogram(
                X[i],
                fs=self.sfreq,
                window="hann",
                nperseg=self._window,
                noverlap=self._window - self._step,
                detrend="constant",
                scaling="density",
                mode="psd",
                axis=-1,
            )  # (n_channels, n_freqs, n_windows)
            for b, mask in enumerate(self._masks):
                Xt[i, b * n_channels : (b + 1) * n_channels] = (
                    psd[:, mask].sum(axis=1) * df
                )
        if self.log:
            return np.log(np.maximum(Xt, np.finfo(np.float64).tiny))
        return Xt

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the test parameter set to return.

        Returns
        -------
        params : dict or list of dict
            Parameters to create testing instances of the class.
        """
        return [
            {
                "sfreq": 8.0,
                "window_length": 1.0,
                "step": 0.25,
                "bands": [("low", 1.0, 2.0), ("high", 2.0, 4.0)],
            },
            {
                "sfreq": 8.0,
                "window_length": 0.5,
                "step": 0.25,
                "bands": [("all", 0.0, 4.0)],
                "log": False,
            },
        ]
