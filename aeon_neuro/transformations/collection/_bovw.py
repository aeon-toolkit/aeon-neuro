"""Bag of Visual Words transformer for collections of time series."""

from __future__ import annotations

__all__ = ["BoVWTransformer"]


import numpy as np
from aeon.transformations.collection import BaseCollectionTransformer
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.cluster import KMeans
from sklearn.utils.random import sample_without_replacement


class BoVWTransformer(BaseCollectionTransformer):
    """Represent each case as a histogram of codewords from a learned dictionary.

    Each case is split into local windows with a sliding window. Each window is
    z-normalised and, optionally, reduced to the approximation coefficients of a
    single-level discrete wavelet transform (DWT). A codebook is learned by
    k-means clustering of the windows seen in ``fit``, and each case is
    represented as a histogram of how often each codeword occurs [1]_.

    As in [1]_, each codeword describes a single channel. Input of shape
    ``(n_cases, 1, n_timepoints)`` gives output of shape ``(n_cases, n_words)``.
    Joining channels into a single window would change the distance used to
    learn the codebook. For multichannel EEG, fit a separate clone per channel
    and concatenate the histograms.

    Parameters
    ----------
    n_words : int, default=1000
        Number of codewords in the dictionary (k-means clusters). Cannot
        exceed the number of training windows after sampling.
    window_size : int, default=128
        Length of each local window.
    stride : int, default=1
        Step between consecutive windows.
    descriptor : {"dwt", "raw"}, default="dwt"
        Descriptor computed from each z-normalised window. ``"dwt"`` keeps the
        approximation coefficients of a single-level DWT and requires
        PyWavelets. ``"raw"`` uses the z-normalised window values.
    wavelet : str, default="db3"
        Wavelet used when ``descriptor="dwt"``. Any wavelet name accepted by
        ``pywt.dwt``.
    normalise : bool, default=True
        If True, divide each histogram by its number of windows so it sums to
        one.
    random_state : int or None, default=None
        Seed for window sampling and k-means clustering.
    max_windows : int or None, default=20000
        Maximum number of windows for learning the codebook. If more windows
        are available, sample uniformly without replacement across all cases
        before extracting descriptors. Set to None to fit on all windows.
        ``transform`` always counts every window.

    Attributes
    ----------
    kmeans_ : sklearn.cluster.KMeans
        Fitted k-means model whose cluster centres are the codewords.

    Raises
    ------
    ValueError
        If a window or codebook parameter is invalid, the series is too short
        for one window, or fewer than ``n_words`` windows are available for fit.
    ImportError
        If ``descriptor="dwt"`` and PyWavelets is not installed.

    References
    ----------
    .. [1] Wang, J., Liu, P., She, M. F. H., Nahavandi, S., and Kouzani, A.
       (2013). Bag-of-words representation for biomedical time series
       classification. Biomedical Signal Processing and Control, 8(6),
       634-644. https://doi.org/10.1016/j.bspc.2013.06.004

    Examples
    --------
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> from aeon_neuro.transformations.collection import BoVWTransformer
    >>> X, _ = make_example_3d_numpy(
    ...     n_cases=5, n_channels=1, n_timepoints=50, random_state=0
    ... )
    >>> bovw = BoVWTransformer(
    ...     n_words=4, window_size=8, descriptor="raw", random_state=0
    ... )
    >>> bovw.fit_transform(X).shape
    (5, 4)

    Broadcast the transformer across channels using aeon's ``clone`` method.
    Keep the fitted transformers to encode new cases with the same codebooks.

    >>> import numpy as np
    >>> X, _ = make_example_3d_numpy(n_cases=5, n_channels=2, n_timepoints=50,
    ...                              random_state=0)
    >>> models = [bovw.clone().fit(X[:, c]) for c in range(X.shape[1])]
    >>> np.hstack([model.transform(X[:, c]) for c, model in enumerate(models)]).shape
    (5, 8)
    """

    _tags = {
        "X_inner_type": "numpy3D",
        "capability:multivariate": False,
        "capability:unequal_length": False,
        "fit_is_empty": False,
        "output_data_type": "Tabular",
    }

    def __init__(
        self,
        n_words=1000,
        window_size=128,
        stride=1,
        descriptor="dwt",
        wavelet="db3",
        normalise=True,
        random_state=None,
        max_windows=20000,
    ):
        self.n_words = n_words
        self.window_size = window_size
        self.stride = stride
        self.descriptor = descriptor
        self.wavelet = wavelet
        self.normalise = normalise
        self.random_state = random_state
        self.max_windows = max_windows
        super().__init__()

    def _fit(self, X, y=None):
        """Extract windows from X and learn the codebook."""
        self._validate_params()
        if self.window_size > X.shape[2]:
            raise ValueError(
                f"window_size ({self.window_size}) must not be longer than the "
                f"series length ({X.shape[2]})."
            )
        per_case = (X.shape[2] - self.window_size) // self.stride + 1
        total = X.shape[0] * per_case
        n_fit = total if self.max_windows is None else min(total, self.max_windows)
        if n_fit < self.n_words:
            raise ValueError(
                f"n_words ({self.n_words}) exceeds the {n_fit} training windows "
                f"available with max_windows={self.max_windows}."
            )

        if n_fit < total:
            # Sample positions before allocating windows or computing descriptors.
            indices = sample_without_replacement(
                total, n_fit, random_state=self.random_state
            )
            cases, offsets = np.divmod(indices, per_case)
            starts = offsets * self.stride
            windows = X[
                cases[:, None], 0, starts[:, None] + np.arange(self.window_size)
            ]
        else:
            windows = self._windows(X).reshape(total, self.window_size)
        self.kmeans_ = KMeans(
            n_clusters=self.n_words, n_init="auto", random_state=self.random_state
        ).fit(self._descriptors(windows))
        return self

    def _transform(self, X, y=None):
        """Return the codeword histogram of each case, shape (n_cases, n_words)."""
        hist = np.empty((X.shape[0], self.n_words), dtype=np.float64)
        # Compute descriptors for one case at a time to limit peak memory.
        for i, windows in enumerate(self._windows(X)):
            features = self._descriptors(windows)
            codes = self.kmeans_.predict(
                features.astype(self.kmeans_.cluster_centers_.dtype, copy=False)
            )
            hist[i] = np.bincount(codes, minlength=self.n_words)
        if self.normalise:
            hist /= hist.sum(axis=1, keepdims=True)
        return hist

    def _windows(self, X):
        """Return a view of all strided windows, grouped by case."""
        return sliding_window_view(X[:, 0], self.window_size, axis=-1)[
            :, :: self.stride
        ]

    def _descriptors(self, windows):
        """Z-normalise the windows and optionally reduce them with the DWT."""
        mean = windows.mean(axis=-1, keepdims=True)
        std = windows.std(axis=-1, keepdims=True)
        z_norm = (windows - mean) / np.maximum(std, 1e-8)

        if self.descriptor == "dwt":
            try:
                import pywt
            except ImportError as exc:
                raise ImportError(
                    "descriptor='dwt' requires the optional dependency "
                    "'PyWavelets'. Install it with: pip install PyWavelets, "
                    "or use descriptor='raw'."
                ) from exc
            features, _ = pywt.dwt(z_norm, self.wavelet, axis=-1)
            return features
        return z_norm

    def _validate_params(self):
        """Check that the parameters are valid."""
        for name in ("n_words", "window_size", "stride", "max_windows"):
            value = getattr(self, name)
            if name == "max_windows" and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value <= 0
            ):
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if self.descriptor not in ("dwt", "raw"):
            raise ValueError(
                f"descriptor must be 'dwt' or 'raw', got {self.descriptor!r}."
            )

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for estimator checks."""
        return [
            {"n_words": 3, "window_size": 4, "descriptor": "raw", "random_state": 0},
            {
                "n_words": 2,
                "window_size": 3,
                "stride": 2,
                "descriptor": "raw",
                "normalise": False,
                "random_state": 1,
            },
        ]
