"""MAtt: manifold attention network, built on SPD Learn."""

from __future__ import annotations

__maintainer__ = ["emaanbaluj"]
__all__ = ["MAttClassifier"]

from aeon_neuro.classification.deep_learning._spdlearn import SPDLearnClassifier


class MAttClassifier(SPDLearnClassifier):
    """Manifold attention network (MAtt) for EEG decoding.

    MAtt [1]_ combines convolutions with self-attention on the manifold of
    symmetric positive definite (SPD) matrices::

        EEG -> spatial conv -> temporal conv -> split into n_patches in time
            -> covariance of each patch -> manifold attention -> ReEig
            -> LogEig -> linear -> class scores

    The convolutions extract features, and the series is cut into
    ``n_patches`` consecutive patches, each summarised by its covariance
    matrix. The attention layer weighs the patches against each other with
    the log-Euclidean distance, so it can follow how the spatial covariance
    changes over a trial, which a single covariance per trial cannot. ReEig
    and LogEig map the result to vectors for the linear layer.

    The network is SPD Learn's ``MAtt`` [2]_. Its spatial convolution has as
    many filters as there are channels; ``n_spatial_filters`` replaces it with
    another number, as the paper's MAMEM-SSVEP-II and BCI-ERN models need.

    The defaults are the paper's settings for BCI Competition IV 2a (22
    channels, 4 classes). The paper's other configurations are:

    ==================  ============  =============
    parameter           MAMEM-SSVEP   BCI-ERN
    ==================  ============  =============
    n_spatial_filters   125           22
    temporal_filters    15            16
    temporal_kernel     36            64
    attention_size      12            8
    n_patches           7             3
    lr                  5e-3          1e-2
    n_epochs            180           130
    batch_size          64            64
    ==================  ============  =============

    The network is built for the number of channels seen in ``fit``, so
    ``predict`` needs data with the same number of channels.

    Parameters
    ----------
    n_spatial_filters : int or None, default=None
        Positive number of spatial convolution filters. If None, use the number
        of channels in ``X``, as in SPD Learn and the paper's BCI IV 2a model.
    temporal_filters : int, default=20
        Number of temporal convolution filters, the size of each patch's
        covariance matrix.
    temporal_kernel : int, default=12
        Length of the temporal convolution kernel, in samples. The convolution
        is padded by ``temporal_kernel // 2`` on each side, as in the paper.
    attention_size : int, default=18
        Size of the SPD matrices after the attention layer, at most
        ``temporal_filters``.
    n_patches : int, default=3
        Number of non-overlapping patches after temporal convolution. SPD Learn
        rounds the patch length down and discards an incomplete final patch.
        Each patch must contain at least two samples for covariance estimation,
        and the number of full patches must equal ``n_patches``.
    batch_size : int, default=128
        Mini-batch size used for training and inference.
    n_epochs : int, default=350
        Number of training epochs.
    lr : float, default=5e-4
        Learning rate.
    optimizer : {"adam", "adamw", "sgd"}, default="adam"
        Optimiser used for training.
    weight_decay : float, default=0.1
        L2 penalty passed to the optimiser.
    device : str or None, default=None
        Torch device string. If None, uses "cuda" when available, otherwise "cpu".
    verbose : bool, default=False
        If True, print epoch losses during training.
    random_state : int or None, default=None
        Random seed.

    Attributes
    ----------
    network_ : torch.nn.Module
        The trained network.
    history_ : list of float
        Mean training loss for each epoch.

    Notes
    -----
    Differences from the paper's code (https://github.com/CECNL/MAtt): the
    bilinear maps are kept orthonormal by SPD Learn's orthogonal
    parametrization and trained with an ordinary torch optimiser, instead of
    a Riemannian optimiser on the Stiefel manifold; and the paper keeps the
    epoch with the lowest loss on a validation split, which this class does
    not do.

    References
    ----------
    .. [1] Pan, Y.-T., Chou, J.-L., and Wei, C.-S. (2022). MAtt: A manifold
       attention network for EEG decoding. Advances in Neural Information
       Processing Systems 35, 31116-31129.
    .. [2] Aristimunha, B., Ju, C., Collas, A., Bouchard, F., Mian, A., Thirion,
       B., Chevallier, S., and Kobler, R. (2026). SPD Learn: A geometric deep
       learning Python library for neural decoding through trivialization.
       arXiv:2602.22895.

    Examples
    --------
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> from aeon_neuro.classification.deep_learning import MAttClassifier
    >>> X, y = make_example_3d_numpy(n_cases=10, n_channels=4, n_timepoints=100,
    ...                              random_state=0)
    >>> clf = MAttClassifier(n_epochs=1, random_state=0)
    >>> clf.fit(X, y)
    MAttClassifier(...)
    >>> clf.predict_proba(X).shape
    (10, 2)
    """

    def __init__(
        self,
        n_spatial_filters=None,
        temporal_filters=20,
        temporal_kernel=12,
        attention_size=18,
        n_patches=3,
        batch_size=128,
        n_epochs=350,
        lr=5e-4,
        optimizer="adam",
        weight_decay=0.1,
        device=None,
        verbose=False,
        random_state=None,
    ):
        self.n_spatial_filters = n_spatial_filters
        self.temporal_filters = temporal_filters
        self.temporal_kernel = temporal_kernel
        self.attention_size = attention_size
        self.n_patches = n_patches

        super().__init__(
            model="MAtt",
            batch_size=batch_size,
            n_epochs=n_epochs,
            lr=lr,
            optimizer=optimizer,
            weight_decay=weight_decay,
            device=device,
            verbose=verbose,
            random_state=random_state,
        )

    def _build_network(self, n_channels, n_timepoints):
        """SPD Learn's MAtt, with ``n_spatial_filters`` spatial filters."""
        from spd_learn.models import MAtt
        from torch import nn

        n_filters = (
            n_channels if self.n_spatial_filters is None else self.n_spatial_filters
        )
        if n_filters <= 0:
            raise ValueError(
                f"n_spatial_filters must be positive or None, got {n_filters}."
            )
        if self.attention_size > self.temporal_filters:
            raise ValueError(
                f"attention_size ({self.attention_size}) must be at most "
                f"temporal_filters ({self.temporal_filters})."
            )
        # series length after the temporal convolution, padded by kernel // 2
        pad = self.temporal_kernel // 2
        length = n_timepoints + 2 * pad - self.temporal_kernel + 1
        if not 1 <= self.n_patches <= length // 2:
            raise ValueError(
                f"n_patches must be positive and allow at least two samples per "
                f"patch for covariance estimation, got {self.n_patches} patches "
                f"for {length} samples after temporal convolution."
            )
        # SPD Learn uses the rounded-down patch length as both width and stride.
        patch_length = length // self.n_patches
        actual_patches = length // patch_length
        if actual_patches != self.n_patches:
            raise ValueError(
                f"With {length} samples after temporal convolution, SPD Learn "
                f"would produce {actual_patches} patches of length {patch_length} "
                f"instead of n_patches={self.n_patches}."
            )

        network = MAtt(
            n_patches=self.n_patches,
            n_chans=n_channels,
            n_outputs=self.n_classes_,
            temporal_out_channels=self.temporal_filters,
            temporal_kernel_size=self.temporal_kernel,
            temporal_padding=pad,
            attention_in_features=self.temporal_filters,
            attention_out_features=self.attention_size,
        )
        if n_filters != n_channels:
            network.spatial_filter = nn.Conv2d(1, n_filters, (n_channels, 1))
            network.spatial_batch_norm = nn.BatchNorm2d(n_filters)
            network.temporal_feature_extractor = nn.Conv2d(
                n_filters,
                self.temporal_filters,
                (1, self.temporal_kernel),
                padding=(0, pad),
            )
        return network

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests.

        Returns
        -------
        params : dict
            Parameters to create a small, fast instance of the class.
        """
        return {
            "temporal_filters": 4,
            "temporal_kernel": 4,
            "attention_size": 3,
            "n_patches": 2,
            "batch_size": 4,
            "n_epochs": 1,
            "random_state": 0,
        }
