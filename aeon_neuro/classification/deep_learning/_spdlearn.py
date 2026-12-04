"""aeon compatible adaptor for SPD Learn models."""

from __future__ import annotations

__maintainer__ = ["emaanbaluj"]
__all__ = ["SPDLearnClassifier", "SUPPORTED_SPD_MODELS"]

import inspect

from aeon_neuro.classification.deep_learning._braindecode import (
    _BaseBraindecodeClassifier,
)

# SPD Learn models tested with SPDLearnClassifier: each builds, fits and
# predicts one label per case with its default settings on (n_cases, n_channels,
# n_timepoints) data. TensorCSPNet is left out: it needs filter-bank input.
SUPPORTED_SPD_MODELS = (
    "SPDNet",
    "EEGSPDNet",
    "TSMNet",
    "PhaseSPDNet",
    "Green",
    "MAtt",
)

# Constructor arguments set by the adaptor, not through ``model_params``.
_RESERVED_PARAMS = ("n_chans", "n_outputs", "sfreq")


class SPDLearnClassifier(_BaseBraindecodeClassifier):
    """aeon classifier for any SPD Learn model.

    SPD Learn [1]_ provides Riemannian neural networks, which work on symmetric
    positive definite (SPD) matrices such as covariance matrices. This adaptor
    builds the SPD Learn model named by ``model`` for the shape of the training
    data and trains it with a standard cross-entropy loop. It expects
    equal-length collections of shape (n_cases, n_channels, n_timepoints), and
    the network is built for the number of channels seen in ``fit``.

    SPD Learn's models use braindecode's conventions (``n_chans``,
    ``n_outputs``), so the training loop, prediction and pickling are those of
    the braindecode adaptor. Subclasses such as ``TSMNetClassifier`` override
    ``_build_network`` to add to a model.

    ``SUPPORTED_SPD_MODELS`` lists the SPD Learn models tested with this adaptor:

    - ``"SPDNet"``: BiMap, ReEig and LogEig layers on the covariance matrix
      (Huang and Van Gool, 2017).
    - ``"EEGSPDNet"``: SPDNet for EEG, with learnt temporal filters.
    - ``"TSMNet"``: convolutions, covariance, SPDNet and SPD batch norm (Kobler
      et al., 2022). This is the single-domain version; ``TSMNetClassifier``
      adds the domain-specific batch norm and adaptation of the paper.
    - ``"PhaseSPDNet"``: SPDNet on phase-delayed signals.
    - ``"Green"``: Gabor filters with Riemannian layers (Paillard et al., 2024).
    - ``"MAtt"``: manifold attention network (Pan et al., 2022).

    Full references are in the SPD Learn documentation for each model.

    Parameters
    ----------
    model : str or type, default="SPDNet"
        Name of a class in ``spd_learn.models``, or an SPD Learn model class.
    model_params : dict or None, default=None
        Extra keyword arguments for the model constructor. ``n_chans``,
        ``n_outputs`` and ``sfreq`` are set by the adaptor, so they cannot be
        given here.
    sfreq : float or None, default=None
        Sampling frequency of the data in Hz, passed to models that accept it
        (e.g. ``Green``). Aligned ``info`` can also supply it.
    batch_size : int, default=64
        Mini-batch size used for training and inference.
    n_epochs : int, default=200
        Number of training epochs.
    lr : float, default=1e-3
        Learning rate.
    optimizer : {"adam", "adamw", "sgd"}, default="adam"
        Optimiser used for training.
    weight_decay : float, default=0.0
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
        The trained SPD Learn network.
    history_ : list of float
        Mean training loss for each epoch.

    References
    ----------
    .. [1] Aristimunha, B., Ju, C., Collas, A., Bouchard, F., Mian, A., Thirion,
       B., Chevallier, S., and Kobler, R. (2026). SPD Learn: A geometric deep
       learning Python library for neural decoding through trivialization.
       arXiv:2602.22895.

    Examples
    --------
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> from aeon_neuro.classification.deep_learning import SPDLearnClassifier
    >>> X, y = make_example_3d_numpy(n_cases=10, n_channels=4, n_timepoints=100,
    ...                              random_state=0)
    >>> clf = SPDLearnClassifier(model="SPDNet", n_epochs=1, random_state=0)
    >>> clf.fit(X, y)
    SPDLearnClassifier(...)
    >>> clf.predict_proba(X).shape
    (10, 2)
    """

    _tags = {
        "python_dependencies": ["spd_learn", "torch"],
    }

    def __init__(
        self,
        model="SPDNet",
        model_params=None,
        sfreq=None,
        batch_size=64,
        n_epochs=200,
        lr=1e-3,
        optimizer="adam",
        weight_decay=0.0,
        device=None,
        verbose=False,
        random_state=None,
    ):
        self.model = model
        self.model_params = model_params
        self.sfreq = sfreq

        super().__init__(
            batch_size=batch_size,
            n_epochs=n_epochs,
            lr=lr,
            optimizer=optimizer,
            weight_decay=weight_decay,
            device=device,
            verbose=verbose,
            random_state=random_state,
        )

    def _resolve_model(self):
        """Return the SPD Learn model class named by ``model``."""
        from torch import nn

        if isinstance(self.model, str):
            import spd_learn.models

            model_class = getattr(spd_learn.models, self.model, None)
            if not (
                inspect.isclass(model_class) and issubclass(model_class, nn.Module)
            ):
                raise ValueError(
                    f"Unknown SPD Learn model {self.model!r}. Use the name of a "
                    f"class in spd_learn.models, e.g. one of {SUPPORTED_SPD_MODELS}."
                )
            return model_class
        if inspect.isclass(self.model) and issubclass(self.model, nn.Module):
            return self.model
        raise ValueError(
            "model must be the name of an SPD Learn model or a torch.nn.Module "
            f"subclass, got {self.model!r}."
        )

    def _build_network(self, n_channels, n_timepoints):
        """Construct the SPD Learn model for data of the given shape."""
        params = self.model_params or {}
        if not isinstance(params, dict):
            raise ValueError(f"model_params must be a dict or None, got {params!r}.")
        reserved = sorted(set(params) & set(_RESERVED_PARAMS))
        if reserved:
            raise ValueError(
                f"model_params cannot set {reserved}. The adaptor sets n_chans to "
                "the number of channels in X, n_outputs to the number of classes "
                "and sfreq from the sfreq argument or info."
            )
        model_class = self._resolve_model()
        accepted = inspect.signature(model_class.__init__).parameters
        kwargs = {"n_chans": n_channels, "n_outputs": self.n_classes_}
        if self.sfreq_ is not None and "sfreq" in accepted:
            kwargs["sfreq"] = self.sfreq_
        return model_class(**kwargs, **params)

    def __getstate__(self):
        """Pickle the network as its weights.

        SPD Learn's ``SPDBatchNormMeanVar`` creates ``running_var`` as a scalar
        but stores it with shape (1, 1) after training, so it is saved as the
        scalar a newly built network expects.
        """
        state = super().__getstate__()
        network = getattr(self, "network_", None)
        if network is not None:
            from spd_learn.modules import SPDBatchNormMeanVar

            weights = state["_network_state"]
            for name, module in network.named_modules():
                if isinstance(module, SPDBatchNormMeanVar):
                    key = f"{name}.running_var" if name else "running_var"
                    weights[key] = weights[key].reshape(())
        return state

    @classmethod
    def _get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests.

        Returns
        -------
        params : list of dict
            Parameters to create small, fast instances of the class.
        """
        small = {"batch_size": 4, "n_epochs": 1, "random_state": 0}
        return [
            {"model": "SPDNet", **small},
            {
                "model": "TSMNet",
                "model_params": {
                    "n_temp_filters": 2,
                    "temp_kernel_length": 5,
                    "n_spatiotemp_filters": 4,
                    "n_bimap_filters": 2,
                },
                **small,
            },
        ]
