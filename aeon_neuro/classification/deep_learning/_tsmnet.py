"""TSMNet with SPD domain-specific batch norm, built on SPD Learn.

The network is SPD Learn's ``TSMNet``. The domain-specific batch norm, the
momentum schedule, the domain-balanced batches and the unsupervised adaptation
follow ``spdnets/batchnorm.py`` and ``experiments/main.py`` of the TSMNet
reference implementation, https://github.com/rkobler/TSMNet (commit
``90293b9``), BSD 3-Clause, Copyright (c) 2022 rkobler, whose license is
reproduced below.
"""

# The original code is distributed under the BSD 3-Clause License, reproduced
# here as its terms require:
#
# BSD 3-Clause License
#
# Copyright (c) 2022, rkobler
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from __future__ import annotations

__maintainer__ = ["emaanbaluj"]
__all__ = ["TSMNetClassifier"]

import copy

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state
from torch import nn

from aeon_neuro.classification.deep_learning._spdlearn import SPDLearnClassifier


class TSMNetClassifier(SPDLearnClassifier):
    """Tangent Space Mapping Network (TSMNet) with SPD domain-specific batch norm.

    TSMNet [1]_ joins a convolutional network to a Riemannian one::

        EEG -> temporal conv -> spatial conv -> covariance -> BiMap -> ReEig
            -> SPD batch norm (per domain) -> LogEig -> linear -> class scores

    The convolutions learn frequency bands and spatial filters. The covariance
    of the filtered signals is an SPD matrix, which BiMap shrinks and ReEig keeps
    positive definite. The batch norm moves each domain's mean to the identity
    and rescales its spread, so all domains are comparable. LogEig maps the
    matrix to a vector that the linear layer classifies.

    The network is SPD Learn's ``TSMNet`` [2]_, with its single batch norm
    replaced by one per domain (SPDDSMBN in [1]_), and the training and
    adaptation of the paper's reference implementation.

    **Domains.** A domain is a group of cases recorded under the same conditions,
    such as one subject or session. The domain of each case is its participant in
    the ``info`` passed to ``fit`` and ``predict``. Without ``info``, or with
    ``domain_adaptation=False``, all cases form one domain.

    **Unsupervised domain adaptation.** With ``domain_adaptation=True``, each
    domain with at least ``min_adapt_cases`` cases in a single ``predict`` call
    gets batch norm statistics fitted to those cases,
    as in the reference evaluation. No labels are needed, so a new subject can be
    classified without calibration data. Predictions therefore depend on which of
    a domain's cases are predicted together: predict all of a new subject's cases
    in one call. A domain with fewer cases uses its statistics from ``fit``, or,
    if it was not in ``fit``, the average over the training domains.

    **Scale.** ReEig's ``reeig_threshold`` is absolute, and the reference
    implementation uses data in microvolts. In volts, almost all of the signal
    falls below the threshold, so ``fit`` warns when the data looks like volts.

    Parameters
    ----------
    n_temp_filters : int, default=4
        Number of temporal convolution filters.
    temp_kernel_length : int, default=25
        Length of the temporal convolution kernel, in samples. Series must be
        longer than half of it.
    n_spatiotemp_filters : int, default=40
        Number of spatial filters, the size of the covariance matrices.
    n_bimap_filters : int, default=20
        Size of the matrices after BiMap, at most ``n_spatiotemp_filters``.
    reeig_threshold : float, default=1e-4
        Smallest eigenvalue allowed after BiMap.
    eta : float, default=0.2
        Final momentum of the batch norm's running statistics. The momentum
        starts at 1 and falls to ``eta`` over all but the last 10 epochs, as in
        the reference ``TSMNet+SPDDSMBN`` configuration.
    domain_adaptation : bool, default=True
        If True, each case's participant in ``info`` is its domain. If False, all
        cases form one domain and predictions use only the statistics from fit.
    min_adapt_cases : int, default=10
        Smallest number of cases of a domain in one ``predict`` call for which
        batch norm statistics are fitted to them. Must be at least two to
        estimate dispersion.
    domains_per_batch : int, default=5
        Number of domains in each training batch. Each batch takes
        ``batch_size // domains_per_batch`` cases from each of its domains.
    validation_size : float or None, default=None
        If a float, this fraction of the training cases, stratified by class and
        domain, is held out, and the network is restored to the epoch with the
        lowest validation loss. The reference uses 0.2. If None, all cases are
        used for training and the last epoch is kept.
    batch_size : int, default=50
        Number of cases in each training batch.
    n_epochs : int, default=50
        Number of training epochs.
    lr : float, default=1e-3
        Learning rate.
    optimizer : {"adam", "adamw", "sgd"}, default="adam"
        Optimiser used for training.
    weight_decay : float, default=1e-4
        L2 penalty for all parameters except the BiMap weight.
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
    domains_ : list
        The training domains, in the order of the batch norm's statistics.
    history_ : list of float
        Mean training loss of each epoch.
    validation_history_ : list of float
        Validation loss of each epoch. Empty when ``validation_size`` is None.

    Notes
    -----
    Differences from the reference implementation: SPD Learn trains BiMap
    through an orthogonal parametrization with an ordinary torch optimiser, and
    normalises each training batch with its own statistics rather than the
    running ones; training batches are balanced across domains but not
    stratified by class.

    References
    ----------
    .. [1] Kobler, R. J., Hirayama, J., Zhao, Q., and Kawanabe, M. (2022). SPD
       domain-specific batch normalization to crack interpretable unsupervised
       domain adaptation in EEG. Advances in Neural Information Processing
       Systems 35, 6219-6235.
    .. [2] Aristimunha, B., Ju, C., Collas, A., Bouchard, F., Mian, A., Thirion,
       B., Chevallier, S., and Kobler, R. (2026). SPD Learn: A geometric deep
       learning Python library for neural decoding through trivialization.
       arXiv:2602.22895.

    Examples
    --------
    >>> from aeon.testing.data_generation import make_example_3d_numpy
    >>> from aeon_neuro.classification.deep_learning import TSMNetClassifier
    >>> X, y = make_example_3d_numpy(n_cases=10, n_channels=4, n_timepoints=100,
    ...                              random_state=0)
    >>> clf = TSMNetClassifier(n_spatiotemp_filters=8, n_bimap_filters=4,
    ...                        n_epochs=1, random_state=0)
    >>> clf.fit(X, y)
    TSMNetClassifier(...)
    >>> clf.predict_proba(X).shape
    (10, 2)
    """

    def __init__(
        self,
        n_temp_filters=4,
        temp_kernel_length=25,
        n_spatiotemp_filters=40,
        n_bimap_filters=20,
        reeig_threshold=1e-4,
        eta=0.2,
        domain_adaptation=True,
        min_adapt_cases=10,
        domains_per_batch=5,
        validation_size=None,
        batch_size=50,
        n_epochs=50,
        lr=1e-3,
        optimizer="adam",
        weight_decay=1e-4,
        device=None,
        verbose=False,
        random_state=None,
    ):
        self.n_temp_filters = n_temp_filters
        self.temp_kernel_length = temp_kernel_length
        self.n_spatiotemp_filters = n_spatiotemp_filters
        self.n_bimap_filters = n_bimap_filters
        self.reeig_threshold = reeig_threshold
        self.eta = eta
        self.domain_adaptation = domain_adaptation
        self.min_adapt_cases = min_adapt_cases
        self.domains_per_batch = domains_per_batch
        self.validation_size = validation_size

        super().__init__(
            model="TSMNet",
            batch_size=batch_size,
            n_epochs=n_epochs,
            lr=lr,
            optimizer=optimizer,
            weight_decay=weight_decay,
            device=device,
            verbose=verbose,
            random_state=random_state,
        )

    def _fit(self, X, y):
        """Build the network and train it."""
        self._check_data(X)
        self.n_timepoints_ = X.shape[2]

        # d holds each case's domain, as an index into domains_
        case_domains = self._domains_of(getattr(self, "subject_ids_", None), len(X))
        self.domains_ = list(dict.fromkeys(case_domains))
        index = {domain: k for k, domain in enumerate(self.domains_)}
        d = np.array([index[c] for c in case_domains])
        y = np.array([self._class_dictionary[label] for label in y])
        X = self._pad(X)

        rng = check_random_state(self.random_state)
        torch.manual_seed(rng.randint(np.iinfo(np.int32).max))

        train, valid = np.arange(len(X)), np.array([], dtype=int)
        if self.validation_size is not None:
            train, valid = train_test_split(
                train,
                test_size=self.validation_size,
                stratify=y * len(self.domains_) + d,
                random_state=rng,
            )

        self.device_ = self._resolve_device()
        self.network_ = self._build_network(X.shape[1], X.shape[2]).to(self.device_)
        # as in the reference configuration, BiMap's weight has no weight decay
        bimap = list(self.network_.spdnet.parameters())
        others = [
            p for p in self.network_.parameters() if all(p is not b for b in bimap)
        ]
        self.optimizer_ = self._build_optimizer(
            [{"params": others}, {"params": bimap, "weight_decay": 0.0}]
        )
        loss_function = torch.nn.CrossEntropyLoss()

        self.history_, self.validation_history_ = [], []
        best_loss, best_state = np.inf, None
        for epoch in range(self.n_epochs):
            self.network_.train()
            self.network_.spdbnorm.set_momentum(self._momentum(epoch))
            total = 0.0
            for batch in self._batches(train, d, rng):
                self.optimizer_.zero_grad()
                scores = _forward(
                    self.network_,
                    torch.from_numpy(X[batch]).to(self.device_),
                    torch.from_numpy(d[batch]),
                )
                loss = loss_function(
                    scores, torch.from_numpy(y[batch]).to(self.device_)
                )
                loss.backward()
                self.optimizer_.step()
                total += loss.item() * len(batch)
            self.history_.append(total / len(train))

            if len(valid):
                probs = self._predict_proba_domains(X[valid], d[valid])
                loss = -np.log(probs[np.arange(len(valid)), y[valid]] + 1e-12).mean()
                self.validation_history_.append(loss)
                if loss < best_loss:
                    best_loss = loss
                    best_state = copy.deepcopy(self.network_.state_dict())
            if self.verbose:
                print(f"Epoch {epoch + 1}: loss {self.history_[-1]:.4f}")  # noqa: T201

        if best_state is not None:
            self.network_.load_state_dict(best_state)
        self.network_.eval()
        return self

    def _predict_proba(self, X):
        """Predict class probabilities, adapting the batch norm to each domain."""
        if X.shape[2] != self.n_timepoints_:
            raise ValueError(
                f"TSMNetClassifier was fitted on series of length "
                f"{self.n_timepoints_}, got {X.shape[2]}."
            )
        info = getattr(self, "_prediction_info", None)
        case_domains = self._domains_of(
            info.participant_ids if info is not None else None, len(X)
        )
        # training domains keep their index; unseen ones get -1, -2, ...
        index = {domain: k for k, domain in enumerate(self.domains_)}
        for domain in case_domains:
            index.setdefault(domain, len(self.domains_) - len(index) - 1)
        d = np.array([index[c] for c in case_domains])
        return self._predict_proba_domains(self._pad(X), d)

    def _predict_proba_domains(self, X, d):
        """Class probabilities of X, where ``d`` holds each case's domain index.

        Negative indices are domains not seen in fit.
        """
        net, batch_norm = self.network_, self.network_.spdbnorm
        net.eval()
        with torch.no_grad():
            S = torch.cat(
                [
                    _spd_features(
                        net,
                        torch.from_numpy(X[i : i + self.batch_size]).to(self.device_),
                    )
                    for i in range(0, len(X), self.batch_size)
                ]
            )
            for domain in np.unique(d):
                rows = np.flatnonzero(d == domain)
                if self.domain_adaptation and len(rows) >= self.min_adapt_cases:
                    mean, var = batch_norm.fit_stats(S[rows])
                elif domain >= 0:
                    mean, var = batch_norm.running_stats(domain)
                else:
                    mean, var = batch_norm.average_stats()
                S[rows] = batch_norm.normalize(S[rows], mean, var)
            probs = torch.softmax(net.head(net.logeig(S)), dim=1)
        return probs.cpu().numpy()

    def _domains_of(self, participant_ids, n_cases):
        """Domain of each case: its participant, or None when there is one domain."""
        if self.domain_adaptation and participant_ids is not None:
            return list(participant_ids)
        return [None] * n_cases

    def _batches(self, cases, d, rng):
        """Training batches for one epoch, balanced across domains.

        Each domain's cases are shuffled and cut into chunks of about
        ``batch_size // domains_per_batch``; each batch joins
        ``domains_per_batch`` chunks. Every case is used once per epoch.
        """
        domains = np.unique(d[cases])
        per_batch = min(self.domains_per_batch, len(domains))
        chunk_size = max(1, self.batch_size // per_batch)
        chunks = []
        for domain in domains:
            members = rng.permutation(cases[d[cases] == domain])
            chunks += np.array_split(members, -(-len(members) // chunk_size))
        order = rng.permutation(len(chunks))
        return [
            np.concatenate([chunks[i] for i in order[k : k + per_batch]])
            for k in range(0, len(chunks), per_batch)
        ]

    def _momentum(self, epoch):
        """Batch norm momentum for an epoch (0-based).

        Falls geometrically from 1 at the first epoch to ``eta`` at epoch
        ``n_epochs - 10`` and stays there, as the reference
        ``MomentumBatchNormScheduler`` does.
        """
        n_decay = self.n_epochs - 10
        if n_decay <= 1:
            return self.eta
        rho = self.eta ** (1 / n_decay)
        remaining = max(n_decay - 1 - epoch, 0) / (n_decay - 1)
        return 1 - rho ** (n_decay * remaining) + self.eta

    def _check_data(self, X):
        if self.domain_adaptation and self.min_adapt_cases < 2:
            raise ValueError(
                "min_adapt_cases must be at least 2 to estimate dispersion."
            )
        if self.n_bimap_filters > self.n_spatiotemp_filters:
            raise ValueError(
                f"n_bimap_filters ({self.n_bimap_filters}) must be at most "
                f"n_spatiotemp_filters ({self.n_spatiotemp_filters})."
            )
        # reflect padding in the temporal convolution needs a longer series
        min_length = self.temp_kernel_length // 2 + 1
        if X.shape[2] < min_length:
            raise ValueError(
                f"TSMNetClassifier requires at least {min_length} timepoints "
                f"(temp_kernel_length // 2 + 1), got {X.shape[2]}."
            )
        if np.median(X.std(axis=2)) < 1e-3:
            import warnings

            warnings.warn(
                "The data has a median channel standard deviation below 1e-3, as "
                "EEG in volts would. TSMNet's reeig_threshold assumes microvolts, "
                "so most of the signal would be lost. Multiply volts by 1e6.",
                UserWarning,
                stacklevel=3,
            )

    def _build_network(self, n_channels, n_timepoints):
        """SPD Learn's TSMNet, with one batch norm per training domain."""
        from spd_learn.models import TSMNet

        network = TSMNet(
            n_chans=n_channels,
            n_outputs=self.n_classes_,
            n_temp_filters=self.n_temp_filters,
            temp_kernel_length=self.temp_kernel_length,
            n_spatiotemp_filters=self.n_spatiotemp_filters,
            n_bimap_filters=self.n_bimap_filters,
            reeig_threshold=self.reeig_threshold,
        )
        network.spdbnorm = SPDDomainBatchNorm(self.n_bimap_filters, len(self.domains_))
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
            "n_temp_filters": 2,
            "temp_kernel_length": 5,
            "n_spatiotemp_filters": 4,
            "n_bimap_filters": 2,
            "batch_size": 4,
            "n_epochs": 1,
            "random_state": 0,
        }


def _spd_features(network, x):
    """(n_cases, n_channels, n_timepoints) -> SPD matrices before batch norm."""
    return network.spdnet(network.covpool(network.cnn(x[:, None])))


def _forward(network, x, d):
    """Class scores of x, with each case normalised by its domain ``d``."""
    S = network.spdbnorm(_spd_features(network, x), d)
    return network.head(network.logeig(S))


class SPDDomainBatchNorm(nn.Module):
    """SPD batch norm with running statistics for each domain (SPDDSMBN).

    Each domain has its own SPD Learn ``SPDBatchNormMeanVar`` (without affine
    parameters), which keeps that domain's running Fréchet mean M and dispersion
    v. A matrix X of the domain becomes::

        (M^{-1/2} X M^{-1/2}) ^ (std / sqrt(v + eps))

    which moves the domain's mean to the identity and rescales its spread to
    ``std``, a learnt value shared by all domains [1]_.

    Parameters
    ----------
    n : int
        Size of the SPD matrices.
    n_domains : int
        Number of domains.

    References
    ----------
    .. [1] Kobler, R. J., Hirayama, J., Zhao, Q., and Kawanabe, M. (2022). SPD
       domain-specific batch normalization to crack interpretable unsupervised
       domain adaptation in EEG. NeurIPS 35.
    """

    def __init__(self, n, n_domains):
        from spd_learn.modules import SPDBatchNormMeanVar

        super().__init__()
        self.batch_norms = nn.ModuleList(
            [SPDBatchNormMeanVar(n, affine=False) for _ in range(n_domains)]
        )
        self.std = nn.Parameter(torch.ones(()))
        self.eps = self.batch_norms[0].eps

    def set_momentum(self, momentum):
        """Set the momentum of every domain's running statistics."""
        for batch_norm in self.batch_norms:
            batch_norm.momentum = momentum

    def forward(self, X, d):
        """Normalise each matrix with its domain's statistics.

        A training domain with at least two cases uses its batch statistics
        and updates its running statistics. Single cases and evaluation batches
        use the running statistics because one case cannot estimate dispersion.
        """
        from spd_learn.functional import matrix_power

        X_out = torch.empty_like(X)
        for domain in d.unique().tolist():
            rows = d == domain
            if self.training and rows.sum() > 1:
                # unit spread, then the shared learnt spread
                unit = self.batch_norms[domain](X[rows])
                X_out[rows] = matrix_power.apply(unit, self.std)
            else:
                X_out[rows] = self.normalize(X[rows], *self.running_stats(domain))
        return X_out

    def normalize(self, X, mean, var):
        """Move X from ``mean`` to the identity and rescale its spread."""
        from spd_learn.functional import matrix_inv_sqrt, matrix_power, spd_centering

        centred = spd_centering(X, matrix_inv_sqrt.apply(mean))
        return matrix_power.apply(centred, self.std / (var + self.eps).sqrt())

    def running_stats(self, domain):
        """Return the running mean and dispersion of one training domain."""
        batch_norm = self.batch_norms[domain]
        return batch_norm.running_mean, batch_norm.running_var

    def average_stats(self):
        """Fréchet mean of the domains' means, and their mean dispersion."""
        means = torch.cat([bn.running_mean for bn in self.batch_norms])
        # SPD Learn stores a scalar until the first update, then a (1, 1) tensor.
        variances = torch.stack([bn.running_var.reshape(()) for bn in self.batch_norms])
        return self.fit_stats(means)[0], variances.mean()

    @staticmethod
    def fit_stats(X):
        """Fréchet mean and dispersion (mean squared distance to it) of X."""
        from spd_learn.functional import frechet_mean

        mean, dist = frechet_mean(X, max_iter=50, return_distances=True)
        return mean, dist.square().mean()
