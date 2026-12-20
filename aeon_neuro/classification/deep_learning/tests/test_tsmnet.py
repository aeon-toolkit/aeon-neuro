"""Test TSMNetClassifier and its SPD domain-specific batch norm."""

import pickle

import numpy as np
import pytest
import torch
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.testing.estimator_checking import check_estimator

from aeon_neuro.classification.deep_learning import TSMNetClassifier
from aeon_neuro.classification.deep_learning._tsmnet import SPDDomainBatchNorm
from aeon_neuro.datasets import EEGDatasetInfo


def _random_spd(n_matrices, n, seed):
    gen = torch.Generator().manual_seed(seed)
    A = torch.randn(n_matrices, n, n, generator=gen)
    return A @ A.transpose(-1, -2) + n * torch.eye(n)


def _data(n_cases=20, n_channels=4, n_timepoints=100, seed=0):
    return make_example_3d_numpy(
        n_cases=n_cases,
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        random_state=seed,
    )


def _info(X, subjects):
    names = [f"E{i}" for i in range(X.shape[1])]
    return EEGDatasetInfo.from_arrays(
        X, sfreq=100, channel_names=names, subjects=subjects
    )


# ---------------------------------------------------------------- batch norm


def test_domain_batch_norm_recentres_each_domain():
    """In training mode each domain's output batch is centred near the identity.

    Only near it: the batch mean comes from one Karcher step, as in the reference.
    """
    bn = SPDDomainBatchNorm(4, n_domains=2).train()
    X = torch.cat([_random_spd(10, 4, seed=1), 5 * _random_spd(10, 4, seed=2)])
    d = torch.tensor([0] * 10 + [1] * 10)

    out = bn(X, d)
    for domain in (0, 1):
        mean, _ = bn.fit_stats(out[d == domain].detach())
        torch.testing.assert_close(mean[0], torch.eye(4), atol=1e-2, rtol=0)
    # each domain kept its own running statistics
    assert not torch.allclose(bn.running_stats(0)[0], bn.running_stats(1)[0])


def test_domain_batch_norm_learns_shared_spread():
    """The shared spread ``std`` gets a gradient through every domain."""
    bn = SPDDomainBatchNorm(3, n_domains=2).train()
    X = torch.cat([_random_spd(6, 3, seed=3), _random_spd(6, 3, seed=4)])
    bn(X, torch.tensor([0] * 6 + [1] * 6)).sum().backward()
    assert bn.std.grad is not None and torch.isfinite(bn.std.grad)


def test_domain_batch_norm_singleton_uses_running_stats():
    """A single case must not replace the running dispersion with zero."""
    bn = SPDDomainBatchNorm(3, n_domains=2).train()
    bn.set_momentum(1.0)
    X = _random_spd(4, 3, seed=1)
    mean, var = (v.clone() for v in bn.running_stats(1))
    out = bn(X, torch.tensor([0, 0, 0, 1]))

    torch.testing.assert_close(bn.running_stats(1), (mean, var))
    torch.testing.assert_close(out[3:], bn.normalize(X[3:], mean, var))
    # Unseen domains can still use the average after only one domain updated.
    _, avg_var = bn.average_stats()
    torch.testing.assert_close(avg_var, (bn.running_stats(0)[1].squeeze() + var) / 2)


# --------------------------------------------------------------- classifier


def test_tsmnet_fit_predict():
    """Check fit, predict and predict_proba on multivariate data."""
    X, y = _data()
    clf = TSMNetClassifier(**TSMNetClassifier._get_test_params()).fit(X, y)

    probs = clf.predict_proba(X)
    assert probs.shape == (20, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
    assert set(clf.predict(X)).issubset(set(clf.classes_))
    assert clf.domains_ == [None]
    assert clf.summary() == {"loss": clf.history_}


def test_tsmnet_reproducible():
    """A fixed random_state gives identical probabilities."""
    X, y = _data()
    params = TSMNetClassifier._get_test_params()
    probs1 = TSMNetClassifier(**params).fit(X, y).predict_proba(X)
    probs2 = TSMNetClassifier(**params).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(probs1, probs2)


def test_tsmnet_domains_from_info():
    """Participants in info become domains with their own statistics."""
    X, y = _data()
    subjects = [f"s{i % 3}" for i in range(20)]
    clf = TSMNetClassifier(**TSMNetClassifier._get_test_params())
    clf.fit(X, y, info=_info(X, subjects))

    assert clf.domains_ == ["s0", "s1", "s2"]
    assert len(clf.network_.spdbnorm.batch_norms) == 3
    assert clf.predict(X, info=_info(X, subjects)).shape == (20,)


def test_tsmnet_without_domain_adaptation_uses_one_domain():
    """Disabling adaptation uses the fitted statistics for every prediction."""
    X, y = _data()
    clf = TSMNetClassifier(
        domain_adaptation=False, **TSMNetClassifier._get_test_params()
    )
    info = _info(X, [f"s{i % 3}" for i in range(20)])
    clf.fit(X, y, info=info)
    assert clf.domains_ == [None]

    # The full prediction call crosses min_adapt_cases, the first batch does not.
    first = clf.predict_proba(X[:4], info=info[:4])
    all_cases = clf.predict_proba(X, info=info)
    np.testing.assert_allclose(first, all_cases[:4], rtol=1e-5)


def test_tsmnet_unseen_domain_adapts_without_changing_fitted_state():
    """An unseen domain gets its own statistics; predict leaves the model as is."""
    X, y = _data()
    clf = TSMNetClassifier(min_adapt_cases=5, **TSMNetClassifier._get_test_params())
    clf.fit(X, y, info=_info(X, [f"s{i % 2}" for i in range(20)]))
    before = {k: v.clone() for k, v in clf.network_.state_dict().items()}

    new = _info(X, ["new"] * 20)
    adapted = clf.predict_proba(X, info=new)
    # fewer than min_adapt_cases: the average of the training domains is used
    averaged = clf.predict_proba(X[:3], info=new[:3])

    assert adapted.shape == (20, 2)
    assert averaged.shape == (3, 2)
    assert not np.allclose(adapted[:3], averaged)
    for key, value in clf.network_.state_dict().items():
        torch.testing.assert_close(value, before[key])


def test_tsmnet_cannot_adapt_from_one_case():
    """A domain needs more than one case for a dispersion estimate."""
    X, y = _data()
    clf = TSMNetClassifier(min_adapt_cases=1, **TSMNetClassifier._get_test_params())
    with pytest.raises(ValueError, match="min_adapt_cases must be at least 2"):
        clf.fit(X, y)


def test_tsmnet_batches_use_every_case_once():
    """Each epoch uses every case once, with at most domains_per_batch domains."""
    d = np.repeat(np.arange(7), [9, 3, 12, 1, 8, 8, 5])
    cases = np.arange(len(d))
    clf = TSMNetClassifier(batch_size=12, domains_per_batch=3)
    batches = clf._batches(cases, d, np.random.RandomState(0))

    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), cases)
    assert all(len(np.unique(d[b])) <= 3 for b in batches)


def test_tsmnet_momentum_schedule():
    """Momentum falls from 1 to eta over n_epochs - 10 epochs, then stays."""
    clf = TSMNetClassifier(n_epochs=50, eta=0.2)
    momentum = [clf._momentum(epoch) for epoch in range(50)]

    assert momentum[0] == pytest.approx(1.0)
    assert momentum[39] == pytest.approx(0.2)
    assert momentum[49] == pytest.approx(0.2)
    assert all(a >= b for a, b in zip(momentum, momentum[1:]))


def test_tsmnet_validation_keeps_best_epoch():
    """With validation_size, a validation loss is recorded for every epoch."""
    X, y = _data(n_cases=30)
    params = {**TSMNetClassifier._get_test_params(), "n_epochs": 4}
    clf = TSMNetClassifier(validation_size=0.3, **params).fit(X, y)
    assert len(clf.validation_history_) == 4
    assert len(clf.history_) == 4


def test_tsmnet_pickle_round_trip():
    """A pickled model gives the same predictions, with and without info."""
    X, y = _data()
    subjects = [f"s{i % 2}" for i in range(20)]
    clf = TSMNetClassifier(**TSMNetClassifier._get_test_params())
    clf.fit(X, y, info=_info(X, subjects))

    loaded = pickle.loads(pickle.dumps(clf))
    np.testing.assert_allclose(
        loaded.predict_proba(X, info=_info(X, subjects)),
        clf.predict_proba(X, info=_info(X, subjects)),
        rtol=1e-5,
    )
    np.testing.assert_allclose(loaded.predict_proba(X), clf.predict_proba(X), rtol=1e-5)


def test_tsmnet_too_short_series():
    """Series shorter than half the temporal kernel raise a clear error."""
    X, y = _data(n_timepoints=10)
    with pytest.raises(ValueError, match="at least 13 timepoints"):
        TSMNetClassifier(n_epochs=1).fit(X, y)


def test_tsmnet_bimap_larger_than_filters():
    """n_bimap_filters must not exceed n_spatiotemp_filters."""
    X, y = _data()
    clf = TSMNetClassifier(n_spatiotemp_filters=4, n_bimap_filters=6, n_epochs=1)
    with pytest.raises(ValueError, match="n_bimap_filters"):
        clf.fit(X, y)


def test_tsmnet_predict_different_length_raises():
    """Predict rejects a series length that differs from fit."""
    X, y = _data()
    clf = TSMNetClassifier(**TSMNetClassifier._get_test_params()).fit(X, y)
    X_long, _ = _data(n_timepoints=150)
    with pytest.raises(ValueError, match="different length"):
        clf.predict(X_long)


def test_tsmnet_warns_for_data_in_volts():
    """Data on the scale of volts triggers a warning."""
    X, y = _data()
    with pytest.warns(UserWarning, match="microvolts"):
        TSMNetClassifier(**TSMNetClassifier._get_test_params()).fit(X * 1e-5, y)


def test_tsmnet_aeon_estimator_checks():
    """Run aeon's estimator checks."""
    check_estimator(TSMNetClassifier, raise_exceptions=True)
