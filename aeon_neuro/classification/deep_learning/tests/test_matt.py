"""Test MAttClassifier."""

import pickle

import numpy as np
import pytest
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.testing.estimator_checking import check_estimator

from aeon_neuro.classification.deep_learning import MAttClassifier

# The paper's three models (Pan et al., 2022), and the parameter count of each
# in the reference code, https://github.com/CECNL/MAtt (mAtt/mAtt.py).
PAPER_MODELS = [
    # BCI IV 2a: 22 channels, 4 classes
    (22, 438, 4, {}, 9026),
    # MAMEM-SSVEP-II: 8 channels, 5 classes
    (
        8,
        500,
        5,
        {
            "n_spatial_filters": 125,
            "temporal_filters": 15,
            "temporal_kernel": 36,
            "attention_size": 12,
            "n_patches": 7,
        },
        72195,
    ),
    # BCI-ERN: 56 channels, 2 classes
    (
        56,
        160,
        2,
        {
            "n_spatial_filters": 22,
            "temporal_filters": 16,
            "temporal_kernel": 64,
            "attention_size": 8,
            "n_patches": 3,
        },
        24476,
    ),
]


@pytest.mark.parametrize(
    "n_channels, n_timepoints, n_classes, params, n_weights", PAPER_MODELS
)
def test_matt_matches_paper_models(
    n_channels, n_timepoints, n_classes, params, n_weights
):
    """The paper's models build, predict, and have the reference's size."""
    X = np.random.default_rng(0).normal(size=(8, n_channels, n_timepoints))
    y = np.arange(8) % n_classes
    clf = MAttClassifier(n_epochs=1, batch_size=8, random_state=0, **params)
    probs = clf.fit(X, y).predict_proba(X)

    assert probs.shape == (8, n_classes)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)
    assert sum(p.numel() for p in clf.network_.parameters()) == n_weights


def test_matt_reproducible():
    """A fixed random_state gives identical probabilities."""
    X, y = make_example_3d_numpy(n_cases=10, n_channels=4, random_state=0)
    params = MAttClassifier._get_test_params()
    probs1 = MAttClassifier(**params).fit(X, y).predict_proba(X)
    probs2 = MAttClassifier(**params).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(probs1, probs2)


def test_matt_pickle_round_trip():
    """A pickled model gives the same predictions."""
    X, y = make_example_3d_numpy(n_cases=10, n_channels=4, random_state=0)
    clf = MAttClassifier(n_spatial_filters=6, **MAttClassifier._get_test_params())
    clf.fit(X, y)
    loaded = pickle.loads(pickle.dumps(clf))
    np.testing.assert_allclose(loaded.predict_proba(X), clf.predict_proba(X))


def test_matt_attention_larger_than_filters():
    """attention_size must not exceed temporal_filters."""
    X, y = make_example_3d_numpy(n_cases=6, n_channels=2, random_state=0)
    clf = MAttClassifier(temporal_filters=4, attention_size=6, n_epochs=1)
    with pytest.raises(ValueError, match="attention_size"):
        clf.fit(X, y)


@pytest.mark.parametrize("n_spatial_filters", [0, -1])
def test_matt_invalid_spatial_filters(n_spatial_filters):
    """Only None selects the default number of spatial filters."""
    X, y = make_example_3d_numpy(n_cases=6, n_channels=2, random_state=0)
    clf = MAttClassifier(n_spatial_filters=n_spatial_filters, n_epochs=1)
    with pytest.raises(ValueError, match="n_spatial_filters must be positive"):
        clf.fit(X, y)


@pytest.mark.parametrize("n_patches", [0, -1, 4, 50])
def test_matt_invalid_patch_length(n_patches):
    """Six samples after convolution allow at most three covariance patches."""
    X, y = make_example_3d_numpy(
        n_cases=6, n_channels=2, n_timepoints=5, random_state=0
    )
    clf = MAttClassifier(n_patches=n_patches, n_epochs=1)
    with pytest.raises(ValueError, match="n_patches.*at least two samples"):
        clf.fit(X, y)


def test_matt_extra_patch():
    """Eight samples split at width two produce four patches instead of three."""
    X, y = make_example_3d_numpy(
        n_cases=6, n_channels=2, n_timepoints=7, random_state=0
    )
    clf = MAttClassifier(n_patches=3, n_epochs=1)
    with pytest.raises(ValueError, match="produce 4 patches.*n_patches=3"):
        clf.fit(X, y)


@pytest.mark.parametrize("temporal_kernel", [3, 4])
def test_matt_minimum_patch_length(temporal_kernel):
    """Six or seven samples give three two-sample patches with either kernel."""
    X, y = make_example_3d_numpy(
        n_cases=6, n_channels=2, n_timepoints=6, random_state=0
    )
    params = MAttClassifier._get_test_params()
    params.update(temporal_kernel=temporal_kernel, n_patches=3)
    clf = MAttClassifier(**params).fit(X, y)
    np.testing.assert_allclose(clf.predict_proba(X).sum(axis=1), 1.0, rtol=1e-5)


def test_matt_aeon_estimator_checks():
    """Run aeon's estimator checks."""
    check_estimator(MAttClassifier, raise_exceptions=True)
