"""Test the SPD Learn adaptor."""

import pickle

import numpy as np
import pytest
from aeon.testing.data_generation import make_example_3d_numpy
from aeon.testing.estimator_checking import check_estimator

from aeon_neuro.classification.deep_learning import SPDLearnClassifier
from aeon_neuro.classification.deep_learning._spdlearn import SUPPORTED_SPD_MODELS


@pytest.mark.parametrize("model", SUPPORTED_SPD_MODELS)
def test_supported_models_fit_and_predict(model):
    """Every supported model fits and gives one probability per class."""
    X, y = make_example_3d_numpy(
        n_cases=12, n_channels=4, n_timepoints=128, random_state=0
    )
    clf = SPDLearnClassifier(model=model, sfreq=128, n_epochs=1, random_state=0)
    probs = clf.fit(X, y).predict_proba(X)

    assert probs.shape == (12, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=1e-5)


@pytest.mark.parametrize("params", SPDLearnClassifier._get_test_params())
def test_pickle_round_trip(params):
    """A pickled model gives the same predictions, including after batch norm."""
    X, y = make_example_3d_numpy(n_cases=10, n_channels=4, random_state=0)
    clf = SPDLearnClassifier(**params).fit(X, y)
    loaded = pickle.loads(pickle.dumps(clf))
    np.testing.assert_allclose(loaded.predict_proba(X), clf.predict_proba(X))


def test_unknown_model_raises():
    """An unknown model name raises a clear error."""
    X, y = make_example_3d_numpy(n_cases=6, n_channels=2, random_state=0)
    with pytest.raises(ValueError, match="Unknown SPD Learn model"):
        SPDLearnClassifier(model="NotAModel", n_epochs=1).fit(X, y)


def test_reserved_model_params_raise():
    """model_params cannot set the inputs the adaptor sets."""
    X, y = make_example_3d_numpy(n_cases=6, n_channels=2, random_state=0)
    clf = SPDLearnClassifier(model_params={"n_chans": 3}, n_epochs=1)
    with pytest.raises(ValueError, match="cannot set"):
        clf.fit(X, y)


def test_aeon_estimator_checks():
    """Run aeon's estimator checks on the adaptor."""
    check_estimator(SPDLearnClassifier, raise_exceptions=True)
