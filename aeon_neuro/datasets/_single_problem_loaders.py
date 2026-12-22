"""Utilities for loading datasets."""

__maintainer__ = ["TonyBagnall"]
__all__ = ["load_kdd_example", "load_kdd_full_example"]

from pathlib import Path

import numpy as np
from aeon.datasets import load_classification

from aeon_neuro.datasets.load_bids import _load_task_rest_split


def load_kdd_example(split=None, return_metadata=False):
    """Load the preprocessed task/rest data from the 2024 KDD tutorial.

    The archived training cases come from run 01 and the archived test
    cases from run 03. Both are part of the training set returned by
    ``load_kdd_full_example``, so keep the two examples separate.

    Parameters
    ----------
    split : {"TRAIN", "TEST"} or None, default=None
        Load a single split or, by default, both splits.
    return_metadata : bool, default=False
        Include the metadata read from the .ts files.

    Returns
    -------
    X : np.ndarray of shape (n_cases, 4, 100)
        Preprocessed windows, 40 per split and 80 in total.
    y : np.ndarray of shape (n_cases,)
        The task or rest label for each window.
    metadata : dict, optional
        Dataset metadata when ``return_metadata=True``.
    """
    root = Path(__file__).resolve().parent / "data/KDD_Example/KDD_Example"
    return load_classification(
        extract_path=str(root),
        name="KDD_MTSC",
        split=split,
        return_metadata=return_metadata,
    )


def load_kdd_full_example(split=None, verbose=False, *, path=None):
    """Load the raw task/rest example from an aeon-neuro source checkout.

    Runs 01 to 03 of both conditions are used for training and runs 04 to 06
    for testing. Earlier versions put windows from each run in both sets.
    Both sets come from the same participant.

    Parameters
    ----------
    split : {"TRAIN", "TEST"} or None, default=None
        Load a single split or, by default, training followed by test cases.
    verbose : bool, default=False
        Show MNE messages when reading and filtering recordings.
    path : str or path-like or None, default=None
        Checkout containing ``example_raw_eeg``. Defaults to the source tree
        for an editable install. When using a wheel, pass the checkout
        directory explicitly, for example ``path="../"`` from ``examples/``.

    Returns
    -------
    X : np.ndarray of shape (n_cases, 32, 1000)
        One-second windows, 240 per split and 480 in total.
    y : np.ndarray of shape (n_cases,)
        The task or rest label for each window.

    Raises
    ------
    ValueError
        If a requested split is neither "TRAIN" nor "TEST".
    """
    if path is None:
        path = Path(__file__).resolve().parents[2]
        if not (path / "example_raw_eeg").is_dir():
            # Wheels omit the raw data. Preserve the original relative path
            # for callers running from the checkout's aeon_neuro/datasets.
            path = "../.."
    if split is not None:
        if split not in ("TRAIN", "TEST"):
            raise ValueError("split must be 'TRAIN', 'TEST' or None.")
        return _load_task_rest_split(path, split, verbose)

    X_train, y_train = _load_task_rest_split(path, "TRAIN", verbose)
    X_test, y_test = _load_task_rest_split(path, "TEST", verbose)
    return np.concatenate((X_train, X_test)), np.concatenate((y_train, y_test))
