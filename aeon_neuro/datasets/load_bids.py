"""Simple example of loading data from BIDS format."""

import os
from pathlib import Path

import mne
import numpy as np
from mne_bids import read_raw_bids

from aeon_neuro.datasets._bids_selection import _find_bids_paths


def load_basic_classification_problem(path="../"):
    """Load the task/rest tutorial with whole recordings held out.

    Aiden Rushbrooke recorded six runs per condition for one participant.
    Each run contributes 40 one-second windows of 32 EEG channels at 1000 Hz.
    The first three runs of each condition form the training set and the
    last three form the test set. Earlier versions split each run in half,
    which allowed overlapping windows to cross the split.

    Parameters
    ----------
    path : str or path-like, default="../"
        Checkout directory containing ``example_raw_eeg``. The default assumes
        the notebook runs from the ``examples`` directory.

    Returns
    -------
    X_train : np.ndarray of shape (240, 32, 1000)
        Task and rest windows from runs 01 to 03.
    y_train : np.ndarray of shape (240,)
        Training labels, 120 task followed by 120 rest.
    X_test : np.ndarray of shape (240, 32, 1000)
        Task and rest windows from runs 04 to 06.
    y_test : np.ndarray of shape (240,)
        Test labels in the same class order.
    """
    return (
        *_load_task_rest_split(path, "TRAIN"),
        *_load_task_rest_split(path, "TEST"),
    )


def _load_task_rest_split(path, split, verbose=None):
    # Filter each recording separately. Splitting after filtering a whole run
    # lets samples across the boundary influence both sets.
    runs = {"TRAIN": ("01", "02", "03"), "TEST": ("04", "05", "06")}[split]
    root = Path(path) / "example_raw_eeg/basic_classification_task/sub-01/ses-01/eeg"
    X, y = [], []
    for task in ("task", "rest"):
        for run in runs:
            header = root / f"sub-01_ses-01_task-{task}_run-{run}_eeg.vhdr"
            with mne.io.read_raw_brainvision(
                header, preload=True, verbose=verbose
            ) as raw:
                raw.drop_channels(["ACC_X", "ACC_Y", "ACC_Z", "DeviceTrigger"])
                raw.filter(l_freq=0.5, h_freq=100, verbose=verbose)
                if task == "task":
                    starts = raw.annotations.onset - 0.2
                else:
                    starts = np.arange(30, 90, 1.5)

                # get_data excludes the stop sample. The original inclusive
                # one-second crops discarded their final sample.
                for start in raw.time_as_index(starts, use_rounding=True):
                    X.append(raw.get_data(start=start, stop=start + 1000))
                    y.append(task)

    return np.asarray(X), np.asarray(y)


def load_bids_data(
    path="../",
    subjects=None,
    sessions=None,
    tasks=None,
    acqs=None,
    runs=None,
    formatts=(".vhdr", ".bdf", ".edf"),
):
    """Load EEG recordings from a BIDS dataset into an aeon-compatible collection.

    Recordings are loaded using MNE and filtered by the specified subject,
    session, task, acquisition, and run identifiers.

    Returns a 3D NumPy array if all recordings have the same shape,
    same sampling frequency and same channel names and order;
    otherwise, returns a list of 2D NumPy arrays.

    Parameters
    ----------
    path : str, default="../"
        Path to the root directory of the BIDS dataset.
    subjects : list of str or None, default=None
        Subject identifiers, excluding the "sub-" prefix.
    sessions : list of str or None, default=None
        Session identifiers, excluding the "ses-" prefix.
        If None, do not filter by session, as for the other entity filters.
    tasks : list of str or None, default=None
        Task identifiers to include. If None, include all tasks.
    acqs : list of str or None, default=None
        Acquisition identifiers to include. If None, include all acquisitions.
    runs : list of str or None, default=None
        Run identifiers to include. If None, include all runs.
    formatts : tuple of str, default=(".vhdr", ".bdf", ".edf")
        EEG file extensions to consider.

    Returns
    -------
    X : np.ndarray or list of np.ndarray
        EEG recordings. A 3D array of shape
        (n_recordings, n_channels, n_times) is returned when all
        recordings have the same shape, sampling rate, channel names and order.
        Otherwise, returns a list of 2D arrays, each with shape (n_channels, n_times).

    metadata : list of dict
        Metadata for each recording, in the same order as X.
        Each entry identifies the source recording, channel names,
        sampling frequency, subject, session, task, acquisition and run.

    Raises
    ------
    ValueError
        If no recordings match, or any requested subject, session, task,
        acquisition or run value has no match under the combined filters.
        The error names all unmatched values before any recording is opened.

    Notes
    -----
    Identifier matching is exact, including case and zero padding. Every
    requested filter value needs at least one matching recording; every
    combination of values need not exist. Errors list available dataset values,
    which may themselves be excluded by the other supplied filters.
    """
    path = os.fspath(path)
    formatts = tuple(ext.lower() for ext in formatts)

    bids_paths = _find_bids_paths(
        path,
        subjects=subjects,
        sessions=sessions,
        tasks=tasks,
        acqs=acqs,
        runs=runs,
        extensions=formatts,
    )

    recordings = []
    metadata = []

    for bids_path in bids_paths:
        # Load BIDS
        raw = read_raw_bids(bids_path, verbose=False)

        recordings.append(raw.get_data())

        metadata.append(
            {
                "filepath": os.path.relpath(bids_path.fpath, path),
                "filename": bids_path.fpath.name,
                "subject": bids_path.subject,
                "session": bids_path.session,
                "task": bids_path.task,
                "acq": bids_path.acquisition,
                "run": bids_path.run,
                "channel_names": list(raw.ch_names),
                "sampling_frequency": float(raw.info["sfreq"]),
            }
        )

    if not recordings:
        raise ValueError(
            f"No EEG recordings found in {path!r} "
            "matching the specified selection criteria."
        )

    reference_channels = metadata[0]["channel_names"]
    reference_sfreq = metadata[0]["sampling_frequency"]
    reference_shape = recordings[0].shape

    compatible = all(
        recording.shape == reference_shape
        and item["channel_names"] == reference_channels
        and np.isclose(item["sampling_frequency"], reference_sfreq)
        for recording, item in zip(recordings, metadata)
    )

    if compatible:
        X = np.stack(recordings, axis=0)
    else:
        X = recordings

    return X, metadata
