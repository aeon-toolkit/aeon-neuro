"""Load BIDS recordings through the verified source adapter."""

import numpy as np

from aeon_neuro.datasets._bids_input import inspect_bids_eeg, open_bids_eeg_recording
from aeon_neuro.datasets._dataset_info import EEGDatasetInfo


def load_bids_dataset(
    root, *, subjects=None, sessions=None, tasks=None, acqs=None, runs=None
):
    """Load EEG samples and metadata from a local BIDS dataset.

    Parameters
    ----------
    root : str or path-like
        Path to a BIDS dataset with continuous EDF, BDF, BrainVision or EEGLAB.
    subjects, sessions, tasks, acqs, runs : str, list of str or None, default=None
        BIDS entity values without prefixes. None selects all values for that
        entity. Every requested value must match within the combined selection.

    Returns
    -------
    X : np.ndarray or list of np.ndarray
        Samples in source order. If shape, channel names and order, and sampling
        rate match across recordings, the result is an array with shape
        (n_recordings, n_channels, n_samples). Otherwise it is a list of arrays
        with shape (n_channels, n_samples) for each recording.
    info : EEGDatasetInfo
        Recording metadata and source events in the same recording order as X.

    Raises
    ------
    OSError
        If the dataset directory is missing or a file cannot be read after
        inspection.
    ValueError
        If the selection fails inspection or a file fails verification when
        reopened.

    Notes
    -----
    This function reads complete recordings into memory and closes each source
    file. Use ``inspect_bids_eeg`` to preview metadata before loading samples.
    """
    info = EEGDatasetInfo(
        inspect_bids_eeg(
            root,
            subjects=subjects,
            sessions=sessions,
            tasks=tasks,
            acqs=acqs,
            runs=runs,
        )
    )
    recordings = []
    for descriptor in info.metadata:
        with open_bids_eeg_recording(root, descriptor) as raw:
            recordings.append(raw.get_data())
    info.validate_layout(recordings)
    reference = info.recordings[0]
    compatible = all(
        values.shape == recordings[0].shape
        and recording.channel_names == reference.channel_names
        and recording.sfreq == reference.sfreq
        for values, recording in zip(recordings, info.recordings, strict=True)
    )
    return (np.stack(recordings) if compatible else recordings), info
