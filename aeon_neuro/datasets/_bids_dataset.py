"""Load BIDS recordings through the verified source adapter."""

import numpy as np

from aeon_neuro.datasets._bids_input import _open_bids_eeg_recording, inspect_bids_eeg
from aeon_neuro.datasets._bids_report import BIDSInspectionReport
from aeon_neuro.datasets._bids_signal import _storage_roots
from aeon_neuro.datasets._dataset_info import EEGDatasetInfo


def load_bids_dataset(
    root,
    *,
    subjects=None,
    sessions=None,
    tasks=None,
    acqs=None,
    runs=None,
    report=None,
    external_roots=(),
    event_timing=None,
):
    """Load EEG samples and metadata from a local BIDS dataset.

    Parameters
    ----------
    root : str or path-like
        Path to a BIDS dataset with continuous EDF, BDF, BrainVision or EEGLAB.
    subjects, sessions, tasks, acqs, runs : str, list of str or None, default=None
        BIDS entity values without prefixes. None selects all values for that
        entity. Every requested value must match within the combined selection.
    report : BIDSInspectionReport or None, default=None
        Load this reviewed selection without discovering recordings again.
        Entity filters and ``event_timing`` must be omitted with a report.
    external_roots : sequence of (str or path-like), default=()
        Existing directories where source symlinks may resolve. Supply these
        again when loading saved reports that use external storage.
    event_timing : dict or None, default=None
        Published sample convention passed to ``inspect_bids_eeg`` when
        discovering recordings. A saved report carries its own convention.

    Returns
    -------
    X : np.ndarray or list of np.ndarray
        Samples in source order. MNE decodes EEG channels in volts, even when
        ``channels.tsv`` lists microvolts. If shape, channel names and order, and
        sampling rate match across recordings, the result is an array with shape
        (n_recordings, n_channels, n_samples). Otherwise it is a list of arrays
        with shape (n_channels, n_samples) for each recording.
    info : EEGDatasetInfo
        Recording metadata and source events in the same recording order as X.
        ``info.layouts`` describes the decoded units for each array. The channel
        rows in ``info.recordings`` retain the original file units.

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
    external_roots = _storage_roots(external_roots)
    if report is None:
        report = inspect_bids_eeg(
            root,
            subjects=subjects,
            sessions=sessions,
            tasks=tasks,
            acqs=acqs,
            runs=runs,
            external_roots=external_roots,
            event_timing=event_timing,
        )
    elif not isinstance(report, BIDSInspectionReport):
        raise ValueError("report must be a BIDSInspectionReport")
    elif any(value is not None for value in (subjects, sessions, tasks, acqs, runs)):
        raise ValueError("Supply an inspection report or entity filters, not both")
    elif event_timing is not None:
        raise ValueError("Supply event_timing during inspection, before replay")
    info = EEGDatasetInfo(report.to_dict())
    if not info.source_ids or any(issue.severity == "error" for issue in report.issues):
        raise ValueError("The inspection report must contain a ready selection")
    recordings = []
    for descriptor in info.metadata:
        with _open_bids_eeg_recording(
            root, descriptor, external_roots=external_roots
        ) as raw:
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
