"""Tests for loading EEG recordings from BIDS datasets."""

import os
from pathlib import Path

import mne
import numpy as np
import pytest

from aeon_neuro.datasets import load_kdd_example, load_kdd_full_example
from aeon_neuro.datasets.load_bids import (
    load_basic_classification_problem,
    load_bids_data,
)


@pytest.fixture
def task_rest_recordings(monkeypatch):
    """Encode the run and sample number so every window can be traced."""
    opened = []

    def read_recording(filename, **kwargs):
        header = Path(filename)
        run = int(header.name.split("_run-")[1][:2])
        opened.append(header)
        info = mne.create_info(
            ["Cz", "ACC_X", "ACC_Y", "ACC_Z", "DeviceTrigger"], 1000, "eeg"
        )
        data = np.zeros((5, 90_000))
        data[0] = run * 100_000 + np.arange(data.shape[1])
        raw = mne.io.RawArray(data, info, verbose=False)
        if "task-task" in header.name:
            onsets = np.arange(40, dtype=float) + 30
            if run == 5:
                onsets[20] -= 0.028  # Match the overlap in the bundled recording.
            raw.set_annotations(mne.Annotations(onsets, 0, "task"))
        return raw

    monkeypatch.setattr(mne.io, "read_raw_brainvision", read_recording)
    # A high-pass filter would remove the run ID from this synthetic signal.
    monkeypatch.setattr(mne.io.BaseRaw, "filter", lambda self, **kwargs: self)
    return opened


def test_task_rest_holds_out_complete_runs(task_rest_recordings):
    """Keep both classes of each run, including overlapping windows, together."""
    train, y_train, test, y_test = load_basic_classification_problem()
    for X, y, runs in [(train, y_train, [1, 2, 3]), (test, y_test, [4, 5, 6])]:
        assert X.shape == (240, 1, 1000)
        np.testing.assert_array_equal(y, ["task"] * 120 + ["rest"] * 120)
        np.testing.assert_array_equal(X[:, 0, 0] // 100_000, np.repeat(runs * 2, 40))
        np.testing.assert_array_equal(X[[0, 120], 0, 0] % 100_000, [29_800, 30_000])
    np.testing.assert_array_equal(test[59, :, -28:], test[60, :, :28])


@pytest.mark.parametrize("split,runs", [("TRAIN", [1, 2, 3]), ("TEST", [4, 5, 6])])
def test_kdd_full_reads_only_requested_runs(
    task_rest_recordings, tmp_path, split, runs
):
    """The public loader must use the same split without reading the other runs."""
    X, y = load_kdd_full_example(split=split, path=tmp_path)
    assert all(header.is_relative_to(tmp_path) for header in task_rest_recordings)
    assert [int(h.name.split("_run-")[1][:2]) for h in task_rest_recordings] == runs * 2
    np.testing.assert_array_equal(y, ["task"] * 120 + ["rest"] * 120)
    np.testing.assert_array_equal(X[:, 0, 0] // 100_000, np.repeat(runs * 2, 40))


def test_kdd_archived_example(tmp_path, monkeypatch):
    """The packaged tutorial files are available outside the datasets directory."""
    monkeypatch.chdir(tmp_path)
    X, y, info = load_kdd_example(split="TRAIN", return_metadata=True)
    assert X.shape == (40, 4, 100)
    np.testing.assert_array_equal(y, ["task"] * 20 + ["rest"] * 20)
    assert info["classlabel"] is True


def test_kdd_full_combines_splits_only_when_requested(task_rest_recordings):
    """A mistyped split must never silently include held-out recordings."""
    with pytest.raises(ValueError, match="split"):
        load_kdd_full_example(split="TRIAN")
    assert not task_rest_recordings
    X, y = load_kdd_full_example()
    assert X.shape == (480, 1, 1000)
    np.testing.assert_array_equal(y, (["task"] * 120 + ["rest"] * 120) * 2)
    np.testing.assert_array_equal(
        X[:, 0, 0] // 100_000, np.repeat([1, 2, 3] * 2 + [4, 5, 6] * 2, 40)
    )


def create_recording(
    root,
    subject="01",
    session="01",
    task="rest",
    acq=None,
    run="01",
    n_times=100,
    sfreq=100,
    ch_names=("EEG01", "EEG02"),
):
    """Create a synthetic EDF recording in a BIDS-like directory."""
    eeg_dir = root / f"sub-{subject}"

    if session is not None:
        eeg_dir /= f"ses-{session}"

    eeg_dir /= "eeg"
    eeg_dir.mkdir(parents=True, exist_ok=True)

    entities = [f"sub-{subject}"]

    if session is not None:
        entities.append(f"ses-{session}")
    if task is not None:
        entities.append(f"task-{task}")
    if acq is not None:
        entities.append(f"acq-{acq}")
    if run is not None:
        entities.append(f"run-{run}")

    filepath = eeg_dir / ("_".join(entities) + "_eeg.edf")

    rng = np.random.default_rng(42)
    data = rng.standard_normal((len(ch_names), n_times)) * 1e-5

    info = mne.create_info(
        ch_names=list(ch_names),
        sfreq=sfreq,
        ch_types=["eeg"] * len(ch_names),
    )
    raw = mne.io.RawArray(data, info)
    raw.export(filepath, fmt="edf", overwrite=True)

    return filepath


def test_equal_length_recordings(tmp_path):
    """Return a 3D array when recordings are compatible."""
    create_recording(tmp_path, run="01", sfreq=100, ch_names=("EEG01", "EEG02"))
    create_recording(tmp_path, run="02", sfreq=100, ch_names=("EEG01", "EEG02"))

    X, metadata = load_bids_data(path=tmp_path)

    assert isinstance(X, np.ndarray)
    assert X.shape == (2, 2, 100)
    assert len(metadata) == 2
    assert all(recording.shape == (2, 100) for recording in X)
    assert metadata[0]["channel_names"] == metadata[1]["channel_names"]
    assert metadata[0]["sampling_frequency"] == pytest.approx(
        metadata[1]["sampling_frequency"]
    )


def test_unequal_length_recordings(tmp_path):
    """Return 2D arrays in a list when recording lengths differ."""
    create_recording(tmp_path, run="01", n_times=100)
    create_recording(tmp_path, run="02", n_times=200)

    X, metadata = load_bids_data(path=tmp_path)

    assert isinstance(X, list)
    assert len(X) == 2
    assert [recording.shape for recording in X] == [
        (2, 100),
        (2, 200),
    ]
    assert len(metadata) == 2


def test_different_channel_names(tmp_path):
    """Return 2D arrays when channel names differ."""
    create_recording(tmp_path, run="01", ch_names=("EEG01", "EEG02"))
    create_recording(tmp_path, run="02", ch_names=("EEG01", "EEG03"))

    X, metadata = load_bids_data(path=tmp_path)

    assert isinstance(X, list)
    assert len(X) == 2
    assert all(recording.shape == (2, 100) for recording in X)
    assert metadata[0]["channel_names"] != metadata[1]["channel_names"]


def test_different_channel_order(tmp_path):
    """Return 2D arrays when channel order differs."""
    create_recording(tmp_path, run="01", ch_names=("EEG01", "EEG02"))
    create_recording(tmp_path, run="02", ch_names=("EEG02", "EEG01"))

    X, metadata = load_bids_data(path=tmp_path)

    assert isinstance(X, list)
    assert len(X) == 2
    assert all(recording.shape == (2, 100) for recording in X)
    assert metadata[0]["channel_names"] != metadata[1]["channel_names"]


def test_different_sampling_frequencies(tmp_path):
    """Return 2D arrays when sampling frequencies differ."""
    create_recording(tmp_path, run="01", sfreq=100)
    create_recording(tmp_path, run="02", sfreq=200)

    X, metadata = load_bids_data(path=tmp_path)

    assert isinstance(X, list)
    assert len(X) == 2
    assert all(recording.ndim == 2 for recording in X)
    assert all(recording.shape[0] == 2 for recording in X)
    assert metadata[0]["sampling_frequency"] == pytest.approx(100.0)
    assert metadata[1]["sampling_frequency"] == pytest.approx(200.0)


def test_multiple_subjects_sessions_and_runs(tmp_path):
    """Load recordings across subjects, sessions, and runs."""
    create_recording(tmp_path, subject="01", session="01", task="rest", run="01")
    create_recording(tmp_path, subject="01", session="02", task="rest", run="01")
    create_recording(tmp_path, subject="02", session="01", task="task", run="01")
    create_recording(tmp_path, subject="02", session="01", task="task", run="02")

    X, metadata = load_bids_data(path=tmp_path)

    assert len(X) == 4
    assert len(metadata) == 4

    entities = {(m["subject"], m["session"], m["task"], m["run"]) for m in metadata}

    assert entities == {
        ("01", "01", "rest", "01"),
        ("01", "02", "rest", "01"),
        ("02", "01", "task", "01"),
        ("02", "01", "task", "02"),
    }


def test_subject_session_task_and_run_selection(tmp_path):
    """Load only recordings matching all supplied selection criteria."""
    create_recording(tmp_path, subject="01", session="01", task="rest", run="01")
    create_recording(tmp_path, subject="01", session="02", task="task", run="02")
    create_recording(tmp_path, subject="02", session="02", task="task", run="02")

    X, metadata = load_bids_data(
        path=tmp_path,
        subjects=["01"],
        sessions=["02"],
        tasks=["task"],
        runs=["02"],
    )

    assert len(X) == 1
    assert len(metadata) == 1
    assert metadata[0]["subject"] == "01"
    assert metadata[0]["session"] == "02"
    assert metadata[0]["task"] == "task"
    assert metadata[0]["run"] == "02"


def test_acquisition_selection(tmp_path):
    """Filter recordings by acquisition identifier."""
    create_recording(tmp_path, acq="standard", run="01")
    create_recording(tmp_path, acq="alternate", run="02")

    X, metadata = load_bids_data(path=tmp_path, acqs=["alternate"])

    assert len(X) == 1
    assert metadata[0]["acq"] == "alternate"
    assert metadata[0]["run"] == "02"


def test_metadata_matches_recordings(tmp_path):
    """Verify metadata for every loaded recording."""
    create_recording(tmp_path, subject="01", session="01", task="rest", run="01")
    create_recording(tmp_path, subject="02", session="02", task="task", run="02")

    X, metadata = load_bids_data(path=tmp_path)
    recordings = X if isinstance(X, list) else list(X)

    assert len(recordings) == len(metadata)

    for recording, item in zip(recordings, metadata):
        assert recording.ndim == 2
        assert recording.shape[0] == len(item["channel_names"])
        assert item["sampling_frequency"] == pytest.approx(100.0)
        assert item["filename"].endswith("_eeg.edf")
        assert os.path.isfile(tmp_path / item["filepath"])
        assert item["filepath"].endswith(item["filename"])
        assert item["subject"] is not None
        assert item["task"] is not None
        assert item["run"] is not None


def test_sessionless_recording(tmp_path):
    """Load a recording without a session directory."""
    create_recording(tmp_path, subject="01", session=None, task="rest", run="01")

    X, metadata = load_bids_data(path=tmp_path)

    assert len(X) == 1
    assert metadata[0]["subject"] == "01"
    assert metadata[0]["session"] is None


def test_optional_bids_entities_are_none(tmp_path):
    """Record absent optional BIDS entities as None."""
    create_recording(
        tmp_path,
        session=None,
        task="rest",
        acq=None,
        run=None,
    )

    X, metadata = load_bids_data(path=tmp_path)

    assert len(X) == 1
    assert metadata[0]["session"] is None
    assert metadata[0]["task"] == "rest"
    assert metadata[0]["acq"] is None
    assert metadata[0]["run"] is None


def test_custom_formatts(tmp_path):
    """Raise ValueError when no recordings match the specified file extensions."""
    create_recording(tmp_path)

    with pytest.raises(ValueError, match="No EEG recordings found"):
        load_bids_data(path=tmp_path, formatts=(".vhdr",))


def test_no_matching_recordings(tmp_path):
    """Raise ValueError when selection criteria match no recordings."""
    create_recording(tmp_path, task="rest")

    with pytest.raises(ValueError, match="No EEG recordings found"):
        load_bids_data(path=tmp_path, tasks=["task"])


def test_empty_dataset(tmp_path):
    """Raise ValueError when the dataset contains no EEG recordings."""
    with pytest.raises(ValueError, match="No EEG recordings found"):
        load_bids_data(path=tmp_path)


def test_empty_selection(tmp_path):
    """Raise ValueError when an empty selection matches no recordings."""
    create_recording(tmp_path)

    with pytest.raises(ValueError, match="No EEG recordings found"):
        load_bids_data(path=tmp_path, subjects=["99"])


def test_single_recording(tmp_path):
    """Return a 3D array for one compatible recording."""
    create_recording(tmp_path)

    X, metadata = load_bids_data(path=tmp_path)

    assert isinstance(X, np.ndarray)
    assert X.shape == (1, 2, 100)
    assert len(metadata) == 1


def test_relative_dataset_path(tmp_path, monkeypatch):
    """Resolve a relative dataset path from the current directory."""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    create_recording(dataset_dir)

    monkeypatch.chdir(tmp_path)
    X, metadata = load_bids_data(path="dataset")

    assert len(X) == 1
    assert len(metadata) == 1
    assert os.path.isfile(dataset_dir / metadata[0]["filepath"])


@pytest.mark.parametrize(
    "name, present",
    [
        ("subjects", "01"),
        ("sessions", "01"),
        ("tasks", "rest"),
        ("acqs", "standard"),
        ("runs", "01"),
    ],
)
def test_unmatched_filter_values_fail_before_reading(
    tmp_path, monkeypatch, name, present
):
    """A partly valid filter must name all unmatched values before decoding."""
    create_recording(tmp_path, acq="standard")

    def unexpected_read(*args, **kwargs):
        raise AssertionError("Selection was not validated before reading")

    monkeypatch.setattr("aeon_neuro.datasets.load_bids.read_raw_bids", unexpected_read)
    with pytest.raises(ValueError) as caught:
        load_bids_data(tmp_path, **{name: [present, "missing", "typo"]})
    message = str(caught.value)
    assert all(value in message for value in (name, "missing", "typo", present))


def test_zero_padding_is_not_silently_corrected(tmp_path, monkeypatch):
    """Exact source identifiers distinguish sub-1 from sub-01."""
    create_recording(tmp_path, subject="1")
    create_recording(tmp_path, subject="2")

    def unexpected_read(*args, **kwargs):
        raise AssertionError("A partly matched selection reached the reader")

    monkeypatch.setattr("aeon_neuro.datasets.load_bids.read_raw_bids", unexpected_read)
    with pytest.raises(ValueError) as caught:
        load_bids_data(tmp_path, subjects=["01", "2"])
    assert "subjects" in str(caught.value) and "01" in str(caught.value)
    assert "dataset values" in str(caught.value)


def test_empty_combined_selection_lists_each_missing_filter(tmp_path):
    """An empty intersection reports every requested filter without guessing."""
    create_recording(tmp_path, subject="01", task="rest")
    with pytest.raises(ValueError) as caught:
        load_bids_data(tmp_path, subjects=["missing-person"], tasks=["missing-task"])
    assert all(
        text in str(caught.value)
        for text in ["subjects", "tasks", "missing-person", "missing-task"]
    )


def test_filter_values_need_matches_not_every_combination(tmp_path):
    """Valid scalar/list filters do not require a full Cartesian product."""
    create_recording(tmp_path, subject="01", session="01")
    create_recording(tmp_path, subject="02", session="02")
    X, metadata = load_bids_data(
        tmp_path, subjects=["01", "02"], sessions=["01", "02"], tasks="rest"
    )
    assert len(X) == len(metadata) == 2
