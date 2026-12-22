"""Exercise source inspection and selected reading with small EEG-BIDS datasets."""

import hashlib
import json
import os
import shutil
from copy import deepcopy

import edfio
import mne
import numpy as np
import pytest
from mne_bids import BIDSPath
from scipy.io import savemat

from aeon_neuro.datasets import (
    BIDSInspectionReport,
    EEGDatasetInfo,
    inspect_bids_eeg,
    load_bids_dataset,
    make_event_cases,
)
from aeon_neuro.datasets import _bids_input as adapter
from aeon_neuro.utils.bids import convert_eeg_to_bids


@pytest.fixture
def bids(tmp_path, request):
    """Use inherited EEG metadata, explicit subjects and distinguishable samples."""
    (tmp_path / "dataset_description.json").write_text(
        '{"Name":"Generated EEG","BIDSVersion":"1.9.0"}'
    )
    (tmp_path / "task-imagery_eeg.json").write_text(
        '{"SamplingFrequency":32,"RecordingDuration":8}'
    )
    (tmp_path / "participants.tsv").write_text(
        "participant_id\tcohort\nsub-01\tcontrol\nsub-02\tpatient\n"
    )
    extension = getattr(request, "param", "bdf")
    signal_type, writer = (
        (edfio.BdfSignal, edfio.Bdf)
        if extension == "bdf"
        else (edfio.EdfSignal, edfio.Edf)
    )
    paths = []
    for subject in ("01", "02"):
        stem = tmp_path / f"sub-{subject}/eeg/sub-{subject}_task-imagery"
        stem.parent.mkdir(parents=True)
        path = stem.with_name(stem.name + f"_eeg.{extension}")
        values = np.random.default_rng(int(subject)).normal(size=(2, 256))
        writer(
            [
                signal_type(row, 32, label=name, physical_dimension="uV")
                for row, name in zip(values, ("C3", "C4"))
            ]
        ).write(path)
        stem.with_name(stem.name + "_channels.tsv").write_text(
            "name\ttype\tunits\nC3\tEEG\tuV\nC4\tEEG\tuV\n"
        )
        # Keep BOM reader coverage independent of the host's default encoding.
        stem.with_name(stem.name + "_events.tsv").write_text(
            "\ufeffonset\tduration\ttrial_type\tsample\n"
            "1\t2\tleft\t32\n4\t2\tright\t128\n",
            encoding="utf-8",
        )
        paths.append(path)
    return tmp_path, paths


def test_inspection_and_metadata_view_never_read_or_hash_signals(bids, monkeypatch):
    """Headers/tables suffice and the saved catalogue survives unavailable signals."""
    root, paths = bids
    original_hash = adapter._hash

    def metadata_hash(path):
        assert path.suffix != ".bdf", "Signal hash during inspection"
        return original_hash(path)

    def unexpected_read(*args, **kwargs):
        raise AssertionError("Sample decoding before explicit materialization")

    monkeypatch.setattr(adapter, "_hash", metadata_hash)
    monkeypatch.setattr(mne.io.BaseRaw, "get_data", unexpected_read)
    report = inspect_bids_eeg(root).to_dict()
    assert report["ready"] and len(report["recordings"]) == 2
    first = report["recordings"][0]
    assert first["participant.cohort"] == "control"
    assert (
        first["metadata_origins"]["fields"]["SamplingFrequency"]
        == "task-imagery_eeg.json"
    )
    assert first["session"] is None
    assert report["events"][0]["sample"] == "32"
    assert all(issue["severity"] == "warning" for issue in report["issues"])
    for path in paths:
        path.unlink()
    saved = json.loads(json.dumps(report))
    info = EEGDatasetInfo(saved)
    assert len(info) == 2 and len(info.events) == 4
    assert info.to_dict() == saved


def test_selection_reads_only_chosen_source_and_exact_samples(bids, monkeypatch):
    """Opening a selected source preserves samples and owns only its handle."""
    root, paths = bids
    report = inspect_bids_eeg(root).to_dict()
    selected = report["recordings"][-1]
    selected["expected_sha256"] = adapter._hash(paths[-1])
    opened = []
    original = adapter.load_eeg_to_mne

    def watched(path, **kwargs):
        opened.append(path)
        return original(path, **kwargs)

    monkeypatch.setattr(adapter, "load_eeg_to_mne", watched)
    with adapter._open_bids_eeg_recording(root, selected) as raw:
        values = raw.get_data(picks=["C4", "C3"], start=144, stop=176)
    assert opened == [paths[-1]]
    with original(paths[-1], preload=False, verbose=False) as raw:
        np.testing.assert_array_equal(
            values, raw.get_data(picks=["C4", "C3"], start=144, stop=176)
        )
    subset = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    assert subset["source_ids"] == [paths[0].relative_to(root).as_posix()]


@pytest.mark.parametrize(
    "samples, warns",
    [(254, True), (255, False), (256, False), (257, False), (258, True)],
)
def test_recording_duration_allows_one_sample(bids, samples, warns):
    """Accept the final sample's timestamp as well as the full duration."""
    root, _ = bids
    metadata = {"SamplingFrequency": 32, "RecordingDuration": samples / 32}
    (root / "task-imagery_eeg.json").write_text(json.dumps(metadata))

    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    assert report["ready"]
    assert report["recordings"][0]["eeg_metadata"]["RecordingDuration"] == samples / 32
    assert (
        any(issue["code"] == "duration_mismatch" for issue in report["issues"]) == warns
    )


@pytest.mark.parametrize(
    "fault",
    ["channels", "rate", "sample_alias", "ambiguous", "sidecar_tie", "bad_header"],
)
def test_blockers_preserve_catalogue_for_review(bids, fault):
    """Keep inspected recordings visible when a different recording blocks loading."""
    root, paths = bids
    stem = paths[-1].name.removesuffix("_eeg.bdf")
    if fault == "channels":
        paths[-1].with_name(stem + "_channels.tsv").write_text("name\nC4\nC3\n")
    elif fault == "rate":
        paths[-1].with_suffix(".json").write_text('{"SamplingFrequency":64}')
    elif fault == "sample_alias":
        paths[-1].with_name(stem + "_events.tsv").write_text(
            "onset\tduration\tsample\tonset_sample\n1\t2\t32\t33\n"
        )
    elif fault == "ambiguous":
        (root / "eeg.json").write_text('{"SamplingFrequency":32}')
    elif fault == "sidecar_tie":
        paths[-1].with_name(stem + "_channels.tsv").unlink()
        paths[-1].rename(
            paths[-1].with_name("sub-02_task-imagery_acq-a_run-01_eeg.bdf")
        )
        for name in [
            "sub-02_task-imagery_acq-a_channels.tsv",
            "sub-02_task-imagery_run-01_channels.tsv",
        ]:
            paths[-1].with_name(name).write_text("name\ttype\nC3\tEEG\nC4\tEEG\n")
    else:
        paths[-1].rename(paths[-1].with_suffix(".vhdr"))
    report = inspect_bids_eeg(root).to_dict()
    assert not report["ready"]
    assert len(report["source_ids"]) == 2
    if fault == "ambiguous":
        assert report["recordings"] is None and report["events"] is None
    else:
        good_id, blocked_id = report["source_ids"]
        assert [entry["recording_id"] for entry in report["recordings"]] == [good_id]
        assert {row["recording_id"] for row in report["events"]} == {good_id}
        published = report["unverified_event_tables"][blocked_id]["rows"][0]
        assert published["onset"] == "1" and "bids_onset_sample" not in published
        with pytest.raises(ValueError, match="metadata must be ready"):
            load_bids_dataset(root)
    errors = [issue for issue in report["issues"] if issue["severity"] == "error"]
    assert errors and errors[0]["message"]


def test_optional_tables_remain_unknown_instead_of_inferred(bids):
    """Recording targets can still use known headers when no event table exists."""
    root, paths = bids
    for path in paths:
        path.with_name(path.name.removesuffix("_eeg.bdf") + "_events.tsv").unlink()
    (root / "participants.tsv").unlink()
    report = inspect_bids_eeg(root).to_dict()
    assert report["ready"] and report["events"] == []
    assert {issue["code"] for issue in report["issues"]} >= {
        "events_missing",
        "participants_missing",
        "quality_unreviewed",
    }
    assert "participant.cohort" not in report["recordings"][0]


def test_recording_reopens_after_touch_or_copy_without_timestamps(
    bids, tmp_path_factory
):
    """A saved descriptor can be used after touching files or moving to a copy."""
    root, paths = bids
    descriptor = inspect_bids_eeg(root, subjects=["01"]).to_dict()["recordings"][0]
    channels = root / descriptor["sidecar_paths"]["channels"]
    for path in (paths[0], channels):
        stat = path.stat()
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))

    copied = tmp_path_factory.mktemp("copied-bids") / "source"
    shutil.copytree(root, copied, copy_function=shutil.copyfile)
    for directory in (root, copied):
        with adapter._open_bids_eeg_recording(directory, descriptor) as raw:
            assert raw.n_times == descriptor["n_samples"]


@pytest.mark.parametrize("changed", ["signal", "metadata", "checksum", "version"])
def test_stale_or_untrusted_sources_fail_before_decode(bids, monkeypatch, changed):
    """Saved file snapshots and optional content checks precede the reader."""
    root, paths = bids
    descriptor = deepcopy(inspect_bids_eeg(root).to_dict()["recordings"][0])
    if changed == "signal":
        with paths[0].open("ab") as stream:
            stream.write(b"x")
    elif changed == "metadata":
        path = root / "participants.tsv"
        stat = path.stat()
        path.write_bytes(path.read_bytes().replace(b"control", b"changed"))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    elif changed == "checksum":
        descriptor["expected_sha256"] = hashlib.sha256(b"wrong source").hexdigest()
    else:
        descriptor["bids_source"]["version"] = 2

    def unexpected(*args, **kwargs):
        raise AssertionError("Stale source reached the decoder")

    monkeypatch.setattr(adapter, "load_eeg_to_mne", unexpected)
    with pytest.raises(ValueError):
        adapter._open_bids_eeg_recording(root, descriptor)


def test_no_matching_sources_is_an_explicit_blocker(bids):
    """A wrong selection is distinguishable from an empty valid dataset."""
    report = inspect_bids_eeg(bids[0], subjects=["99"]).to_dict()
    assert not report["ready"] and report["source_ids"] == []
    assert report["issues"][0]["code"] == "selection_failed"


def test_partial_filter_mismatch_blocks_before_header_inspection(bids, monkeypatch):
    """The adapter shares the existing loader's strict selection boundary."""

    def unexpected(*args, **kwargs):
        raise AssertionError("Partial selection reached a source header")

    monkeypatch.setattr(adapter, "load_eeg_to_mne", unexpected)
    report = inspect_bids_eeg(bids[0], subjects=["01", "typo"]).to_dict()
    assert not report["ready"] and report["recordings"] is None
    assert "typo" in report["issues"][0]["message"]


@pytest.mark.parametrize("bids", ["edf"], indirect=True)
def test_edf_sources_use_the_same_metadata_and_reader_boundary(bids):
    """Both advertised single-file encodings use the shared source opener."""
    root, _ = bids
    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    assert report["ready"] and report["source_ids"][0].endswith(".edf")
    with adapter._open_bids_eeg_recording(root, report["recordings"][0]) as raw:
        assert raw.get_data(start=48, stop=80).shape == (2, 32)


def test_converted_brainvision_exposes_labels_and_tracks_companions(tmp_path):
    """Inspect a real conversion and verify every linked file on reopen."""
    pytest.importorskip("pybv")
    raw = mne.io.RawArray(
        np.arange(512).reshape(2, 256) * 1e-7,
        mne.create_info(["C3", "C4"], 32, "eeg"),
        verbose=False,
    )
    raw.set_annotations(mne.Annotations([1, 4], [0, 0], ["target", "standard"]))
    destination = BIDSPath(root=tmp_path, subject="01", task="oddball", datatype="eeg")
    entry = convert_eeg_to_bids(
        raw, destination, format="BrainVision", allow_preload=True
    ).fpath

    report = inspect_bids_eeg(tmp_path).to_dict()
    assert report["ready"], report["issues"]
    assert [row["trial_type"] for row in report["events"]] == ["target", "standard"]
    descriptor = report["recordings"][0]
    snapshots = descriptor["bids_source"]["files"]
    binary, markers = entry.with_suffix(".eeg"), entry.with_suffix(".vmrk")
    assert "sha256" in snapshots[entry.relative_to(tmp_path).as_posix()]
    assert "sha256" in snapshots[markers.relative_to(tmp_path).as_posix()]
    assert "sha256" not in snapshots[binary.relative_to(tmp_path).as_posix()]
    with adapter._open_bids_eeg_recording(tmp_path, descriptor) as reopened:
        assert not reopened.preload
        np.testing.assert_allclose(reopened.get_data(), raw.get_data(), atol=1e-11)

    incomplete = deepcopy(descriptor)
    incomplete["bids_source"]["files"].pop(binary.relative_to(tmp_path).as_posix())
    with pytest.raises(ValueError, match="omits recording file"):
        adapter._open_bids_eeg_recording(tmp_path, incomplete)
    marker_bytes = markers.read_bytes()
    markers.write_bytes(b"X" + marker_bytes[1:])
    with pytest.raises(ValueError, match=r"Inspected source changed: .*\.vmrk"):
        adapter._open_bids_eeg_recording(tmp_path, descriptor)
    markers.write_bytes(marker_bytes)
    entry.write_bytes(
        entry.read_bytes().replace(binary.name.encode(), b"../outside.eeg")
    )
    with pytest.raises(ValueError, match="Invalid .eeg companion reference"):
        adapter._open_bids_eeg_recording(tmp_path, descriptor)


def _link(path, target):
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        pytest.skip("Creating symlinks requires Windows Developer Mode or privileges")


@pytest.mark.parametrize("linked", ["signal", "subject"])
def test_shared_storage_requires_explicit_roots(bids, tmp_path_factory, linked):
    """Replay uses the caller's storage roots and retains the BIDS paths."""
    root, paths = bids
    path = paths[0] if linked == "signal" else root / "sub-01"
    storage = tmp_path_factory.mktemp("shared")
    target = path.rename(storage / path.name)
    _link(path, target)

    blocked = inspect_bids_eeg(root)
    assert not blocked.ready
    assert blocked.recordings[0].entities["subject"] == "02"
    assert any("outside the BIDS root" in issue.message for issue in blocked.issues)
    if linked == "signal":
        table = blocked.unverified_event_tables[blocked.source_ids[0]]
        assert [row["trial_type"] for row in table.rows] == ["left", "right"]

    report = inspect_bids_eeg(root, external_roots=[storage])
    assert report.ready, report.issues
    assert report.source_ids == blocked.source_ids
    with pytest.raises(ValueError, match="outside the BIDS root"):
        load_bids_dataset(root, report=report)
    X, info = load_bids_dataset(root, report=report, external_roots=[storage])
    assert X.shape == (2, 2, 256)
    assert info.source_ids == report.source_ids

    new_storage = tmp_path_factory.mktemp("moved")
    path.unlink()
    target = target.rename(new_storage / target.name)
    _link(path, target)
    with pytest.raises(ValueError, match="outside the BIDS root"):
        load_bids_dataset(root, report=report, external_roots=[storage])


def test_shared_storage_checks_companions(bids, tmp_path_factory):
    """EEGLAB sample links follow the same rule as the SET entry file."""
    root, _ = bids
    entry, _ = _add_eeglab(root, layout="split")
    binary = entry.with_suffix(".fdt")
    storage = tmp_path_factory.mktemp("shared")
    _link(binary, binary.rename(storage / binary.name))
    report = inspect_bids_eeg(root, subjects="03", external_roots=[storage])
    assert report.ready, report.issues
    X, _ = load_bids_dataset(root, subjects="03", external_roots=[storage])
    assert X.shape == (1, 2, 256)
    with pytest.raises(ValueError, match=r"outside the BIDS root.*\.fdt"):
        load_bids_dataset(root, report=report)


def _add_eeglab(root, *, layout, trials=1, reference=None):
    entry = root / "sub-03/eeg/sub-03_task-imagery_eeg.set"
    entry.parent.mkdir(parents=True)
    values = np.arange(512, dtype="<f4").reshape(2, 256)
    data = values
    if layout != "embedded":
        binary = entry.with_suffix(".fdt")
        values.T.tofile(binary)
        data = reference or ("original.fdt" if layout == "renamed" else binary.name)
    savemat(
        entry,
        {
            "data": data,
            "nbchan": 2,
            "trials": trials,
            "pnts": 256,
            "srate": 32,
            "chanlocs": np.array([("C3",), ("C4",)], dtype=[("labels", object)]),
        },
        appendmat=False,
    )
    entry.with_name("sub-03_task-imagery_events.tsv").write_text(
        "onset\tduration\ttrial_type\n1\t0\ttarget\n4\t0\tstandard\n"
    )
    return entry, values


@pytest.mark.parametrize("layout", ["split", "embedded", "renamed"])
def test_eeglab_loads_with_bdf_and_preserves_label_sources(bids, layout):
    """Inspect and load both continuous SET layouts in the same catalogue as BDF."""
    root, _ = bids
    entry, values = _add_eeglab(root, layout=layout)
    entry.with_name("sub-03_task-imagery_channels.tsv").write_text(
        "name\ttype\tunits\nC3\tEEG\tuV\nC4\tEEG\tuV\n"
    )
    recording_id = entry.relative_to(root).as_posix()
    report = inspect_bids_eeg(root).to_dict()
    assert report["ready"], report["issues"]
    assert len(report["recordings"]) == 3
    assert [
        row["trial_type"]
        for row in report["events"]
        if row["recording_id"] == recording_id
    ] == ["target", "standard"]
    descriptor = report["recordings"][-1]
    snapshots = descriptor["bids_source"]["files"]
    assert ("sha256" in snapshots[recording_id]) == (layout != "embedded")
    signals, info = load_bids_dataset(root)
    assert signals.shape == (3, 2, 256) and info.source_ids[-1] == recording_id
    # The source table describes the microvolt ramp stored in the SET file.
    assert info.recordings[-1].channels[0]["units"] == "uV"
    assert info.units == ("V", "V")
    np.testing.assert_allclose(signals[-1], values.astype(float) * 1e-6)

    if layout != "embedded":
        binary = entry.with_suffix(".fdt")
        with binary.open("ab") as stream:
            stream.write(b"x")
        with pytest.raises(ValueError, match=r"Inspected source changed: .*\.fdt"):
            adapter._open_bids_eeg_recording(root, descriptor)


def test_epoched_eeglab_keeps_published_label_values(bids):
    """Sidecar labels stay explorable when the continuous loader is unavailable."""
    root, _ = bids
    entry, _ = _add_eeglab(root, layout="embedded", trials=2)
    recording_id = entry.relative_to(root).as_posix()
    (root / "task-imagery_events.json").write_text(
        '{"trial_type":{"Levels":{"target":"Target","standard":"Standard"}}}'
    )
    report = inspect_bids_eeg(root).to_dict()
    assert not report["ready"] and len(report["recordings"]) == 2
    assert any(
        issue["recording_id"] == recording_id
        and issue["code"] == "unsupported_recording"
        for issue in report["issues"]
    )
    published = report["unverified_event_tables"][recording_id]
    assert [row["trial_type"] for row in published["rows"]] == ["target", "standard"]
    assert published["metadata"]["trial_type"]["Levels"]["target"] == "Target"
    with pytest.raises(ValueError, match="require an epoch reader"):
        load_bids_dataset(root)


def test_eeglab_rejects_unsafe_links_before_decoding(bids, monkeypatch):
    """A same-stem FDT cannot mask an unsafe reference in the SET file."""
    root, _ = bids
    _add_eeglab(root, layout="split", reference="../outside.fdt")

    def unexpected(*args, **kwargs):
        raise AssertionError("The unsafe recording reached the decoder")

    monkeypatch.setattr(adapter, "load_eeg_to_mne", unexpected)
    report = inspect_bids_eeg(root, subjects="03").to_dict()
    assert not report["ready"]
    assert any(
        "Invalid .fdt companion reference" in i["message"] for i in report["issues"]
    )


def test_changed_header_closes_the_newly_owned_handle(bids, monkeypatch):
    """A descriptor/header mismatch must not leak its source handle."""
    root, paths = bids
    descriptor = inspect_bids_eeg(root).to_dict()["recordings"][0]
    descriptor["n_samples"] += 1
    raw = adapter.load_eeg_to_mne(paths[0], preload=False, verbose=False)
    closed = []
    close = raw.close

    def watched_close():
        closed.append(True)
        close()

    monkeypatch.setattr(raw, "close", watched_close)
    monkeypatch.setattr(adapter, "load_eeg_to_mne", lambda *args, **kwargs: raw)
    with pytest.raises(ValueError, match="header differs"):
        adapter._open_bids_eeg_recording(root, descriptor)
    assert closed == [True]


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_dataset_sidecars_retain_complete_population_and_selected_scope(bids, newline):
    """Selecting signals must not rewrite the population described by the source."""
    root, paths = bids
    readme = "# Generated study\nCaf\u00e9 metadata.\n"
    # Select the source bytes explicitly rather than inherit host text translation.
    (root / "README.md").write_text(readme, encoding="utf-8", newline=newline)
    dictionary = {"cohort": {"Levels": {"control": "Comparison group"}}}
    (root / "participants.json").write_text(json.dumps(dictionary), encoding="utf-8")
    report = inspect_bids_eeg(root, subjects=["02"]).to_dict()
    assert report["version"] == 2 and report["ready"]
    dataset = report["dataset"]
    assert dataset["description"] == json.loads(
        (root / "dataset_description.json").read_text()
    )
    assert dataset["readme"] == readme.replace("\n", newline)
    assert dataset["participants"] == {
        "columns": ["participant_id", "cohort"],
        "rows": [
            {"participant_id": "sub-01", "cohort": "control"},
            {"participant_id": "sub-02", "cohort": "patient"},
        ],
    }
    assert dataset["participants_json"] == dictionary
    assert dataset["selected_participants"] == ["sub-02"]
    assert dataset["paths"]["readme"] == "README.md"
    descriptor = report["recordings"][0]
    assert descriptor["filepath"] == paths[1].relative_to(root).as_posix()
    assert descriptor["participant.cohort"] == "patient"
    for name in [
        "dataset_description.json",
        "README.md",
        "participants.tsv",
        "participants.json",
    ]:
        assert (
            descriptor["bids_source"]["files"][name]["sha256"]
            == hashlib.sha256((root / name).read_bytes()).hexdigest()
        )


@pytest.mark.parametrize("column", [None, "sample", "onset_sample"])
def test_normalized_event_samples_preserve_original_columns(bids, column):
    """Export exact zero-based integers even if the source omitted sample indices."""
    root, paths = bids
    event_path = paths[0].with_name("sub-01_task-imagery_events.tsv")
    header = "onset\tduration\ttrial_type" + (f"\t{column}" if column else "")
    values = "1\tn/a\tleft" + ("\t32" if column else "")
    event_path.write_text(header + "\n" + values + "\n", encoding="utf-8")
    before = event_path.read_bytes()
    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    assert report["ready"]
    row = report["events"][0]
    assert type(row["bids_onset_sample"]) is int
    assert row["bids_onset_sample"] == 32
    assert row["onset"] == "1" and row["duration"] == "n/a"
    if column:
        assert row[column] == "32"
    assert event_path.read_bytes() == before


def test_declared_sample_index_base_replays_bids_events(bids):
    """Preserve published timing while resolving one-based sample coordinates."""
    root, paths = bids
    event_path = paths[0].with_name("sub-01_task-imagery_events.tsv")
    event_path.write_text(
        "onset\tduration\ttrial_type\tsample\tonset_sample\n"
        "1.0000\t0\tleft\t33\t32\n"
        "4.0312\t0\tright\t130\t129\n"
        "n/a\t0\tleft\t65\tn/a\n"
        "5.0000\t0\tright\tn/a\tn/a\n",
        encoding="utf-8",
    )
    original = event_path.read_bytes()
    selection = {"subjects": "01"}
    assert not inspect_bids_eeg(root, **selection).ready
    timing = {"field": "sample", "index_base": 1, "onset_tolerance": 0.00005}
    report = inspect_bids_eeg(root, **selection, event_timing=timing)
    assert report.ready, report.issues
    state = json.loads(json.dumps(report.to_dict()))
    restored = BIDSInspectionReport(state)
    assert restored.event_timing == timing
    X, info = load_bids_dataset(root, report=restored)
    assert X.shape == (1, 2, 256)
    assert info.to_dict()["bids_event_timing"] == timing
    assert [row["bids_event_sample"] for row in info.events] == [32, 129, 64, None]
    assert [row["bids_onset_sample"] for row in info.events] == [32, None, None, 160]
    assert (info.events[1]["sample"], info.events[1]["onset"]) == ("130", "4.0312")
    targets = info.events_for_cases()
    assert [row["source_event"] for row in targets] == info.events
    cases = make_event_cases(X, info, targets, tmin=0, tmax=1)
    assert [row["start_sample"] for row in cases] == [32, 129, 64, 160]
    assert event_path.read_bytes() == original
    fresh, fresh_info = load_bids_dataset(root, **selection, event_timing=timing)
    np.testing.assert_array_equal(fresh, X)
    assert fresh_info.events == info.events

    with pytest.raises(ValueError, match="before replay"):
        load_bids_dataset(root, report=restored, event_timing=timing)
    state["events"][1]["bids_event_sample"] = 130
    with pytest.raises(ValueError, match="Normalized event sample disagrees"):
        load_bids_dataset(root, report=BIDSInspectionReport(state))


@pytest.mark.parametrize(
    "sample, onset_sample, message",
    [
        ("131", "n/a", "declared index base"),
        ("130", "130", "resolved sample"),
        ("130.5", "n/a", "must be an integer"),
    ],
)
def test_declared_sample_index_base_rejects_other_conflicts(
    bids, sample, onset_sample, message
):
    """A declared convention still rejects contradictory source metadata."""
    root, paths = bids
    paths[0].with_name("sub-01_task-imagery_events.tsv").write_text(
        "onset\tduration\tsample\tonset_sample\n"
        f"4.0312\t0\t{sample}\t{onset_sample}\n",
        encoding="utf-8",
    )
    timing = {"field": "sample", "index_base": 1, "onset_tolerance": 0.00005}
    report = inspect_bids_eeg(root, subjects="01", event_timing=timing)
    assert not report.ready
    assert report.event_timing == timing
    assert any(
        issue.severity == "error" and message in issue.message
        for issue in report.issues
    )
    assert (
        report.unverified_event_tables[report.source_ids[0]].rows[0]["sample"] == sample
    )


@pytest.mark.parametrize(
    "change", [{"field": "onset"}, {"index_base": True}, {"onset_tolerance": -1}]
)
def test_declared_sample_index_base_rejects_invalid_options(bids, change):
    """Reject misspecified conventions before inspecting the files."""
    timing = {"field": "sample", "index_base": 1, "onset_tolerance": 0.00005}
    with pytest.raises(ValueError, match="event_timing"):
        inspect_bids_eeg(bids[0], event_timing=timing | change)


def test_declared_sample_index_base_preserves_reserved_source_columns(bids):
    """Only a chosen sample convention needs to reserve its output column."""
    root, paths = bids
    paths[0].with_name("sub-01_task-imagery_events.tsv").write_text(
        "onset\tduration\tsample\tbids_event_sample\n1\t0\t32\tpublished\n",
        encoding="utf-8",
    )
    report = inspect_bids_eeg(root, subjects="01")
    assert report.ready
    assert report.recordings[0].events[0]["bids_event_sample"] == "published"
    info = EEGDatasetInfo(report.to_dict())
    assert info.events_for_cases(label_column="sample")[0]["onset"] == 1
    timing = {"field": "sample", "index_base": 0, "onset_tolerance": 0}
    report = inspect_bids_eeg(root, subjects="01", event_timing=timing)
    assert not report.ready
    assert (
        report.unverified_event_tables[report.source_ids[0]].rows[0][
            "bids_event_sample"
        ]
        == "published"
    )


@pytest.mark.parametrize(
    "fault", ["json", "duplicate_participant", "readmes", "reserved_sample"]
)
def test_invalid_dataset_metadata_and_reserved_sample_block_inspection(bids, fault):
    """Never choose an attribution file or overwrite a source column silently."""
    root, paths = bids
    if fault == "json":
        (root / "participants.json").write_text("[]", encoding="utf-8")
    elif fault == "duplicate_participant":
        with (root / "participants.tsv").open("a", encoding="utf-8") as stream:
            stream.write("sub-02\tother\n")
    elif fault == "readmes":
        (root / "README").write_text("one", encoding="utf-8")
        (root / "README.md").write_text("two", encoding="utf-8")
    else:
        paths[0].with_name("sub-01_task-imagery_events.tsv").write_text(
            "onset\tduration\tbids_onset_sample\n1\t2\t32\n", encoding="utf-8"
        )
    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    assert not report["ready"]
    assert report["recordings"] is None and report["events"] is None
    assert report["source_ids"] == [paths[0].relative_to(root).as_posix()]


@pytest.fixture
def sidecars(bids):
    """Place geometry at subject scope and acquisition facts in scans.tsv."""
    root, paths = bids
    (root / "README.md").write_text("Generated study\n", encoding="utf-8")
    (root / "participants.json").write_text(
        '{"cohort":{"Description":"Group"}}', encoding="utf-8"
    )
    for path in paths:
        subject_dir = path.parent.parent
        subject = subject_dir.name
        (subject_dir / f"{subject}_electrodes.tsv").write_text(
            "name\tx\ty\tz\nC4\tn/a\t2\t3\nC3\t4\t5\t6\nREF\t7\t8\t9\n",
            encoding="utf-8",
        )
        (subject_dir / f"{subject}_coordsystem.json").write_text(
            '{"EEGCoordinateSystem":"Other","EEGCoordinateUnits":"mm",'
            '"EEGCoordinateSystemDescription":"Source frame"}',
            encoding="utf-8",
        )
        (subject_dir / f"{subject}_scans.tsv").write_text(
            "filename\tacq_time\tquality\n"
            "eeg/other_eeg.bdf\tn/a\tother\n"
            f"eeg/{path.name}\t2020-01-01T12:00:00\tn/a\n",
            encoding="utf-8",
        )
    return root, paths


def test_recording_sidecars_preserve_source_geometry_and_scan_identity(
    sidecars, monkeypatch
):
    """Geometry rows are source facts, not a channel permutation or a new montage."""
    root, paths = sidecars

    def unexpected_read(*args, **kwargs):
        raise AssertionError("Sample read during sidecar inspection")

    monkeypatch.setattr(mne.io.BaseRaw, "get_data", unexpected_read)
    original_hash = adapter._hash

    def metadata_hash(path):
        assert path.suffix not in (".bdf", ".edf")
        return original_hash(path)

    monkeypatch.setattr(adapter, "_hash", metadata_hash)
    report = inspect_bids_eeg(root).to_dict()
    assert report["ready"]
    first = report["recordings"][0]
    assert first["channel_names"] == ["C3", "C4"]
    assert [row["name"] for row in first["electrodes"]["rows"]] == ["C4", "C3", "REF"]
    assert first["electrodes"]["rows"][0]["x"] == "n/a"
    assert first["coordsystem"]["EEGCoordinateUnits"] == "mm"
    assert first["scan"]["row_index"] == 1
    assert first["scan"]["row"]["filename"] == f"eeg/{paths[0].name}"
    assert first["scan"]["row"]["quality"] == "n/a"
    assert first["sidecar_paths"]["coordsystem"] == "sub-01/sub-01_coordsystem.json"
    assert first["sidecar_paths"]["scans"] == "sub-01/sub-01_scans.tsv"
    for path in first["sidecar_paths"].values():
        assert (
            first["bids_source"]["files"][path]["sha256"]
            == hashlib.sha256((root / path).read_bytes()).hexdigest()
        )
    assert json.loads(json.dumps(report)) == report


@pytest.mark.parametrize(
    "name",
    [
        "README.md",
        "participants.json",
        "sub-01/sub-01_electrodes.tsv",
        "sub-01/sub-01_coordsystem.json",
        "sub-01/sub-01_scans.tsv",
    ],
)
def test_new_sidecar_changes_rejected_before_opening_signal(
    sidecars, monkeypatch, name
):
    """Every newly consumed metadata file participates in source replay checks."""
    root, _ = sidecars
    descriptor = inspect_bids_eeg(root).to_dict()["recordings"][0]
    with (root / name).open("a", encoding="utf-8") as stream:
        stream.write("\n")

    def unexpected(*args, **kwargs):
        raise AssertionError("Changed metadata reached signal opening")

    monkeypatch.setattr(adapter, "load_eeg_to_mne", unexpected)
    with pytest.raises(ValueError, match="Inspected source changed"):
        adapter._open_bids_eeg_recording(root, descriptor)


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate_scan",
        "missing_filename",
        "invalid_coordinates",
        "ambiguous_geometry",
        "electrode_columns",
    ],
)
def test_malformed_or_ambiguous_recording_sidecars_block_catalogue(sidecars, fault):
    """A recording with unresolved sidecar identity cannot disappear silently."""
    root, paths = sidecars
    directory = paths[0].parent.parent
    if fault == "duplicate_scan":
        with (directory / "sub-01_scans.tsv").open("a", encoding="utf-8") as stream:
            stream.write(f"eeg/{paths[0].name}\tn/a\tduplicate\n")
    elif fault == "missing_filename":
        (directory / "sub-01_scans.tsv").write_text("acq_time\nn/a\n", encoding="utf-8")
    elif fault == "invalid_coordinates":
        (directory / "sub-01_coordsystem.json").write_text("[]", encoding="utf-8")
    elif fault == "electrode_columns":
        (directory / "sub-01_electrodes.tsv").write_text(
            "name\tx\nC3\t1\n", encoding="utf-8"
        )
    else:
        data = (directory / "sub-01_electrodes.tsv").read_text(encoding="utf-8")
        (directory / "sub-01_electrodes.tsv").unlink()
        for space in ("A", "B"):
            (directory / f"sub-01_space-{space}_electrodes.tsv").write_text(
                data, encoding="utf-8"
            )
    report = inspect_bids_eeg(root).to_dict()
    assert not report["ready"]
    assert [entry["recording_id"] for entry in report["recordings"]] == [
        paths[1].relative_to(root).as_posix()
    ]
    assert any(
        issue["recording_id"].endswith(paths[0].name)
        for issue in report["issues"]
        if issue["severity"] == "error"
    )


def test_absent_optional_metadata_stays_unknown(bids):
    """Absent geometry does not become inferred sensor positions or quality."""
    root, _ = bids
    report = inspect_bids_eeg(root).to_dict()
    assert report["ready"]
    assert report["dataset"]["readme"] is None
    assert report["dataset"]["participants_json"] is None
    first = report["recordings"][0]
    assert (
        first["electrodes"] is None
        and first["coordsystem"] is None
        and first["scan"] is None
    )
    assert first["sidecar_paths"]["scans"] is None


def test_missing_coordinate_units_and_scan_row_remain_explicit(sidecars):
    """Incomplete optional facts stay available with diagnostics for consumers."""
    root, paths = sidecars
    directory = paths[0].parent.parent
    (directory / "sub-01_coordsystem.json").write_text("{}", encoding="utf-8")
    (directory / "sub-01_scans.tsv").write_text(
        "filename\tacq_time\neeg/other_eeg.bdf\tn/a\n", encoding="utf-8"
    )
    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    assert report["ready"]
    first = report["recordings"][0]
    assert first["coordsystem"] == {} and first["scan"] is None
    assert {issue["code"] for issue in report["issues"]} >= {
        "coordinate_units_missing",
        "scan_row_missing",
    }


def test_changed_metadata_during_read_is_rejected(bids, monkeypatch):
    """A saved checksum must not describe different bytes from the parsed values."""
    root, _ = bids
    original = adapter._table

    def changed(path):
        result = original(path)
        if path.name == "participants.tsv":
            with path.open("a", encoding="utf-8") as stream:
                stream.write("sub-03\tnew\n")
        return result

    monkeypatch.setattr(adapter, "_table", changed)
    report = inspect_bids_eeg(root).to_dict()
    assert not report["ready"] and report["dataset"] is None
    assert "Metadata changed during inspection" in report["issues"][-1]["message"]


def test_coordinate_system_matches_the_electrode_space(sidecars):
    """A single electrode space must not acquire another space's units/frame."""
    root, paths = sidecars
    directory = paths[0].parent.parent
    (directory / "sub-01_electrodes.tsv").rename(
        directory / "sub-01_space-A_electrodes.tsv"
    )
    (directory / "sub-01_coordsystem.json").rename(
        directory / "sub-01_space-A_coordsystem.json"
    )
    (directory / "sub-01_space-B_coordsystem.json").write_text(
        '{"EEGCoordinateUnits":"m"}', encoding="utf-8"
    )
    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    assert report["ready"]
    first = report["recordings"][0]
    assert first["coordsystem"]["EEGCoordinateUnits"] == "mm"
    assert first["sidecar_paths"]["coordsystem"].endswith("space-A_coordsystem.json")
    assert "sub-01/sub-01_space-B_coordsystem.json" not in first["bids_source"]["files"]


def test_scans_are_scoped_to_the_recording_session(sidecars):
    """A subject-level manifest cannot substitute another acquisition's row."""
    root, paths = sidecars
    subject = paths[0].parent.parent
    session = subject / "ses-01"
    session.mkdir()
    paths[0].parent.rename(session / "eeg")
    for path in (session / "eeg").iterdir():
        path.rename(path.with_name(path.name.replace("sub-01_", "sub-01_ses-01_")))
    (session / "sub-01_ses-01_scans.tsv").write_text(
        "filename\tacq_time\neeg/sub-01_ses-01_task-imagery_eeg.bdf\t"
        "2020-02-01T12:00:00\n",
        encoding="utf-8",
    )
    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    assert report["ready"]
    first = report["recordings"][0]
    assert first["scan"]["row"]["acq_time"] == "2020-02-01T12:00:00"
    assert first["sidecar_paths"]["scans"] == "sub-01/ses-01/sub-01_ses-01_scans.tsv"


def test_readme_preserves_line_endings_and_metadata_is_parsed_once(bids, monkeypatch):
    """The dataset record is shared by scope, not reparsed for each recording."""
    root, _ = bids
    (root / "README.txt").write_bytes(b"First line\r\nSecond line\r\n")
    original = adapter._table
    calls = []

    def watched(path):
        calls.append(path.name)
        return original(path)

    monkeypatch.setattr(adapter, "_table", watched)
    report = inspect_bids_eeg(root).to_dict()
    assert report["ready"]
    assert report["dataset"]["readme"] == "First line\r\nSecond line\r\n"
    assert calls.count("participants.tsv") == 1


def test_existing_version_one_source_descriptor_still_opens(bids):
    """The new report format does not change the existing source-snapshot reader."""
    root, _ = bids
    descriptor = inspect_bids_eeg(root, subjects=["01"]).to_dict()["recordings"][0]
    for key in ("electrodes", "coordsystem", "scan", "sidecar_paths"):
        descriptor.pop(key)
    assert descriptor["bids_source"]["version"] == 1
    with adapter._open_bids_eeg_recording(
        root, json.loads(json.dumps(descriptor))
    ) as raw:
        assert raw.n_times == descriptor["n_samples"]
        assert not raw.preload


@pytest.mark.parametrize(
    "onset,sample,warning",
    [
        ("-1", -32, "event_outside_recording"),
        ("0.01", None, "event_off_grid"),
    ],
)
def test_source_events_preserve_valid_context_before_case_selection(
    bids, onset, sample, warning
):
    """Source inspection must retain valid BIDS events outside an epoch recipe."""
    root, paths = bids
    events = paths[0].with_name(paths[0].name.replace("_eeg.bdf", "_events.tsv"))
    events.write_text(f"onset\tduration\ttrial_type\n{onset}\t0\tcontext\n1\t1\tleft\n")
    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    assert report["ready"]
    assert report["events"][0]["onset"] == onset
    assert report["events"][0]["bids_onset_sample"] == sample
    assert warning in {row["code"] for row in report["issues"]}
    info = EEGDatasetInfo(report)
    assert info.recordings[0].events[0]["onset"] == onset


def test_eeg_json_snapshot_stays_bound_to_the_values_returned_by_its_reader(
    bids, monkeypatch
):
    """A change after parsing must invalidate loading rather than pin newer bytes."""
    root, _ = bids
    original = adapter._read_eeg_json

    def read_then_change(path, **kwargs):
        parsed, origins = original(path, **kwargs)
        source = root / origins["sources"][0]
        changed = json.loads(source.read_text())
        changed["EEGReference"] = "Changed after parsing"
        source.write_text(json.dumps(changed))
        return parsed, origins

    monkeypatch.setattr(adapter, "_read_eeg_json", read_then_change)
    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    if report["ready"]:
        descriptor = report["recordings"][0]
        assert "EEGReference" not in descriptor["eeg_metadata"]
        with pytest.raises(ValueError, match="Inspected source changed"):
            adapter._open_bids_eeg_recording(root, descriptor)
    else:
        assert "changed" in report["issues"][-1]["message"].lower()


def test_unknown_onset_survives_inspection_and_saved_case_selection(bids):
    """Unknown timing leaves other events usable and preserves source row IDs."""
    root, paths = bids
    events = paths[0].with_name(paths[0].name.replace("_eeg.bdf", "_events.tsv"))
    events.write_text(
        "onset\tduration\ttrial_type\tsample\n"
        "1\t0\tleft\t32\nn/a\t2\tcontext\t64\n4\t1\tright\t128\n",
        encoding="utf-8",
    )
    X, info = load_bids_dataset(root, subjects=["01"])
    saved = EEGDatasetInfo(json.loads(json.dumps(info.to_dict())))
    unknown = saved.recordings[0].events[1]
    assert unknown["onset"] == "n/a"
    assert unknown["sample"] == "64"
    assert unknown["bids_onset_sample"] is None
    assert unknown["bids_event_id"] == "row-1"
    assert "event_onset_unknown" in {
        issue["code"] for issue in saved.to_dict()["issues"]
    }
    selected = saved.events_for_cases()
    assert [row["event_id"] for row in selected] == ["row-0", "row-2"]
    cases = make_event_cases(X, saved, selected, tmin=0, tmax=1)
    assert [row["start_sample"] for row in cases] == [32, 128]
    corrupted = saved.to_dict()
    corrupted["events"][1]["bids_onset_sample"] = 64
    with pytest.raises(ValueError, match="sample disagrees"):
        EEGDatasetInfo(corrupted)


def test_inherited_event_dictionary_is_detached_and_in_source_snapshot(bids):
    """The effective codebook and its origins follow the inspected TSV rows."""
    root, paths = bids
    task = root / "task-imagery_events.json"
    task.write_text(
        '{"trial_type":{"Description":"Task"},"value":{"Levels":{"11":"Left"}}}',
        encoding="utf-8-sig",
    )
    local = paths[0].with_name(paths[0].name.replace("_eeg.bdf", "_events.json"))
    local.write_text('{"trial_type":{"Description":"Local task"}}', encoding="utf-8")
    report = inspect_bids_eeg(root, subjects=["01"]).to_dict()
    info = EEGDatasetInfo(json.loads(json.dumps(report)))
    recording = info.recordings[0]
    assert recording.events_json == {
        "trial_type": {"Description": "Local task"},
        "value": {"Levels": {"11": "Left"}},
    }
    metadata = recording.metadata
    assert metadata["events_metadata_origins"] == {
        "sources": [task.name, local.relative_to(root).as_posix()],
        "fields": {
            "trial_type": local.relative_to(root).as_posix(),
            "value": task.name,
        },
    }
    recording.events_json["value"]["Levels"]["11"] = "Edited"
    assert recording.events_json["value"]["Levels"]["11"] == "Left"
    task.write_text('{"value":{"Levels":{"11":"Right"}}}', encoding="utf-8")
    with pytest.raises(
        ValueError, match="Inspected source changed: task-imagery_events.json"
    ):
        adapter._open_bids_eeg_recording(root, metadata)
