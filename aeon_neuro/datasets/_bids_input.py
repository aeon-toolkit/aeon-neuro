"""Inspect local BIDS EEG sources without constructing signal arrays."""

import csv
import hashlib
import json
import re
import warnings
from copy import deepcopy
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
from mne_bids import get_bids_path_from_fname

from aeon_neuro.datasets._bids_report import BIDSInspectionReport
from aeon_neuro.datasets._bids_selection import _find_bids_paths
from aeon_neuro.datasets._bids_signal import (
    _EEG_EXTENSIONS,
    _path,
    _recording_files,
    _storage_roots,
)
from aeon_neuro.datasets._bids_timing import _event_timing, _normalized_event_sample
from aeon_neuro.datasets._info_view import _event_onset, _event_sample
from aeon_neuro.utils._bids_json import _read_bids_json, _read_eeg_json
from aeon_neuro.utils.data_io import load_eeg_to_mne


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot(path, *, metadata=False):
    stat = path.stat()
    # Decimal text preserves nanosecond precision through JavaScript JSON clients.
    result = {"size": stat.st_size, "mtime_ns": str(stat.st_mtime_ns)}
    if metadata:
        result["sha256"] = _hash(path)
    return result


def _table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        fields = reader.fieldnames or []
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(f"Missing or duplicate table columns: {path.name}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Inconsistent table row width: {path.name}")
    return fields, rows


def _text(path):
    return path.read_bytes().decode("utf-8-sig")


def _json_object(path):
    value = json.loads(_text(path))
    if not isinstance(value, dict):
        raise ValueError(f"JSON metadata must contain an object: {path.name}")
    json.dumps(value, allow_nan=False)
    return value


def _metadata(root, path, reader, *, files, external_roots):
    name = path.relative_to(root).as_posix()
    path = _path(root, name, external_roots)
    before = _snapshot(path, metadata=True)
    value = reader(path)
    # Bind the returned values to the same bytes as the saved snapshot. These
    # checks detect changes during a read, without claiming a filesystem lock.
    if _snapshot(path, metadata=True) != before:
        raise ValueError(f"Metadata changed during inspection: {name}")
    files[name] = before
    return value


def _dataset_info(root, paths, issues, external_roots):
    files = {}
    result = dict(
        description=None,
        readme=None,
        participants=None,
        participants_json=None,
        selected_participants=sorted({f"sub-{path.subject}" for path in paths}),
        paths={},
        files=files,
    )
    readmes = [
        root / name
        for name in ("README", "README.md", "README.rst", "README.txt")
        if (root / name).exists()
    ]
    if len(readmes) > 1:
        raise ValueError("Multiple dataset README files; keep one unambiguous source")
    sources = {
        "description": root / "dataset_description.json",
        "readme": readmes[0] if readmes else None,
        "participants": root / "participants.tsv",
        "participants_json": root / "participants.json",
    }
    for key, path in sources.items():
        result["paths"][key] = None
        if path is None or not path.exists():
            _issue(
                issues, None, f"{key}_missing", f"Dataset {key} metadata is unavailable"
            )
            continue
        reader = _json_object
        if key == "participants":
            reader = _table
        elif key == "readme":
            reader = _text
        value = _metadata(
            root, path, reader, files=files, external_roots=external_roots
        )
        if key == "participants":
            columns, rows = value
            if "participant_id" not in columns:
                raise ValueError("participants.tsv needs participant_id")
            identities = [row["participant_id"] for row in rows]
            if len(identities) != len(set(identities)):
                raise ValueError("Duplicate participant rows in participants.tsv")
            value = dict(columns=columns, rows=rows)
        result[key] = value
        result["paths"][key] = path.relative_to(root).as_posix()
    return result


def _issue(issues, recording_id, code, message, severity="warning"):
    issues.append(
        dict(
            recording_id=recording_id,
            code=code,
            severity=severity,
            message=str(message),
        )
    )


def _header(raw):
    return {
        "channel_names": list(raw.ch_names),
        "sampling_frequency": float(raw.info["sfreq"]),
        "n_samples": int(raw.n_times),
        "first_samp": int(raw.first_samp),
        "channel_types": raw.get_channel_types(),
        "channel_units_fiff": [int(channel["unit"]) for channel in raw.info["chs"]],
    }


def _check_reader(raw, entry, recording_files):
    data = next(path for path, metadata in recording_files.items() if not metadata)
    if entry.suffix in (".vhdr", ".set") and (
        len(raw.filenames) != 1
        or raw.filenames[0] is None
        or Path(raw.filenames[0]).resolve() != data.resolve()
    ):
        raise ValueError("The reader opened a different signal file")
    # Some MNE versions and older SET layouts load embedded samples in order
    # to read the header. The external-signal layouts should remain lazy.
    if raw.preload and not (entry.suffix == ".set" and entry == data):
        raise ValueError("Source reader unexpectedly preloaded the recording")
    if (
        data.suffix == ".fdt"
        and data.stat().st_size != 4 * len(raw.ch_names) * raw.n_times
    ):
        raise ValueError("EEGLAB FDT size disagrees with the channel and sample counts")


def _sidecar(root, bids_path, suffix, extension=".tsv"):
    # MNE-BIDS uses the same error mode for absent and ambiguous sidecars.
    # Establish absence first, then retain its strict best-match resolution.
    directory = bids_path.fpath.parent
    while True:
        for path in directory.glob(f"*{suffix}{extension}"):
            entities = (
                {}
                if path.name == f"{suffix}{extension}"
                else get_bids_path_from_fname(path.name, check=False).entities
            )
            if all(
                value is None
                or bids_path.entities.get(key) == value
                or (
                    key == "space"
                    and bids_path.space is None
                    and suffix in ("electrodes", "coordsystem")
                )
                for key, value in entities.items()
            ):
                return bids_path.find_matching_sidecar(
                    suffix=suffix, extension=extension, on_error="raise"
                )
        if directory == root:
            return None
        directory = directory.parent


def _recording_sidecars(root, bids_path, descriptor, read_metadata, issues):
    recording_id = descriptor["recording_id"]
    descriptor.update(electrodes=None, coordsystem=None, scan=None)
    paths = descriptor["sidecar_paths"]
    electrode_path = _sidecar(root, bids_path, "electrodes")
    geometry_path = bids_path
    if electrode_path is not None:
        space = get_bids_path_from_fname(electrode_path.name, check=False).space
        # A geometry file can name a space absent from the raw recording name.
        # Resolve its coordinate system in that same space, never another one.
        geometry_path = bids_path.copy().update(space=space, check=False)
    coordinate_path = _sidecar(root, geometry_path, "coordsystem", ".json")
    # scans.tsv belongs to this subject/session, rather than inheriting a
    # different session's acquisition rows through a generic sidecar search.
    scan_path = (
        bids_path.copy()
        .update(
            task=None,
            acquisition=None,
            run=None,
            processing=None,
            recording=None,
            space=None,
            split=None,
            description=None,
            datatype=None,
            suffix="scans",
            extension=".tsv",
            check=False,
        )
        .fpath
    )
    for suffix, path in (
        ("electrodes", electrode_path),
        ("coordsystem", coordinate_path),
        ("scans", scan_path if scan_path.exists() else None),
    ):
        paths[suffix] = None
        if path is None:
            _issue(
                issues,
                recording_id,
                f"{suffix}_missing",
                f"No applicable {suffix} metadata",
            )
            continue
        paths[suffix] = path.relative_to(root).as_posix()
        if suffix == "coordsystem":
            descriptor["coordsystem"] = read_metadata(path, _json_object)
            continue
        columns, rows = read_metadata(path, _table)
        if suffix == "electrodes":
            if not {"name", "x", "y", "z"} <= set(columns):
                raise ValueError("Electrode table needs name, x, y and z columns")
            names = [row["name"] for row in rows]
            if len(names) != len(set(names)):
                raise ValueError("Duplicate electrode names")
            descriptor["electrodes"] = dict(columns=columns, rows=rows)
        else:
            if "filename" not in columns:
                raise ValueError("Scans table needs a filename column")
            name = PurePosixPath(bids_path.fpath.relative_to(path.parent).as_posix())
            matches = [
                (i, row)
                for i, row in enumerate(rows)
                if PurePosixPath(row["filename"]) == name
            ]
            if len(matches) > 1:
                raise ValueError("Duplicate scans rows for this recording")
            if matches:
                index, row = matches[0]
                descriptor["scan"] = dict(row_index=index, row=row)
            else:
                _issue(
                    issues,
                    recording_id,
                    "scan_row_missing",
                    "No scans row for this recording",
                )
    if electrode_path is not None and (descriptor["coordsystem"] or {}).get(
        "EEGCoordinateUnits"
    ) in (None, "", "n/a"):
        _issue(
            issues,
            recording_id,
            "coordinate_units_missing",
            "Electrode coordinate units are unknown; source values retained",
        )


def _events(rows, recording_id, sfreq, n_samples, issues, event_timing):
    events = []
    unknown, off_grid, outside = 0, 0, 0
    reserved_names = {
        "recording_id",
        "bids_event_id",
        "bids_event_row",
        "bids_onset_sample",
    }
    columns = ("sample", "onset_sample")
    if event_timing is not None:
        reserved_names.add("bids_event_sample")
        columns = ("onset_sample",)
    for index, original in enumerate(rows):
        row = dict(original)
        reserved = reserved_names & row.keys()
        if reserved:
            raise ValueError(
                f"Event columns shadow adapter identities: {sorted(reserved)}"
            )
        try:
            onset = _event_onset(row["onset"])
            sample = None if onset is None else _event_sample(onset, sfreq)
            duration = row["duration"]
            length = None if duration == "n/a" else float(duration)
            valid = length is None or (np.isfinite(length) and length >= 0)
            normalized = None
            if event_timing is not None:
                normalized = _normalized_event_sample(row, sfreq, event_timing)
                row["bids_event_sample"] = normalized
            expected = sample if normalized is None else normalized
            declared = []
            for column in columns:
                if row.get(column, "n/a") != "n/a":
                    position = float(row[column])
                    valid = valid and np.isfinite(position) and position.is_integer()
                    declared.append(position)
                    if expected is not None and position != expected:
                        raise ValueError(
                            f"{column}={row[column]} disagrees with "
                            f"resolved sample {expected}"
                        )
            if declared:
                valid = valid and all(value == declared[0] for value in declared)
            if not valid:
                raise ValueError("Inconsistent event timing")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Event row {index} has invalid onset/duration/sample timing: {exc}"
            ) from exc
        # Row identities deliberately describe this published table, without
        # pretending to recover original acquisition-trial identities.
        row.update(
            recording_id=recording_id,
            bids_event_id=f"row-{index}",
            bids_event_row=index,
            bids_onset_sample=sample,
        )
        events.append(row)
        if onset is None:
            unknown += 1
        else:
            off_grid += sample is None
        if normalized is not None:
            outside += not 0 <= normalized < n_samples
        elif onset is not None:
            outside += not 0 <= onset < n_samples / sfreq
    # BIDS permits pre-recording events and continuous-valued onsets. Retain them
    # for explicit selection; exact epoch extraction remains the case engine's job.
    if unknown:
        _issue(
            issues,
            recording_id,
            "event_onset_unknown",
            f"{unknown} events have unknown onsets; rows retained as source context",
        )
    if off_grid:
        _issue(
            issues,
            recording_id,
            "event_off_grid",
            f"{off_grid} published onsets do not fall exactly on the sample grid; "
            "source rows retained",
        )
    if outside:
        _issue(
            issues,
            recording_id,
            "event_outside_recording",
            f"{outside} events are outside the recording; source rows retained",
        )
    return events


def _inspect(
    root, bids_path, issues, dataset, event_table, external_roots, event_timing
):
    relative = bids_path.fpath.relative_to(root)
    recording_id = relative.as_posix()
    if not bids_path.subject:
        raise ValueError("A recording needs an explicit BIDS subject identity")
    if bids_path.suffix != "eeg" or bids_path.extension not in _EEG_EXTENSIONS:
        raise NotImplementedError("Unsupported BIDS EEG filename or encoding")
    _path(root, relative.parent.as_posix(), external_roots)
    files = deepcopy(dataset["files"])
    read_metadata = partial(_metadata, root, files=files, external_roots=external_roots)
    metadata, origins = _read_eeg_json(
        bids_path,
        read_json=lambda path: read_metadata(path, _json_object),
        allow_linked_directory=True,
    )
    descriptor = {
        "recording_id": recording_id,
        "filepath": recording_id,
        "subject": bids_path.subject,
        "participant_id": f"sub-{bids_path.subject}",
        "session": bids_path.session,
        "task": bids_path.task,
        "acq": bids_path.acquisition,
        "run": bids_path.run,
        "eeg_metadata": metadata,
        "metadata_origins": origins,
        "sidecar_paths": {},
    }
    if dataset["description"] is not None:
        descriptor["dataset_metadata"] = deepcopy(dataset["description"])
    if dataset["participants"] is not None:
        rows = dataset["participants"]["rows"]
        matches = [
            row for row in rows if row["participant_id"] == descriptor["participant_id"]
        ]
        if len(matches) > 1:
            raise ValueError("Duplicate participant rows for this recording")
        if matches:
            # Flat prefixed keys are ordinary binding columns, not a new path
            # language. They cannot shadow recording IDs or source-header facts.
            descriptor.update(
                {f"participant.{key}": value for key, value in matches[0].items()}
            )
        else:
            _issue(
                issues,
                recording_id,
                "participant_missing",
                "No matching participant row",
            )
    event_path = _sidecar(root, bids_path, "events")
    event_rows = []
    if event_path is not None:
        columns, event_rows = read_metadata(event_path, _table)
        # Readers can explore published labels even if the timing or signal
        # later fails to load. Keep these rows separate from validated events.
        event_table.update(
            path=event_path.relative_to(root).as_posix(),
            columns=columns,
            rows=event_rows,
        )
    else:
        _issue(
            issues,
            recording_id,
            "events_missing",
            "No event table; event-epoch problems remain unresolved",
        )
    # Resolve the codebook independently of the table. A task-level dictionary
    # can describe this recording's local events without a matching basename.
    events_metadata, events_origins = _read_bids_json(
        bids_path,
        "events",
        read_json=lambda path: read_metadata(path, _json_object),
        allow_linked_directory=True,
    )
    if events_origins["sources"]:
        descriptor.update(
            events_metadata=events_metadata,
            events_metadata_origins=events_origins,
        )
        event_table.update(metadata=events_metadata, metadata_origins=events_origins)
    recording_type = metadata.get("RecordingType")
    if recording_type in ("epoched", "discontinuous"):
        raise NotImplementedError(
            f"RecordingType={recording_type} requires a reader for that recording type"
        )
    channels = _sidecar(root, bids_path, "channels")
    channel_rows = []
    if channels is not None:
        fields, channel_rows = read_metadata(channels, _table)
        if "name" not in fields:
            raise ValueError("Channel table needs a name column")
        if not channel_rows:
            raise ValueError("Channel table is empty")
        if "type" not in fields:
            _issue(
                issues,
                recording_id,
                "channel_types_missing",
                "Channel table has no type column; no roles are inferred",
            )
    else:
        _issue(
            issues,
            recording_id,
            "channels_missing",
            "No channel table; use decoded header names and review channel roles",
        )
    descriptor["sidecar_paths"].update(
        channels=(
            channels.relative_to(root).as_posix() if channels is not None else None
        ),
        events=(
            event_path.relative_to(root).as_posix() if event_path is not None else None
        ),
    )
    _recording_sidecars(root, bids_path, descriptor, read_metadata, issues)
    signal = _path(root, recording_id, external_roots)
    initial = _snapshot(signal)
    recording_files = _recording_files(root, signal, external_roots)
    for path, metadata_only in recording_files.items():
        name = path.relative_to(root).as_posix()
        if not path.is_file():
            raise FileNotFoundError(f"Missing recording file: {name}")
        files[name] = _snapshot(path, metadata=metadata_only)
    if any(files[recording_id][key] != value for key, value in initial.items()):
        raise ValueError("Source changed during header inspection")
    with load_eeg_to_mne(signal, preload=False, verbose=False) as raw:
        _check_reader(raw, signal, recording_files)
        descriptor.update(_header(raw))
        rate = metadata.get("SamplingFrequency")
        if rate is None:
            _issue(
                issues,
                recording_id,
                "sampling_frequency_missing",
                "EEG JSON has no SamplingFrequency; decoded header value retained",
            )
        if rate is not None and (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not np.isfinite(rate)
            or rate != descriptor["sampling_frequency"]
        ):
            raise ValueError("EEG JSON SamplingFrequency disagrees with decoded header")
        if channel_rows and [row["name"] for row in channel_rows] != raw.ch_names:
            raise ValueError("Channel table order/names disagree with decoded header")
        descriptor["channel_metadata"] = channel_rows
        events = _events(
            event_rows,
            recording_id,
            raw.info["sfreq"],
            raw.n_times,
            issues,
            event_timing,
        )
        if any(
            row["onset"] != "n/a"
            and row["duration"] != "n/a"
            and float(row["onset"]) + float(row["duration"])
            > raw.n_times / raw.info["sfreq"]
            for row in events
        ):
            _issue(
                issues,
                recording_id,
                "event_duration_outside",
                "Published event duration extends beyond the recording; "
                "rows retained for explicit interval review",
            )
        duration = metadata.get("RecordingDuration")
        # MNE-BIDS writes the last sample's time, one sample period short of
        # the full duration. Compute both bounds directly to avoid subtraction
        # error at exactly one sample.
        sfreq = raw.info["sfreq"]
        min_duration = (raw.n_times - 1) / sfreq
        max_duration = (raw.n_times + 1) / sfreq
        if isinstance(duration, (int, float)) and not (
            min_duration <= duration <= max_duration
        ):
            _issue(
                issues,
                recording_id,
                "duration_mismatch",
                "Published duration differs from decoded sample count/rate; "
                "original value retained",
            )
    for path, metadata_only in recording_files.items():
        name = path.relative_to(root).as_posix()
        if _snapshot(path, metadata=metadata_only) != files[name]:
            raise ValueError(f"Recording file changed during inspection: {name}")
    descriptor["bids_source"] = {"version": 1, "files": files}
    _issue(
        issues,
        recording_id,
        "quality_unreviewed",
        "Event inclusion and channel quality require an explicit problem/source policy",
    )
    _issue(
        issues,
        recording_id,
        "content_unverified",
        "Source stats/headers inspected; signal content has not been hashed",
    )
    if any(row.get("trial_type") == "discontinuity" for row in events):
        _issue(
            issues,
            recording_id,
            "discontinuity",
            "Published discontinuity marker retained; "
            "review intervals before classification",
        )
    return descriptor, events


def inspect_bids_eeg(
    root,
    *,
    subjects=None,
    sessions=None,
    tasks=None,
    acqs=None,
    runs=None,
    external_roots=(),
    event_timing=None,
):
    """Read headers and metadata for EEG recordings in a local BIDS dataset.

    Parameters
    ----------
    root : str or path-like
        Path to an existing BIDS dataset directory.
    subjects, sessions, tasks, acqs, runs : str, list of str or None, default=None
        BIDS entity values without prefixes. None selects all values for that
        entity. Every requested value must match within the combined selection.
    external_roots : sequence of (str or path-like), default=()
        Existing directories where source symlinks may resolve. By default,
        files must resolve under the BIDS dataset root.
    event_timing : dict or None, default=None
        Optional interpretation of published event samples. Set ``field`` to
        ``"sample"``, ``index_base`` to 0 or 1, and ``onset_tolerance`` to the
        maximum difference from the published onset in seconds. Normalized
        positions are available as ``bids_event_sample``. None uses the
        default timing checks.

    Returns
    -------
    report : BIDSInspectionReport
        Selected source IDs, dataset facts, recording metadata and diagnostics.
        Errors set ``ready`` to False. Successfully inspected recordings and
        their events remain available for review. ``unverified_event_tables``
        holds readable event sidecars for blocked recordings, keyed by source ID.
        Use ``to_dict()`` to save the report.

    Raises
    ------
    FileNotFoundError
        If ``root`` is missing or is not a directory.
    ValueError
        If an external storage root or event timing declaration is invalid.

    Notes
    -----
    Supports continuous EDF, BDF, BrainVision and EEGLAB. The reader for some
    embedded EEGLAB files may load samples while opening the header. Inspection
    does not hash signal files. Unsupported layouts, unmatched selections and
    conflicts between headers and sidecars are reported in ``issues``. Missing
    optional tables produce warnings.
    """
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"BIDS root is not a directory: {root}")
    external_roots = _storage_roots(external_roots)
    event_timing = _event_timing(event_timing)
    timing_state = {} if event_timing is None else {"bids_event_timing": event_timing}
    try:
        paths = _find_bids_paths(
            root,
            subjects=subjects,
            sessions=sessions,
            tasks=tasks,
            acqs=acqs,
            runs=runs,
            extensions=_EEG_EXTENSIONS,
        )
    except ValueError as exc:
        issues = []
        _issue(issues, None, "selection_failed", exc, "error")
        return BIDSInspectionReport(
            dict(
                version=2,
                ready=False,
                source_ids=[],
                issues=issues,
                recordings=None,
                events=None,
                dataset=None,
                **timing_state,
            )
        )
    paths = sorted(paths, key=lambda path: str(path.fpath))
    issues, recordings, events = [], [], []
    unverified_event_tables = {}
    source_ids = [path.fpath.relative_to(root).as_posix() for path in paths]
    try:
        dataset = _dataset_info(root, paths, issues, external_roots)
    except (OSError, ValueError, RuntimeError) as exc:
        _issue(issues, None, "dataset_metadata_failed", exc, "error")
        return BIDSInspectionReport(
            dict(
                version=2,
                ready=False,
                source_ids=source_ids,
                dataset=None,
                recordings=None,
                events=None,
                issues=issues,
                **timing_state,
            )
        )
    for path in paths:
        recording_id = path.fpath.relative_to(root).as_posix()
        event_table = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                descriptor, rows = _inspect(
                    root,
                    path,
                    issues,
                    dataset,
                    event_table,
                    external_roots,
                    event_timing,
                )
            except NotImplementedError as exc:
                _issue(issues, recording_id, "unsupported_recording", exc, "error")
            except (OSError, ValueError, RuntimeError, TypeError) as exc:
                _issue(issues, recording_id, "inspection_failed", exc, "error")
            else:
                recordings.append(descriptor)
                events.extend(rows)
                event_table.clear()
        if event_table:
            unverified_event_tables[recording_id] = event_table
        for warning in caught:
            _issue(issues, recording_id, "reader_warning", warning.message)
    ready = not any(issue["severity"] == "error" for issue in issues)
    report = dict(
        version=2,
        ready=ready,
        source_ids=source_ids,
        issues=issues,
        recordings=recordings or None,
        events=events if recordings else None,
        dataset=dataset,
        **timing_state,
    )
    if unverified_event_tables:
        report["unverified_event_tables"] = unverified_event_tables
    return BIDSInspectionReport(report)


def _open_bids_eeg_recording(root, descriptor, *, external_roots=()):
    """Open one previously inspected EEG recording for reading with MNE.

    Parameters
    ----------
    root : str or path-like
        Path to a BIDS dataset directory containing the inspected files.
    descriptor : dict
        Portable recording metadata from the inspection report.
        An optional ``expected_sha256`` gives the entry file checksum as
        a lowercase hexadecimal string.
    external_roots : tuple of pathlib.Path, default=()
        Resolved directories where source symlinks may point.

    Returns
    -------
    raw : mne.io.BaseRaw
        Recording opened for deferred reading where supported by MNE. Some
        embedded EEGLAB files load samples on open. Use a ``with`` block or call
        ``close()`` when finished.

    Raises
    ------
    OSError
        If a source file is missing or cannot be read.
    ValueError
        If the saved file information is unsupported, a path resolves outside
        the BIDS root and allowed storage, or a file fails verification.

    Notes
    -----
    Metadata file hashes, signal file sizes and the decoded header must match
    the inspection. A full entry file hash is checked when ``expected_sha256``
    is supplied. Reinspect to use new or changed metadata files.
    """
    root = Path(root).expanduser().resolve()
    snapshot = descriptor.get("bids_source", {})
    if type(snapshot.get("version")) is not int or snapshot["version"] != 1:
        raise ValueError("Unsupported BIDS source snapshot version")
    recording_id = descriptor["recording_id"]
    if recording_id not in snapshot["files"]:
        raise ValueError("Source snapshot omits its signal file")
    signal = _path(root, recording_id, external_roots)
    if signal.suffix not in _EEG_EXTENSIONS:
        raise ValueError("Unsupported BIDS EEG encoding")
    recording_files = _recording_files(root, signal, external_roots)
    for path in recording_files:
        name = path.relative_to(root).as_posix()
        if name not in snapshot["files"]:
            raise ValueError(f"Source snapshot omits recording file: {name}")
    # Timestamps detect some changes during inspection. They need not match
    # across checkouts of the same data. Keep reading older saved snapshots.
    for name, expected in snapshot["files"].items():
        path = _path(root, name, external_roots)
        if recording_files.get(path, True) or "sha256" in expected:
            unchanged = _hash(path) == expected.get("sha256")
        else:
            unchanged = path.stat().st_size == expected.get("size")
        if not unchanged:
            raise ValueError(f"Inspected source changed: {name}")
    digest = descriptor.get("expected_sha256")
    if digest is not None:
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("expected_sha256 must be a lowercase SHA256 string")
        if _hash(signal) != digest:
            raise ValueError("Signal checksum differs from expected_sha256")
    raw = load_eeg_to_mne(signal, preload=False, verbose=False)
    try:
        _check_reader(raw, signal, recording_files)
        header = _header(raw)
        if header != {key: descriptor[key] for key in header}:
            raise ValueError("Decoded source header differs from inspection")
    except BaseException:
        raw.close()
        raise
    return raw
