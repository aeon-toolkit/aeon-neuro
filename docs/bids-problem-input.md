# Inspect local BIDS EEG sources

`inspect_bids_eeg` reads recording headers and BIDS sidecars. Use it to check
an existing dataset and find event values or participant fields that could be
used as labels. Choose the label mapping, case windows and evaluation in a
classification recipe.

Entity discovery uses [MNE-BIDS](https://mne.tools/mne-bids/stable/generated/mne_bids.find_matching_paths.html).
Sidecars use its [BIDSPath matching](https://mne.tools/mne-bids/stable/generated/mne_bids.BIDSPath.html)
and aeon-neuro's existing EEG JSON inheritance resolver. Supported native
headers are opened through the existing MNE reader. Inspection never calls
`get_data` or hashes full signal files. With some embedded EEGLAB layouts or
MNE versions, reading the header may also load samples. Inspection closes all
recording handles.

For explicit whole-recording loading and paired signal/metadata selection, see
[loaded BIDS recordings](bids-dataset-info.md).

## Inspect and read the diagnostics

```python
from aeon_neuro.datasets import inspect_bids_eeg

report = inspect_bids_eeg("/data/nm000245", subjects=["1"])
for issue in report.issues:
    print(issue.severity, issue.recording_id, issue.message)
```

The continuous readers support EDF (`.edf`), BioSemi (`.bdf`), BrainVision
(`.vhdr`, `.eeg`, `.vmrk`) and EEGLAB (`.set` with embedded samples or a separate
`.fdt`). Files must resolve inside the dataset by default. Use
`external_roots=["/data/shared-eeg"]` for sources, sidecars or companions linked
into a shared directory. Files declared
as epoched or discontinuous require a reader for that recording type. EEGLAB
files stored as MATLAB 7.3 require the `aeon-neuro[eeg_io]` extra.
Filters `subjects`, `sessions`, `tasks`, `acqs` and `runs` use BIDS entity values
without prefixes. No matching recordings is an explicit error report.
Every supplied filter value must match within the combined selection. A partial
match such as `subjects=["1", "typo"]` is a blocking selection diagnostic, using
the same guard as `load_bids_data`, before any native header is opened.

`BIDSInspectionReport` exposes these properties.

| Field | Meaning |
| --- | --- |
| `ready` | Whether all selected sources passed this source inspection. It does not establish that a particular problem or evaluation is ready. |
| `source_ids` | Every selected recording's root-relative source path, in deterministic order. |
| `recordings` | A tuple of `RecordingInfo` views for successfully inspected recordings. Each view includes its source events with row IDs and any computed sample positions. |
| `dataset` | Dataset-level description, README, complete participant table/dictionary, selected participant IDs and consumed-file identities. `None` if dataset metadata could not be inspected. |
| `issues` | `BIDSInspectionIssue` records with `severity`, `code`, `recording_id` and `message`. |
| `event_timing` | The declared interpretation of published samples, or `None` when using the default checks. |
| `unverified_event_tables` | `BIDSEventTable` records keyed by blocked source ID. Each exposes published `columns` and `rows`, the table `path`, and any event `metadata` and `metadata_origins`. |

Malformed or ambiguous metadata, channel-order/rate conflicts, invalid event
timing and unreadable or unsupported sources make the selection unready for
loading. The verified part of the catalogue remains visible for review. Select
a narrower scope explicitly to load a subset.

## Explore possible labels

```python
from collections import Counter

counts = Counter(
    event["trial_type"]
    for recording in report.recordings
    for event in recording.events
    if "trial_type" in event
)
print(counts)
for recording_id, table in report.unverified_event_tables.items():
    values = Counter(row["trial_type"] for row in table.rows if "trial_type" in row)
    print(recording_id, values)
```

Look up the meanings of event codes in each recording's `events_json` or
the unverified table's `metadata`. The counts describe published values. Case
counts depend on the label mapping, windows and exclusions in the recipe.
Unverified rows can be used for label discovery while source timing or reader
errors are resolved.

Missing optional participant/channel/event tables produce warnings. Known header
facts remain available; missing participant attributes, session identities and
event rows are not invented. An event-epoch problem still needs actual events.
Inspection reports published discontinuities and leaves the source values intact.
It warns when `RecordingDuration` differs from the decoded recording length by
more than one sample period. This accepts the MNE-BIDS convention of writing the
last sample's time as the duration.

Descriptors retain actual channel order, rate, exact sample count, first sample,
native channel types and FIFF unit codes. Sidecars do not rescale or retype the
decoded samples. Resolved EEG JSON and field origins are retained separately,
along with dataset attribution/conversion metadata when available. Participant
attributes use literal flat keys such as `participant.cohort`; these are ordinary
binding column names rather than dotted lookup expressions.

Event rows retain their original columns, adding `recording_id`, `bids_event_id`,
zero-based `bids_event_row` and an exact integer `bids_onset_sample` where the
onset lies on the decoded sample grid. These IDs identify rows of the published
table. Negative onsets remain source context, with a warning when outside the
recording. Unknown `onset="n/a"` and off-grid onsets have distinct diagnostics
and retain `bids_onset_sample=None`. By default, `EEGDatasetInfo.events_for_cases()`
uses published onsets and omits rows with unknown onsets. Supplied
sample columns must be integers, agree with one another, and match onset
when it has an exact grid coordinate.
`bids_onset_sample` is computed from onset seconds and the decoded rate, measured
from the recording's first stored sample. An exact coordinate is provided even when the published table has no sample
column. Select source events and an explicit epoch recipe before extraction.
The case engine requires exact sample bounds. The added names are reserved.
A source column with one of these names blocks inspection.
Unknown `duration="n/a"` is preserved. Quality annotations require a separately
reviewed interpretation; their mere absence never means that trials are clean.

## Declare a published sample convention

Some sources store one-based event indices and round `onset` to a fixed number
of decimal places. For ERP CORE P3 v1.1.1, `sample` matches the embedded EEGLAB
latency. The first stored sample is 1 in that field, and the published onsets
have four decimal places. A tolerance of 0.00005 seconds covers half of that
decimal step.

```python
timing = {"field": "sample", "index_base": 1, "onset_tolerance": 0.00005}
report = inspect_bids_eeg("/data/nm000132", tasks="P3", event_timing=timing)
```

The option supports `field="sample"` and index base 0 or 1. It adds
`bids_event_sample`, a zero-based integer measured from the first stored sample,
or `None` when `sample` is absent or `n/a`. The published columns and the
onset-derived `bids_onset_sample` retain their original meanings. When both
`sample` and `onset` are available, they must agree within the declared
tolerance. Any `onset_sample` value must agree with the normalized index
where both are present. Conflicts still
block loading. Declaring a convention also reserves `bids_event_sample`.
The JSON report saves the declaration as `bids_event_timing`.

After loading, `info.events_for_cases()` uses the validated `bids_event_sample`
even if `onset` is rounded or `n/a`. For example, a one-based sample of 130
at 32 Hz gives an onset of `129 / 32 = 4.03125` seconds. The published value
`"4.0312"` stays in `info.events`. If the sample is missing, the helper uses
the published onset without rounding. Rows with neither time remain in
`info.events` and are omitted from case construction.

For a cropped or resampled recording, call `events_for_cases()` on the
information matching the current array. The helper maps each declared sample
from the native grid to the nearest current sample, rounding ties to even.
It leaves window offsets and any experimental corrections to the caller.
The P3 notebook uses raw triggers and applies no display delay correction.

## Dataset and additional recording sidecars

Dataset-level files are read once for the selected scope. All TSV values remain
strings, including `n/a`; JSON values retain their types and arbitrary fields.
Tables have `columns` and `rows`, preserving column and row order. This report
does not require pandas or construct an in-memory signal/metadata container.

| Dataset field | Contents |
| --- | --- |
| `description` | Complete `dataset_description.json` object, or `None`. The earlier per-recording `dataset_metadata` field is retained too. |
| `readme` | UTF-8 text with original line endings, or `None`. Supports `README`, `README.md`, `README.rst` or `README.txt`; multiple variants block inspection. |
| `participants` | Complete `participants.tsv` table, including unselected participants, or `None`. Duplicate participant IDs block inspection. |
| `participants_json` | Complete participant-column dictionary, or `None`. |
| `selected_participants` | Sorted distinct `sub-` identifiers for the selected recordings, independently of the source participant table. |
| `paths` | Root-relative filenames for the four metadata fields, with `None` for absent files. |
| `files` | Size, nanosecond modification time and SHA256 for each consumed dataset metadata file. |

Each recording additionally provides:

| Recording field | Contents |
| --- | --- |
| `electrodes` | Applicable electrode table as `columns`/`rows`, or `None`. Preserves published values, missing coordinates and electrode order. Electrode rows may include references absent from signal channels. |
| `coordsystem` | Applicable coordinate-system JSON object, or `None`. Coordinates and units are neither converted nor inferred. |
| `scan` | The matching scans-table row as `row_index` and `row`, or `None`. The row index is zero-based in the source table. Duplicate matching rows block inspection. |
| `sidecar_paths` | Root-relative paths for channels, events, electrodes, coordsystem and scans, including `None` for absent files. |
| `events_metadata`, `events_metadata_origins` | Effective event column definitions from `*_events.json`, with contributing files and root-relative origins by field. The recording snapshot includes each contributing dictionary. |

```python
if report.ready:
    participants = report.dataset["participants"]
    for recording in report.recordings:
        print(recording.recording_id, recording.metadata["sidecar_paths"])
        if recording.coordsystem is not None:
            print(recording.coordsystem.get("EEGCoordinateUnits"))
```

Electrode/coordinate files use public MNE-BIDS sidecar matching, retaining strict
ambiguity errors. A single electrode `space-` can be resolved even when the raw
filename has no space entity; its coordinate system must match that space.
Multiple equally applicable geometries block inspection. Geometry rows do not
reorder signal channels or apply a montage. Missing coordinate units remain a
warning and do not establish that coordinates are usable for spatial operations.

The scans table belongs to the recording's subject/session. Its `filename`
joins the source path relative to that table's directory, using POSIX paths.
Original filename and acquisition-time text are retained. A missing matching
row is a warning, rather than an invented acquisition time or a row from another
session. This is structural inspection, not complete BIDS validation.

All consumed dataset and recording sidecars enter each recording's `bids_source`
snapshot. Changed README, dictionary, geometry or scans files therefore fail
before source opening. Metadata is checked around parsing to detect changes
during inspection. These checks are not a filesystem transaction; keep sources
immutable during use. Missing optional metadata is explicit through `None` and
diagnostics. Malformed tables/JSON block the catalogue.

`report.to_dict()` returns detached version-2 state for saving with JSON.
Pass the decoded dictionary to `BIDSInspectionReport` to restore it.
Reinspect to include newly available metadata in the report.
The [loaded metadata view](bids-dataset-info.md) reuses this report for paired
selection and caller-reported history. Scientific choices remain explicit in
case recipes.

## Load the reviewed selection

```python
from aeon_neuro.datasets import load_bids_dataset

X, info = load_bids_dataset("/data/nm000245", report=report)
```

Loading resolves the recording files again and checks that each appears in
the snapshot. It verifies hashes for sidecars, BrainVision headers and markers,
and EEGLAB `.set` files with external signals. Signal file sizes and decoded
headers must also match. The report can open files in a byte-identical copy with
different modification times. The caller supplies any allowed `external_roots`
again because those paths depend on the local machine.

`expected_sha256` checks the recording's entry file against a trusted checksum.
For BrainVision or split EEGLAB, the entry is the `.vhdr` or `.set`; the `.eeg`
or `.fdt` binary is a separate file. By default the check for signal bytes
covers file size and the decoded header.

File snapshots are local stale-input checks, not signatures or a filesystem
transaction. Keep inspected inputs immutable during use. Metadata additions do
not redefine a saved catalogue: reinspect to adopt new source files or corrected
metadata. Different paths may alias one original recording; original-source
identities and full processing supports still need an explicit evaluation policy.

## Format changes remain a separate responsibility

The adapter consumes BIDS sources and produces source facts; it does not parse
or migrate problem documents. Its report/snapshot version and the authored
`format_version` identify different contracts. New problem types can use the
same inspected facts when those inputs remain sufficient. Other modalities
need appropriate source adapters.

Retain authored problem documents separately from source evidence. Reinspect
when adopting corrected source metadata or a different selection. The inspector
does not migrate problem formats or certify scientific suitability.
