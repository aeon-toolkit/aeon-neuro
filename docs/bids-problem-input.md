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
for issue in report["issues"]:
    print(issue["severity"], issue["recording_id"], issue["message"])
```

The continuous readers support EDF (`.edf`), BioSemi (`.bdf`), BrainVision
(`.vhdr`, `.eeg`, `.vmrk`) and EEGLAB (`.set` with embedded samples or a separate
`.fdt`). Companion references must resolve inside the dataset. Files declared
as epoched or discontinuous require a reader for that recording type. EEGLAB
files stored as MATLAB 7.3 require the `aeon-neuro[eeg_io]` extra.
Filters `subjects`, `sessions`, `tasks`, `acqs` and `runs` use BIDS entity values
without prefixes. No matching recordings is an explicit error report.
Every supplied filter value must match within the combined selection. A partial
match such as `subjects=["1,", "2"]` is a blocking selection diagnostic, using
the same guard as `load_bids_data`, before any native header is opened.

The returned ordinary dictionary has:

| Field | Meaning |
| --- | --- |
| `version` | Inspection-report version, currently `2`; separate from source-snapshot versions. |
| `ready` | Whether all selected sources passed this source inspection. It does not establish that a particular problem or evaluation is ready. |
| `source_ids` | Every selected recording's root-relative source path, in deterministic order. |
| `recordings` | Source descriptors for successfully inspected recordings, or `None` when no recording could be inspected. |
| `events` | Events for those recordings, with recording IDs, table-row IDs and computed sample positions when available. `None` when no recording could be inspected. |
| `dataset` | Dataset-level description, README, complete participant table/dictionary, selected participant IDs and consumed-file identities. `None` if dataset metadata could not be inspected. |
| `issues` | Dictionaries containing `severity`, `code`, `recording_id` and an actionable `message`. |
| `unverified_event_tables` | Present when a blocked recording has readable event sidecars. Entries keyed by recording ID contain published `columns` and `rows` and the table `path` when available, plus any event `metadata` dictionary and `metadata_origins`. |

Malformed or ambiguous metadata, channel-order/rate conflicts, invalid event
timing and unreadable or unsupported sources make the selection unready for
loading. The verified part of the catalogue remains visible for review. Select
a narrower scope explicitly to load a subset.

## Explore possible labels

```python
from collections import Counter

counts = Counter(
    event["trial_type"] for event in report["events"] or [] if "trial_type" in event
)
print(counts)
for recording_id, table in report.get("unverified_event_tables", {}).items():
    values = Counter(
        row["trial_type"] for row in table.get("rows", []) if "trial_type" in row
    )
    print(recording_id, values)
```

Look up the meanings of event codes in each recording's `events_metadata` or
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
and retain `bids_onset_sample=None`. `EEGDatasetInfo.events_for_cases()` omits
unknown onsets because they cannot locate epochs. Supplied sample columns must be integers, agree with one
another, and match onset when it has an exact grid coordinate.
`bids_onset_sample` is computed from onset seconds and the decoded rate, measured
from the recording's first stored sample. An exact coordinate is provided even when the published table has no sample
column. Select source events and an explicit epoch recipe before extraction;
the case engine still rejects intervals without exact sample bounds. The four added names are reserved: an existing source
column with one of those names blocks inspection rather than being overwritten.
Unknown `duration="n/a"` is preserved. Quality annotations require a separately
reviewed interpretation; their mere absence never means that trials are clean.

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
if report["ready"]:
    participants = report["dataset"]["participants"]
    for recording in report["recordings"]:
        print(recording["recording_id"], recording["sidecar_paths"])
        if recording["coordsystem"] is not None:
            print(recording["coordsystem"].get("EEGCoordinateUnits"))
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

Report version 2 adds dataset and recording sidecars and reserves
`bids_onset_sample`. `open_bids_eeg_recording` still accepts earlier version-1
source snapshots. Reinspect to include newly available metadata in the report.
The [loaded metadata view](bids-dataset-info.md) reuses this report for paired
selection and caller-reported history. Scientific choices remain explicit in
case recipes.

## Open an explicitly selected source

```python
from aeon_neuro.datasets import open_bids_eeg_recording

if not report["ready"]:
    raise ValueError(report["issues"])

descriptor = report["recordings"][0]
with open_bids_eeg_recording("/data/nm000245", descriptor) as raw:
    values = raw.get_data(start=0, stop=min(128, raw.n_times))
```

The opener resolves the recording files again and checks that each appears in
the snapshot. It verifies hashes for sidecars, BrainVision headers and markers,
and EEGLAB `.set` files with external signals. Signal file sizes and decoded
headers must also match. The report can open files in a byte-identical copy with
different modification times. Use the MNE object in a `with` block to close it.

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
