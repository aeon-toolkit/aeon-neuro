# Dataset utilities

## NEMAR acquisition

`fetch_nemar_dataset` downloads an exact release and explicit EEG selection,
including compatible BIDS metadata and declared signal companions. Completed
selections are verified locally on reuse. Entity labels must match complete
alphanumeric tokens; malformed labels are excluded from subject/task selection.
BrainVision companion references come from the header's Common Infos section.
See [the dataset guide](../../docs/datasets.md#nemar-bids-recordings) for installation,
offline caches and reading EEGLAB files. Development installs include nemar-py
so the offline provider integration tests run alongside the ordinary suite.

## Aligned EEG information

`EEGDatasetInfo.from_arrays` records explicit rate, ordered channels, optional
units, subjects and groups for dense or variable-length collections. Direct
construction accepts optional source/dataset metadata without reading files.
Paired selection copies signals and information in the same order; `to_dict`
provides restorable detached state. See [the information guide](../../docs/eeg-information.md).
Both information classes list their public properties, types and optional values
in their class docstrings. The guide's
[dictionary reference](../../docs/eeg-information.md#dictionary-structure)
documents source state and current views together, including their different
selection scopes.
Fixed internal records use named dataclass fields; public properties and the
versioned dictionary format retain their detached values. Flexible source JSON,
table rows and custom metadata fields remain available without schema coercion.

Source participant IDs may be unknown (`None`), including in a collection with
known IDs. Aligned rows retain these unknowns; the serialized selected-participant
scope lists only known string/integer IDs, preserving their types through selection.

Source-only selection preserves omitted optional diagnostics and filters supplied
diagnostics to the selected recordings and dataset scope. Restored sample grids
must lie inside their half-open source support `[start, stop)`, excluding `stop`.
Declared case participants may differ from original recording subjects, such as
event-level actors. Unknown identities and independent groups remain supported.
NumPy integer identities and layout numbers normalize to Python values for
portable state. Grid checks reject overflow, and malformed diagnostics fail during construction. Empty collections
still validate dense channel/sample axes, numeric types and supplied units.


## Local BIDS sources

`inspect_bids_eeg` reads headers and sidecars for continuous EDF, BDF,
BrainVision and EEGLAB. A blocked recording can still expose its published
event labels through the named inspection report. `load_bids_dataset` accepts
entity filters or a reviewed report and returns full recordings with aligned
`EEGDatasetInfo`. It checks metadata hashes, signal file sizes and the decoded
header, so identical copies can have different file timestamps. Supply
`external_roots` at inspection and loading when source files use shared storage.
Use `event_timing` during inspection to declare a published sample index base
and onset tolerance. The reviewed report carries that declaration into replay.
Existing case helpers retain source provenance in `dataset.info`.
Explicitly supplied channel rows remain available when an unrelated sidecar path
is supplied. Only an explicit absent channel sidecar marks those rows
unavailable. See [BIDS loading](../../docs/bids-dataset-info.md).

## Executed EEG processing

`info.process` keeps arrays, current layouts, original source support and executed
history aligned for channel selection, scaling, crop, resampling, filtering and
reference operations. Resampling uses the exact requested rate ratio with bounded
filter factors and preserves exact source-grid coordinates through JSON replay.
Changing the rate requires at least two input samples per row. Resampling at
the current rate preserves temporal context. Pass the full `EEGDatasetInfo`
to the case builder to retain processing provenance and original-source
support checks during split validation.
See the [EEG information guide](../../docs/eeg-information.md).
