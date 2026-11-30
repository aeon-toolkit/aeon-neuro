"""Public views of an inspected BIDS selection."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

from aeon_neuro.datasets._bids_timing import _event_timing
from aeon_neuro.datasets._dataset_info import RecordingInfo


@dataclass(frozen=True)
class BIDSInspectionIssue:
    """An inspection diagnostic, optionally scoped to one recording."""

    recording_id: str | None
    code: str
    severity: str
    message: str


@dataclass(frozen=True)
class BIDSEventTable:
    """Published event metadata from a recording that failed inspection."""

    path: str | None = None
    columns: tuple[str, ...] = ()
    rows: tuple[dict, ...] = ()
    metadata: dict | None = None
    metadata_origins: dict | None = None


class BIDSInspectionReport:
    """Findings and selected recording IDs from a BIDS inspection.

    Parameters
    ----------
    state : dict
        Version-2 report state, typically restored from ``to_dict()``.

    Raises
    ------
    ValueError
        If the report version or required top-level fields are invalid.

    Notes
    -----
    Obtain a new report with ``inspect_bids_eeg``. Report metadata contains
    no signal samples. Properties return detached views of the saved facts.
    Use ``load_bids_dataset`` to check a saved selection against a dataset
    directory and read its signals.
    """

    def __init__(self, state):
        if (
            not isinstance(state, dict)
            or type(state.get("version")) is not int
            or state["version"] != 2
        ):
            raise ValueError("Supply version-2 BIDS inspection state")
        fields = {"source_ids", "issues", "recordings", "events", "dataset"}
        if type(state.get("ready")) is not bool or not fields <= state.keys():
            raise ValueError("Incomplete BIDS inspection state")
        _event_timing(state.get("bids_event_timing"))
        self._state = deepcopy(state)

    @property
    def ready(self):
        """Whether all selected recordings passed inspection."""
        return self._state["ready"]

    @property
    def source_ids(self):
        """Root-relative identities of all selected recordings, in order."""
        return tuple(self._state["source_ids"])

    @property
    def issues(self):
        """Diagnostics in inspection order."""
        return tuple(BIDSInspectionIssue(**issue) for issue in self._state["issues"])

    @property
    def dataset(self):
        """Dataset description, participant metadata and related source files."""
        return deepcopy(self._state["dataset"])

    @property
    def event_timing(self):
        """Declared published sample convention, or None for default checks."""
        return deepcopy(self._state.get("bids_event_timing"))

    @property
    def recordings(self):
        """RecordingInfo views of sources that passed inspection, in source order."""
        events = defaultdict(list)
        for event in self._state["events"] or ():
            events[event["recording_id"]].append(event)
        return tuple(
            RecordingInfo(recording, events[recording["recording_id"]])
            for recording in self._state["recordings"] or ()
        )

    @property
    def unverified_event_tables(self):
        """Readable published event tables for blocked sources, keyed by source ID."""
        return {
            recording_id: BIDSEventTable(
                path=table.get("path"),
                columns=tuple(table.get("columns", ())),
                rows=tuple(deepcopy(table.get("rows", ()))),
                metadata=deepcopy(table.get("metadata")),
                metadata_origins=deepcopy(table.get("metadata_origins")),
            )
            for recording_id, table in self._state.get(
                "unverified_event_tables", {}
            ).items()
        }

    def to_dict(self):
        """Return a detached version-2 report for JSON serialization."""
        return deepcopy(self._state)
