"""Validate a declared interpretation of published BIDS event samples."""

import math
from collections.abc import Mapping
from decimal import Decimal


def _event_timing(timing):
    """Validate the declaration and return detached JSON-compatible state."""
    if timing is None:
        return None
    if not isinstance(timing, Mapping) or timing.keys() != {
        "field",
        "index_base",
        "onset_tolerance",
    }:
        raise ValueError("event_timing needs field, index_base and onset_tolerance")
    if timing["field"] != "sample":
        raise ValueError("event_timing field must be 'sample'")
    base = timing["index_base"]
    if type(base) is not int or base not in (0, 1):
        raise ValueError("event_timing index_base must be 0 or 1")
    tolerance = timing["onset_tolerance"]
    try:
        if type(tolerance) not in (int, float) or not math.isfinite(tolerance):
            raise ValueError
        if tolerance < 0:
            raise ValueError
    except (ValueError, OverflowError) as exc:
        raise ValueError(
            "event_timing onset_tolerance must be finite seconds >= 0"
        ) from exc
    return dict(field="sample", index_base=base, onset_tolerance=float(tolerance))


def _normalized_event_sample(row, sfreq, timing):
    """Convert the published sample to a zero-based native grid coordinate."""
    published = row.get("sample", "n/a")
    if published == "n/a":
        return None
    try:
        sample = int(str(published)) - timing["index_base"]
    except ValueError as exc:
        raise ValueError("Published sample must be an integer") from exc
    if row["onset"] != "n/a":
        # Compare decimal source values on the native grid so a residual at
        # the published rounding limit does not fail due to binary rounding.
        rate = Decimal(str(sfreq))
        error = abs(Decimal(str(row["onset"])) * rate - sample)
        tolerance = Decimal(str(timing["onset_tolerance"])) * rate
        if error > tolerance:
            raise ValueError(
                f"sample={published} disagrees with onset={row['onset']} "
                "under the declared index base and onset tolerance"
            )
    return sample
