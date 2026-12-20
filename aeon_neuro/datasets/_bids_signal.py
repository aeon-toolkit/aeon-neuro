"""Identify the files a native reader needs for a BIDS EEG recording."""

from configparser import Error as ConfigError
from functools import partial
from pathlib import Path, PureWindowsPath

from scipy.io import loadmat, whosmat
from scipy.io.matlab import MatReadError

from aeon_neuro.utils.data_io import _brainvision_references

_EEG_EXTENSIONS = (".edf", ".bdf", ".vhdr", ".set")


def _storage_roots(external_roots):
    roots = tuple(Path(path).expanduser().resolve() for path in external_roots)
    for path in roots:
        if not path.is_dir():
            raise ValueError(f"External storage root is not a directory: {path}")
    return roots


def _path(root, name, external_roots=()):
    relative = Path(name)
    if (
        not relative.parts
        or relative.is_absolute()
        or PureWindowsPath(name).drive
        or "\\" in str(name)
        or ".." in relative.parts
    ):
        raise ValueError(f"Expected a root-relative BIDS path: {name}")
    path = root / relative
    resolved = path.resolve()
    if not any(resolved.is_relative_to(base) for base in (root, *external_roots)):
        raise ValueError(f"Source is outside the BIDS root and allowed storage: {name}")
    # The native readers use the dataset filename to find adjacent companions.
    return path


def _companion(root, entry, reference, suffix, external_roots):
    relative = Path(reference)
    if (
        relative.is_absolute()
        or PureWindowsPath(reference).drive
        or "\\" in reference
        or ".." in relative.parts
        or relative.suffix != suffix
    ):
        raise ValueError(f"Invalid {suffix} companion reference in {entry.name}")
    name = (entry.parent / relative).relative_to(root).as_posix()
    return _path(root, name, external_roots)


def _mat_inventory(path):
    try:
        variables = whosmat(path, appendmat=False)
    except NotImplementedError:
        # SciPy handles the ordinary SET files. MATLAB 7.3 uses HDF5.
        try:
            from pymatreader import read_mat
            from pymatreader import whosmat as hdf5_inventory
        except ImportError as exc:
            raise NotImplementedError(
                "EEGLAB MATLAB 7.3 files require aeon-neuro[eeg_io]"
            ) from exc
        return {name: kind for name, _, kind in hdf5_inventory(path)}, read_mat
    return (
        {name: kind for name, _, kind in variables},
        partial(loadmat, appendmat=False, simplify_cells=True),
    )


def _eeglab_data_reference(path):
    try:
        variables, read = _mat_inventory(path)
        if "ALLEEG" in variables:
            raise NotImplementedError("An EEGLAB ALLEEG array is not a recording")
        fields = ["EEG"] if "EEG" in variables else ["trials"]
        if "EEG" not in variables and variables.get("data") == "char":
            fields.append("data")
        # Skip numeric data stored as a top-level variable. Legacy structures
        # may contain both the metadata and the samples in the same variable.
        content = read(path, variable_names=fields)
        content = content.get("EEG", content)
        content = content.get("EEG", content)
        trials = int(content.get("trials", 1))
    except (AttributeError, IndexError, MatReadError, TypeError) as exc:
        raise ValueError(f"Cannot read EEGLAB header {path.name}: {exc}") from exc
    if trials != 1:
        raise NotImplementedError("Epoched EEGLAB data require an epoch reader")
    reference = content.get("data")
    return reference if isinstance(reference, str) else None


def _recording_files(root, entry, external_roots):
    """Return paths mapped to whether they contain metadata only."""
    match entry.suffix:
        case ".vhdr":
            try:
                references = _brainvision_references(entry)
            except ConfigError as exc:
                raise ValueError(
                    f"Cannot read BrainVision header {entry.name}"
                ) from exc
            if references.keys() != {"DataFile", "MarkerFile"}:
                raise ValueError(
                    "BrainVision header needs DataFile and MarkerFile links"
                )
            signal = _companion(
                root, entry, references["DataFile"], ".eeg", external_roots
            )
            markers = _companion(
                root, entry, references["MarkerFile"], ".vmrk", external_roots
            )
            return {entry: True, signal: False, markers: True}
        case ".set":
            reference = _eeglab_data_reference(entry)
            if reference is not None:
                signal = _companion(root, entry, reference, ".fdt", external_roots)
                if not signal.exists():
                    # MNE also tries the same-stem FDT after BIDS tooling renames
                    # the files without updating a stale relative reference.
                    name = entry.with_suffix(".fdt").relative_to(root).as_posix()
                    signal = _path(root, name, external_roots)
                return {entry: True, signal: False}
    return {entry: False}
