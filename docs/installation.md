# Installation

`aeon-neuro` supports Python 3.11, 3.12 and 3.13. The test suite runs on
Ubuntu, macOS and Windows. Results can vary across platforms.

For most users, start with a [virtual environment](#using-a-pip-venv)
and [install from PyPI](#install-the-latest-release-from-pypi).
To run the notebooks or edit the code, use a
[source checkout](#run-the-examples-from-a-source-checkout).

## Using a pip venv

Check which Python interpreter you are using before creating the environment.
These commands assume a supported Python version is on your path.

On macOS and Linux, run

```{code-block} bash
python3 --version
python3 -m venv aeon-neuro-venv
source aeon-neuro-venv/bin/activate
```

On Windows in PowerShell, run

```{code-block} powershell
python --version
python -m venv aeon-neuro-venv
.\aeon-neuro-venv\Scripts\Activate.ps1
```

Activate the environment again when you open a new terminal. Using
`python -m pip` installs packages for the active Python interpreter.

## Install the latest release from PyPI

Install the [PyPI package](https://pypi.org/project/aeon-neuro/) and
check that Python can import it.

```{code-block} console
$ python -m pip install --upgrade aeon-neuro
$ python -c "import aeon_neuro; print(aeon_neuro.__version__)"
```

## Optional dependencies

Choose the extras needed for your workflow. For example, to install
additional EEG file readers and writers, run

```{code-block} console
$ python -m pip install --upgrade "aeon-neuro[eeg_io]"
```

| Extra | Use |
| --- | --- |
| `eeg_io` | Additional EEG readers and writers |
| `openneuro` | Fetch OpenNeuro datasets |
| `nemar` | Fetch NEMAR recordings |
| `dl` | TensorFlow and Keras |
| `binder` | Notebook environment |
| `dev` | Development tools and test fixtures |
| `docs` | Build the documentation |

The `all_extras` group requests `aeon[all_extras]` and `aeon-neuro[eeg_io]`.
Other groups such as `openneuro` and `nemar` are declared separately.
Combine extras in one quoted requirement when needed.

```{code-block} console
$ python -m pip install "aeon-neuro[eeg_io,openneuro]"
```

See [the dependency declarations](https://github.com/aeon-toolkit/aeon-neuro/blob/main/pyproject.toml)
for the package lists on the development branch.

## Run the examples from a source checkout

Use Git to get the notebooks and example recordings. The wheel omits the
raw EEG files. From an activated environment, install the checkout in
editable mode and start JupyterLab.

```{code-block} console
$ git clone https://github.com/aeon-toolkit/aeon-neuro.git
$ cd aeon-neuro
$ python -m pip install -e ".[binder,dev]"
$ python -m jupyterlab
```

Open `examples/bids_inspection.ipynb` for an offline example. The `dev`
extra supplies PyBV to generate the BrainVision recordings. The
[examples README](https://github.com/aeon-toolkit/aeon-neuro/blob/main/examples/README.md)
also gives commands to execute notebooks from a terminal.

## Install the latest development version using pip

To try the current `main` branch in a fresh environment without keeping a
checkout, install directly from GitHub. This requires Git.

```{code-block} console
$ python -m pip install "aeon-neuro @ git+https://github.com/aeon-toolkit/aeon-neuro.git@main"
```

## Install from conda-forge

Check the version available on
[conda-forge](https://anaconda.org/conda-forge/aeon-neuro) if you need a
specific feature. Package versions may differ between channels.

```{code-block} console
$ conda create -n aeon-neuro-env -c conda-forge aeon-neuro
$ conda activate aeon-neuro-env
$ conda list aeon-neuro
```

Install any optional dependencies separately in the conda environment.

## Troubleshooting

### `ModuleNotFoundError` or `ImportError`

Check which interpreter is running, where the package is installed and
whether its dependencies are consistent.

```{code-block} console
$ python -c "import sys; print(sys.executable)"
$ python -m pip show aeon-neuro
$ python -m pip check
```

In a notebook, run `import sys` and `print(sys.executable)` in a cell.
If the paths differ, choose the kernel for the environment where you
installed `aeon-neuro`. For a missing optional package, install the
[corresponding extra](#optional-dependencies) in that environment.

### Installing extras on macOS with an ARM processor

If an optional dependency has no compatible wheel for your platform,
try installing just the extras you need. Include the Python version,
platform and failing package in any
[installation issue](https://github.com/aeon-toolkit/aeon-neuro/issues).

### `no matches found` when installing extras

Some shells treat square brackets as filename patterns. Quote the full
requirement, for example `python -m pip install "aeon-neuro[all_extras]"`.
