# Examples

`bids_inspection.ipynb` shows how to inspect local BIDS EEG, save and load a
selection, and build labelled windows around events. It runs offline on a
generated dataset. Set `AEON_NEURO_P3_ROOT` to a local ERP CORE v1.1.1 BIDS
directory with P3 participant 021 to check the published sample convention and
build raw-trigger P3 cases.

`classification.ipynb` generates BrainVision recordings, converts them to BIDS,
aligns explicitly mapped channel names/orders and constructs labelled windows.
An aeon distance baseline and CSP+LDA use the same participant-held-out split.
Assertions check source preservation, exact sample picks, channel errors, case
assignments and prediction alignment. The signals are generated and establish
software behavior rather than real EEG performance.

`data_loading.ipynb` uses the bundled task/rest recordings from one
participant. For both conditions it trains on runs 01–03, then opens runs
04–06 for testing. Earlier versions split each recording in half, so the
two scores are not directly comparable. The archived KDD files use runs
01 and 03 and are only used for loading and plotting.

From a source checkout, install the notebook and development dependencies:

```bash
python -m pip install -e '.[binder,dev]'
jupyter nbconvert --to notebook --execute examples/bids_inspection.ipynb \
    --output bids-inspection-executed.ipynb --output-dir /tmp
jupyter nbconvert --to notebook --execute examples/classification.ipynb \
    --output classification-executed.ipynb --output-dir /tmp
jupyter nbconvert --to notebook --execute examples/data_loading.ipynb \
    --output data-loading-executed.ipynb --output-dir /tmp
```

The development extra includes PyBV for generating BrainVision fixtures; no new
core dependency is required. The example downloads no data and cleans up its
temporary recording/BIDS files. Saved notebook outputs are unnecessary for the
source example.
