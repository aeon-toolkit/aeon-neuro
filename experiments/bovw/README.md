# BoVW on the Bonn epilepsy dataset

This historical comparison was run by Claude (Anthropic) as a coding assistant.
It used the Bonn epilepsy EEG dataset (Andrzejak et al., 2001), sets A–E.
The five classes contained 500 single-channel series in total, each truncated
to 4,096 samples. The run required a data download and took about 20 minutes.

## Setup

Each stratified cross-validation fold used a codebook learned on the training
windows, followed by one-nearest-neighbour classification with chi-squared
distance. The original run predated window sampling. Use `max_windows=None`
to retain all training windows with the current transformer.

```python
from aeon_neuro.transformations.collection import BoVWTransformer

bovw = BoVWTransformer(
    n_words=1000,
    window_size=128,
    stride=8,
    descriptor="dwt",
    wavelet="db3",
    max_windows=None,
)
```

## Results

The ten fold accuracies were 76%, 94%, 94%, 92%, 92%, 94%, 84%, 90%, 88%
and 84%. The reported mean was **88.8% ± 5.6%**.

[Wang et al. (2013)](https://doi.org/10.1016/j.bspc.2013.06.004) report
93.8% for five-class EEG in Table II. They selected the best result from a
parameter sweep that included codebooks of up to 3,500 words. This run used a
single setting with the coarsest reported stride of eight. The authors did
not publish the fold assignments, so the splits could also differ.
