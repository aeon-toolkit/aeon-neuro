"""Deep learning based EEG classifiers."""

__all__ = [
    "BraindecodeClassifier",
    "CBraModClassifier",
    "DeepConvNetClassifier",
    "EEGConformerClassifier",
    "EEGNetClassifier",
    "EEGPTClassifier",
    "LabramClassifier",
    "MAttClassifier",
    "SPDLearnClassifier",
    "TSMNetClassifier",
]


from aeon_neuro.classification.deep_learning._braindecode import BraindecodeClassifier
from aeon_neuro.classification.deep_learning._cbramod import CBraModClassifier
from aeon_neuro.classification.deep_learning._deepconvnet import DeepConvNetClassifier
from aeon_neuro.classification.deep_learning._eegconformer import (
    EEGConformerClassifier,
)
from aeon_neuro.classification.deep_learning._eegnet import EEGNetClassifier
from aeon_neuro.classification.deep_learning._eegpt import EEGPTClassifier
from aeon_neuro.classification.deep_learning._labram import LabramClassifier
from aeon_neuro.classification.deep_learning._matt import MAttClassifier
from aeon_neuro.classification.deep_learning._spdlearn import SPDLearnClassifier
from aeon_neuro.classification.deep_learning._tsmnet import TSMNetClassifier
