.. _data_ref:

Data
====

OpenNeuro fetching and preparation
-----------------------------------

.. autofunction:: aeon_neuro.datasets.fetch_openneuro_dataset

.. autoexception:: aeon_neuro.datasets.BIDSPreparationError

NEMAR acquisition
-----------------

.. autofunction:: aeon_neuro.datasets.fetch_nemar_dataset

Usage
-----

.. toctree::
   :maxdepth: 1

   ../classification-problems
   ../eeg-information
   ../bids-problem-input
   ../bids-dataset-info

Classification case construction
--------------------------------

.. autoclass:: aeon_neuro.datasets.ClassificationDataset

.. autofunction:: aeon_neuro.datasets.make_recording_cases

.. autofunction:: aeon_neuro.datasets.make_fixed_length_cases

.. autofunction:: aeon_neuro.datasets.make_event_cases

.. autofunction:: aeon_neuro.datasets.build_classification_dataset

.. autofunction:: aeon_neuro.datasets.validate_group_split

.. autofunction:: aeon_neuro.datasets.validate_classification_split

Aligned EEG information
-----------------------

.. autoclass:: aeon_neuro.datasets.EEGDatasetInfo
   :members:

.. autoclass:: aeon_neuro.datasets.RecordingInfo
   :members:

BIDS inspection and loading
---------------------------

.. autofunction:: aeon_neuro.datasets.inspect_bids_eeg

.. autoclass:: aeon_neuro.datasets.BIDSInspectionReport
   :members:

.. autoclass:: aeon_neuro.datasets.BIDSInspectionIssue

.. autoclass:: aeon_neuro.datasets.BIDSEventTable

.. autofunction:: aeon_neuro.datasets.load_bids_dataset

Task/rest tutorial data
-----------------------

.. autofunction:: aeon_neuro.datasets.load_kdd_full_example

.. autofunction:: aeon_neuro.datasets.load_bids.load_basic_classification_problem

.. autofunction:: aeon_neuro.datasets.load_kdd_example
