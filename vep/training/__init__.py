"""
Training pipelines for the v3 protocol — the one the study uses.

The nested cross-validation, class-imbalance dispatch and experiment runners
live in :mod:`vep.training.v3`:

    from vep.training.v3 import nested_cv_v3, species_transfer_cv_v3

The v1/v2 training path (``runner``, ``cross_validation``, ``evaluation``) and
the v2 model factory (``vep.models.registry``) were removed: nothing in the
repository called them once the v1/v2 drivers and their improvement experiments
were dropped, and they encoded a different protocol than the one reported.
``vep.training.v3.model_registry`` is self-contained.
"""
