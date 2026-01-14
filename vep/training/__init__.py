"""
Training pipelines and evaluation.

This subpackage provides:
- cross_validation: Nested CV with multi-seed support
- hyperopt: Optuna-based hyperparameter optimization
- evaluation: Metrics computation and result storage
- runner: Experiment runner for local and HPC execution
"""

from vep.training.cross_validation import (
    nested_cross_validation,
    simple_cross_validation,
    NestedCVResult,
)
from vep.training.evaluation import (
    compute_metrics,
    aggregate_results,
)

__all__ = [
    'nested_cross_validation',
    'simple_cross_validation',
    'NestedCVResult',
    'compute_metrics',
    'aggregate_results',
]
