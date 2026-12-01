"""Compatibility imports for the former MIRA model module."""

from learning.mira_model import (
    ADDPairErrorMetrics,
    CARRY_FEATURE_SLICES,
    CARRY_GROUPS,
    CARRY_VELOCITY_FEATURE_SLICES,
    CARRY_VELOCITY_GROUPS,
    EXPECTED_GROUPS,
    FEATURE_DIM,
    FEATURE_SLICES,
    HIDDEN_WIDTHS,
    METRIC_NAMES,
    MIRAModel,
    MONOTONE_SCHEMA_VERSION,
    NonnegativeNormalizedLinear,
    aggregate_error_metrics,
    physical_feature_slices,
)

MIRAMonotoneModel = MIRAModel
