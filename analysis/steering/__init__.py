"""Canonical additive SAE causal steering hooks for ProGen-3."""
from analysis.steering.additive_hook import (
    AdditiveSteeringConfig,
    ProGen3AdditiveSteeringHook,
    compute_additive_hidden_displacement,
    make_matched_orthogonal_direction,
    verify_hook_boundary_equivalence,
)

__all__ = [
    "AdditiveSteeringConfig",
    "ProGen3AdditiveSteeringHook",
    "compute_additive_hidden_displacement",
    "make_matched_orthogonal_direction",
    "verify_hook_boundary_equivalence",
]
