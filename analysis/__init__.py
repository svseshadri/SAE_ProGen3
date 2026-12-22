"""Reusable scientific analysis package organized by functionality.

Provides minimal import aliases strictly for the five module paths referenced
by frozen, SHA-256-fingerprinted files under ``topk_sae/sweeps/``
(``evaluation.py`` and ``methodology.py``), which remain byte-identical for
historical reproducibility.
"""
from __future__ import annotations

import importlib
import sys

_FROZEN_SWEEP_ALIASES = {
    "analysis.autoregressive_metrics": "analysis.fidelity.autoregressive_metrics",
    "analysis.fidelity_metrics": "analysis.fidelity.fidelity_metrics",
    "analysis.numerical_reproducibility": "analysis.fidelity.numerical_reproducibility",
    "analysis.representation_validation": "analysis.fidelity.representation_validation",
    "analysis.sprint5_behavior_aware": "analysis.fidelity.behavior_aware_objective",
}


def _install_frozen_aliases() -> None:
    for legacy_name, target_name in _FROZEN_SWEEP_ALIASES.items():
        if legacy_name not in sys.modules:
            sys.modules[legacy_name] = importlib.import_module(target_name)


_install_frozen_aliases()
