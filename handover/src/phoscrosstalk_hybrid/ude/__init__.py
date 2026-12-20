# SPDX-License-Identifier: MIT
"""
Universal differential equation (UDE) hybrid model::

    dx/dt = f_mech(x, theta, t) + g_phi(x, t)

Formerly called "PINN"; it has no physics-informed (collocation) loss. The
``[pinn]`` config section, ``lambda_pinn`` and the ``pinn_*`` file, directory
and column names are kept unchanged.
"""

from phoscrosstalk_hybrid.ude.config import (
    UDE_DEFAULTS,
    get_ude_cfg,
    validate_ude_config,
)
from phoscrosstalk_hybrid.ude.io import load_ude_model_bundle, save_ude_model_bundle
from phoscrosstalk_hybrid.ude.loss import make_ude_loss_fn
from phoscrosstalk_hybrid.ude.model import UDEAugmentation
from phoscrosstalk_hybrid.ude.pipeline import run_ude_pipeline
from phoscrosstalk_hybrid.ude.rhs import make_ude_rhs

__all__ = [
    "UDE_DEFAULTS",
    "UDEAugmentation",
    "get_ude_cfg",
    "load_ude_model_bundle",
    "make_ude_loss_fn",
    "make_ude_rhs",
    "run_ude_pipeline",
    "save_ude_model_bundle",
    "validate_ude_config",
]
