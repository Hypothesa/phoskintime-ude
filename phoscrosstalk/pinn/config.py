# SPDX-License-Identifier: MIT
"""Legacy path of :mod:`phoscrosstalk_hybrid.ude.config`."""

from phoscrosstalk_hybrid.ude.config import (
    UDE_DEFAULTS as PINN_DEFAULTS,
)
from phoscrosstalk_hybrid.ude.config import (
    get_ude_cfg as get_pinn_cfg,
)
from phoscrosstalk_hybrid.ude.config import (
    validate_ude_config as validate_pinn_config,
)

__all__ = [
    "PINN_DEFAULTS",
    "get_pinn_cfg",
    "validate_pinn_config",
]
