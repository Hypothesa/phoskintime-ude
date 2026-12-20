# SPDX-License-Identifier: MIT
"""Legacy path of :mod:`phoscrosstalk_hybrid.ude.io`."""

from phoscrosstalk_hybrid.ude.io import (
    load_ude_model_bundle as load_pinn_model_bundle,
)
from phoscrosstalk_hybrid.ude.io import (
    save_ude_model_bundle as save_pinn_model_bundle,
)
from phoscrosstalk_hybrid.ude.io import (
    save_ude_outputs as save_pinn_outputs,
)
from phoscrosstalk_hybrid.ude.io import (
    save_ude_residuals as save_pinn_residuals,
)

__all__ = [
    "load_pinn_model_bundle",
    "save_pinn_model_bundle",
    "save_pinn_outputs",
    "save_pinn_residuals",
]
