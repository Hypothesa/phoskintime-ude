# SPDX-License-Identifier: MIT
"""Legacy path of :mod:`phoscrosstalk_hybrid.ude.utils`."""

from phoscrosstalk_hybrid.ude.utils import (
    safe_to_numpy,
    state_labels,
)
from phoscrosstalk_hybrid.ude.utils import (
    ude_param_count as pinn_param_count,
)

__all__ = [
    "pinn_param_count",
    "safe_to_numpy",
    "state_labels",
]
