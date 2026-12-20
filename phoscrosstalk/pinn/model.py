# SPDX-License-Identifier: MIT
"""Legacy path of :mod:`phoscrosstalk_hybrid.ude.model`."""

from phoscrosstalk_hybrid.ude.model import (
    _ACTIVATIONS,
)
from phoscrosstalk_hybrid.ude.model import (
    _UDE_OUTPUT_CLAMP as _PINN_OUTPUT_CLAMP,
)
from phoscrosstalk_hybrid.ude.model import (
    UDEAugmentation as PINNAugmentation,
)

__all__ = [
    "_ACTIVATIONS",
    "_PINN_OUTPUT_CLAMP",
    "PINNAugmentation",
]
