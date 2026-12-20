# SPDX-License-Identifier: MIT
"""Legacy path of :mod:`phoscrosstalk_hybrid.ude.loss`."""

from phoscrosstalk_hybrid.ude.loss import (
    make_ude_loss_fn as make_pinn_loss_fn,
)

__all__ = [
    "make_pinn_loss_fn",
]
