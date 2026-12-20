# SPDX-License-Identifier: MIT
"""Legacy path of :mod:`phoscrosstalk_hybrid.ude.plotting`."""

from phoscrosstalk_hybrid.ude.plotting import (
    plot_ude_fit_comparison as plot_pinn_fit_comparison,
)
from phoscrosstalk_hybrid.ude.plotting import (
    plot_ude_loss_trajectory as plot_pinn_loss_trajectory,
)
from phoscrosstalk_hybrid.ude.plotting import (
    plot_ude_residual_heatmap as plot_pinn_residual_heatmap,
)
from phoscrosstalk_hybrid.ude.plotting import (
    save_ude_plots as save_pinn_plots,
)

__all__ = [
    "plot_pinn_fit_comparison",
    "plot_pinn_loss_trajectory",
    "plot_pinn_residual_heatmap",
    "save_pinn_plots",
]
