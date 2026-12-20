"""
Neural latent-rate ODE: networks, losses, training, export and plots.

Start at :func:`run_neural_latent_rate_refinement`.  The specification is
``handover/SPEC.md``, Part 1.
"""

from phoscrosstalk_hybrid.node.io import (
    load_neural_ode_bundle,
    save_neural_ode_bundle,
    save_neural_ode_residuals,
)
from phoscrosstalk_hybrid.node.model import (
    JointNeuralMechanisticModel,
    LatentRateMLP,
    NeuralRateGenerator,
)
from phoscrosstalk_hybrid.node.plotting import (
    plot_neural_ode_overlay,
    plot_neural_residuals,
    save_neural_ode_plots,
)
from phoscrosstalk_hybrid.node.refine import run_neural_latent_rate_refinement

__all__ = [
    "JointNeuralMechanisticModel",
    "LatentRateMLP",
    "NeuralRateGenerator",
    "load_neural_ode_bundle",
    "plot_neural_ode_overlay",
    "plot_neural_residuals",
    "run_neural_latent_rate_refinement",
    "save_neural_ode_bundle",
    "save_neural_ode_plots",
    "save_neural_ode_residuals",
]
