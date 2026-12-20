"""Re-exports the neural-ODE overlay and residual reports under the old name."""

import matplotlib
from phoscrosstalk_hybrid.node import (  # noqa: F401
    plot_neural_ode_overlay,
    plot_neural_residuals,
    save_neural_ode_residuals,
)

# Importing this module has always selected the Agg backend.
matplotlib.use("Agg")
