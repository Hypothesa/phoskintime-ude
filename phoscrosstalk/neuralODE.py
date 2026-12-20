"""Re-exports :mod:`phoscrosstalk_hybrid.node` under the old module name."""

from phoscrosstalk_hybrid.node import (  # noqa: F401
    JointNeuralMechanisticModel,
    LatentRateMLP,
    NeuralRateGenerator,
    load_neural_ode_bundle,
    run_neural_latent_rate_refinement,
    save_neural_ode_bundle,
    save_neural_ode_plots,
)
from phoscrosstalk_hybrid.node.model import _EPS  # noqa: F401
