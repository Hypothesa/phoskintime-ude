"""Single place for the model imports used by the golden tests.

The hand-over package (``phoscrosstalk_hybrid``) is tried first. The fallback is
the pre-refactor layout at commit 5baae9b, so that the goldens can still be
regenerated from that code.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["JAX_ENABLE_X64"] = "true"

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

try:
    import phoscrosstalk_hybrid as PACKAGE  # noqa: E402
    from phoscrosstalk_hybrid.core.bounds import create_bounds
    from phoscrosstalk_hybrid.core.config import ModelDims
    from phoscrosstalk_hybrid.core.derived_rates import make_k_act_fn, make_s_prod_fn
    from phoscrosstalk_hybrid.core.mechanisms import compute_prev_site_idx, make_rhs
    from phoscrosstalk_hybrid.core.state import build_full_A0
    from phoscrosstalk_hybrid.node import (
        NeuralRateGenerator,
        load_neural_ode_bundle,
        run_neural_latent_rate_refinement,
        save_neural_ode_bundle,
    )
    from phoscrosstalk_hybrid.ude import UDEAugmentation as PINNAugmentation
    from phoscrosstalk_hybrid.ude import load_ude_model_bundle as load_pinn_model_bundle
    from phoscrosstalk_hybrid.ude import make_ude_rhs as make_combined_rhs
    from phoscrosstalk_hybrid.ude import run_ude_pipeline as run_pinn_pipeline
    from phoscrosstalk_hybrid.ude import save_ude_model_bundle as save_pinn_model_bundle
    from phoscrosstalk_hybrid.ude.loss import make_ude_loss_fn as make_pinn_loss_fn
except ModuleNotFoundError:  # pre-refactor layout
    import phoscrosstalk as PACKAGE  # noqa: E402
    from phoscrosstalk.config import ModelDims
    from phoscrosstalk.derived_rates import make_k_act_fn, make_s_prod_fn
    from phoscrosstalk.mechanisms import compute_prev_site_idx, make_rhs
    from phoscrosstalk.neuralODE import (
        NeuralRateGenerator,
        load_neural_ode_bundle,
        run_neural_latent_rate_refinement,
        save_neural_ode_bundle,
    )
    from phoscrosstalk.optimization import create_bounds
    from phoscrosstalk.pinn import (
        PINNAugmentation,
        load_pinn_model_bundle,
        make_combined_rhs,
        run_pinn_pipeline,
        save_pinn_model_bundle,
    )
    from phoscrosstalk.pinn.loss import make_pinn_loss_fn
    from phoscrosstalk.simulation import build_full_A0

__all__ = [
    "PACKAGE",
    "ModelDims",
    "NeuralRateGenerator",
    "PINNAugmentation",
    "build_full_A0",
    "compute_prev_site_idx",
    "create_bounds",
    "load_neural_ode_bundle",
    "load_pinn_model_bundle",
    "make_combined_rhs",
    "make_k_act_fn",
    "make_pinn_loss_fn",
    "make_rhs",
    "make_s_prod_fn",
    "run_neural_latent_rate_refinement",
    "run_pinn_pipeline",
    "save_neural_ode_bundle",
    "save_pinn_model_bundle",
]
