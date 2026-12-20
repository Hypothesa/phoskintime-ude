# Configuration

`core.config.load_config(path)` merges a TOML file over built-in defaults.

=== "Neural ODE"

    ```toml
    [neural_ode]
    learn_theta = false        # true: refine theta jointly
    width = 32
    depth = 2
    steps = 500
    learning_rate = 1e-3
    optimizer = "adabelief"    # adam, adamw, adan, radam, nadam, nadamw, lion, sgd
    optax_loop = "python"      # or "scan"
    lbfgs_polish = false
    seed = 0
    rtol = 1e-5
    atol = 1e-7
    ```

=== "UDE"

    ```toml
    [pinn]                     # legacy section name
    width_size = 64
    depth = 2
    activation = "tanh"
    lambda_pinn = 0.1
    regularize = "residual_l2" # or "param_l2"
    max_steps = 500
    learning_rate = 1e-3
    lbfgs_polish_steps = 50
    seed = 0

    [solver]
    ode_adjoint = "recursive"  # the default "forward" cannot train

    [loss_weights]
    phospho = 1.0
    abundance = 1.0
    mrna = 1.0
    reg = 1.0
    ```

The `[pinn]` section, `lambda_pinn` and the `pinn_*` output names are kept from the
earlier code so that configurations and bundles still work.
