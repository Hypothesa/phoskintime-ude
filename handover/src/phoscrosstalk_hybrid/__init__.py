"""
Reference implementation of the two hybrid models handed over to phoskintime.

``node``  neural latent-rate ODE
``ude``   universal differential equation (mechanistic RHS + neural correction)
``core``  the mechanistic model, rate closures, config and input readers

Importing this package does not import JAX.
"""
