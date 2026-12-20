"""Find what a fitted PhosKinTime model misses.

A neural network multiplies the reaction rates of a fitted model by ``exp(g(x, t))``.
The fitted parameters are never changed: only the network is trained.

    >>> ude = UDE.from_petab("petab/problem.yaml")     # doctest: +SKIP
    >>> ude.check()                                    # doctest: +SKIP
    >>> result = ude.fit(steps=300)                    # doctest: +SKIP
    >>> result.reactions.head()                        # doctest: +SKIP
"""

import jax

jax.config.update("jax_enable_x64", True)  # ODE solving needs double precision

from phoskintime_ude.correction import Correction  # noqa: E402
from phoskintime_ude.petab import PEtabProblem, UnsupportedModel  # noqa: E402
from phoskintime_ude.result import Result  # noqa: E402
from phoskintime_ude.ude import UDE, Parity, ParityError, export_run  # noqa: E402

__version__ = "0.1.0"

__all__ = [
    "UDE",
    "Correction",
    "PEtabProblem",
    "Parity",
    "ParityError",
    "Result",
    "UnsupportedModel",
    "export_run",
    "__version__",
]
