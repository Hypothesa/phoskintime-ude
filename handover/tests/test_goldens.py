"""Golden (characterisation) tests for the neural ODE and UDE ("PINN") models.

They pin the behaviour of the pre-refactor code (commit 5baae9b). Passing does
not show that either model is scientifically valid, only that it is unchanged.

Tolerances
----------
``|new - golden| <= atol + rtol * |golden|``.

* Default: ``rtol=1e-8``, ``atol=1e-11``.
* ``ude_train_lbfgs``: ``rtol=1e-5``, ``atol=1e-8``. L-BFGS with a backtracking
  line search amplifies rounding: inputs perturbed by 1e-14 (relative) moved its
  outputs by up to about 75 times the default tolerance.

Measured on the pre-refactor code (CPU, x86_64 Linux): a second process, and one
restricted to a single core and a single XLA/OpenMP thread, reproduced the golden
arrays bit for bit (spread 0). Under the 1e-14 input perturbation every case
except ``ude_train_lbfgs`` stayed within 0.3 of the default tolerance. A
different CPU or JAX version was not measured.

Runtime
-------
Each case is dominated by JAX tracing and compilation, so the cases are computed
concurrently in worker processes. ``GOLDEN_WORKERS=1`` runs them serially.
"""

from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from generate_goldens import CASES, GOLDEN_DIR, load_inputs, run_case

DEFAULT_TOL = (1e-8, 1e-11)  # (rtol, atol)
CASE_TOL = {"ude_train_lbfgs": (1e-5, 1e-8)}


def check(name, result):
    rtol, atol = CASE_TOL.get(name, DEFAULT_TOL)
    with np.load(GOLDEN_DIR / f"{name}.npz") as golden:
        assert sorted(result) == sorted(golden.files)
        for key in golden.files:
            assert np.shape(result[key]) == golden[key].shape, f"{name}:{key} shape"
            np.testing.assert_allclose(
                result[key], golden[key], rtol=rtol, atol=atol, err_msg=f"{name}:{key}"
            )


def _compute(name, workdir):
    os.chdir(workdir)  # the model code writes into the current directory
    return run_case(name, load_inputs(), Path(workdir))


@pytest.fixture(scope="module")
def results(request, tmp_path_factory):
    """Return ``get(name)``, computing all selected cases up front in parallel."""
    selected = [
        item.callspec.params["name"]
        for item in request.session.items
        if item.module is request.module and hasattr(item, "callspec")
    ]
    workers = int(os.environ.get("GOLDEN_WORKERS", min(len(selected), os.cpu_count() or 1)))
    workdirs = {n: str(tmp_path_factory.mktemp(n)) for n in selected}
    if workers <= 1:
        cwd = os.getcwd()

        def get(name):
            try:
                return _compute(name, workdirs[name])
            finally:
                os.chdir(cwd)

        yield get
        return
    ctx = multiprocessing.get_context("spawn")  # JAX is not fork-safe
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = {n: pool.submit(_compute, n, workdirs[n]) for n in selected}
        yield lambda name: futures[name].result()


@pytest.mark.parametrize("name", list(CASES))
def test_golden(name, results):
    check(name, results(name))


def test_goldens_are_not_penalty_values():
    """A failed ODE solve returns a constant penalty, which would pin nothing."""
    for name, penalty in (("neural_frozen", 1e6), ("neural_joint", 1e6)):
        with np.load(GOLDEN_DIR / f"{name}.npz") as g:
            assert g["loss_initial"] < penalty and g["loss_final"] < penalty
    with np.load(GOLDEN_DIR / "ude_loss.npz") as g:
        assert g["total"] != 1e3 and np.abs(g["grad_theta"]).max() > 0
