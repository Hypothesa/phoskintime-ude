"""The universal differential equation with the fitted parameters frozen."""

from __future__ import annotations

import fnmatch
import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

from phoskintime_ude.correction import Correction
from phoskintime_ude.petab import PEtabProblem, UnsupportedModel
from phoskintime_ude.result import Result
from phoskintime_ude.sbml import MULTIPLIER, NOISE, OBSERVABLE, compile_problem

SOLVERS = {"kvaerno5": diffrax.Kvaerno5, "kvaerno3": diffrax.Kvaerno3, "tsit5": diffrax.Tsit5}


class ParityError(RuntimeError):
    """The JAX model does not reproduce the fitted model; training on it would mislead."""


@dataclass(frozen=True)
class Parity:
    """Comparison of the JAX model (no correction) with PhosKinTime's predictions."""

    max_relative_difference: float
    n_compared: int
    tolerance: float

    @property
    def ok(self) -> bool:
        return self.n_compared > 0 and self.max_relative_difference <= self.tolerance


@dataclass(frozen=True)
class _Condition:
    name: str
    p: jax.Array  # every constant, fitted values included; never trained
    x0: jax.Array
    rows: np.ndarray  # positions in the measurement table
    time_index: np.ndarray
    observable_index: np.ndarray
    noise_index: np.ndarray


class UDE:
    """A fitted model plus a trainable correction on its reaction rates.

    Build it with :meth:`from_petab` or :meth:`from_run`.
    """

    def __init__(
        self,
        problem: PEtabProblem,
        *,
        solver: str = "kvaerno3",
        rtol: float = 1e-8,
        atol: float = 1e-10,
        max_steps: int = 100_000,
        dense_points: int = 50,
    ):
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {sorted(SOLVERS)}")
        self.problem = problem
        self.settings = dict(
            solver=solver, rtol=rtol, atol=atol, max_steps=max_steps, dense_points=dense_points
        )
        self.compiled = compile_problem(problem)
        module = self.compiled.module
        self._pid = {name: i for i, name in enumerate(module.PIDS)}
        self._xid = {name: i for i, name in enumerate(module.XIDS)}
        self._yid = {name: i for i, name in enumerate(module.YIDS)}
        self._multipliers = jnp.array(
            [self._pid[MULTIPLIER + r] for r in self.compiled.reactions], dtype=int
        )

        times = problem.measurements["time"].to_numpy(float)
        t_end = float(times.max())
        if t_end <= 0:
            raise UnsupportedModel("all measurements are at time 0")
        events = [r.time for r in self.compiled.recordings if r.time <= t_end]
        self.times = np.unique(np.concatenate([times, events, np.linspace(0, t_end, dense_points)]))
        self.t_end = t_end
        self.conditions = [
            self._condition(c) for c in problem.measurements["simulationConditionId"].unique()
        ]
        self.measurement = problem.measurements["measurement"].to_numpy(float)
        observable = problem.observables.loc[problem.measurements["observableId"]]
        self._log_base = self._column(
            observable,
            "observableTransformation",
            "lin",
            {"lin": 0.0, "log": 1.0, "log10": np.log(10.0)},
        )
        self._laplace = self._column(
            observable, "noiseDistribution", "normal", {"normal": 0.0, "laplace": 1.0}
        )

    @staticmethod
    def _column(table: pd.DataFrame, name: str, default: str, codes: dict) -> np.ndarray:
        values = table[name].fillna(default) if name in table else [default] * len(table)
        unknown = set(values) - set(codes)
        if unknown:
            raise UnsupportedModel(f"{name}: unsupported value(s) {sorted(unknown)}")
        return np.array([codes[v] for v in values], dtype=float)

    def _value(self, item) -> float:
        if isinstance(item, str) and item in self.problem.parameters.index:
            return float(self.problem.parameters.loc[item, "nominalValue"])
        return float(item)

    def _condition(self, name: str) -> _Condition:
        module = self.compiled.module
        p = np.array(module.P0, dtype=float)
        for pid, row in self.problem.parameters.iterrows():
            if pid in self._pid:
                p[self._pid[pid]] = float(row["nominalValue"])
        row = self.problem.conditions.loc[name]
        states = {}
        for column, value in row.items():
            if column == "conditionName" or pd.isna(value):
                continue
            if column in self._pid:
                p[self._pid[column]] = self._value(value)
            elif column in self._xid:
                states[self._xid[column]] = self._value(value)
            else:
                raise UnsupportedModel(f"condition column {column!r} is not a parameter or state")
        x0, p_full = module.initial_values(jnp.asarray(p))
        for index, value in states.items():
            x0 = x0.at[index].set(value)

        measurements = self.problem.measurements
        rows = np.flatnonzero((measurements["simulationConditionId"] == name).to_numpy())
        observables = measurements["observableId"].to_numpy()[rows]
        return _Condition(
            name=name,
            p=p_full,
            x0=x0,
            rows=rows,
            time_index=np.searchsorted(self.times, measurements["time"].to_numpy(float)[rows]),
            observable_index=np.array([self._yid[OBSERVABLE + o] for o in observables]),
            noise_index=np.array([self._yid[NOISE + o] for o in observables]),
        )

    @classmethod
    def from_petab(cls, path: str | Path, **options) -> UDE:
        """Load from a PEtab YAML file or folder. Options are those of :class:`UDE`."""
        return cls(PEtabProblem.from_yaml(path), **options)

    @classmethod
    def from_run(cls, run_dir: str | Path, out: str | Path, *, project_dir=None, **options) -> UDE:
        """Export a finished PhosKinTime run to ``out`` and load it (needs ``phoskintime``)."""
        export_run(run_dir, out, project_dir=project_dir)
        return cls.from_petab(out, **options)

    # ------------------------------------------------------------------ simulation

    def _parameters(self, correction, selected, condition: _Condition, t, x):
        if correction is None:
            return condition.p, None
        g = correction(t, x)
        return condition.p.at[self._multipliers[selected]].set(jnp.exp(g)), g

    def _simulate(self, correction, selected, condition: _Condition, tolerances):
        """States, outputs and log-multipliers at ``self.times``; plus a success flag."""
        module = self.compiled.module

        def vector_field(t, x, args):
            p, _ = self._parameters(correction, selected, condition, t, x)
            return module.f_dxdt(t, x, p)

        solution = diffrax.diffeqsolve(
            diffrax.ODETerm(vector_field),
            SOLVERS[self.settings["solver"]](),
            t0=0.0,
            t1=self.t_end,
            dt0=None,
            y0=condition.x0,
            saveat=diffrax.SaveAt(ts=jnp.asarray(self.times)),
            stepsize_controller=diffrax.PIDController(rtol=tolerances[0], atol=tolerances[1]),
            max_steps=self.settings["max_steps"],
            adjoint=diffrax.RecursiveCheckpointAdjoint(),
            throw=False,
        )
        states = solution.ys

        def constants(t, x):
            return self._parameters(correction, selected, condition, t, x)

        p, g = (
            jax.vmap(constants)(jnp.asarray(self.times), states)
            if correction is not None
            else (
                jnp.broadcast_to(condition.p, (len(self.times), condition.p.size)),
                jnp.zeros((len(self.times), 0)),
            )
        )
        for record in self.compiled.recordings:
            if record.time > self.t_end:
                continue
            at = int(np.searchsorted(self.times, record.time))
            stored = module.f_y(self.times[at], states[at], p[at])[self._yid[record.source]]
            after = jnp.asarray(self.times >= record.time)
            column = self._pid[record.target]
            p = p.at[:, column].set(jnp.where(after, stored, p[:, column]))
        outputs = jax.vmap(module.f_y)(jnp.asarray(self.times), states, p)
        return states, outputs, g, solution.result == diffrax.RESULTS.successful

    def _predict(self, correction, selected, tolerances=None):
        """Predictions and noise for every measurement row, mean squared correction."""
        tolerances = tolerances or (self.settings["rtol"], self.settings["atol"])
        prediction = jnp.zeros(len(self.measurement))
        sigma = jnp.zeros(len(self.measurement))
        penalty, ok, traces = 0.0, True, []
        for condition in self.conditions:
            _, outputs, g, success = self._simulate(correction, selected, condition, tolerances)
            prediction = prediction.at[condition.rows].set(
                outputs[condition.time_index, condition.observable_index]
            )
            sigma = sigma.at[condition.rows].set(
                outputs[condition.time_index, condition.noise_index]
            )
            if correction is not None:
                penalty = penalty + jnp.mean(g**2) / len(self.conditions)
            ok = ok & success
            traces.append(g)
        return prediction, sigma, penalty, ok, traces

    def _nllh(self, prediction, sigma) -> jax.Array:
        """Negative log-likelihood per measurement, following the PEtab definitions."""
        # everything computed with numpy here is constant data, never traced
        logged = self._log_base > 0
        base = np.where(logged, self._log_base, 1.0)
        positive = np.where(logged, self.measurement, 1.0)
        measured = np.where(logged, np.log(positive) / base, self.measurement)
        jacobian = np.where(logged, np.log(positive * base), 0.0)
        safe = jnp.where(logged, jnp.clip(prediction, 1e-30), 1.0)
        residual = measured - jnp.where(logged, jnp.log(safe) / base, prediction)
        normal = 0.5 * jnp.log(2 * jnp.pi * sigma**2) + 0.5 * (residual / sigma) ** 2
        laplace = jnp.log(2 * sigma) + jnp.abs(residual) / sigma
        return jnp.where(self._laplace > 0, laplace, normal) + jacobian

    def _misfit(self, prediction, sigma) -> jax.Array:
        """The data-dependent part of the nllh: what a better prediction can reduce."""
        logged = self._log_base > 0
        constant = np.where(
            logged,
            np.log(np.where(logged, self.measurement, 1.0) * np.where(logged, self._log_base, 1.0)),
            0.0,
        )
        scale = jnp.where(
            self._laplace > 0, jnp.log(2 * sigma), 0.5 * jnp.log(2 * jnp.pi * sigma**2)
        )
        return self._nllh(prediction, sigma) - scale - constant

    def _compiled_predict(self, tolerances=None):
        """A freshly compiled :meth:`_predict`, so no stale model values are ever reused."""

        def run(correction, selected):
            return self._predict(correction, selected, tolerances)

        return eqx.filter_jit(run)

    def predict(self) -> np.ndarray:
        """Predictions of the fitted model (no correction), one per measurement row."""
        prediction, _, _, ok, _ = self._compiled_predict()(None, np.array([], dtype=int))
        if not bool(ok):
            raise RuntimeError("the ODE solver failed on the fitted model")
        return np.asarray(prediction)

    def check(self, tolerance: float = 1e-4, reference: str | Path | None = None) -> Parity:
        """Compare with the predictions PhosKinTime exported (``phoskintime_reference.tsv``)."""
        path = (
            Path(reference) if reference else self.problem.directory / "phoskintime_reference.tsv"
        )
        if not path.is_file():
            return Parity(float("inf"), 0, tolerance)
        table = pd.read_csv(path, sep="\t")
        mine = self.problem.measurements.assign(_mine=self.predict())
        keys = ["observableId", "time"]
        if "simulationConditionId" in table:
            keys.append("simulationConditionId")
        merged = mine.merge(table[keys + ["prediction"]].drop_duplicates(keys), on=keys)
        if merged.empty:
            return Parity(float("inf"), 0, tolerance)
        difference = np.abs(merged["_mine"] - merged["prediction"]) / np.maximum(
            np.abs(merged["prediction"]), 1e-8
        )
        return Parity(float(difference.max()), len(merged), tolerance)

    def parity(self, tolerance: float = 1e-4, reference: str | Path | None = None) -> pd.DataFrame:
        """:meth:`check` as a one-row table: ``max_relative_difference``, ``n_compared``,
        ``tolerance``, ``ok``."""
        parity = self.check(tolerance, reference)
        return pd.DataFrame(
            [
                {
                    "max_relative_difference": parity.max_relative_difference,
                    "n_compared": parity.n_compared,
                    "tolerance": parity.tolerance,
                    "ok": parity.ok,
                }
            ]
        )

    # ------------------------------------------------------------------ training

    def select(self, patterns: str | Sequence[str]) -> np.ndarray:
        """Indices of the reactions whose id or name matches any of the glob patterns."""
        patterns = [patterns] if isinstance(patterns, str) else list(patterns)
        chosen = [
            i
            for i, (rid, name) in enumerate(
                zip(self.compiled.reactions, self.compiled.reaction_names, strict=True)
            )
            if any(fnmatch.fnmatch(rid, p) or fnmatch.fnmatch(name, p) for p in patterns)
        ]
        if not chosen:
            raise ValueError(f"no reaction matches {patterns}")
        return np.array(chosen)

    def _network(self, settings: dict, x_scale) -> Correction:
        return Correction.from_settings(
            settings, x_scale, self.t_end, len(self.select(settings["reactions"]))
        )

    def fit(
        self,
        reactions: str | Sequence[str] = "*",
        *,
        steps: int = 500,
        learning_rate: float = 1e-2,
        penalty: float = 0.1,
        bound: float = 3.0,
        width: int = 32,
        depth: int = 2,
        seed: int = 0,
        holdout_times: Sequence[float] = (),
        rtol: float = 1e-6,
        atol: float = 1e-8,
        require_parity: bool = True,
        log_every: int = 25,
        progress: Callable[[dict], None] | None = None,
    ) -> Result:
        """Train the correction. The fitted parameters stay exactly as loaded.

        The loss is ``misfit / misfit_of_the_fitted_model + penalty * mean(g**2)`` on
        the training data, so ``penalty`` does not depend on how the noise values are
        scaled: it is the fraction of the original misfit that an RMS log-multiplier
        of 1 costs. The weights with the lowest loss are returned.

        Args:
            reactions: glob pattern(s) selecting which reactions may be corrected.
            holdout_times: measurement times left out of the loss, to see whether the
                correction generalises.
            require_parity: refuse to train unless :meth:`check` passes.
            rtol: relative solver tolerance during training.
            atol: absolute solver tolerance during training.
            progress: callable receiving each logged history row.
        """
        if require_parity:
            parity = self.check()
            if not parity.ok:
                raise ParityError(
                    f"parity check failed ({parity.n_compared} compared, max relative "
                    f"difference {parity.max_relative_difference:.3g} > {parity.tolerance:g}); "
                    "pass require_parity=False only if you know why"
                )
        selected = self.select(reactions)
        settings = dict(
            reactions=[self.compiled.reactions[i] for i in selected],
            steps=steps,
            learning_rate=learning_rate,
            penalty=penalty,
            bound=bound,
            width=width,
            depth=depth,
            seed=seed,
            holdout_times=list(holdout_times),
            rtol=rtol,
            atol=atol,
        )
        times = self.problem.measurements["time"].to_numpy(float)
        held = np.isin(times, np.asarray(holdout_times, dtype=float))
        train = ~held
        if not train.any():
            raise ValueError("holdout_times leaves no training data")

        # scale each state by its largest value along the fitted trajectory
        scale = np.zeros(len(self.compiled.module.XIDS))
        for condition in self.conditions:
            states, _, _, ok = self._simulate(None, selected, condition, (rtol, atol))
            if not bool(ok):
                raise RuntimeError("the ODE solver failed on the fitted model")
            scale = np.maximum(scale, np.abs(np.asarray(states)).max(axis=0))
        x_scale = tuple(np.where(scale > 1e-8, scale, 1.0))
        settings["x_scale"] = list(x_scale)
        network = self._network(settings, x_scale)

        start, sigma0, _, _, _ = self._compiled_predict((rtol, atol))(None, selected)
        reference = float(jnp.sum(jnp.where(train, self._misfit(start, sigma0), 0.0)))
        reference = max(reference, 1e-12)

        def loss_function(net):
            prediction, sigma, squared, ok, _ = self._predict(net, selected, (rtol, atol))
            data = jnp.sum(jnp.where(train, self._misfit(prediction, sigma), 0.0)) / reference
            return jnp.where(ok, data + penalty * squared, jnp.inf), data

        optimiser = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(learning_rate))
        state = optimiser.init(eqx.filter(network, eqx.is_array))

        @eqx.filter_jit
        def step(net, opt_state):
            (loss, data), grads = eqx.filter_value_and_grad(loss_function, has_aux=True)(net)
            updates, opt_state = optimiser.update(grads, opt_state)
            return eqx.apply_updates(net, updates), opt_state, loss, data, optax.global_norm(grads)

        best, best_loss, history = network, np.inf, []
        for number in range(steps):
            updated, state, loss, data, norm = step(network, state)
            loss, norm = float(loss), float(norm)
            if not (np.isfinite(loss) and np.isfinite(norm)):
                if number == 0:
                    raise RuntimeError("the solve or its gradient failed before the first step")
                break
            if loss < best_loss:
                best, best_loss = network, loss  # the loss belongs to the weights before the step
            if number % log_every == 0 or number == steps - 1:
                row = dict(step=number, loss=loss, relative_misfit=float(data), gradient_norm=norm)
                history.append(row)
                if progress:
                    progress(row)
            network = updated
        return self._result(best, selected, settings, held, pd.DataFrame(history))

    def _result(self, network, selected, settings, held, history) -> Result:
        predict = self._compiled_predict()
        base, sigma0, _, _, _ = predict(None, selected)
        new, sigma1, _, _, traces = predict(network, selected)
        before, after = np.asarray(self._nllh(base, sigma0)), np.asarray(self._nllh(new, sigma1))
        misfit0 = np.asarray(self._misfit(base, sigma0))
        misfit1 = np.asarray(self._misfit(new, sigma1))

        summary = {
            "n_train": int((~held).sum()),
            "n_held_out": int(held.sum()),
            "train_nllh_fitted_model": float(before[~held].sum()),
            "train_nllh_corrected": float(after[~held].sum()),
        }
        summary["train_relative_misfit"] = float(misfit1[~held].sum() / misfit0[~held].sum())
        if held.any():
            summary["held_out_relative_misfit"] = float(misfit1[held].sum() / misfit0[held].sum())
            summary["held_out_nllh_fitted_model"] = float(before[held].sum())
            summary["held_out_nllh_corrected"] = float(after[held].sum())

        predictions = self.problem.measurements[
            ["observableId", "simulationConditionId", "time", "measurement"]
        ].assign(mechanistic=np.asarray(base), corrected=np.asarray(new), held_out=held)

        g = np.concatenate([np.asarray(t) for t in traces], axis=0)
        reactions = pd.DataFrame(
            {
                "reaction": [self.compiled.reactions[i] for i in selected],
                "name": [self.compiled.reaction_names[i] for i in selected],
                "rms_g": np.sqrt((g**2).mean(axis=0)),
                "mean_factor": np.exp(g).mean(axis=0),
                "max_factor": np.exp(g).max(axis=0),
                "min_factor": np.exp(g).min(axis=0),
            }
        ).sort_values("rms_g", ascending=False, ignore_index=True)
        return Result(network, history, predictions, reactions, summary, settings)

    def load(self, directory: str | Path) -> Correction:
        """Reload the weights written by :meth:`Result.save` for this model."""
        directory = Path(directory)
        settings = json.loads((directory / "settings.json").read_text())
        skeleton = self._network(settings, settings["x_scale"])
        return eqx.tree_deserialise_leaves(directory / "correction.eqx", skeleton)


def export_run(
    run_dir: str | Path, out: str | Path, *, project_dir: str | Path | None = None
) -> Path:
    """Run ``phoskintime``'s PEtab export on a finished run.

    Args:
        run_dir: the run's results folder.
        out: folder to write the PEtab problem into.
        project_dir: folder holding the run's ``config.toml``; default: the parent of
            ``run_dir``. PhosKinTime reads its configuration from the working directory.
    """
    run_dir, out = Path(run_dir).resolve(), Path(out).resolve()
    cwd = Path(project_dir).resolve() if project_dir else run_dir.parent
    command = [
        sys.executable,
        "-m",
        "phoskintime.networkmodel.exchange.petab",
        "--run",
        str(run_dir),
        "--out",
        str(out),
    ]
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"phoskintime export failed (in {cwd}):\n{done.stderr[-2000:]}")
    return out
