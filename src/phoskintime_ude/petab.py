"""Read the subset of PEtab v1 that ``phoskintime export petab`` writes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


class UnsupportedModel(ValueError):
    """The problem uses a feature this package cannot reproduce faithfully."""


@dataclass(frozen=True)
class PEtabProblem:
    """One PEtab v1 problem with a single SBML model.

    Attributes:
        sbml_path: the fitted model.
        parameters: the parameter table, indexed by ``parameterId``. ``nominalValue``
            holds the fitted values that stay frozen.
        observables: the observable table, indexed by ``observableId``.
        measurements: the measurement table.
        conditions: the condition table, indexed by ``conditionId``.
        directory: folder of the YAML file.
    """

    sbml_path: Path
    parameters: pd.DataFrame
    observables: pd.DataFrame
    measurements: pd.DataFrame
    conditions: pd.DataFrame
    directory: Path

    @classmethod
    def from_yaml(cls, path: str | Path) -> PEtabProblem:
        """Load a problem from its YAML file or from the folder holding ``problem.yaml``.

        Raises:
            UnsupportedModel: for anything outside the supported subset.
        """
        path = Path(path)
        if path.is_dir():
            path = path / "problem.yaml"
        spec = yaml.safe_load(path.read_text())
        if str(spec.get("format_version")).split(".")[0] != "1":
            raise UnsupportedModel(f"PEtab format_version {spec.get('format_version')!r}: only 1")
        problems = spec.get("problems", [])
        if len(problems) != 1:
            raise UnsupportedModel("exactly one PEtab problem is supported")
        root, problem = path.parent, problems[0]

        def table(names) -> pd.DataFrame:
            names = [names] if isinstance(names, str) else names
            return pd.concat([pd.read_csv(root / n, sep="\t") for n in names], ignore_index=True)

        sbml = problem["sbml_files"]
        if len(sbml) != 1:
            raise UnsupportedModel("exactly one SBML file is supported")
        measurements = table(problem["measurement_files"])
        for column in ("preequilibrationConditionId", "observableParameters", "noiseParameters"):
            if column in measurements and measurements[column].notna().any():
                raise UnsupportedModel(f"measurement column {column!r} is not supported")
        if not np.isfinite(measurements["time"].to_numpy(float)).all():
            raise UnsupportedModel("steady-state measurements (time = inf) are not supported")
        if (measurements["time"].to_numpy(float) < 0).any():
            raise UnsupportedModel("negative measurement times are not supported")
        return cls(
            sbml_path=root / sbml[0],
            parameters=table(spec["parameter_file"]).set_index("parameterId"),
            observables=table(problem["observable_files"]).set_index("observableId"),
            measurements=measurements,
            conditions=table(problem["condition_files"]).set_index("conditionId"),
            directory=root,
        )
