"""Loading, parity with PhosKinTime, and what the package refuses."""

import numpy as np
import pandas as pd
import pytest

from phoskintime_ude import UDE, PEtabProblem, UnsupportedModel
from phoskintime_ude.cli import main


def _edit(path, column, value):
    table = pd.read_csv(path, sep="\t")
    table[column] = value
    table.to_csv(path, sep="\t", index=False)


def test_loads_every_reaction(ude):
    assert len(ude.compiled.reactions) == len(set(ude.compiled.reactions)) == 36
    assert ude.compiled.recordings
    assert all(r.target.startswith("R4_") for r in ude.compiled.recordings)


def test_matches_phoskintime_predictions(ude):
    parity = ude.check()
    assert parity.n_compared == 128
    assert parity.ok, parity


def test_fitted_parameters_are_the_nominal_values(ude):
    table = ude.problem.parameters
    constants = dict(zip(ude.compiled.module.PIDS, np.asarray(ude.conditions[0].p), strict=True))
    shared = [p for p in table.index if p in constants]
    assert len(shared) > 20
    for name in shared:
        assert constants[name] == table.loc[name, "nominalValue"]


def test_cli_check(petab_dir, capsys):
    assert main(["check", str(petab_dir)]) == 0
    assert "OK" in capsys.readouterr().out


def test_refuses_preequilibration(petab_copy):
    _edit(petab_copy / "measurements.tsv", "preequilibrationConditionId", "c0")
    with pytest.raises(UnsupportedModel, match="preequilibration"):
        PEtabProblem.from_yaml(petab_copy)


def test_refuses_an_event_that_changes_the_dynamics(petab_copy):
    path = petab_copy / "model.xml"
    text = path.read_text()
    # make the recording event assign a kinetic constant instead of a stored value
    changed = text.replace('variable="R4_A"', 'variable="A_A"', 1)
    assert changed != text
    path.write_text(changed)
    with pytest.raises(UnsupportedModel, match="affects the dynamics"):
        UDE.from_petab(petab_copy)


def test_refuses_an_unknown_noise_distribution(petab_copy):
    _edit(petab_copy / "observables.tsv", "noiseDistribution", "student")
    with pytest.raises(UnsupportedModel, match="noiseDistribution"):
        UDE.from_petab(petab_copy)
