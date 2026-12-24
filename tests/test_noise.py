"""Noise formulas that name a PEtab parameter, as an estimated-noise run writes them (issue #72)."""

import libsbml
import numpy as np
import pandas as pd
import pytest

from phoskintime_ude import UDE, PEtabProblem, UnsupportedModel
from phoskintime_ude.sbml import prepare


def _estimated(folder, values=None):
    """Rewrite the copy at ``folder`` as an estimated-noise run: noiseFormula sigma_<modality>,
    with the fitted sigma in the parameters table (by default the old numeric value)."""
    observables = pd.read_csv(folder / "observables.tsv", sep="\t")
    modality = observables["observableId"].str.split("_").str[1]
    fitted = observables.groupby(modality)["noiseFormula"].first().astype(float).to_dict()
    fitted.update(values or {})
    observables["noiseFormula"] = "sigma_" + modality
    observables.to_csv(folder / "observables.tsv", sep="\t", index=False)
    parameters = pd.read_csv(folder / "parameters.tsv", sep="\t")
    rows = pd.DataFrame(
        {
            "parameterId": [f"sigma_{m}" for m in fitted],
            "parameterName": [f"sigma[{m}]" for m in fitted],
            "parameterScale": "log",
            "lowerBound": 1e-3,
            "upperBound": 1e3,
            "estimate": 1,
            "nominalValue": list(fitted.values()),
        }
    )
    pd.concat([parameters, rows], ignore_index=True).to_csv(
        folder / "parameters.tsv", sep="\t", index=False
    )
    return modality


def _sigma(ude):
    prediction, sigma, _, ok, _ = ude._predict(None, np.arange(len(ude.compiled.reactions)))
    assert bool(ok)
    return np.asarray(prediction), np.asarray(sigma)


def test_estimated_noise_is_the_fitted_value(ude, petab_copy):
    _estimated(petab_copy)
    estimated = UDE.from_petab(petab_copy)
    for name in ("sigma_protein", "sigma_mrna", "sigma_phospho"):
        assert name in estimated._pid  # a model parameter, set like the others
    prediction, sigma = _sigma(estimated)
    expected_prediction, expected_sigma = _sigma(ude)
    np.testing.assert_array_equal(prediction, expected_prediction)
    # one rounding step at most: pandas parses nominalValue (as for every other parameter),
    # libsbml the number that was in the formula
    np.testing.assert_allclose(sigma, expected_sigma, rtol=1e-15, atol=0)
    assert estimated.check().ok


def test_estimated_noise_follows_the_parameters_table(petab_copy):
    _estimated(petab_copy, {"protein": 2.0})
    estimated = UDE.from_petab(petab_copy)
    _, sigma = _sigma(estimated)
    rows = estimated.problem.measurements["observableId"].str.startswith("obs_protein_")
    np.testing.assert_array_equal(sigma[rows.to_numpy()], 2.0)
    assert (sigma[~rows.to_numpy()] != 2.0).all()


def test_unknown_noise_parameter_is_refused_by_name(petab_copy):
    observables = pd.read_csv(petab_copy / "observables.tsv", sep="\t", dtype=str)
    observables.loc[0, "noiseFormula"] = "2 * sigma_nowhere"
    observables.to_csv(petab_copy / "observables.tsv", sep="\t", index=False)
    with pytest.raises(UnsupportedModel, match="sigma_nowhere"):
        UDE.from_petab(petab_copy)


def test_estimated_noise_run_fits(ude, petab_copy):
    _estimated(petab_copy)
    result = UDE.from_petab(petab_copy).fit(steps=2, log_every=1)
    numeric = ude.fit(steps=2, log_every=1)
    assert result.summary["train_nllh_fitted_model"] == pytest.approx(
        numeric.summary["train_nllh_fitted_model"], rel=1e-12
    )


def test_missing_nominal_value_is_refused_by_name(petab_copy):
    _estimated(petab_copy)
    parameters = pd.read_csv(petab_copy / "parameters.tsv", sep="\t")
    parameters.loc[parameters["parameterId"] == "sigma_mrna", "nominalValue"] = np.nan
    parameters.to_csv(petab_copy / "parameters.tsv", sep="\t", index=False)
    with pytest.raises(UnsupportedModel, match="sigma_mrna.*nominalValue"):
        UDE.from_petab(petab_copy)


def test_a_local_parameter_under_its_sbmlode_name_is_not_rebound(ude, petab_copy):
    """A formula may name a reaction's local parameter as sbmlode names it,
    ``<reaction>_<id>``; that compiles as before and is not shadowed by a new constant,
    even when the PEtab parameters table has the name: the table's value is the one used,
    as for every model parameter."""
    document = libsbml.readSBMLFromFile(str(petab_copy / "model.xml"))
    reaction = document.getModel().getReaction(0)
    local = reaction.getKineticLaw().createLocalParameter()
    local.setId("ude_test_k")
    local.setValue(5.0)  # unused by the rate law; the parameters table overrides it
    libsbml.writeSBMLToFile(document, str(petab_copy / "model.xml"))
    name = f"{reaction.getId()}_ude_test_k"
    observables = pd.read_csv(petab_copy / "observables.tsv", sep="\t", dtype=str)
    formula = observables.loc[0, "observableFormula"]
    observables.loc[0, "observableFormula"] = f"({formula}) * {name}"
    observables.to_csv(petab_copy / "observables.tsv", sep="\t", index=False)
    parameters = pd.read_csv(petab_copy / "parameters.tsv", sep="\t")
    row = pd.DataFrame({"parameterId": [name], "estimate": [0], "nominalValue": [2.0]})
    pd.concat([parameters, row], ignore_index=True).to_csv(
        petab_copy / "parameters.tsv", sep="\t", index=False
    )

    text, *_ = prepare(PEtabProblem.from_yaml(petab_copy))
    assert libsbml.readSBMLFromString(text).getModel().getParameter(name) is None
    shifted = UDE.from_petab(petab_copy)
    assert name in shifted._pid  # sbmlode's own symbol for the local parameter
    rows = shifted.problem.measurements["observableId"] == observables.loc[0, "observableId"]
    rows = rows.to_numpy()
    prediction, expected = _sigma(shifted)[0], _sigma(ude)[0]
    np.testing.assert_allclose(prediction[rows], 2.0 * expected[rows], rtol=1e-12)
    np.testing.assert_array_equal(prediction[~rows], expected[~rows])
