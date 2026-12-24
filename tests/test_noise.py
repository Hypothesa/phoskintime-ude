"""Noise formulas that name a PEtab parameter, as an estimated-noise run writes them (issue #72)."""

import numpy as np
import pandas as pd
import pytest

from phoskintime_ude import UDE, UnsupportedModel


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
