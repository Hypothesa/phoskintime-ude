"""Plant an error in one reaction and check that training finds it."""

import dataclasses

from phoskintime_ude import UDE

TARGET = "rx_dephosphorylation_A_S_1"
REVERSE = "rx_phosphorylation_A_S_1"


def test_recovers_a_planted_error(petab_dir):
    # data from a model whose dephosphorylation of A_S_1 is three times faster
    truth = UDE.from_petab(petab_dir)
    column = truth._multipliers[truth.compiled.reactions.index(TARGET)]
    truth.conditions = [dataclasses.replace(c, p=c.p.at[column].set(3.0)) for c in truth.conditions]
    ude = UDE.from_petab(petab_dir)
    ude.measurement = truth.predict()

    result = ude.fit(steps=40, penalty=0.01, require_parity=False)

    assert result.summary["train_relative_misfit"] < 0.1
    # the planted reaction and its reverse cannot be told apart from the data
    assert set(result.reactions["reaction"][:2]) == {TARGET, REVERSE}
    factor = result.reactions.set_index("reaction")["mean_factor"]
    assert factor[TARGET] > 1.2 and factor[REVERSE] < 0.85
