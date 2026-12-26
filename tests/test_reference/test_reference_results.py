"""Results of the code before the restructure of December 2026: moving code must not change any number.

The case is synthetic: a round target and a small organ next to it, on a 2 mm grid. Run this file as a script to write
the reference again, only when a change of the results is intended.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from Probabilistic_Evaluation.core.probabilisticEvaluator import ProbabilisticEvaluator
from Probabilistic_Evaluation.core.sampling.voronoiSampling import VoronoiSampling
from Probabilistic_Evaluation.data import PatientData
from Probabilistic_Evaluation.data.clinicalGoals import (
    DCCClinicalGoal,
    DMaxClinicalGoal,
    DMeanClinicalGoal,
    DMinClinicalGoal,
    DXClinicalGoal,
    VCCClinicalGoal,
    VXClinicalGoal,
)
from Probabilistic_Evaluation.data.uncertaintyModel import Gaussian3DUncertaintyModel

REFERENCE = Path(__file__).with_name("reference_results.json")
CASES = {
    "standard grid, random errors": {"simulateRandom": True, "enhancedSampling": False},
    "enhanced grid, no random errors": {"simulateRandom": False, "enhancedSampling": True},
}


def evaluate_case(simulateRandom, enhancedSampling):
    spacing = np.array([2.0, 2.0, 2.0])
    x, y, z = (np.indices((24, 24, 24)) - 11.5) * 2.0  # mm
    r = np.sqrt(x**2 + y**2 + z**2)
    dose = (60.0 / (1.0 + np.exp((r - 14.0) / 1.5)) + 0.05 * x - 0.03 * y).clip(0).astype(np.float32)
    target = np.clip((10.0 - r) / 2.0, 0, 1).astype(np.float32)
    organ = np.clip((5.0 - np.sqrt((x - 16) ** 2 + y**2 + (z - 3) ** 2)) / 2.0, 0, 1).astype(np.float32)
    patient = PatientData(dose, {"Target": target, "Organ": organ}, spacing)
    options = {"probabilistic": True}
    patient.clinicalGoalsList = [
        DXClinicalGoal(52.0, target, "Target", False, 1, volume=0.98, **options),
        VXClinicalGoal(0.98, target, "Target", False, 2, dose=53.0, **options),
        DMinClinicalGoal(45.0, target, "Target", False, 3, **options),
        DMeanClinicalGoal(22.0, organ, "Organ", True, 4, **options),
        VCCClinicalGoal(0.05, organ, "Organ", True, 5, dose=45.0, **options),
        DCCClinicalGoal(48.0, organ, "Organ", True, 6, volume=0.03, **options),
        DMaxClinicalGoal(52.0, organ, "Organ", True, 7, **options),
        DMeanClinicalGoal(55.0, target, "Target", False, 8),
    ]
    np.random.seed(0)  # the enhanced grid gets its probabilities from random samples
    model = Gaussian3DUncertaintyModel(marginSize=5, n=20, simulateRandom=simulateRandom)
    sampler = VoronoiSampling(model, np.array([6.0, 6.0, 6.0]), probabilityMass=0.9, enhancedSampling=enhancedSampling)
    evaluator = ProbabilisticEvaluator(patient, sampler, nThreads=2)
    table = evaluator.evaluate()
    probabilistic = table[table["Probabilistic Objective"].astype(bool)]
    return {
        "Goals": table["Clinical Goal"].tolist(),
        "Nominal Value": table["Nominal Value"].tolist(),
        "Passing Rate": [float(rate) for rate in probabilistic["Passing Rate"]],
        "Cumulative Passing Rate": [float(rate) for rate in probabilistic["Cumulative Passing Rate"]],
        "Probabilities": evaluator.prob_list.tolist(),
        "Values": [[float(value) for value in values] for values in probabilistic["Value Array"]],
    }


@pytest.mark.parametrize("name", CASES)
def test_results_equal_the_reference(name):
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))[name]
    result = evaluate_case(**CASES[name])
    assert result.keys() == expected.keys()
    assert result.pop("Goals") == expected.pop("Goals")
    for key, value in result.items():
        assert np.allclose(value, expected[key], rtol=1e-6, atol=1e-6), key


if __name__ == "__main__":
    results = {name: evaluate_case(**options) for name, options in CASES.items()}
    REFERENCE.write_text("{\n" + ",\n".join(f'"{name}": {json.dumps(result)}' for name, result in results.items()) + "\n}\n", encoding="utf-8")
