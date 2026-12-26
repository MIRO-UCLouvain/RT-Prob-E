"""The evaluation loop, with a dose model that is not the photon model."""

from types import SimpleNamespace

import numpy as np
import pytest

from Probabilistic_Evaluation.case import PatientData
from Probabilistic_Evaluation.core.probabilisticEvaluator import ProbabilisticEvaluator
from Probabilistic_Evaluation.data.clinicalGoals import DMeanClinicalGoal
from Probabilistic_Evaluation.dose import DoseModel, PhotonShift
from Probabilistic_Evaluation.evaluate import evaluate, make_scenarios
from Probabilistic_Evaluation.scenarios import ScenarioTable, VoronoiSampling
from Probabilistic_Evaluation.uncertainty import Gaussian3DUncertaintyModel


def _patient():
    mask = np.zeros((8, 8, 8))
    mask[2:6, 2:6, 2:6] = 1
    dose = np.broadcast_to(np.arange(8.0)[:, None, None] * 10, (8, 8, 8)).copy()
    patient = PatientData(dose, {"ROI": mask}, np.array([2.0, 2.0, 2.0]))
    patient.clinicalGoalsList = [DMeanClinicalGoal(30.0, mask, "ROI", True, probabilistic=True)]
    return patient


class RangeScaling(DoseModel):
    """Stand-in for a proton model: the dose is scaled with the range error."""

    supports = frozenset({("position", "treatment"), ("range", "treatment")})

    def prepare(self, patient, uncertainty, scenarios):
        self._dose = patient.doseImage

    def dose(self, scenario):
        return self._dose * (1 + scenario["range"] / 100)


def test_another_dose_model_and_another_error_fit_in_the_same_loop():
    uncertainty = SimpleNamespace(errors={("position", "treatment"), ("range", "treatment")}, settings=lambda: {})
    scenarios = ScenarioTable(("x", "y", "z", "range"), [[0, 0, 0, 0], [0, 0, 0, -20], [0, 0, 0, 10]], [0.5, 0.3, 0.2])
    result = evaluate(_patient(), uncertainty, scenarios, RangeScaling(), nThreads=1)
    assert np.allclose(result.values, [[35.0, 28.0, 38.5]])
    assert result.passing_rates() == [0.3]
    with pytest.raises(ValueError, match="cannot handle: range per treatment"):
        evaluate(_patient(), uncertainty, scenarios, PhotonShift(), nThreads=1)


def test_new_route_equals_the_old_evaluator():
    model = Gaussian3DUncertaintyModel(marginSize=5, simulateRandom=True)
    sampler = VoronoiSampling(model, np.array([6.0, 6.0, 6.0]), probabilityMass=0.9)
    patient = _patient()
    result = evaluate(patient, model, make_scenarios(patient, sampler), PhotonShift())
    old = ProbabilisticEvaluator(_patient(), sampler).evaluate()
    assert old["Passing Rate"].tolist() == result.passing_rates()
    assert np.array_equal(old["Value Array"][0], result.values[0])
