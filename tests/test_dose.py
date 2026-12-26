"""The dose models."""

from types import SimpleNamespace

import numpy as np
import pytest

from Probabilistic_Evaluation.dose import PhotonShift
from Probabilistic_Evaluation.dose.photon import shift_dose_image
from Probabilistic_Evaluation.uncertainty import Gaussian3DUncertaintyModel


def _prepared(shifts, simulateRandom=False, spacing=(1.1, 1.3, 1.7)):
    dose = np.random.default_rng(0).random((12, 12, 12))
    model = PhotonShift()
    patient = SimpleNamespace(doseImage=dose, spacing=np.array(spacing))
    scenarios = SimpleNamespace(columns=lambda *names: np.array(shifts))
    model.prepare(patient, Gaussian3DUncertaintyModel(simulateRandom=simulateRandom), scenarios)
    return dose, model


def test_shift_in_mm_moves_the_dose_by_whole_voxels():
    dose, model = _prepared([[3.3, -2.6, 0.0]])
    assert np.array_equal(model.dose({"x": 3.3, "y": -2.6, "z": 0.0}), shift_dose_image(dose, (3, -2, 0)))
    assert model.half_shifted_dose is None and model.blurred_dose is None


def test_half_voxels_and_blurring_are_prepared_when_needed():
    dose, model = _prepared([[0.0, 0.0, 0.0], [1.65, -0.65, 0.85]], simulateRandom=True)
    assert model.blurred_dose.std() < dose.std()
    expected = shift_dose_image(model.half_shifted_dose, (1, -1, 0))
    assert np.array_equal(model.dose({"x": 1.65, "y": -0.65, "z": 0.85}), expected)


def test_a_shift_between_the_grid_points_is_refused():
    _, model = _prepared([[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="whole or half number of voxels"):
        model.dose({"x": 0.4, "y": 0.0, "z": 0.0})


def test_an_error_that_the_model_cannot_handle_stops_the_run():
    uncertainty = SimpleNamespace(errors={("position", "treatment"), ("range", "treatment")})
    with pytest.raises(ValueError, match="PhotonShift cannot handle: range per treatment"):
        PhotonShift().check(uncertainty)
