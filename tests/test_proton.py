"""The proton route: density errors, the dose library and the errors that are left over."""

import json

import numpy as np
import pytest
from simple_proton_engine import SimpleProtonEngine

from Probabilistic_Evaluation.case import PatientData
from Probabilistic_Evaluation.dose import PhotonShift, ProtonLibrary, water_equivalent_depth
from Probabilistic_Evaluation.dose.photon import shift_dose_image
from Probabilistic_Evaluation.dose.water_depth import distance_to_scaled_depth
from Probabilistic_Evaluation.evaluate import evaluate, make_scenarios
from Probabilistic_Evaluation.goals import DMeanClinicalGoal, DXClinicalGoal
from Probabilistic_Evaluation.scenarios import ScenarioTable, SetupDensitySampling, VoronoiSampling
from Probabilistic_Evaluation.uncertainty import Gaussian3DUncertaintyModel, SetupDensityUncertaintyModel

NAMES = ("x", "y", "z", "density")
SPACING = np.array([2.0, 2.0, 2.0])


def _case(directions=((1, 0, 0), (0, 1, 0))):
    """Round target behind a slab of bone and an air cavity, with an organ behind it."""
    x, y, z = (np.indices((32, 32, 32)) - 15.5) * 2.0
    stopping_power = np.ones(x.shape, dtype=np.float32)
    stopping_power[(x > -26) & (x < -18) & (y > 3)] = 1.6
    stopping_power[np.sqrt((x + 18) ** 2 + (y + 9) ** 2) < 5] = 0.05
    target = np.clip((11 - np.sqrt(x**2 + y**2 + z**2)) / 2, 0, 1).astype(np.float32)
    organ = np.clip((7 - np.sqrt((x - 20) ** 2 + y**2 + z**2)) / 2, 0, 1).astype(np.float32)
    engine = SimpleProtonEngine(stopping_power, target, SPACING, directions, water_in_front=60.0, margin=5.0)
    patient = PatientData(engine.dose(np.zeros(3), 0.0).sum(axis=0), {"Target": target, "Organ": organ}, SPACING, patientID="p")
    patient.clinicalGoalsList = [
        DXClinicalGoal(50.0, "Target", False, 1, probabilistic=True, volume=0.95),
        DMeanClinicalGoal(22.0, "Organ", True, 2, probabilistic=True),
    ]
    engine.calls = 0
    return patient, engine


def _uncertainty(margin=5, random=False, density=1.5, n=30):
    return SetupDensityUncertaintyModel(Gaussian3DUncertaintyModel(marginSize=margin, n=n, simulateRandom=random), density)


def _table(*rows):
    return ScenarioTable(NAMES, np.array(rows, dtype=float), np.full(len(rows), 1 / len(rows)))


def _prepared(rows, uncertainty=None, directions=((1, 0, 0), (0, 1, 0)), **options):
    patient, engine = _case(directions)
    model = ProtonLibrary(engine, **options)
    model.prepare(patient, uncertainty or _uncertainty(), _table(*rows))
    return patient, engine, model


def _difference(model, dose, expected):
    return np.sqrt(np.mean((dose[model._box] - expected[model._box]) ** 2))


# ---- scenarios ----


def test_density_errors_are_added_and_the_setup_scenarios_stay_the_same():
    uncertainty = _uncertainty()
    setup_sampler = VoronoiSampling(uncertainty.setup, np.array([6.0, 6.0, 6.0]))
    table = make_scenarios(_case()[0], SetupDensitySampling(uncertainty, setup_sampler))
    setup = setup_sampler.scenarios(SPACING)
    assert table.names == NAMES and len(table) == 19 * len(setup)
    assert np.allclose(np.unique(table.columns("density")), np.arange(-9, 10) * 0.5)
    summed = {}
    for shift, probability in zip(table.columns("x", "y", "z"), table.probabilities):
        summed[tuple(shift)] = summed.get(tuple(shift), 0) + probability
    assert np.allclose([summed[tuple(shift)] for shift in setup.values], setup.probabilities)
    assert np.all(np.diff(table.columns("density")[:, 0]) >= 0)  # one density error after the other


def test_density_probabilities_are_those_of_the_gaussian():
    uncertainty = _uncertainty()
    sampler = SetupDensitySampling(uncertainty, VoronoiSampling(uncertainty.setup, np.array([2.0, 2.0, 2.0])), density_step=1.5)
    errors, probabilities = sampler.density_errors()
    assert np.allclose(errors, np.arange(-3, 4) * 1.5)
    assert np.isclose(probabilities.sum(), 1)
    assert np.isclose(probabilities[3], 0.3829249)  # within half a standard deviation
    assert np.isclose(probabilities[0], 0.0062097)  # everything below -2.5 standard deviations


def test_probability_mass_holds_for_setup_and_density_together():
    uncertainty = _uncertainty()
    patient = _case()[0]
    table = make_scenarios(patient, SetupDensitySampling(uncertainty, VoronoiSampling(uncertainty.setup, np.array([6.0, 6.0, 6.0])), probabilityMass=0.9))
    assert 0.9 <= table.probabilities.sum() < 0.93
    kept = {tuple(np.round(row, 6)) for row in table.values}
    assert all(tuple(np.round(row * sign, 6) + 0.0) in {tuple(np.array(k) + 0.0) for k in kept} for row in table.values[:20] for sign in (1, -1))
    with pytest.raises(ValueError, match="setup and density errors together"):
        SetupDensitySampling(uncertainty, VoronoiSampling(uncertainty.setup, np.array([6.0, 6.0, 6.0]), probabilityMass=0.9))


# ---- water-equivalent depth ----


@pytest.mark.parametrize("direction", [(1, 0, 0), (0, -1, 0), (1, 1, 0), (-1, 2, 0.5)])
def test_water_depth_in_water_is_the_distance_to_the_edge(direction):
    spacing = np.array([1.0, 1.5, 2.0])
    depth = water_equivalent_depth(np.ones((40, 40, 40)), spacing, direction)
    unit = np.array(direction) / np.linalg.norm(direction)
    centre = (np.array([20, 20, 20]) + 0.5) * spacing
    to_edge = min((c if u > 0 else n * s - c) / abs(u) for c, u, n, s in zip(centre, unit, (40, 40, 40), spacing) if u)
    assert abs(depth[20, 20, 20] - to_edge) < 1.0


def test_water_depth_counts_the_tissue_in_front():
    tissue = np.ones((20, 5, 5))
    tissue[5:10] = 1.6
    depth = water_equivalent_depth(tissue, np.ones(3), (1, 0, 0))
    assert np.allclose(depth[[0, 4, 5, 10, 19], 2, 2], [0.5, 4.5, 5.8, 13.5, 22.5])


def test_distance_to_the_scaled_depth():
    depth = np.broadcast_to(60 + np.arange(80.0)[:, None, None], (80, 6, 6))
    box = (np.arange(30, 40), np.arange(6), np.arange(6))
    for scale in (1.01, 0.99):
        distance = distance_to_scaled_depth(depth, np.ones(3), (1, 0, 0), scale, box)
        assert np.allclose(distance, (scale - 1) * depth[30:40], atol=1e-3)


# ---- dose of a scenario ----


def test_a_scenario_of_the_library_gives_the_calculated_dose():
    _, engine, model = _prepared([[0, 0, 0, 0], [6, 0, 0, 1.5]], setup_order=1)
    assert np.allclose(model.setup_nodes[model.setup_nodes[:, 0] > 0], [[6, 0, 0]])
    expected = engine.dose(np.array([6.0, 0, 0]), 1.5).sum(axis=0)
    assert np.allclose(model.dose(dict(zip(NAMES, [6, 0, 0, 1.5])))[model._box], expected[model._box], atol=1e-4)


def test_leftover_setup_error_moves_every_beam_across_its_own_direction():
    _, engine, model = _prepared([[2, 0, 2, 0]], setup_order=1)
    beams = engine.dose(np.zeros(3), 0.0)  # beam 0 runs along x and does not see the 2 mm along x
    expected = shift_dose_image(beams[0], (0, 0, 1)) + shift_dose_image(beams[1], (1, 0, 1))
    assert np.allclose(model.dose(dict(zip(NAMES, [2, 0, 2, 0])))[model._box], expected[model._box], atol=1e-4)


@pytest.mark.parametrize("row", [[2, 0, 2, 0], [0, 0, 0, 0.75], [0, 0, 0, -0.75], [0, -2, 2, 3.7]])
def test_the_leftover_brings_the_dose_closer_to_a_new_calculation(row):
    _, engine, model = _prepared([row], setup_order=1)
    _, _, nearest = _prepared([row], setup_order=1, use_leftover_setup=False, use_leftover_density=False)
    exact = engine.dose(np.array(row[:3], dtype=float), row[3]).sum(axis=0)
    scenario = dict(zip(NAMES, row))
    assert _difference(model, model.dose(scenario), exact) < 0.6 * _difference(nearest, nearest.dose(scenario), exact)


@pytest.mark.parametrize("number, expected", [(1, [0]), (3, [-4.5, 0, 4.5]), (5, [-4.5, -2.25, 0, 2.25, 4.5]), (7, [-4.5, -3, -1.5, 0, 1.5, 3, 4.5])])
def test_the_number_of_density_errors_can_be_set(number, expected):
    row = [0, 0, 0, 4.0]
    _, engine, model = _prepared([row], setup_order=1, number_of_density_errors=number)
    assert np.allclose(model.density_nodes, expected)
    assert len(model.settings()["Density Errors In Library (%)"]) == number
    exact = engine.dose(np.zeros(3), 4.0).sum(axis=0)
    nominal = engine.dose(np.zeros(3), 0.0).sum(axis=0)
    dose = model.dose(dict(zip(NAMES, row)))
    assert _difference(model, dose, exact) < 0.5 * _difference(model, nominal, exact)


@pytest.mark.parametrize("number", [0, 2, 4, -3, 3.5])
def test_an_impossible_number_of_density_errors_is_refused(number):
    with pytest.raises(ValueError, match="odd whole number"):
        ProtonLibrary(None, number_of_density_errors=number)


def test_errors_beyond_the_library_still_move_the_dose():
    row = [0, 0, 16, 0]
    _, engine, model = _prepared([row], setup_order=1)
    assert model.setup_nodes.max() < 16
    exact = engine.dose(np.array(row[:3], dtype=float), 0.0).sum(axis=0)
    assert _difference(model, model.dose(dict(zip(NAMES, row))), exact) < 1.0


def test_fraction_errors_have_the_spread_of_the_uncertainty_model():
    uncertainty = _uncertainty(margin=5, random=True, n=5)
    table = _table(*[[1, 0, 0, 0]] * 4000)
    errors = ProtonLibrary(None).fraction_errors(uncertainty, table)
    assert errors.shape == (4000, 5, 3)
    assert np.allclose(errors.mean(axis=1), [1, 0, 0])  # the scenario holds the mean of its fractions
    assert np.isclose(errors[..., 1].std(), uncertainty.rand_parameters["sigma_y"], rtol=0.02)
    assert np.array_equal(errors, ProtonLibrary(None).fraction_errors(uncertainty, table))


def test_a_treatment_equals_a_new_dose_for_every_fraction():
    np.random.seed(0)
    uncertainty = _uncertainty(margin=3, random=True, n=10)
    rows = uncertainty.sample(6)
    patient, engine, model = _prepared(rows, uncertainty)
    errors = model.fraction_errors(uncertainty, _table(*rows))
    for row, fractions in zip(rows, errors):
        exact = np.mean([engine.dose(shift, row[3]).sum(axis=0) for shift in fractions], axis=0)
        dose = model.dose(dict(zip(NAMES, row)))
        for roi, mask in patient.maskDict.items():
            assert abs(((dose - exact) * mask).sum() / mask.sum()) < 1.0, roi  # Gy; the voxels are 2 mm


def test_an_unknown_scenario_is_refused():
    _, _, model = _prepared([[0, 0, 0, 0]])
    with pytest.raises(ValueError, match="was not in the scenario table"):
        model.dose({"x": 2.0, "y": 0.0, "z": 0.0, "density": 0.0})


def test_doses_of_a_wrong_shape_or_unit_are_refused():
    patient, engine = _case()
    engine.dose = lambda shift, density: np.zeros(patient.doseImage.shape)
    with pytest.raises(ValueError, match="one dose per beam"):
        ProtonLibrary(engine).prepare(patient, _uncertainty(), _table([0, 0, 0, 0]))
    engine.dose = lambda shift, density: np.full((2, *patient.doseImage.shape), 6000.0)
    with pytest.raises(ValueError, match="at most 100 Gy"):
        ProtonLibrary(engine).prepare(patient, _uncertainty(), _table([0, 0, 0, 0]))


@pytest.mark.parametrize("mistake, kind", [
    (lambda shift, density: (-shift, density), "setup"),
    (lambda shift, density: (shift / 10, density), "setup"),
    (lambda shift, density: (shift, -density), "density"),
    (lambda shift, density: (shift, density / 100), "density"),
])
def test_an_error_with_another_sign_or_unit_is_found(mistake, kind):
    patient, engine = _case()
    calculate = engine.dose
    engine.dose = lambda shift, density: calculate(*mistake(np.asarray(shift), density))
    with pytest.raises(ValueError, match=f"does not seem to use the {kind} error"):
        ProtonLibrary(engine).prepare(patient, _uncertainty(), _table([0, 0, 0, 0]))
    assert engine.calls <= 4


# ---- library on disk ----


def test_stored_doses_are_used_again(tmp_path):
    rows = [[0, 0, 0, 0], [2, 0, 2, 0.5], [6, 0, 0, 1.5]]
    _, engine, first = _prepared(rows, folder=tmp_path)
    assert engine.calls == len(list(tmp_path.glob("*.npy"))) > 1
    _, engine, second = _prepared(rows, folder=tmp_path)
    assert engine.calls == 0
    in_memory = _prepared(rows)[2]
    for row in rows:
        scenario = dict(zip(NAMES, row))
        assert np.array_equal(first.dose(scenario), second.dose(scenario))
        assert np.array_equal(first.dose(scenario), in_memory.dose(scenario))


def test_a_library_of_another_plan_is_refused(tmp_path):
    _prepared([[0, 0, 0, 0]], folder=tmp_path)
    patient, engine = _case()
    engine.scatter = 4.0
    with pytest.raises(ValueError, match="another calculation .different: Engine."):
        ProtonLibrary(engine, folder=tmp_path).prepare(patient, _uncertainty(), _table([0, 0, 0, 0]))


# ---- the whole route ----


def test_whole_route_and_json(tmp_path):
    patient, engine = _case()
    uncertainty = _uncertainty(margin=4, random=True, n=10)
    sampler = SetupDensitySampling(uncertainty, VoronoiSampling(uncertainty.setup, np.array([4.0, 4.0, 4.0])), density_step=1.0, probabilityMass=0.9)
    scenarios = make_scenarios(patient, sampler)
    result = evaluate(patient, uncertainty, scenarios, ProtonLibrary(engine), nThreads=2)
    repeated = evaluate(patient, uncertainty, scenarios, ProtonLibrary(engine), nThreads=3)
    assert np.array_equal(result.values, repeated.values)
    assert all(0 < rate <= scenarios.probabilities.sum() for rate in result.passing_rates())
    result.save_json(tmp_path / "result.json")
    stored = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert np.allclose(stored["Other Errors"]["density"], scenarios.columns("density")[:, 0])
    assert stored["Settings"]["Uncertainty Model"]["Density Sigma (%)"] == 1.5
    assert len(stored["Settings"]["Dose Model"]["Setup Errors In Library"]) == 33


def test_photon_dose_refuses_a_density_error_and_its_file_stays_the_same(tmp_path):
    patient, _ = _case()
    uncertainty = _uncertainty()
    with pytest.raises(ValueError, match="PhotonShift cannot handle: density per treatment"):
        evaluate(patient, uncertainty, _table([0, 0, 0, 0]), PhotonShift())
    scenarios = make_scenarios(patient, VoronoiSampling(uncertainty.setup, np.array([2.0, 2.0, 2.0])))
    evaluate(patient, uncertainty.setup, scenarios, PhotonShift()).save_json(tmp_path / "photon.json")
    stored = json.loads((tmp_path / "photon.json").read_text(encoding="utf-8"))
    assert list(stored) == ["Probability Mass", "Patient ID", "Settings", "Probability Array", "Shift Array (mm)", "Table"]
    assert list(stored["Settings"]) == ["Code Version", "Date", "Uncertainty Model", "Sampling", "Dose"]
