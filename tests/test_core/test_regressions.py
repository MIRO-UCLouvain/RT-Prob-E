"""Regression tests for the defects fixed after the September 2026 audit.

Each test is small enough to run in a few seconds on a laptop; the synthetic dose is a
30^3 sphere with a 1 mm penumbra.
"""

import json
import logging
from collections import Counter

import numpy as np
import pytest

from Probabilistic_Evaluation.core.probabilisticEvaluator import ProbabilisticEvaluator
from Probabilistic_Evaluation.core.sampling.voronoiSampling import VoronoiSampling
from Probabilistic_Evaluation.data import PatientData, ROIContour
from Probabilistic_Evaluation.data.clinicalGoals import DCCClinicalGoal, DMaxClinicalGoal, DMeanClinicalGoal, DXClinicalGoal
from Probabilistic_Evaluation.data.uncertaintyModel._Gaussian3D import Gaussian3DUncertaintyModel
from Probabilistic_Evaluation.utils import get_partial_volume_mask, resampling_grid, shift_dose_for_enhanced_sampling, shift_dose_image

logging.getLogger("ProbEval").addHandler(logging.NullHandler())


# ----------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def synthetic():
    g = np.indices((30, 30, 30)).astype(float) - 14.5
    r = np.sqrt((g**2).sum(0))
    dose = (60.0 / (1.0 + np.exp((r - 8.0) / 1.0))).astype(np.float32)
    target = (r <= 6).astype(np.float32)
    oar = ((g[0] > 9) & (g[0] < 13) & (np.abs(g[1]) < 3) & (np.abs(g[2]) < 3)).astype(np.float32)
    return dose, {"TGT": target, "OAR": oar}


def _patient(synthetic, order):
    dose, masks = synthetic
    pd = PatientData(dose, masks, np.array([1.0, 1.0, 1.0]), patientID="synthetic")
    goals = []
    for kind in order:
        if kind == "np_oar":
            goals.append(DMeanClinicalGoal(20.0, masks["OAR"], "OAR", True, 0))
        elif kind == "p_tgt":
            g = DXClinicalGoal(50.0, masks["TGT"], "TGT", False, 0, volume=0.98)
            g.probabilistic = True
            goals.append(g)
        elif kind == "p_oar":
            g = DMaxClinicalGoal(20.0, masks["OAR"], "OAR", True, 0)
            g.probabilistic = True
            goals.append(g)
        elif kind == "p_bad":  # 5 cc requested on a 0.15 cc structure -> ignored
            g = DCCClinicalGoal(30.0, masks["OAR"], "OAR", True, 0, volume=5.0)
            g.probabilistic = True
            goals.append(g)
    pd.clinicalGoalsList = goals
    return pd


@pytest.fixture(scope="module")
def sampler():
    model = Gaussian3DUncertaintyModel(marginSize=3, simulateRandom=False)
    return VoronoiSampling(model, np.array([2.0, 2.0, 2.0]), np.array([1.0, 1.0, 1.0]), probabilityMass=0.99, enhancedSampling=False)


# ----------------------------------------------------------------------------- C2
def test_passing_rates_follow_goal_identity_not_position(synthetic, sampler):
    """Rates of the probabilistic goals must not depend on where non-probabilistic goals sit in the list."""
    t_first = ProbabilisticEvaluator(_patient(synthetic, ["p_tgt", "p_oar", "np_oar"]), sampler, nThreads=2).evaluate()
    t_mixed = ProbabilisticEvaluator(_patient(synthetic, ["np_oar", "p_tgt", "p_oar"]), sampler, nThreads=2).evaluate()

    def rates(table):
        prob = table[table["Probabilistic Objective"] == True]  # noqa: E712 - pandas boolean filter
        return dict(zip(prob["Clinical Goal"], prob["Passing Rate"]))

    assert rates(t_first) == rates(t_mixed)
    assert len(rates(t_mixed)) == 2
    assert t_mixed.iloc[0]["Passing Rate"] == "N/A"  # the non-probabilistic goal keeps its placeholder


def test_nominal_value_is_numeric(synthetic, sampler):
    table = ProbabilisticEvaluator(_patient(synthetic, ["p_tgt", "np_oar"]), sampler, nThreads=2).evaluate()
    assert all(isinstance(v, float) for v in table["Nominal Value"])


# ----------------------------------------------------------------------------- C3
def test_worker_exception_is_raised_not_swallowed(synthetic, sampler, monkeypatch):
    pd = _patient(synthetic, ["p_tgt"])
    evaluator = ProbabilisticEvaluator(pd, sampler, nThreads=2)

    def boom(*args, **kwargs):
        raise ZeroDivisionError("synthetic failure inside a scenario thread")

    monkeypatch.setattr(pd.clinicalGoalsList[0], "compute", boom)
    with pytest.raises(RuntimeError, match="scenarios failed") as excinfo:
        evaluator.evaluate()
    assert isinstance(excinfo.value.__cause__, ZeroDivisionError)


@pytest.mark.parametrize("order", [["p_bad"], ["np_oar", "p_bad", "p_tgt"]])
def test_goal_on_a_too_small_structure_is_ignored(synthetic, sampler, order, caplog, monkeypatch):
    """D5cc on a 0.15 cc structure is left out with an error message; the other goals are not affected."""
    monkeypatch.setattr(logging.getLogger("ProbEval"), "propagate", True)
    table = ProbabilisticEvaluator(_patient(synthetic, order), sampler, nThreads=2).evaluate()
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(messages) == 1 and "D5cc" in messages[0] and "OAR" in messages[0]
    expected = [kind for kind in order if kind != "p_bad"]
    assert len(table) == len(expected)
    if expected:
        reference = ProbabilisticEvaluator(_patient(synthetic, expected), sampler, nThreads=2).evaluate()
        assert table["Passing Rate"].tolist() == reference["Passing Rate"].tolist()
        assert table["Nominal Value"].tolist() == reference["Nominal Value"].tolist()


# ----------------------------------------------------------------------------- H1
@pytest.mark.parametrize("spacing", [np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 2.0]), np.array([2.0, 2.0, 2.0])])
def test_monte_carlo_probabilities_match_analytical_for_any_spacing(spacing):
    model = Gaussian3DUncertaintyModel(marginSize=3, n=28, simulateRandom=True)
    sampler = VoronoiSampling(model, np.array([6.0, 6.0, 6.0]), spacing, probabilityMass=None, enhancedSampling=False)
    points = sampler.voronoiPoints
    analytical = sampler._computeVoronoiProbabilitiesAnalytical(points, spacing)
    np.random.seed(0)
    mc = sampler._computeVoronoiProbabilitiesMC(points, spacing, num_samples=400_000)
    for p in ([0, 0, 0], [1, 0, 0], [0, 0, 1]):
        sel = np.all(points == p, axis=1)
        assert np.isclose(mc[sel][0], analytical[sel][0], atol=2e-3), (spacing, p)


# ----------------------------------------------------------------------------- H2
def test_symmetry_classes_respect_anisotropic_sigma_and_spacing():
    iso = Gaussian3DUncertaintyModel(marginSize=3, simulateRandom=False)
    s = VoronoiSampling(iso, np.array([3.0, 3.0, 3.0]), np.array([1.0, 1.0, 1.0]), probabilityMass=None, enhancedSampling=False)
    assert s._symmetry_key([1, 0, 0]) == s._symmetry_key([0, 0, -1])  # permutation + sign flip
    assert s._symmetry_key([2, 1, 0]) == s._symmetry_key([0, -1, 2])
    assert s._symmetry_key([3, 0, 0]) != s._symmetry_key([2, 2, 1])  # same norm, not equivalent

    aniso = Gaussian3DUncertaintyModel(manual_input={"sys_parameters": {"mu_x": 0, "mu_y": 0, "mu_z": 0, "sigma_x": 1.0, "sigma_y": 1.0, "sigma_z": 2.0}, "rand_parameters": None})
    s = VoronoiSampling(aniso, np.array([3.0, 3.0, 3.0]), np.array([1.0, 1.0, 1.0]), probabilityMass=None, enhancedSampling=False)
    assert s._symmetry_key([1, 0, 0]) == s._symmetry_key([0, 1, 0])  # x and y interchangeable
    assert s._symmetry_key([1, 0, 0]) != s._symmetry_key([0, 0, 1])  # z has a different sigma

    s = VoronoiSampling(iso, np.array([3.0, 3.0, 3.0]), np.array([1.0, 1.0, 2.0]), probabilityMass=None, enhancedSampling=False)
    assert s._symmetry_key([1, 0, 0]) != s._symmetry_key([0, 0, 1])  # z has a different spacing


def test_reduction_averages_only_over_symmetry_classes():
    aniso = Gaussian3DUncertaintyModel(manual_input={"sys_parameters": {"mu_x": 0, "mu_y": 0, "mu_z": 0, "sigma_x": 1.0, "sigma_y": 1.0, "sigma_z": 2.0}, "rand_parameters": None})
    np.random.seed(1)
    s = VoronoiSampling(aniso, np.array([4.0, 4.0, 4.0]), np.array([1.0, 1.0, 1.0]), probabilityMass=0.9, enhancedSampling=True)
    pts, pr = s.voronoiPoints, s.voronoiProbabilities

    def prob(p):
        sel = np.all(pts == p, axis=1)
        return pr[sel][0]

    assert prob([1, 0, 0]) == prob([0, -1, 0])  # equivalent cells share one averaged value
    assert prob([0, 0, 1]) > prob([1, 0, 0])  # larger sigma along z: more mass in the z neighbour cell


# ----------------------------------------------------------------------------- H4
def _sphere_contours(r, dz, npts=360):
    polys = []
    for z in np.arange(-r + 0.0001, r, dz):
        rz = np.sqrt(max(r * r - z * z, 0.0))
        th = np.linspace(0, 2 * np.pi, npts, endpoint=False)
        polys.append(np.column_stack([rz * np.cos(th), rz * np.sin(th), np.full(npts, z)]).ravel())
    return polys


@pytest.mark.parametrize("dz,tol", [(1.0, 0.02), (2.5, 0.04), (3.0, 0.05)])
def test_partial_volume_mask_volume_with_coarse_contours(dz, tol):
    r = 10.0
    contour = ROIContour("sphere", _sphere_contours(r, dz))
    mask = get_partial_volume_mask(contour, np.array([-20.0, -20.0, -20.0]), np.array([41, 41, 41]), np.array([1.0, 1.0, 1.0]), precision=16)
    exact = 4.0 / 3.0 * np.pi * r**3
    assert abs(mask.sum() / exact - 1.0) < tol


def test_between_contour_slices_are_distance_weighted():
    # two square contours 4 mm apart, 16 and 32 mm^2: the cross-section grows linearly in between, and each plane extends
    # half the plane distance beyond the ends, so the volume is (16 + 32) mm^2 * 4 mm for any voxel size
    lower = np.array([0, 0, 0, 4, 0, 0, 4, 4, 0, 0, 4, 0], float)
    upper = np.array([0, 0, 4, 8, 0, 4, 8, 4, 4, 0, 4, 4], float)
    wedge = ROIContour("wedge", [lower, upper])
    mask = get_partial_volume_mask(wedge, np.array([-4.0, -4.0, -4.0]), np.array([16, 16, 12]), np.array([1.0, 1.0, 1.0]), precision=16)
    area = mask.sum(axis=(0, 1))  # mm^2 in each 1 mm slice
    k0, k1 = 4, 8  # slice indices of the two contours
    assert np.allclose(area[k0 + 1 : k1], [20.0, 24.0, 28.0], atol=0.05)
    for spacing in (0.5, 1.0, 2.0):  # in-plane edges fall on sub-voxel boundaries, so only z can change the volume
        size, origin = resampling_grid([16, 16, 12], [1.0, 1.0, 1.0], [-4.0, -4.0, -4.0], [spacing] * 3)
        mask = get_partial_volume_mask(wedge, origin, size, np.array([spacing] * 3), precision=16)
        assert np.isclose(mask.sum() * spacing**3, 192.0, rtol=0.005), spacing


# ----------------------------------------------------------------------------- mask / dose grid alignment
@pytest.mark.parametrize("spacing", [(0.5, 0.5, 0.5), (1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (3.0, 3.0, 3.0), (2.0, 2.0, 1.0)])
def test_partial_volume_mask_stays_on_the_contours_for_any_spacing(spacing):
    """Masks sit on the contours for any voxel size: in-plane around the grid origin taken as the centre of the first voxel
    (RayStation Corner + spacing/2), along z with every contour plane covering half the plane distance on either side.

    The rasterizer used to add 0.5 * (1 - spacing) mm in-plane, and to snap the planes and the ROI ends to whole voxels in z.
    """
    spacing = np.asarray(spacing, dtype=float)
    size, origin = resampling_grid([60, 60, 40], [1.0, 1.0, 1.0], [-30.0, -30.0, -20.0], spacing)  # as the DICOM reader builds it
    offsets, volumes = [], []
    for k in range(8):  # sub-voxel box positions, so that the partial-volume quantization averages out
        cx, cy = 0.37 + k * spacing[0] / 8, -0.61 + k * spacing[1] / 8
        box = [np.array([cx - 8.3, cy - 5.7, z, cx + 8.3, cy - 5.7, z, cx + 8.3, cy + 5.7, z, cx - 8.3, cy + 5.7, z]) for z in np.arange(-8.0, 8.5, 1.0)]
        mask = get_partial_volume_mask(ROIContour("box", box), origin, size, spacing, precision=16).astype(np.float64)
        index = np.indices(mask.shape).reshape(3, -1)
        centroid = origin + (index * mask.ravel()).sum(axis=1) / mask.sum() * spacing
        offsets.append(centroid - [cx, cy, 0.0])
        volumes.append(mask.sum() * np.prod(spacing))
    # partial-volume quantization scales with the voxel size; the old in-plane offset was 5 to 10 times this tolerance
    assert np.allclose(np.mean(offsets, axis=0), 0.0, atol=0.05 * spacing.max())
    assert np.isclose(np.mean(volumes), 16.6 * 11.4 * 17.0, rtol=0.01)  # 17 planes 1 mm apart


# ----------------------------------------------------------------------------- M14 / H6
def test_resampling_grid_keeps_the_voxel_edge_extent():
    size, origin = resampling_grid([100, 8, 8], [2.5, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert list(size) == [250, 8, 8]
    assert np.allclose(origin, [-0.75, 0.0, 0.0])  # outer edge -1.25 mm + half a new voxel
    size, origin = resampling_grid([10, 10, 10], [3.0, 3.0, 3.0], [5.0, 5.0, 5.0], [3.0, 3.0, 3.0])
    assert list(size) == [10, 10, 10] and np.allclose(origin, [5.0, 5.0, 5.0])  # unchanged for equal spacing
    size, _ = resampling_grid([3, 3, 3], [0.1, 0.1, 0.1], [0.0, 0.0, 0.0], [0.1, 0.1, 0.1])
    assert list(size) == [3, 3, 3]  # no extra voxel from floating point noise


# ----------------------------------------------------------------------------- M11 (editor round trip, no Streamlit needed)
def test_editor_keeps_probabilistic_flag_and_file_order(tmp_path):
    from Probabilistic_Evaluation.ui.clinicalGoalsEditor import _insert_in_roi_group, _sort_goals, load_goals, save_goals

    path = tmp_path / "goals.json"
    path.write_text(
        '[{"ROI": "Zeta", "type": "Dx", "dose": 50.4, "volume": 98, "lower_is_better": false, "probabilistic": true},\n'
        ' {"ROI": "Alpha", "type": "Dmean", "dose": 20.0, "lower_is_better": true},\n'
        ' {"ROI": "Zeta", "type": "Dmax", "dose": 55.0, "lower_is_better": true, "probabilistic": false}]',
        encoding="utf-8",
    )
    goals = load_goals(path)
    assert [g["probabilistic"] for g in goals] == [True, False, False]
    assert [g["ROI"] for g in _sort_goals(goals)] == ["Alpha", "Zeta", "Zeta"]  # display order only

    new = {"ROI": "Zeta", "base": "Dmin", "dose": 40.0, "volume": None, "in_cc": False, "lower_is_better": False, "priority": 0, "probabilistic": True, "extra": {}}
    _insert_in_roi_group(goals, new)
    save_goals(path, goals)
    reloaded = load_goals(path)
    assert [g["ROI"] for g in reloaded] == ["Zeta", "Alpha", "Zeta", "Zeta"]  # file order kept, new goal after its ROI group
    assert [g["probabilistic"] for g in reloaded] == [True, False, False, True]


# ----------------------------------------------------------------------------- M12 (viewer formatting)
def test_viewer_formats_nominal_values_with_the_goal_unit():
    from pathlib import Path

    from Probabilistic_Evaluation.ui.resultsViewer import build_payload

    table = [
        {"Mask Name": "Brain", "Clinical Goal": "V60.0Gy<=3.00cc", "Nominal Value": 0.42, "Nominal Success": True, "Probabilistic Objective": False},
        {"Mask Name": "GTV", "Clinical Goal": "D98.0%>=50.4", "Nominal Value": 50.3996, "Nominal Success": False, "Probabilistic Objective": False},
        {"Mask Name": "X", "Clinical Goal": "V50.0Gy>=95.00%", "Nominal Value": 0.9712, "Nominal Success": True, "Probabilistic Objective": False},
        {"Mask Name": "Y", "Clinical Goal": "D0.03cc<=45.0", "Nominal Value": "N/A", "Nominal Success": "N/A", "Probabilistic Objective": False},
    ]
    payload = build_payload({"x": {"data": {"Probability Array": [1.0], "Probability Mass": 1.0, "Table": table}, "path": Path("x.json")}})
    shown = [row["nominal"] for row in payload[0]["nominal_rows"]]
    assert shown == ["0.42cc", "50.40Gy", "97.12%", "N/A"]  # two decimals, unit from the goal


# ----------------------------------------------------------------------------- H2
def test_sampler_without_spacing_follows_each_dose(synthetic):
    """Without a spacing the sampler uses the dose spacing, also when it is used again for another patient."""
    model = Gaussian3DUncertaintyModel(marginSize=5, simulateRandom=False)
    bounds = np.array([6.0, 5.0, 6.0])
    used = VoronoiSampling(model, bounds)
    for spacing in (np.array([2.0, 2.5, 3.0]), np.array([1.0, 1.0, 1.0])):
        patient = _patient(synthetic, ["p_tgt"])
        patient.spacing = spacing
        evaluator = ProbabilisticEvaluator(patient, used, nThreads=1)
        expected = VoronoiSampling(model, bounds, spacing)
        assert np.array_equal([s.displacement for s in evaluator.scenarios], expected.voronoiPoints)
        assert np.allclose(evaluator.prob_list, expected.voronoiProbabilities)
        assert patient.doseImage is synthetic[0]  # not resampled


@pytest.mark.parametrize("new_spacing", [np.array([1.0, 1.0, 1.0]), np.array([2.0, 1.5, 3.0])])
def test_dose_and_masks_are_resampled_to_the_sampler_spacing(new_spacing):
    """A spacing given to the sampler sets the evaluation grid; positions, volumes and shared masks are kept."""
    old_spacing = np.array([2.0, 2.0, 2.5])
    shape = (30, 28, 24)
    x, y, z = [(np.arange(n) + 0.5) * s for n, s in zip(shape, old_spacing)]
    dose = np.broadcast_to((10 + 0.5 * x)[:, None, None], shape).astype(np.float32)  # linear in x: position is readable
    mask = np.zeros(shape, dtype=bool)
    mask[8:20, 8:20, 8:16] = True
    patient = PatientData(dose, {"ROI": mask}, old_spacing)
    goal = DMeanClinicalGoal(20.0, mask, "ROI", True, 0)
    goal.probabilistic = True
    patient.clinicalGoalsList = [goal]

    model = Gaussian3DUncertaintyModel(marginSize=5, simulateRandom=False)
    ProbabilisticEvaluator(patient, VoronoiSampling(model, np.array([3.0, 3.0, 3.0]), new_spacing), nThreads=1)

    assert np.allclose(patient.spacing, new_spacing)
    new = patient.maskDict["ROI"]
    assert new.shape == patient.doseImage.shape
    assert goal.mask is new
    assert np.isclose(new.sum() * new_spacing.prod(), mask.sum() * old_spacing.prod(), rtol=1e-4)
    centres = (np.arange(new.shape[0]) + 0.5) * new_spacing[0]
    assert np.allclose(patient.doseImage[3:-3, 10, 5], (10 + 0.5 * centres)[3:-3], atol=1e-3)
    assert np.isclose(np.average(patient.doseImage, weights=new), np.average(dose, weights=mask), atol=1e-3)


def test_sampler_without_spacing_cannot_be_used_alone():
    model = Gaussian3DUncertaintyModel(marginSize=5, simulateRandom=False)
    with pytest.raises(RuntimeError, match="no spacing"):
        VoronoiSampling(model, np.array([6.0, 6.0, 6.0])).analyticalSampling()


# ----------------------------------------------------------------------------- M8
def test_json_holds_settings_shifts_and_values(synthetic, sampler, tmp_path):
    from Probabilistic_Evaluation.ui.resultsViewer import build_payload

    patient = _patient(synthetic, ["np_oar", "p_tgt"])
    evaluator = ProbabilisticEvaluator(patient, sampler, nThreads=2)
    path = tmp_path / "result.json"
    evaluator.saveTableToJSON(evaluator.evaluate(), str(path))
    data = json.loads(path.read_text(encoding="utf-8"))

    n = len(evaluator.scenarios)
    assert len(data["Shift Array (mm)"]) == len(data["Probability Array"]) == n
    nominal, probabilistic = data["Table"]
    assert "Value Array" not in nominal
    assert [key for key in probabilistic if "Passing Rate" in key] == ["Passing Rate", "Cumulative Passing Rate"]
    assert np.allclose(probabilistic["Value Array"], patient.clinicalGoalsList[1].valueList, atol=1e-5)
    settings = data["Settings"]
    assert settings["Uncertainty Model"]["Margin"] == 3
    assert settings["Sampling"]["Number Of Scenarios"] == n
    assert settings["Sampling"]["Requested Probability Mass"] == 0.99
    assert settings["Dose"]["Spacing"] == [1.0, 1.0, 1.0]
    assert set(settings["Code Version"]) == {"Package", "Git"}
    # the viewer still reads the file
    shown = build_payload({"result": {"data": data, "path": path}})[0]
    assert len(shown["prob_rows"]) == 1 and len(shown["nominal_rows"]) == 1


# ----------------------------------------------------------------------------- M17
def test_goal_labels_keep_small_differences():
    mask = np.ones((2, 2, 2))
    labels = [str(DCCClinicalGoal(45.0, mask, "OAR", True, 0, volume=v)) for v in (0.03, 0.035, 0.04)]
    assert labels == ["D0.03cc<=45.0", "D0.035cc<=45.0", "D0.04cc<=45.0"]
    assert str(DXClinicalGoal(50.0, mask, "TGT", False, 0, volume=0.9995)) == "D99.95%>=50.0"
    assert str(DXClinicalGoal(50.0, mask, "TGT", False, 0, volume=0.07)) == "D7%>=50.0"


# ----------------------------------------------------------------------------- M2
@pytest.mark.parametrize("shift", [(3, 0, -2), (-1, 4, 5), (0, 0, 0), (-15, 2, 40)])
def test_shifted_dose_does_not_wrap_around(shift):
    dose = np.random.default_rng(0).random((10, 12, 14))
    source = np.ix_(*[np.clip(np.arange(n) - k, 0, n - 1) for n, k in zip(dose.shape, shift)])
    assert np.array_equal(shift_dose_image(dose, shift), dose[source])


def test_half_voxel_shift_keeps_the_edge_dose():
    assert np.allclose(shift_dose_for_enhanced_sampling(np.full((5, 5, 5), 60.0)), 60.0)


# ----------------------------------------------------------------------------- M4
@pytest.mark.parametrize("limit", [np.array([2.0, 2.0, 2.0]), np.array([0.0, 2.0, 6.0])])
def test_probability_beyond_the_limit_is_counted_at_the_edge(limit):
    model = Gaussian3DUncertaintyModel(marginSize=5, simulateRandom=False)  # sigma 2 mm
    spacing = np.array([1.0, 1.0, 1.0])
    sampler = VoronoiSampling(model, limit, spacing)
    analytical = sampler.voronoiProbabilities
    assert np.isclose(analytical.sum(), 1.0)
    np.random.seed(0)
    monte_carlo = sampler._computeVoronoiProbabilitiesMC(sampler.voronoiPoints, spacing, num_samples=1_000_000)
    assert np.allclose(analytical, monte_carlo, atol=3e-3)


# ----------------------------------------------------------------------------- M5
@pytest.mark.parametrize("margin,mass", [(3, 0.8), (5, 0.95), (6, 0.7), (6, 0.98), (8, 0.5), (8, 0.95)])
def test_reduction_keeps_the_mass_and_whole_groups(margin, mass):
    """At least the requested mass is kept, without splitting equally likely scenarios or keeping an extra group."""
    model = Gaussian3DUncertaintyModel(marginSize=margin, n=28, simulateRandom=True)
    bounds, spacing = np.array([10.0, 10.0, 10.0]), np.array([2.0, 2.0, 2.0])
    full = VoronoiSampling(model, bounds, spacing)
    kept = VoronoiSampling(model, bounds, spacing, probabilityMass=mass)

    def groups(points):
        return Counter(tuple(sorted(np.abs(p))) for p in points)

    all_groups, kept_groups = groups(full.voronoiPoints), groups(kept.voronoiPoints)
    assert all(all_groups[g] == n for g, n in kept_groups.items())
    probabilities = kept.voronoiProbabilities
    assert probabilities.sum() >= mass
    assert probabilities[probabilities > probabilities.min()].sum() < mass


def test_axes_with_another_limit_are_not_averaged():
    model = Gaussian3DUncertaintyModel(marginSize=5, simulateRandom=False)
    arguments = (model, np.array([2.0, 4.0, 4.0]), np.array([1.0, 1.0, 1.0]))
    full, kept = VoronoiSampling(*arguments), VoronoiSampling(*arguments, probabilityMass=1.0)
    expected = {tuple(p): q for p, q in zip(full.voronoiPoints, full.voronoiProbabilities)}
    assert np.allclose(kept.voronoiProbabilities, [expected[tuple(p)] for p in kept.voronoiPoints])


# ----------------------------------------------------------------------------- H7
def _box_volumes(planes, spacing_z=1.0):
    """Volume in mm^3 per mm along z of a 10 x 10 mm box, drawn on the given planes."""
    square = [(5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0)]
    contour = ROIContour("box", [np.array([(x, y, z) for x, y in square]).ravel() for z in planes])
    spacing = np.array([1.0, 1.0, spacing_z])
    size = np.array([20, 20, round(60 / spacing_z)])
    mask = get_partial_volume_mask(contour, spacing / 2, size, spacing, precision=16)
    return mask.sum(axis=(0, 1)) * spacing_z


@pytest.mark.parametrize("spacing_z", [0.5, 1.0, 3.0])
@pytest.mark.parametrize("gap", [4.0, 6.0, 20.0])
def test_gap_between_separate_parts_stays_empty(gap, spacing_z):
    lower = np.arange(5.0, 16.0, 2.0)  # 6 planes, 2 mm apart: 4 to 16 mm
    upper = lower + 10.0 + gap
    volumes = _box_volumes([*lower, *upper], spacing_z)
    assert np.isclose(volumes.sum(), 2 * 12 * 100, rtol=0.02)
    low = np.arange(len(volumes)) * spacing_z
    in_gap = (low >= 16.0) & (low + spacing_z <= upper[0] - 1.0)
    assert np.all(volumes[in_gap] == 0)


@pytest.mark.parametrize("planes", [
    [5.0, 7.0, 9.0, 11.0, 13.0, 15.0],
    [5.0, 7.02, 8.98, 11.0, 13.03, 15.0],  # rounding in the plane coordinates
    [5.0, 7.0, 9.9, 12.0, 14.0],  # one distance of 1.45 times the usual one
])
def test_one_part_is_not_split(planes):
    volumes = _box_volumes(planes)
    assert np.all(volumes[5:14] > 98)


def test_part_of_a_single_plane_covers_the_usual_distance():
    assert np.isclose(_box_volumes([5.0, 7.0, 9.0, 11.0, 31.0]).sum(), (8 + 2) * 100, rtol=0.02)


@pytest.mark.parametrize("distances", [
    [3.0] * 8 + [5.0] * 4,
    [5.0] * 4 + [3.0] * 8,
    [2.5] * 6 + [1.25] * 16,
])
def test_change_of_slice_distance_is_not_a_gap(distances):
    planes = 5.0 + np.concatenate([[0.0], np.cumsum(distances)])
    length = planes[-1] - planes[0] + 0.5 * (distances[0] + distances[-1])
    assert np.isclose(_box_volumes(planes).sum(), length * 100, rtol=0.02)


def test_gap_next_to_a_change_of_slice_distance_stays_empty():
    planes = [5.0, 8.0, 11.0, 14.0, 17.0, 37.0, 42.0, 47.0]  # 3 mm apart, a gap of 20 mm, 5 mm apart
    volumes = _box_volumes(planes)
    assert np.isclose(volumes.sum(), (15 + 15) * 100, rtol=0.02)
    assert np.all(volumes[19:34] == 0)


# ----------------------------------------------------------------------------- L5
def test_probabilities_of_all_cells_at_once_match_one_by_one():
    model = Gaussian3DUncertaintyModel(marginSize=5)
    spacing = np.array([1.0, 2.0, 3.0])
    sampler = VoronoiSampling(model, np.array([3.0, 4.0, 6.0]), spacing)
    points, probabilities = sampler.voronoiPoints, sampler.voronoiProbabilities
    assert probabilities.shape == (len(points),)
    edge = np.abs(points).max(axis=0)
    for point, probability in zip(points, probabilities):
        low = [-np.inf if p == -e else (p - 0.5) * s for p, e, s in zip(point, edge, spacing)]
        high = [np.inf if p == e else (p + 0.5) * s for p, e, s in zip(point, edge, spacing)]
        assert np.isclose(probability, model.boundedIntegral(low, high), rtol=1e-12)
