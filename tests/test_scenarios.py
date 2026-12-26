"""The scenario table and how the sampling methods fill it."""

import numpy as np
import pytest

from Probabilistic_Evaluation.scenarios import ClassicalSampling, ScenarioTable, VoronoiSampling
from Probabilistic_Evaluation.uncertainty import Gaussian3DUncertaintyModel


def test_rows_and_columns_are_found_by_name():
    table = ScenarioTable(("x", "y", "z", "range"), np.arange(8.0).reshape(2, 4), [0.6, 0.3])
    assert len(table) == 2
    assert table.row(1) == {"x": 4.0, "y": 5.0, "z": 6.0, "range": 7.0}
    assert np.array_equal(table.columns("range", "x"), [[3.0, 0.0], [7.0, 4.0]])
    assert table.nominal_index is None


def test_table_refuses_parts_that_do_not_fit():
    with pytest.raises(ValueError, match="do not fit"):
        ScenarioTable(("x", "y"), np.zeros((2, 3)), [0.5, 0.5])


def test_voronoi_scenarios_are_in_mm():
    spacing = np.array([2.0, 2.5, 3.0])
    sampler = VoronoiSampling(Gaussian3DUncertaintyModel(marginSize=5), np.array([6.0, 5.0, 6.0]), spacing, probabilityMass=0.9)
    table = sampler.scenarios(spacing)
    assert np.array_equal(table.values, sampler.voronoiPoints * spacing)
    assert np.array_equal(table.probabilities, sampler.voronoiProbabilities)
    assert np.array_equal(table.values[table.nominal_index], [0, 0, 0])
    assert table.settings["Requested Probability Mass"] == 0.9


def test_classical_points_are_already_in_mm():
    sampler = ClassicalSampling(Gaussian3DUncertaintyModel(marginSize=5))
    table = sampler.scenarios(np.array([2.0, 2.0, 2.0]))
    assert table.values.max() == 5.0  # the default bounds of the method, in mm
