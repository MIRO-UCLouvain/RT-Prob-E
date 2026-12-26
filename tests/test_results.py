"""Passing rates, table and JSON file, from plain numbers."""

import json

import numpy as np

from Probabilistic_Evaluation.results import EvaluationResult


def _result():
    return EvaluationResult(
        rois=["Organ", "Target", "Target"],
        goals=["DMEAN<=20", "D98%>=57", "DMIN>=50"],
        columns=[None, 0, 1],
        nominal_values=[12.0, 58.0, None],
        nominal_successes=[True, True, None],
        values=np.array([[58.0, 56.0, 57.5], [51.0, 52.0, 49.0]]),
        successes=np.array([[True, False, True], [True, True, False]]),
        probabilities=np.array([0.5, 0.25, 0.125]),
        shifts=np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        patient_id="made up",
        settings={"Dose": {"Spacing": np.array([1.0, 1.0, 1.0])}},
    )


def test_rates_are_absolute_and_the_missing_probability_counts_as_failed():
    assert _result().passing_rates() == [0.625, 0.75]
    assert _result().cumulative_passing_rates() == [0.625, 0.5]


def test_table_has_one_row_per_goal():
    table = _result().table()
    assert table["Passing Rate"].tolist() == ["N/A", 0.625, 0.75]
    assert table["Nominal Value"].tolist() == [12.0, 58.0, "N/A"]
    assert "Cumulative Passing Rate" not in _result().table(cumulative=False)


def test_json_file_holds_scenarios_settings_and_values(tmp_path):
    _result().save_json(tmp_path / "result.json")
    data = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert data["Probability Mass"] == 0.875
    assert data["Shift Array (mm)"] == [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    assert data["Settings"] == {"Dose": {"Spacing": [1.0, 1.0, 1.0]}}
    assert data["Table"][1]["Value Array"] == [58.0, 56.0, 57.5]
    assert "Value Array" not in data["Table"][0]
