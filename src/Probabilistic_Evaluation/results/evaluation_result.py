"""The outcome of one evaluation, as plain numbers and texts."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from Probabilistic_Evaluation.logging_utils import logger

from .json_file import save_json
from .rates import cumulative_passing_rates, passing_rates


@dataclass
class EvaluationResult:
    """
    Values of all goals in all scenarios, and what is derived from them.

    Attributes
    ----------
    rois, goals : list of str
        ROI and text of every goal, for example "D98%>=57".
    columns : list of (int or None)
        Row of every goal in ``values`` and ``successes``, or None for a goal that is only evaluated without errors.
    nominal_values, nominal_successes : list
        Value of every goal without errors and whether it is met, or None when it is not known.
    values, successes : np.ndarray
        Value of every probabilistic goal in every scenario and whether it is met, of shape (goals, scenarios), in the
        order of the cumulative passing rate.
    probabilities : np.ndarray
        Probability of every scenario.
    shifts : np.ndarray
        Setup error of every scenario in mm, of shape (scenarios, 3).
    patient_id : str or None
        Patient ID to store with the results.
    settings : dict
        What is needed to repeat the evaluation.
    other_errors : dict
        The errors of every scenario other than the setup error by name, for example the density error in percent.
    """

    rois: list
    goals: list
    columns: list
    nominal_values: list
    nominal_successes: list
    values: np.ndarray
    successes: np.ndarray
    probabilities: np.ndarray
    shifts: np.ndarray
    patient_id: str | None = None
    settings: dict = field(default_factory=dict)
    other_errors: dict = field(default_factory=dict)

    def passing_rates(self) -> list:
        """Passing rate of every probabilistic goal."""
        return passing_rates(self.successes, self.probabilities)

    def cumulative_passing_rates(self) -> list:
        """Probability that a probabilistic goal and all those before it are met together."""
        return cumulative_passing_rates(self.successes, self.probabilities)

    def table(self, cumulative: bool = True) -> pd.DataFrame:
        """
        Table with one row per goal: nominal value, passing rates and the value in every scenario.

        Parameters
        ----------
        cumulative : bool
            Add the cumulative passing rate. Default True.
        """
        headers = ["Mask Name", "Clinical Goal", "Nominal Value", "Nominal Success", "Passing Rate", "Probabilistic Objective"]
        headers += (["Cumulative Passing Rate"] if cumulative else []) + ["Success Array", "Value Array"]
        rates, cumulative_rates = self.passing_rates(), self.cumulative_passing_rates()
        rows = []
        for roi, goal, k, value, success in zip(self.rois, self.goals, self.columns, self.nominal_values, self.nominal_successes):
            row = {
                "Mask Name": roi,
                "Clinical Goal": goal,
                "Nominal Value": float(value) if value is not None else "N/A",
                "Nominal Success": success if success is not None else "N/A",
                "Passing Rate": rates[k] if k is not None else "N/A",
                "Probabilistic Objective": k is not None,
            }
            if cumulative and k is not None:
                row["Cumulative Passing Rate"] = cumulative_rates[k]
            row["Success Array"] = self.successes[k] if k is not None else "N/A"
            row["Value Array"] = self.values[k] if k is not None else "N/A"
            rows.append(row)
            logger.debug("Passing rate table row: " + ", ".join(f"{key}: {value}" for key, value in row.items() if key not in ("Success Array", "Value Array")))
        return pd.DataFrame(rows, columns=headers)

    def save_json(self, filepath, table: pd.DataFrame = None):
        """Write the table (by default the full one), the scenarios and the settings to a JSON file for the results viewer."""
        table = self.table() if table is None else table
        save_json(filepath, table, self.probabilities, self.shifts, self.patient_id, self.settings, self.other_errors)
