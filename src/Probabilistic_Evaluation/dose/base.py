"""What every dose model offers. A new dose engine is a new class of this type."""

from abc import ABC, abstractmethod

import numpy as np


class DoseModel(ABC):
    """
    Gives the dose of every scenario.

    Attributes
    ----------
    supports : frozenset
        The errors this model can handle, as pairs of what the error changes and how often it is drawn, for example
        ("position", "treatment") for a systematic and ("position", "fraction") for a random setup error.
    planned_dose_without_errors : bool
        True when a scenario without any error gives exactly the planned dose, so that its values are the nominal values.
    """

    supports = frozenset()
    planned_dose_without_errors = True

    def settings(self) -> dict:
        """Settings of this model to store with the results. Nothing by default."""
        return {}

    def check(self, uncertainty):
        """Stop with a ValueError when the uncertainty model holds an error that this dose model would ignore."""
        missing = sorted(set(uncertainty.errors) - self.supports)
        if missing:
            raise ValueError(f"{type(self).__name__} cannot handle: " + ", ".join(f"{what} per {when}" for what, when in missing))

    @abstractmethod
    def prepare(self, patient, uncertainty, scenarios):
        """
        Do the work that is needed once, before the first scenario.

        Parameters
        ----------
        patient : PatientData
            The case, with the planned dose in Gy and its spacing in mm.
        uncertainty : AbstractUncertaintyModel
            The uncertainty model.
        scenarios : ScenarioTable
            All scenarios that will be asked for.
        """

    @abstractmethod
    def dose(self, scenario) -> np.ndarray:
        """
        Dose of one scenario in Gy, on the grid of the patient. It is called from several threads at once.

        Parameters
        ----------
        scenario : dict
            The errors of the scenario by name, for example ``{"x": 1.0, "y": 0.0, "z": -2.0}`` in mm.
        """
