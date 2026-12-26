"""The scenario table: one row of named errors per scenario, with its probability."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ScenarioTable:
    """
    All scenarios of one evaluation.

    An error that is added later, such as a range error, is one more name and one more column.

    Attributes
    ----------
    names : tuple of str
        Name of every column, for example ("x", "y", "z") for the setup error in mm.
    values : np.ndarray
        The errors, of shape (number of scenarios, number of names).
    probabilities : np.ndarray
        Probability of every scenario. Their sum is the kept probability mass and can be below 1.
    settings : dict
        How the scenarios were made, to store with the results.
    """

    names: tuple
    values: np.ndarray
    probabilities: np.ndarray
    settings: dict = field(default_factory=dict)

    def __post_init__(self):
        """Check that names, values and probabilities belong together."""
        self.values = np.asarray(self.values)
        self.probabilities = np.array(self.probabilities)
        if self.values.shape != (len(self.probabilities), len(self.names)):
            raise ValueError(f"{len(self.names)} names and {len(self.probabilities)} probabilities do not fit values of shape {self.values.shape}.")

    def __len__(self):
        """Give the number of scenarios."""
        return len(self.probabilities)

    def row(self, index: int) -> dict:
        """Errors of one scenario by name."""
        return dict(zip(self.names, self.values[index]))

    def columns(self, *names) -> np.ndarray:
        """Errors of all scenarios for the given names, one column per name."""
        return self.values[:, [self.names.index(name) for name in names]]

    @property
    def nominal_index(self) -> int | None:
        """Index of the first scenario without any error, or None when there is none."""
        without_error = np.flatnonzero(np.all(np.isclose(self.values, 0), axis=1))
        return int(without_error[0]) if without_error.size else None
