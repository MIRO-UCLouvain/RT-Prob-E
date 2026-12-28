"""Setup errors together with a density error, for protons."""

import numpy as np
from scipy.special import erf

from .base import AbstractUncertaintyModel


class SetupDensityUncertaintyModel(AbstractUncertaintyModel):
    """
    A setup model with a density error added to it.

    The density error scales the density of the whole CT with one percentage. It is drawn once per treatment, so it is the
    same for all beams and all fractions. It is Gaussian with a mean of zero and does not depend on the setup errors.

    Attributes
    ----------
    setup : AbstractUncertaintyModel
        The model of the setup errors, for example Gaussian3DUncertaintyModel. It is not changed.
    density_sigma : float (default: 1.5)
        Standard deviation of the density error in percent.
    sys_parameters, rand_parameters, n_fractions
        Those of the setup model.
    """

    def __init__(self, setup: AbstractUncertaintyModel, density_sigma: float = 1.5):
        super().__init__()
        if not density_sigma > 0:
            raise ValueError("density_sigma must be above 0 %. Without a density error, use the setup model on its own.")
        self.name = "SetupDensityUncertaintyModel"
        self.setup = setup
        self.density_sigma = float(density_sigma)
        self.sys_parameters = setup.sys_parameters
        self.rand_parameters = setup.rand_parameters
        self.n_fractions = getattr(setup, "n_fractions", None)

    @property
    def errors(self) -> set:
        """The errors of the setup model and one density error per treatment."""
        return self.setup.errors | {("density", "treatment")}

    def settings(self) -> dict:
        """Settings to store with the results. Lengths are in mm and the density error in percent."""
        settings = {**self.setup.settings(), "Density Sigma (%)": self.density_sigma}
        settings["Random (per fraction, around their mean)"] = settings.pop("Random (dose blurring)", None)  # protons are not blurred
        return settings

    def density_probability(self, a, b):
        """Probability of a density error between a and b, in percent. Both can be arrays and can be infinite."""
        scale = self.density_sigma * np.sqrt(2)
        return 0.5 * (erf(np.asarray(b, dtype=float) / scale) - erf(np.asarray(a, dtype=float) / scale))

    def pdf(self, x):
        """Probability density at the point (x, y, z, density)."""
        return self.setup.pdf(x[:3]) * np.exp(-0.5 * (x[3] / self.density_sigma) ** 2) / (self.density_sigma * np.sqrt(2 * np.pi))

    def cdf(self, x):
        """Cumulative probability at the point (x, y, z, density)."""
        return self.setup.cdf(x[:3]) * self.density_probability(-np.inf, x[3])

    def sample(self, n):
        """Draw n random errors, of shape (n, 4): x, y and z in mm and the density error in percent."""
        return np.column_stack([self.setup.sample(n), np.random.normal(0.0, self.density_sigma, n)])
