"""What every uncertainty model offers."""

from abc import ABC, abstractmethod


class AbstractUncertaintyModel(ABC):
    """
    Abstract base class for uncertainty models.

    Attributes
    ----------
    name : str
        The name of the uncertainty model.
    sys_parameters : dict
        A dictionary to hold systematic setup error parameters.
    rand_parameters : dict
        A dictionary to hold random setup error parameters.
    """

    def __init__(self):
        super().__init__()
        self.name: str = "AbstractUncertaintyModel"
        self.sys_parameters: dict = {}
        self.rand_parameters: dict = {}

    @property
    def errors(self) -> set:
        """
        What the errors of this model change and how often they are drawn, as pairs such as ("position", "treatment").

        A dose model compares them with what it can handle, so that an error is never ignored silently.
        """
        errors = {("position", "treatment")}
        if self.rand_parameters is not None:
            errors.add(("position", "fraction"))
        return errors

    def settings(self) -> dict:
        """Settings of this model to store with the results. Lengths are in mm."""
        manual_input = getattr(self, "manual_input", None)
        return {
            "Name": self.name,
            "Margin": getattr(self, "marginSize", None) if manual_input is None else None,  # not used with manual input
            "Manual Input": manual_input,
            "Number Of Fractions": getattr(self, "n_fractions", None),
            "Systematic (scenarios)": self.sys_parameters,
            "Random (dose blurring)": self.rand_parameters,
        }

    @abstractmethod
    def pdf(self, x):
        """
        Compute the probability density function at point x.

        Parameters
        ----------
        x : float or array-like
            The point at which to evaluate the PDF.

        Returns
        -------
        float
            The value of the PDF at point x.

        """
        pass

    @abstractmethod
    def cdf(self, x):
        """
        Compute the cumulative distribution function at point x.

        Parameters
        ----------
        x : float
            The point at which to evaluate the CDF.

        Returns
        -------
        float
            The value of the CDF at point x.

        """
        pass

    @abstractmethod
    def sample(self, n):
        """
        Generate n random samples from the uncertainty model.

        Parameters
        ----------
        n : int
            The number of samples to generate.

        Returns
        -------
        list
            A list of n random samples.

        """
        pass
