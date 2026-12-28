"""What a proton dose engine must offer to fill the dose library."""

from abc import ABC, abstractmethod

import numpy as np


class ProtonDoseEngine(ABC):
    """
    Calculates the dose of the plan for one setup error and one density error.

    This is the only class to write for a new engine, such as MCsquare. The engine holds the CT and the plan itself. All
    arrays are on the grid of the patient that is evaluated, with axes (x, y, z).

    Attributes
    ----------
    beam_directions : np.ndarray
        Direction in which every beam travels, of shape (beams, 3), in the axes of the dose grid. The length does not matter.
    """

    beam_directions = None

    def prepare(self, patient):
        """
        Do what is needed once, before the first dose. Does nothing by default.

        Parameters
        ----------
        patient : PatientData
            The case after resampling. Its ``doseImage.shape`` and ``spacing`` are the grid that the doses must have.
        """

    @abstractmethod
    def dose(self, shift: np.ndarray, density: float) -> np.ndarray:
        """
        Dose of every beam in Gy, for the whole treatment and not per fraction.

        Parameters
        ----------
        shift : np.ndarray
            Setup error (x, y, z) in mm: the beams move by +shift with respect to the patient. This is the sign of
            PhotonShift. In other words, the isocentre moves by +shift, or the patient by -shift.
        density : float
            Density error in percent: the density of the whole CT is multiplied by 1 + density / 100.

        Returns
        -------
        np.ndarray
            Of shape (beams, nx, ny, nz), in the coordinates of the patient: the ROIs do not move.
        """

    @abstractmethod
    def water_depth(self) -> np.ndarray:
        """
        Water-equivalent depth of every voxel centre along every beam in mm, without errors.

        ``water_equivalent_depth`` calculates it from the relative stopping power on the grid of the patient.

        Returns
        -------
        np.ndarray
            Of shape (beams, nx, ny, nz).
        """

    def settings(self) -> dict:
        """Settings to store with the results, such as the engine version and the number of particles. A stored library is only used again when they are equal."""
        return {}
