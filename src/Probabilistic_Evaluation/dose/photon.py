"""Photon dose of a scenario: the planned dose, moved by whole voxels."""

import numpy as np
from scipy import ndimage

from Probabilistic_Evaluation.logging_utils import logger

from .base import DoseModel


class PhotonShift(DoseModel):
    """
    The static dose cloud: the dose keeps its shape and moves with the setup error.

    Random errors blur the planned dose once. Every scenario then takes the dose moved by a whole number of voxels. For
    the scenarios of the enhanced grid, which lie half a voxel in between, the dose is first interpolated once at half
    a voxel.

    Attributes
    ----------
    blurred_dose : np.ndarray or None
        The planned dose blurred by the random errors, or None without random errors.
    half_shifted_dose : np.ndarray or None
        The (blurred) dose moved by half a voxel, or None when no scenario needs it.
    """

    supports = frozenset({("position", "treatment"), ("position", "fraction")})

    def __init__(self):
        self.blurred_dose = None
        self.half_shifted_dose = None
        self._dose = None
        self._spacing = None

    def prepare(self, patient, uncertainty, scenarios):
        """Blur the dose for the random errors and interpolate it at half a voxel when a scenario needs that."""
        self.check(uncertainty)
        self._spacing = np.asarray(patient.spacing, dtype=float)
        self._dose = patient.doseImage
        self.blurred_dose = self.half_shifted_dose = None
        if ("position", "fraction") in uncertainty.errors:
            self.blurred_dose = self._dose = blur_dose(patient.doseImage, uncertainty.rand_parameters, self._spacing)
        else:
            logger.debug("No random setup error parameters in the uncertainty model: scenarios are evaluated on the unblurred dose.")
        steps = self._grid_steps(scenarios.columns("x", "y", "z"))
        if not np.all(_is_whole(steps)):
            self.half_shifted_dose = shift_dose_for_enhanced_sampling(self._dose)
            logger.debug("Half-shifted dose computed for enhanced sampling.")

    def dose(self, scenario):
        """Dose of one scenario, for its shift ``x``, ``y`` and ``z`` in mm."""
        steps = self._grid_steps([scenario["x"], scenario["y"], scenario["z"]])
        if np.all(_is_whole(steps)):
            return shift_dose_image(self._dose, steps)
        if np.all(_is_whole(steps - 0.5)):
            return shift_dose_image(self.half_shifted_dose, steps - 0.5)
        raise ValueError(f"A shift of {steps * self._spacing} mm is not a whole or half number of voxels of {self._spacing} mm.")

    def _grid_steps(self, shifts):
        """Convert shifts in mm to voxels. Rounding removes the floating point noise of the division."""
        return np.round(np.asarray(shifts, dtype=float) / self._spacing, 6)


def _is_whole(steps):
    return np.isclose(steps, np.round(steps), rtol=0, atol=1e-6)


def blur_dose(doseImage, sigma, spacing):
    """
    Blur the dose with the random setup errors.

    Parameters
    ----------
    doseImage : np.ndarray
        The planned dose.
    sigma : dict
        Standard deviations 'sigma_x', 'sigma_y' and 'sigma_z' in mm.
    spacing : np.ndarray
        Voxel spacing in mm (x, y, z).

    Returns
    -------
    np.ndarray
        The blurred dose.
    """
    sigma_x, sigma_y, sigma_z = sigma["sigma_x"], sigma["sigma_y"], sigma["sigma_z"]
    print(f"Blurring dose map with sigma_x={sigma_x}, sigma_y={sigma_y}, sigma_z={sigma_z}")
    print(f"Voxel spacing: {spacing}")
    sigma_voxels = np.array([sigma_x, sigma_y, sigma_z]) / spacing
    blurred_dose = ndimage.gaussian_filter(doseImage, sigma=sigma_voxels)
    logger.debug(
        f"Dose blurred with sigma {np.array([sigma_x, sigma_y, sigma_z])} mm, i.e. {sigma_voxels} voxels; "
        f"max dose {np.max(doseImage):.3f} before and {np.max(blurred_dose):.3f} after blurring."
    )
    return blurred_dose


def shift_dose_image(doseImage, shift):
    """
    Shift the dose image by the specified amount in each dimension.

    Voxels that come from outside the dose grid take the dose of the nearest edge voxel.

    Parameters
    ----------
    doseImage : np.ndarray
        The dose image to be shifted.
    shift : tuple
        A tuple specifying the shift in each dimension (x,y,z).

    Returns
    ------- 
    shifted_dose : np.ndarray
        The shifted dose image.
    """
    logger.debug(f"Shifting dose image by {shift} voxels.")
    
    rounded_shift = (int(round(shift[0])), int(round(shift[1])), int(round(shift[2])))
    if not np.allclose(shift, rounded_shift):
        logger.debug(f"Non-integer shift {np.asarray(shift, dtype=float)} rounded to {rounded_shift} voxels: the dose is evaluated at the rounded displacement.")
    shift = rounded_shift
    if len(shift) != doseImage.ndim:
        raise ValueError("Shift dimensions must match dose image dimensions.")
    shift = [max(-(n - 1), min(n - 1, k)) for k, n in zip(shift, doseImage.shape)]  # beyond the grid only the edge dose is left
    shifted_dose = np.roll(doseImage, shift=shift, axis=(0, 1, 2))
    # np.roll brings dose back in on the opposite side: replace it with the dose of the nearest edge voxel
    for axis, k in enumerate(shift):
        if k == 0:
            continue
        wrapped, edge = [slice(None)] * 3, [slice(None)] * 3
        wrapped[axis] = slice(0, k) if k > 0 else slice(k, None)
        edge[axis] = slice(k, k + 1) if k > 0 else slice(k - 1, k)
        shifted_dose[tuple(wrapped)] = shifted_dose[tuple(edge)]
    return shifted_dose


def shift_dose_for_enhanced_sampling(doseImage):
    """Shift the dose image by half a voxel in each dimension, with linear interpolation."""
    shift_vec = [0.5, 0.5, 0.5]
    logger.debug(f"Shifting dose image for enhanced sampling by {shift_vec} voxels.")
    return ndimage.shift(doseImage, shift=shift_vec, order=1, mode="nearest")
