import numpy as np
import subprocess
from importlib import metadata
from pathlib import Path

from scipy.ndimage import shift

from Probabilistic_Evaluation.case.grid import resample_image, resample_mask, resampling_grid
from Probabilistic_Evaluation.case.roi_mask import get_partial_volume_mask
from Probabilistic_Evaluation.logging_utils import logger
from Probabilistic_Evaluation.timing import Timer, timed

def code_version() -> dict:
    """
    Version of this package, to store with the results.

    Returns
    -------
    dict
        "Package": the installed version. "Git": the commit, ending in "-dirty" when there are uncommitted
        changes. Each is None when it is not known, for example without git.
    """
    try:
        package = metadata.version("Prob-E")
    except metadata.PackageNotFoundError:
        package = None

    def git(*arguments):
        command = ["git", "--no-optional-locks", "-C", str(Path(__file__).parent), *arguments]
        return subprocess.run(command, capture_output=True, text=True, timeout=10, check=True).stdout.strip()

    try:
        git("ls-files", "--error-unmatch", Path(__file__).name)  # fails when installed inside another repository
        commit = git("describe", "--always", "--dirty")
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"Package": package, "Git": commit}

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
        shift_vec = [0.5, 0.5, 0.5]  # Shift by half a voxel in each dimension
        logger.debug(f"Shifting dose image for enhanced sampling by {shift_vec} voxels.")
        half_shifted_dose = shift(doseImage, shift=shift_vec, order=1, mode='nearest' )  
        return half_shifted_dose


def linearInterpolator(x: float, x_array: np.ndarray, y_array: np.ndarray) -> float:
    """
    Linear interpolation helper.

    Parameters
    ----------
    x : float
        Target x value.
    x_array : np.ndarray
        Monotonic array of x values.
    y_array : np.ndarray
        Array of y values corresponding to x_array.

    Returns
    -------
    float
        Interpolated y value at x.
    """
    if x <= x_array[0]:
        return y_array[0]
    if x >= x_array[-1]:
        return y_array[-1]

    idx = np.searchsorted(x_array, x) - 1

    x0, x1 = x_array[idx], x_array[idx + 1]
    y0, y1 = y_array[idx], y_array[idx + 1]

    if x1 == x0:
        return y0

    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
