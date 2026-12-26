"""Resample a dose or a mask from one voxel grid to another."""

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

from Probabilistic_Evaluation.logging_utils import logger


def resample_image(imageArray, spacing, origin, newSpacing, newGridSize, newOrigin, antialias=True):
    """
    Resample a 3D image (x, y, z) onto a new grid.

    Every target voxel centre is mapped to its fractional index in the current
    grid and the image is interpolated there (trilinear). Both ``origin`` and
    ``newOrigin`` are the coordinates of the centre of the first voxel (DICOM
    ImagePositionPatient convention), so target centres lie at
    ``newOrigin + i * newSpacing`` and current centres at ``origin + j * spacing``.
    Target voxels that fall outside the current grid take the value of the
    nearest edge voxel. The grids are axis aligned, so the mapping is a scale
    and an offset per axis, applied with ``affine_transform`` without building
    the coordinates of every target voxel. When the target grid equals the
    current grid, ``imageArray`` itself is returned.

    Along axes where the target spacing is coarser than the current one, point
    sampling would alias the gradients. With ``antialias`` the image is first
    low-pass filtered along those axes with a Gaussian of standard deviation
    ``(ratio - 1) / 2`` current voxels, where ``ratio`` is the downsampling
    factor (the same rule scikit-image uses). Axes that are upsampled or
    unchanged are not filtered.

    Parameters
    ----------
    imageArray : np.ndarray
        3D image with axis order (x, y, z).
    spacing : array-like
        Current voxel spacing in mm (x, y, z).
    origin : array-like
        Current coordinates in mm of the centre of the first voxel (x, y, z).
    newSpacing : array-like
        Target voxel spacing in mm (x, y, z).
    newGridSize : array-like
        Target number of voxels (x, y, z).
    newOrigin : array-like
        Target coordinates in mm of the centre of the first voxel (x, y, z).
    antialias : bool, optional
        Low-pass filter before downsampling. Default True.

    Returns
    -------
    np.ndarray
        Resampled image of shape ``newGridSize`` and the same dtype as ``imageArray``
        (``imageArray`` itself, not a copy, when the grid is unchanged).
    """
    spacing = np.asarray(spacing, dtype=float)
    origin = np.asarray(origin, dtype=float)
    newSpacing = np.asarray(newSpacing, dtype=float)
    newGridSize = np.asarray(newGridSize, dtype=int)
    newOrigin = np.asarray(newOrigin, dtype=float)

    # same grid up to floating point noise (e.g. from resampling_grid): nothing to interpolate
    if (np.array_equal(newGridSize, imageArray.shape) and np.allclose(newSpacing, spacing, rtol=0, atol=1e-9)
            and np.allclose(newOrigin, origin, rtol=0, atol=1e-6)):
        logger.debug("The target grid equals the current grid: image returned without resampling.")
        return imageArray

    image = imageArray
    ratio = newSpacing / spacing
    if antialias and np.any(ratio > 1):
        sigma = np.where(ratio > 1, (ratio - 1) / 2, 0.0)
        logger.debug(f"Downsampling by a factor {ratio}: anti-aliasing Gaussian filter with sigma {sigma} voxels applied before interpolation.")
        image = gaussian_filter(image, sigma=sigma, mode="nearest")

    # target index i along an axis maps to the fractional index ratio * i + (newOrigin - origin) / spacing
    return affine_transform(
        image, ratio, offset=(newOrigin - origin) / spacing, output_shape=tuple(newGridSize.tolist()),
        order=1, mode="nearest", output=imageArray.dtype,
    )


def resample_mask(mask, spacing, newSpacing, newGridSize):
    """
    Resample a (partial volume) mask onto a grid with the same corner, by the overlap of the old and new voxels.

    Unlike interpolation this keeps the volume of the structure and does not smear its edges.

    Parameters
    ----------
    mask : np.ndarray
        3D mask with values between 0 and 1, axis order (x, y, z).
    spacing : array-like
        Current voxel spacing in mm (x, y, z).
    newSpacing : array-like
        Target voxel spacing in mm (x, y, z).
    newGridSize : array-like
        Target number of voxels (x, y, z), as returned by resampling_grid.

    Returns
    -------
    np.ndarray
        Resampled mask (float32) of shape ``newGridSize``.
    """
    result = np.asarray(mask, dtype=np.float32)
    for axis in range(3):
        old_edges = np.arange(mask.shape[axis] + 1) * float(spacing[axis])
        new_edges = np.arange(newGridSize[axis] + 1) * float(newSpacing[axis])
        overlap = np.minimum(new_edges[1:, None], old_edges[None, 1:]) - np.maximum(new_edges[:-1, None], old_edges[None, :-1])
        overlap[overlap < 1e-6] = 0.0  # no overlap, or only floating point noise
        fraction = (overlap / float(newSpacing[axis])).astype(np.float32)
        result = np.moveaxis(np.tensordot(fraction, result, axes=(1, axis)), 0, axis)
    return result


def resampling_grid(gridSize, spacing, origin, newSpacing):
    """
    Target grid for resampling an image onto a new voxel spacing while keeping its physical extent.

    ``origin`` is the coordinate of the centre of the first voxel (DICOM ImagePositionPatient
    convention). The physical extent of the current grid runs from the outer edge of its first voxel
    to the outer edge of its last voxel, i.e. ``gridSize * spacing`` per axis. The returned grid starts
    at that same outer edge, so its first voxel centre lies at ``origin - spacing/2 + newSpacing/2``,
    and it holds ``ceil(gridSize * spacing / newSpacing)`` voxels per axis, so that it covers at least
    the same extent. For ``newSpacing == spacing`` the grid is returned unchanged.

    Use it for every resampling so that dose and masks derived from the same source grid share one
    origin (e.g. a RayStation dose grid resampled to 1 mm and ROI masks requested with the RayStation
    grid corner and 1 mm voxels).

    Parameters
    ----------
    gridSize : array-like
        Current number of voxels (x, y, z).
    spacing : array-like
        Current voxel spacing in mm (x, y, z).
    origin : array-like
        Current coordinates in mm of the centre of the first voxel (x, y, z).
    newSpacing : array-like
        Target voxel spacing in mm (x, y, z).

    Returns
    -------
    newGridSize : np.ndarray of int
        Target number of voxels (x, y, z).
    newOrigin : np.ndarray of float
        Target coordinates in mm of the centre of the first voxel (x, y, z).
    """
    gridSize = np.asarray(gridSize, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    origin = np.asarray(origin, dtype=float)
    newSpacing = np.asarray(newSpacing, dtype=float)
    if np.any(spacing <= 0) or np.any(newSpacing <= 0):
        raise ValueError("spacing and newSpacing must be strictly positive.")

    extent = gridSize * spacing
    # round before ceil so that exact ratios affected by floating point noise do not gain a voxel
    newGridSize = np.ceil(np.round(extent / newSpacing, 6)).astype(int)
    newOrigin = origin - spacing / 2.0 + newSpacing / 2.0
    return newGridSize, newOrigin
