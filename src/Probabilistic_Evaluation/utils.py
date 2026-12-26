import numpy as np
import subprocess
from importlib import metadata
from pathlib import Path

from skimage.draw import polygon2mask
from scipy.ndimage import shift, gaussian_filter, affine_transform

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

def _polygon_to_mask_slice(
    polygons_xy,
    contour_origin_xy,
    contour_spacing_xy,
    grid_xy,
    precision: int,
    combine_mode: str = "xor",
) -> np.ndarray:
    """Convert polygons on one z slice into a partial-volume mask."""
    gx, gy = int(grid_xy[0]), int(grid_xy[1])
    hr_shape = (gx * precision, gy * precision)
    slice_mask = np.zeros((gx, gy), dtype=np.float32)

    ox, oy = float(contour_origin_xy[0]), float(contour_origin_xy[1])
    sx, sy = float(contour_spacing_xy[0]), float(contour_spacing_xy[1])
    # (ox, oy) is the centre of the first voxel (RayStation Corner + spacing/2) and polygon2mask samples sub-pixel
    # centres at integer coordinates, so the precision x precision sub-pixels of a voxel are centred on its centre
    center_offset = 0.5 * (precision - 1)

    for poly in polygons_xy:
        rows = ((poly[:, 0] - ox) / sx) * precision + center_offset
        cols = ((poly[:, 1] - oy) / sy) * precision + center_offset
        polygon_mask = polygon2mask(hr_shape, np.column_stack((rows, cols)))

        if precision == 1:
            down = polygon_mask.astype(np.float32)
        else:
            down = polygon_mask.astype(np.float32).reshape(gx, precision, gy, precision).mean(axis=(1, 3))

        if combine_mode == "union":
            slice_mask = np.maximum(slice_mask, down)
        else:
            slice_mask = np.abs(slice_mask - down)

    return np.clip(slice_mask, 0.0, 1.0)

def _group_polygons_by_z(polygonMesh, z_tolerance: float = 1e-2) -> list:
    """
    Group the polygons of a contour into planes.

    Polygons whose z lies within ``z_tolerance`` mm of the previous one (in z order) belong to the same plane, located
    at the mean z of its polygons.

    Returns
    -------
    list of (float, list of np.ndarray)
        Planes sorted by z, each with its polygons as (N, 2) arrays of x, y coordinates in mm.
    """
    polygons = []
    for contour_data in polygonMesh:
        coords = np.asarray(contour_data, dtype=float)
        if coords.size < 9 or coords.size % 3 != 0:
            continue
        triplets = coords.reshape(-1, 3)
        polygons.append((float(np.median(triplets[:, 2])), triplets[:, :2]))
    polygons.sort(key=lambda polygon: polygon[0])

    planes = []
    for z, xy in polygons:
        if planes and z - planes[-1][0][-1] <= z_tolerance:
            planes[-1][0].append(z)
            planes[-1][1].append(xy)
        else:
            planes.append(([z], [xy]))
    return [(float(np.mean(zs)), polys) for zs, polys in planes]

def _split_planes_at_gaps(plane_z, max_ratio: float = 1.5) -> list:
    """
    Split the contour planes of an ROI into separate parts.

    A distance between two consecutive planes is a gap when it is more than ``max_ratio`` times the usual (median)
    distance of the original contour and also more than ``max_ratio`` times both neighbouring distances: the ROI is not
    filled in there. The second condition keeps an ROI whole where the slice distance changes, for example from 3 to 5 mm.

    Parameters
    ----------
    plane_z : np.ndarray
        Sorted coordinates in mm of the contour planes, as drawn (before any resampling).
    max_ratio : float (default=1.5)
        Largest distance, relative to the usual and to the neighbouring distances, that still belongs to one part.

    Returns
    -------
    list of (np.ndarray, float, float)
        Per part its plane coordinates and the extent in mm below its first and above its last plane, which is half the
        distance to the neighbouring plane of that part (half the usual distance for a part of one plane).
    """
    distances = np.diff(plane_z)
    usual = float(np.percentile(distances, 50, method="lower"))
    padded = np.pad(distances, 1)  # the first and last distance have one neighbour
    neighbours = np.maximum(padded[:-2], padded[2:])
    gaps = distances > max_ratio * np.maximum(usual, neighbours)
    parts = []
    for part in np.split(plane_z, np.flatnonzero(gaps) + 1):
        inner = np.diff(part) if len(part) > 1 else np.array([usual])
        parts.append((part, 0.5 * float(inner[0]), 0.5 * float(inner[-1])))
    return parts

def _plane_weights(voxel_z, voxel_size, plane_z, cap_below, cap_above) -> np.ndarray:
    """
    Weight of every contour plane in the average of the ROI cross-section over the z extent of each voxel.

    Between two consecutive planes the cross-section is interpolated linearly. Below the first and above the last plane
    it is kept unchanged over ``cap_below`` and ``cap_above`` mm, so that planes a distance d apart hold the volume
    sum(plane area) * d, whatever the voxel size.

    Parameters
    ----------
    voxel_z : np.ndarray
        Coordinates in mm of the voxel centres along z.
    voxel_size : float
        Voxel size in mm along z.
    plane_z : np.ndarray
        Sorted coordinates in mm of the contour planes.
    cap_below, cap_above : float
        Extent in mm of the cross-section below the first and above the last plane.

    Returns
    -------
    np.ndarray
        Weights of shape (len(voxel_z), len(plane_z)).
    """
    low, high = voxel_z - voxel_size / 2.0, voxel_z + voxel_size / 2.0
    weights = np.zeros((len(voxel_z), len(plane_z)))
    weights[:, 0] += np.clip(np.minimum(high, plane_z[0]) - np.maximum(low, plane_z[0] - cap_below), 0.0, None)
    weights[:, -1] += np.clip(np.minimum(high, plane_z[-1] + cap_above) - np.maximum(low, plane_z[-1]), 0.0, None)
    for i in range(len(plane_z) - 1):
        z0, z1 = plane_z[i], plane_z[i + 1]
        a, b = np.clip(low, z0, z1), np.clip(high, z0, z1)
        # integral over [a, b] of the linear weight (z - z0) / (z1 - z0) of the upper plane
        upper = ((b - z0) ** 2 - (a - z0) ** 2) / (2.0 * (z1 - z0))
        weights[:, i] += (b - a) - upper
        weights[:, i + 1] += upper
    return weights / voxel_size

def get_partial_volume_mask(
    contour,
    origin,
    gridSize,
    spacing,
    precision=16,
    binarization_threshold=None,
):
    """
    Convert the ROI contour to a partial-volume mask image.

    Every contour plane is rasterized in-plane with supersampling. An ROI with separate parts along z is split where the
    distance between two planes is more than 1.5 times the usual distance of the contour; every part is handled on its
    own and the gap stays empty. Along z, the cross-section is interpolated linearly between consecutive planes and kept unchanged over half the distance to the neighbouring plane beyond the first and
    last planes, and every voxel receives the average over its z extent. The mask therefore holds the volume
    sum(plane area * plane distance) at the position of the contours, whatever the voxel size.

    Parameters
    ---------
    origin: array
        Coordinates in mm of the centre of the first voxel of the output mask image (DICOM-like origin,
        i.e. RayStation Corner + spacing/2), as returned by resampling_grid for the dose grid.
    gridSize: array
        Grid size of the output mask image.
    spacing: array
        Voxel spacing of the output mask image.
    precision: int (optional)
        Supersampling factor used during rasterization. Higher values improve
        partial-volume accuracy but increase computation time.
    binarization_threshold: float (optional)
        If provided, convert the partial-volume mask to a binary mask using
        this threshold in [0.0, 1.0].

    Returns
    -------
    mask: ROIMask
        Partial-volume ROI mask (or binary mask when
        ``binarization_threshold`` is provided).
    """

    if contour is None or not hasattr(contour, "polygonMesh"):
        raise ValueError("contour must provide a polygonMesh attribute.")

    if spacing is None:
        spacing = (1.0, 1.0, 1.0)

    if precision is None or int(precision) <= 0:
        raise ValueError("precision must be a positive integer.")
    precision = int(precision)

    spacing = np.asarray(spacing, dtype=float)
    origin = np.asarray(origin, dtype=float)
    gridSize = np.asarray(gridSize, dtype=int)

    if spacing.shape[0] != 3 or origin.shape[0] != 3 or gridSize.shape[0] != 3:
        raise ValueError("origin, spacing and gridSize must be 3D.")
    if np.any(spacing <= 0):
        raise ValueError("spacing values must be strictly positive.")
    if np.any(gridSize <= 0):
        raise ValueError("gridSize values must be strictly positive.")

    planes = _group_polygons_by_z(contour.polygonMesh)
    roi_name = getattr(contour, "name", None)
    n_rings = sum(len(polygons) for _, polygons in planes)
    if n_rings < len(contour.polygonMesh):
        logger.debug(f"ROI {roi_name}: {len(contour.polygonMesh) - n_rings} of {len(contour.polygonMesh)} contour rings skipped (fewer than 3 points or malformed coordinates).")
    if not planes:
        logger.debug(f"ROI {roi_name}: no valid contour plane, empty mask returned.")
        return np.zeros(tuple(gridSize.tolist()), dtype=np.float32)
    plane_z = np.array([z for z, _ in planes])
    xy = np.concatenate([polygon for _, polygons in planes for polygon in polygons])

    # every plane covers half the distance to its neighbours; a lone plane covers one voxel
    if len(planes) > 1:
        parts = _split_planes_at_gaps(plane_z)
    else:
        parts = [(plane_z, 0.5 * float(spacing[2]), 0.5 * float(spacing[2]))]
    if len(parts) > 1:
        logger.info(f"ROI {roi_name}: split into {len(parts)} separate parts along z: " + ", ".join(f"{part[0]:.2f} to {part[-1]:.2f} mm" for part, _, _ in parts))

    contour_min = np.array([xy[:, 0].min(), xy[:, 1].min(), plane_z[0] - parts[0][1]], dtype=float)
    contour_max = np.array([xy[:, 0].max(), xy[:, 1].max(), plane_z[-1] + parts[-1][2]], dtype=float)

    box_start_idx = np.floor((contour_min - origin) / spacing - 0.5).astype(int)
    box_end_idx = np.ceil((contour_max - origin) / spacing + 0.5).astype(int)

    box_start_idx = np.maximum(box_start_idx, 0)
    box_end_idx = np.minimum(box_end_idx, gridSize - 1)
    if np.any(box_end_idx < box_start_idx):
        logger.debug(f"ROI {roi_name}: the contour lies outside the mask grid, empty mask returned.")
        return np.zeros(tuple(gridSize.tolist()), dtype=np.float32)
    if np.any(contour_min < origin - spacing / 2.0 - 1e-6) or np.any(contour_max > origin + (gridSize - 0.5) * spacing + 1e-6):
        logger.debug(f"ROI {roi_name}: the contour extends beyond the mask grid, the mask is cropped to the grid.")

    box_grid_size = (box_end_idx - box_start_idx + 1).astype(int)
    box_origin = origin + box_start_idx.astype(float) * spacing

    gx, gy, gz = int(box_grid_size[0]), int(box_grid_size[1]), int(box_grid_size[2])
    local_mask3D = np.zeros((gx, gy, gz), dtype=np.float32)

    max_high_res_side = 512
    if max(gx, gy) >= 256:
        adaptive_precision = 1
    else:
        adaptive_precision = max(
            1,
            min(
                int(precision),
                int(max_high_res_side / max(gx, gy)) if max(gx, gy) > 0 else int(precision),
            ),
        )
    logger.debug(
        f"ROI {roi_name}: rasterizing {len(planes)} contour planes (z {plane_z[0]:.2f} to {plane_z[-1]:.2f}) in a {gx}x{gy}x{gz} voxel box "
        f"starting at voxel {box_start_idx.tolist()}, supersampling precision {adaptive_precision} (requested {precision})."
    )

    # every voxel holds the z-average of the cross-section over its extent: a weighted sum of the nearby rasterized planes
    voxel_z = box_origin[2] + np.arange(gz) * spacing[2]
    weights = np.hstack([_plane_weights(voxel_z, float(spacing[2]), part, below, above) for part, below, above in parts])
    plane_masks = {}
    for k in range(gz):
        for i in np.flatnonzero(weights[k] > 0):
            if i not in plane_masks:
                plane_masks[i] = _polygon_to_mask_slice(
                    polygons_xy=planes[i][1],
                    contour_origin_xy=box_origin[:2],
                    contour_spacing_xy=spacing[:2],
                    grid_xy=(gx, gy),
                    precision=adaptive_precision,
                    combine_mode="xor",
                )
            local_mask3D[:, :, k] += np.float32(weights[k, i]) * plane_masks[i]

    if binarization_threshold is not None:
        if not (0.0 <= float(binarization_threshold) <= 1.0):
            raise ValueError("binarization_threshold must be in the range [0.0, 1.0].")
        local_mask3D = (local_mask3D >= float(binarization_threshold)).astype(bool)


    # Insert local aligned box directly into requested grid.
    full_mask = np.zeros(tuple(gridSize.tolist()), dtype=np.float32)
    x0, y0, z0 = int(box_start_idx[0]), int(box_start_idx[1]), int(box_start_idx[2])
    x1, y1, z1 = x0 + gx, y0 + gy, z0 + gz
    full_mask[x0:x1, y0:y1, z0:z1] = local_mask3D

    return np.clip(full_mask.astype(np.float32), 0.0, 1.0)
