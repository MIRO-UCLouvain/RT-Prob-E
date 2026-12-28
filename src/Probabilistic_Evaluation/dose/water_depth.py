"""Water-equivalent depth along a beam, and how far a density error moves the dose."""

import numpy as np
from scipy.ndimage import map_coordinates


def water_equivalent_depth(stopping_power: np.ndarray, spacing: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """
    Water-equivalent depth of every voxel centre for a parallel beam.

    The volume is sheared so that the beam runs along one grid axis, summed along that axis and sheared back. Outside the
    grid there is assumed to be nothing that slows the beam down.

    Parameters
    ----------
    stopping_power : np.ndarray
        Stopping power relative to water, on the grid (x, y, z).
    spacing : np.ndarray
        Voxel spacing in mm.
    direction : np.ndarray
        Direction in which the beam travels.

    Returns
    -------
    np.ndarray
        The depth in mm water.
    """
    spacing = np.asarray(spacing, dtype=float)
    direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
    main = int(np.argmax(np.abs(direction / spacing)))  # the grid axis along which the beam crosses the most voxels
    others = [axis for axis in range(3) if axis != main]
    volume = np.moveaxis(np.asarray(stopping_power, dtype=np.float32), main, 0)
    if direction[main] < 0:
        volume = volume[::-1]
    slope = direction[others] / spacing[others] * spacing[main] / abs(direction[main])  # voxels sideways per slice

    n, *size = volume.shape
    drift = np.arange(n)[:, None] * slope  # per slice, for the two other axes
    first = np.floor(np.minimum(0, -drift[-1])).astype(int)
    last = np.array(size) - 1 + np.ceil(np.maximum(0, -drift[-1])).astype(int)
    rays = [np.arange(a, b + 1) for a, b in zip(first, last)]
    length = spacing[main] / abs(direction[main])  # mm along the beam per slice

    crossed = np.zeros([len(rays[0]), len(rays[1])])  # water from the start of the beam to the current slice
    depth = np.empty(volume.shape, dtype=np.float32)
    for i in range(n):
        points = np.meshgrid(rays[0] + drift[i, 0], rays[1] + drift[i, 1], indexing="ij")
        slab = map_coordinates(volume[i], points, order=1, mode="constant", cval=0.0) * length
        back = np.meshgrid(np.arange(size[0]) - drift[i, 0] - first[0], np.arange(size[1]) - drift[i, 1] - first[1], indexing="ij")
        depth[i] = map_coordinates(crossed + slab / 2, back, order=1, mode="nearest")
        crossed += slab
    if direction[main] < 0:
        depth = depth[::-1]
    return np.moveaxis(depth, 0, main)


def distance_to_scaled_depth(depth: np.ndarray, spacing: np.ndarray, direction: np.ndarray, scale: float, indices: tuple, reach: float = 30.0) -> np.ndarray:
    """
    Distance along the beam from a voxel to the point where the water-equivalent depth is ``scale`` times as large.

    When the density goes up by 1%, a voxel receives the dose that belongs to a 1% larger depth. This gives the place where
    that dose can be read.

    Parameters
    ----------
    depth : np.ndarray
        Water-equivalent depth of the whole grid in mm.
    spacing : np.ndarray
        Voxel spacing in mm.
    direction : np.ndarray
        Direction in which the beam travels.
    scale : float
        Ratio of the two densities.
    indices : tuple of np.ndarray
        Voxel indices along x, y and z of the box in which the distance is needed.
    reach : float
        Largest distance in mm that is looked at. Farther points, for example behind the patient, get this distance.

    Returns
    -------
    np.ndarray
        Distance in mm, positive along the beam. Zero where the beam has not entered the patient yet.
    """
    step = np.asarray(direction, dtype=float) / np.linalg.norm(direction) / np.asarray(spacing, dtype=float)  # voxels per mm
    grid = np.meshgrid(*[np.asarray(index, dtype=np.float32) for index in indices], indexing="ij", copy=False)

    def depth_at(distance):
        return map_coordinates(depth, [g + distance * s for g, s in zip(grid, step)], order=1, mode="nearest")

    start = depth_at(0.0)
    target = start * scale
    sign = 1.0 if scale > 1 else -1.0
    near, far = np.zeros_like(start), np.full_like(start, reach)
    depth_near, depth_far = start, depth_at(sign * reach)
    for _ in range(6):  # the depth never goes down along the beam, so halving the interval always works
        middle = (near + far) / 2
        depth_middle = depth_at(sign * middle)
        passed = sign * (depth_middle - target) >= 0
        far, depth_far = np.where(passed, middle, far), np.where(passed, depth_middle, depth_far)
        near, depth_near = np.where(passed, near, middle), np.where(passed, depth_near, depth_middle)
    difference = depth_far - depth_near
    part = np.divide(target - depth_near, difference, out=np.ones_like(start), where=np.abs(difference) > 1e-6)
    distance = sign * (near + np.clip(part, 0, 1) * (far - near))
    return np.where(start > 0, distance, 0.0).astype(np.float32)
