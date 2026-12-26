"""Fast, result-preserving kernels for image registration.

These replace three slow library calls on the registration hot path:

* ``optical_flow_tvl1`` repeats scikit-image's TV-L1 arithmetic in the same order,
  but works through the volume in small slabs with reused buffers. The library
  version allocates several full volumes per iteration, which dominated its cost.
* ``median_filter_3x3x3`` finds each median with a fixed sequence of vectorized
  min/max operations, sharing the sorted rows between neighboring voxels.
* ``warp_labels`` resamples an integer mask through an affine plus displacement
  field. The displacement grid is axis-aligned, so its interpolation weights
  depend on one axis at a time and need not be recomputed for every voxel.

``tests/test_registration_kernels.py`` checks each one against the library version.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.ndimage import zoom
from skimage.transform import pyramid_reduce, warp

# Slabs of about this many voxels keep the working set in the CPU cache.
_SLAB_VOXELS = 24_000


def _slabs(shape):
    planes = max(1, _SLAB_VOXELS // max(1, shape[1] * shape[2]))
    return [(z, min(z + planes, shape[0])) for z in range(0, shape[0], planes)]


# --------------------------------------------------------------------------- median


def _batcher_pairs(n):
    """Comparator pairs of Batcher's odd-even merge sort for ``n`` wires."""

    pairs = []
    p = 1
    while p < n:
        k = p
        while k >= 1:
            for j in range(k % p, n - k, 2 * k):
                for i in range(min(k, n - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        pairs.append((i + j, i + j + k))
            k //= 2
        p *= 2
    return pairs


@lru_cache(maxsize=None)
def _merge_plan(list_length, outputs):
    """Comparators that merge three sorted lists, keeping only what ``outputs`` needs.

    By the 0-1 principle, a comparator that never swaps for any sorted 0/1 input
    never swaps for any sorted input, so it can be dropped.
    """

    wires = 3 * list_length
    cases = np.array([
        [int(i >= list_length - ones) for ones in counts for i in range(list_length)]
        for counts in product(range(list_length + 1), repeat=3)
    ])
    active = []
    for low, high in _batcher_pairs(wires):
        swaps = cases[:, low] > cases[:, high]
        if swaps.any():
            active.append((low, high))
            cases[swaps, low], cases[swaps, high] = cases[swaps, high], cases[swaps, low]
    needed = set(outputs)
    plan = []
    for low, high in reversed(active):
        if low in needed or high in needed:
            plan.append((low, high, low in needed, high in needed))
            needed |= {low, high}
    return tuple(reversed(plan))


def _run_plan(values, plan):
    for low, high, keep_low, keep_high in plan:
        a, b = values[low], values[high]
        if keep_low:
            values[low] = np.minimum(a, b)
        if keep_high:
            values[high] = np.maximum(a, b)
    return values


def median_filter_3x3x3(volume):
    """Equal to ``scipy.ndimage.median_filter(volume, 3)`` for finite 3D input."""

    padded = np.pad(volume, 1, mode="edge")
    merge_rows = _merge_plan(3, tuple(range(9)))
    merge_planes = _merge_plan(9, (13,))

    def sorted_plane(plane):
        a, b, c = plane[:, :-2], plane[:, 1:-1], plane[:, 2:]
        low, high = np.minimum(a, b), np.maximum(a, b)
        middle = np.minimum(high, c)
        row = (np.minimum(low, middle), np.maximum(low, middle), np.maximum(high, c))
        return _run_plan([
            part[start:start + volume.shape[1]] for start in range(3) for part in row
        ], merge_rows)

    result = np.empty_like(volume)
    window = [sorted_plane(padded[0]), sorted_plane(padded[1])]
    for z in range(volume.shape[0]):
        window.append(sorted_plane(padded[z + 2]))
        result[z] = _run_plan([v for plane in window for v in plane], merge_planes)[13]
        window.pop(0)
    return result


# ----------------------------------------------------------------------- TV-L1 flow


def _tvl1_data_step(flow, grad, rho_0, norm_sq, limit, f0):
    """Pointwise thresholding step, in place."""

    for start, stop in _slabs(rho_0.shape):
        s = np.s_[start:stop]
        rho = grad[0, s] * flow[0, s]
        scratch = np.empty_like(rho)
        for axis in (1, 2):
            rho += np.multiply(grad[axis, s], flow[axis, s], out=scratch)
        np.add(rho_0[s], rho, out=rho)
        clipped = np.abs(rho, out=scratch) > limit[s]
        any_clipped = clipped.any()
        signed = f0 * np.sign(rho) if any_clipped else None
        for axis in range(3):
            np.multiply(rho, grad[axis, s], out=scratch)
            scratch /= norm_sq[s]
            if any_clipped:
                np.copyto(scratch, signed * grad[axis, s], where=clipped)
            flow[axis, s] -= scratch


def _tvl1_smooth_step(flow, target, dual, dt, f1):
    """One projection step for one flow component; updates ``flow`` and ``dual``."""

    depth = flow.shape[0]
    planes = _slabs(flow.shape)[0]
    buffers = np.zeros((6, planes[1] - planes[0], *flow.shape[1:]), dtype=flow.dtype)
    for start, stop in _slabs(flow.shape):
        s = np.s_[start:stop]
        gz, gy, gx, norm, scratch, divergence = buffers[:, :stop - start]
        f = flow[s]
        # Forward differences; the last sample on each axis stays zero.
        inner = min(stop, depth - 1) - start
        np.subtract(flow[start + 1:start + 1 + inner], f[:inner], out=gz[:inner])
        gz[inner:] = 0
        np.subtract(f[:, 1:], f[:, :-1], out=gy[:, :-1])
        np.subtract(f[:, :, 1:], f[:, :, :-1], out=gx[:, :, :-1])
        np.multiply(gz, gz, out=norm)
        norm += np.multiply(gy, gy, out=scratch)
        norm += np.multiply(gx, gx, out=scratch)
        np.sqrt(norm, out=norm)
        norm *= f1
        norm += 1.0
        pz, py, px = dual[0, s], dual[1, s], dual[2, s]
        for p, g in ((pz, gz), (py, gy), (px, gx)):
            p -= np.multiply(g, dt, out=scratch)
            p /= norm
        np.add(pz, py, out=divergence)
        divergence += px
        np.negative(divergence, out=divergence)
        first = 1 if start == 0 else 0
        divergence[first:] += dual[0, start + first - 1:stop - 1]
        divergence[:, 1:] += py[:, :-1]
        divergence[:, :, 1:] += px[:, :, :-1]
        # Safe in place: the next slab only needs flow planes from ``stop`` on.
        np.add(target[s], divergence, out=f)


def _tvl1(reference, moving, flow, *, attachment, tightness, num_warp, num_iter, tol):
    grid = np.meshgrid(*[np.arange(n, dtype=reference.dtype) for n in reference.shape],
                       indexing="ij", sparse=True)
    dt = 0.5 / 3
    f0, f1 = attachment * tightness, dt / tightness
    tol = tol * reference.size
    dual = np.zeros((3, 3) + reference.shape, dtype=reference.dtype)
    previous = flow
    for _ in range(num_warp):
        flow = np.stack([median_filter_3x3x3(component) for component in flow])
        warped = warp(moving, np.stack([v + g for v, g in zip(flow, grid)]), mode="edge")
        grad = np.array(np.gradient(warped))
        norm_sq = (grad * grad).sum(0)
        norm_sq[norm_sq == 0] = 1
        rho_0 = warped - reference - (grad * flow).sum(0)
        limit = f0 * norm_sq
        for _ in range(num_iter):
            _tvl1_data_step(flow, grad, rho_0, norm_sq, limit, f0)
            target = flow.copy()
            for axis in range(3):
                for _ in range(2):
                    _tvl1_smooth_step(flow[axis], target[axis], dual[axis], dt, f1)
        change = previous - flow
        if (change * change).sum() < tol:
            break
        previous = flow
    return flow


def _resize_flow(flow, shape):
    scale = [n / o for n, o in zip(shape, flow.shape[1:])]
    factor = np.array(scale, dtype=flow.dtype)[:, None, None, None]
    return factor * zoom(flow, [1] + scale, order=0, mode="nearest", prefilter=False)


def optical_flow_tvl1(reference, moving, *, attachment, tightness, num_warp, num_iter, tol=1e-4):
    """Same result as ``skimage.registration.optical_flow_tvl1(..., prefilter=True)``.

    Accepts finite 3D ``float32`` volumes of equal shape.
    """

    if reference.shape != moving.shape or reference.ndim != 3:
        raise ValueError("Optical flow needs two 3D volumes of the same shape.")
    pyramid = [(np.asarray(reference, dtype=np.float32), np.asarray(moving, dtype=np.float32))]
    while len(pyramid) < 10 and min(pyramid[-1][0].shape) > 2 * 16:
        pyramid.append(tuple(pyramid_reduce(v, 2, channel_axis=None) for v in pyramid[-1]))
    options = dict(attachment=attachment, tightness=tightness, num_warp=num_warp,
                   num_iter=num_iter, tol=tol)
    flow = np.zeros((3,) + pyramid[-1][0].shape, dtype=np.float32)
    for level, (a, b) in enumerate(reversed(pyramid)):
        flow = _tvl1(a, b, _resize_flow(flow, a.shape) if level else flow, **options)
    return flow


# ----------------------------------------------------------------------- label warp


def _linear_axis(length, step, grid_length):
    """Grid indices and weights for linear interpolation at ``range(length)``."""

    position = np.clip(np.arange(length, dtype=float) / step, 0, grid_length - 1)
    lower = np.floor(position).astype(np.intp)
    upper_weight = position - lower
    return lower, np.minimum(lower + 1, grid_length - 1), 1.0 - upper_weight, upper_weight


def warp_labels(labels, matrix, offset, flow, flow_step, shape):
    """Nearest-neighbor resample of ``labels`` onto the A grid at unit step.

    For output voxel ``p`` this reads ``labels`` at
    ``inv(matrix) @ (p + displacement(p) - offset)``; samples outside the volume
    are zero, as in ``scipy.ndimage.map_coordinates(..., order=0)``.
    """

    inverse = np.linalg.inv(matrix)
    axes = [_linear_axis(n, step, size) for n, step, size in zip(shape, flow_step, flow.shape[1:])]
    (z_low, z_high, z_low_weight, z_high_weight), (y_low, y_high, y_low_weight, y_high_weight), x_axis = axes
    x_low, x_high, x_low_weight, x_high_weight = x_axis
    result = np.zeros(shape, dtype=labels.dtype)
    source_labels = np.ascontiguousarray(labels).reshape(-1)
    limits = np.array(labels.shape) - 1
    x_positions = np.arange(shape[2], dtype=float)
    rows_per_block = max(1, _SLAB_VOXELS // shape[2])
    for z in range(shape[0]):
        corners = [flow[:, z_low[z]] * z_low_weight[z]]
        if z_high_weight[z]:
            corners.append(flow[:, z_high[z]] * z_high_weight[z])
        for start in range(0, shape[1], rows_per_block):
            rows = slice(start, min(start + rows_per_block, shape[1]))
            y_positions = np.arange(rows.start, rows.stop, dtype=float)[:, None]
            point = []
            for axis, base in enumerate((float(z), y_positions, x_positions)):
                moved = 0.0
                for plane in corners:
                    for index, weight in ((y_low, y_low_weight), (y_high, y_high_weight)):
                        line = plane[axis][index[rows]] * weight[rows, None]
                        moved = moved + line[:, x_low] * x_low_weight
                        moved += line[:, x_high] * x_high_weight
                # map_coordinates returns float32 for a float32 flow. Without the same rounding,
                # a sample next to a half-voxel boundary can land on the neighboring voxel.
                moved = moved.astype(flow.dtype).astype(float) * flow_step[axis]
                moved += base
                moved -= offset[axis]
                point.append(moved)
            inside = True
            indices = []
            for axis in range(3):
                source = point[0] * inverse[axis, 0]
                source += point[1] * inverse[axis, 1]
                source += point[2] * inverse[axis, 2]
                inside = inside & (source >= 0) & (source <= limits[axis])
                source += 0.5
                indices.append(np.floor(source, out=source))
            position = (indices[0] * labels.shape[1] + indices[1]) * labels.shape[2] + indices[2]
            flat = np.where(inside, position, 0).astype(np.intp)
            block = source_labels[flat]
            block[~inside] = 0
            result[z, rows] = block
    return result
