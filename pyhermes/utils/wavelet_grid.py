"""Wavelet scaling-function grids, particle projection, and spectra."""

import math

import numpy as np
import pywt
from numba import get_num_threads, njit, prange, set_num_threads


def sample_scaling_function(wavelet_name="db2", level=10):
    """Return sampled scaling-function values for a PyWavelets wavelet."""
    wavelet = pywt.Wavelet(wavelet_name)
    phi_values, _, _ = wavelet.wavefun(level=level)
    return phi_values[:-1]


@njit
def _project_scaling_grid_impl(
        positions,
        weights,
        phi_array,
        output_x,
        base_x,
        x_padding,
        phi_resolution,
        grid_power,
        box_size):
    grid_size = 1 << grid_power
    phi_support = phi_array.shape[0] // phi_resolution
    scale_factor = grid_size / box_size
    phi_offsets = np.arange(phi_support, dtype=np.int32) * phi_resolution
    scaled_pos = positions[:, :3] * scale_factor
    coarse_pos = np.floor(scaled_pos).astype(np.int32)
    frac_index = ((scaled_pos - coarse_pos) * phi_resolution).astype(np.int32)
    particle_count = positions.shape[0]
    scaling_grid = np.zeros((output_x, grid_size, grid_size), dtype=np.float64)
    weights = weights.astype(np.float64)
    for particle_idx in range(particle_count):
        weight = weights[particle_idx]
        x_cell = coarse_pos[particle_idx, 0]
        y_cell = coarse_pos[particle_idx, 1]
        z_cell = coarse_pos[particle_idx, 2]
        x_frac = frac_index[particle_idx, 0]
        y_frac = frac_index[particle_idx, 1]
        z_frac = frac_index[particle_idx, 2]
        for x_stencil in range(phi_support):
            phi_x = weight * phi_array[x_frac + phi_offsets[x_stencil]]
            local_x = (x_cell - x_stencil) - base_x + x_padding
            for y_stencil in range(phi_support):
                phi_xy = phi_x * phi_array[y_frac + phi_offsets[y_stencil]]
                for z_stencil in range(phi_support):
                    scaling_grid[local_x, y_cell - y_stencil, z_cell - z_stencil] += (
                        phi_xy * phi_array[z_frac + phi_offsets[z_stencil]]
                    )
    return scaling_grid


@njit
def project_scaling_grid_numba(
        positions,
        weights,
        phi_array,
        phi_resolution=1024,
        J=8,
        box_size=1000.0):
    """Project weighted particles onto the full 3D scaling-function grid."""
    grid_size = 1 << J
    return _project_scaling_grid_impl(
        positions, weights, phi_array, grid_size, 0, 0, phi_resolution, J, box_size
    )


@njit
def project_scaling_slab_numba(
        slab_index,
        positions,
        weights,
        phi_array,
        core_width,
        phi_resolution=1024,
        J=8,
        box_size=1000.0):
    """Project weighted particles onto one x-slab plus scaling-function padding."""
    phi_support = phi_array.shape[0] // phi_resolution
    pad_width = phi_support - 1
    slab_width = core_width + 2 * pad_width
    base_x = slab_index * core_width
    return _project_scaling_grid_impl(
        positions, weights, phi_array, slab_width, base_x, pad_width,
        phi_resolution, J, box_size
    )


@njit(cache=True)
def _tile_rows(local_x, width, support, tile):
    """Stable counting sort by destination tile, including the periodic seam."""
    # Each x stencil runs backwards. It touches at most two tiles because
    # tile >= support and the periodic grid is divisible by tile. Padded MPI
    # slabs have no wrap, so their final tile can be shorter.
    count = (width + tile - 1) // tile
    offsets = np.zeros(count + 1, np.int64)
    for x in local_x:
        first = x // tile
        last = ((x - support + 1) % width) // tile
        offsets[first + 1] += 1
        if last != first:
            offsets[last + 1] += 1
    offsets = np.cumsum(offsets)
    cursor = offsets[:-1].copy()
    rows = np.empty(offsets[-1], np.int64)
    for row, x in enumerate(local_x):
        first = x // tile
        last = ((x - support + 1) % width) // tile
        rows[cursor[first]] = row
        cursor[first] += 1
        if last != first:
            rows[cursor[last]] = row
            cursor[last] += 1
    return offsets, rows


@njit(parallel=True, cache=True)
def _project_tiles(positions, weights, phi, resolution, size, scale, width, shift, tile):
    support = len(phi) // resolution
    cell = np.empty((len(positions), 3), np.int32)
    frac = np.empty_like(cell)
    for row in prange(len(positions)):
        for axis in range(3):
            u = positions[row, axis] * scale
            i = math.floor(u)
            cell[row, axis] = i
            frac[row, axis] = int((u - i) * resolution)
        cell[row, 0] += shift

    offsets, rows = _tile_rows(cell[:, 0], width, support, tile)
    grid = np.zeros((width, size, size), np.float64)
    # One writer per tile, no reduction. Within each cell the sum is in
    # catalogue order even for signed marks and coincident particles.
    for block in prange(len(offsets) - 1):
        lo = np.int64(block) * tile
        for idx in range(offsets[block], offsets[block + 1]):
            row = rows[idx]
            x0, y0, z0 = cell[row]
            fx, fy, fz = frac[row]
            for i in range(support):
                x = x0 - i
                if x < 0:
                    x += width
                if lo <= x < lo + tile:
                    wx = weights[row] * phi[i * resolution + fx]
                    for j in range(support):
                        wxy = wx * phi[j * resolution + fy]
                        for k in range(support):
                            grid[x, y0 - j, z0 - k] += wxy * phi[k * resolution + fz]
    return grid


def project_scaling_grid(positions, weights, phi_array, phi_resolution, J, box_size,
                         threads, *, slab_index=None, core_width=None):
    """Dispatch a full periodic grid or one padded MPI slab to its painter."""
    size = 1 << J
    support = len(phi_array) // phi_resolution
    tile = 1 << (support - 1).bit_length()
    if threads == 1 or tile >= size:
        if slab_index is None:
            return project_scaling_grid_numba(
                positions, weights, phi_array, phi_resolution, J, box_size)
        return project_scaling_slab_numba(
            slab_index, positions, weights, phi_array, core_width, phi_resolution, J, box_size)

    width, shift = size, 0
    if slab_index is not None:
        pad = support - 1
        width, shift = core_width + 2 * pad, pad - slab_index * core_width
    previous = get_num_threads()
    try:
        set_num_threads(threads)
        return _project_tiles(positions, weights, phi_array, phi_resolution, size,
                              size / box_size, width, shift, tile)
    finally:
        set_num_threads(previous)


def fourier_power_spectrum(values, k_min, k_max, k_count, phi_resolution):
    """Return the squared magnitude of the sampled 1D Fourier spectrum."""
    spectrum = fourier_spectrum_vectorized(values, k_min, k_max, k_count, phi_resolution)
    power = np.zeros(k_count + 1, dtype=np.double)
    for k_index in range(k_count + 1):
        power[k_index] = spectrum[2 * k_index] ** 2 + spectrum[2 * k_index + 1] ** 2
    return power


def fourier_spectrum_vectorized(values, k_min, k_max, k_count, phi_resolution):
    """Compute interleaved real/imaginary Fourier samples of a 1D vector."""
    sample_count = values.shape[0]
    x_min = 0
    x_max = values.shape[0] / phi_resolution
    dx = (x_max - x_min) / sample_count
    dk = (k_max - k_min) / k_count
    x_samples = np.arange(sample_count) * dx
    k_samples = np.arange(k_count + 1) * dk
    x_grid, k_grid = np.meshgrid(x_samples, k_samples)
    real_part = np.sum(values * dx * np.cos(-2 * np.pi * k_grid * x_grid), axis=1)
    imag_part = np.sum(values * dx * np.sin(-2 * np.pi * k_grid * x_grid), axis=1)
    spectrum = np.empty((k_count + 1) * 2, dtype=np.double)
    spectrum[::2] = real_part
    spectrum[1::2] = imag_part
    return spectrum


@njit(parallel=True)
def scaling_stencil_at_pos_numba(positions, phi_array, scale_factor, phi_resolution, phi_support):
    """Evaluate local scaling-function stencil values around each position."""
    phi_offsets = np.arange(phi_support) * phi_resolution
    scaled_pos = positions * scale_factor
    coarse_pos = np.floor(scaled_pos).astype(np.int32)
    frac_index = ((scaled_pos - coarse_pos) * phi_resolution).astype(np.int32)
    point_count = scaled_pos.shape[0]
    local_phi = np.zeros((point_count, phi_support, phi_support, phi_support), dtype=np.float64)
    for point_idx in prange(point_count):
        x_frac, y_frac, z_frac = frac_index[point_idx]
        for x_stencil in range(phi_support):
            phi_x = phi_array[x_frac + phi_offsets[x_stencil]]
            for y_stencil in range(phi_support):
                phi_xy = phi_x * phi_array[y_frac + phi_offsets[y_stencil]]
                for z_stencil in range(phi_support):
                    local_phi[point_idx, -x_stencil, -y_stencil, -z_stencil] = (
                        phi_xy * phi_array[z_frac + phi_offsets[z_stencil]]
                    )
    return coarse_pos, local_phi


@njit(parallel=True)
def interpolate_grid_at_pos_numba(
        output_values,
        scaled_positions,
        grid_values,
        phi_array,
        grid_size,
        phi_resolution,
        phi_support,
        dx=0.0,
        dy=0.0,
        dz=0.0):
    """Evaluate normalized ``n(x)`` on scaled grid positions, with optional offsets."""
    grid_mask = grid_size - 1
    point_count = scaled_positions.shape[0]

    for point_idx in prange(point_count):
        scaled_x = scaled_positions[point_idx, 0] + dx
        scaled_y = scaled_positions[point_idx, 1] + dy
        scaled_z = scaled_positions[point_idx, 2] + dz

        x_cell = int(math.floor(scaled_x))
        y_cell = int(math.floor(scaled_y))
        z_cell = int(math.floor(scaled_z))

        x_frac = int((scaled_x - x_cell) * phi_resolution)
        y_frac = int((scaled_y - y_cell) * phi_resolution)
        z_frac = int((scaled_z - z_cell) * phi_resolution)

        interpolated = 0.0
        for x_stencil in range(phi_support):
            x_grid = (x_cell - x_stencil) & grid_mask
            phi_x = phi_array[x_frac + x_stencil * phi_resolution]
            for y_stencil in range(phi_support):
                y_grid = (y_cell - y_stencil) & grid_mask
                phi_y = phi_array[y_frac + y_stencil * phi_resolution]
                for z_stencil in range(phi_support):
                    z_grid = (z_cell - z_stencil) & grid_mask
                    phi_z = phi_array[z_frac + z_stencil * phi_resolution]
                    interpolated += (
                        grid_values[x_grid, y_grid, z_grid] * phi_x * phi_y * phi_z
                    )

        output_values[point_idx] = interpolated
