"""Resample a sequence of phase-matched signed orbital cubes into display meshes.

Ported from the verified OrbitalStudio ``path_cubes.py``. Two parameters were added:

* ``display_frames`` — how many display samples the cosine-eased resampling produces
  (the reference used a fixed 76; it is a display choice, not physics).
* ``upsample`` — passed through to ``fields.mesh`` for a rounder isosurface.

Everything else is the reference contract: every geometry row must share element
order, origin and delta with the first cube; the orbital identity check between
adjacent geometries refuses a path that mixes orbitals; and the
``bonds``/``brown_fragment`` fields stay explicit drawing weights.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fields import mesh, read_cube

MIN_OVERLAP_DEFAULT = 0.8


def coordinate_tables(config, size):
    """Validate explicit drawing connections. Radius factors are visual controls."""
    pairs, weights = [], []
    for item in config.get('bonds', []):
        i, j = item[:2]
        if min(i, j) < 0 or max(i, j) >= size or i == j or len(item) not in (2, 3):
            raise ValueError('Invalid atom pair.')
        if tuple(sorted((i, j))) in pairs:
            raise ValueError('Duplicate atom pair.')
        pairs.append(tuple(sorted((i, j))))
        row = item[2] if len(item) == 3 else [1.] * len(config['frames'])
        if len(row) != len(config['frames']) or min(row) < 0 or max(row) > 1:
            raise ValueError('Expected one drawing radius factor in [0,1] per geometry.')
        weights.append(row)
    group = np.zeros(size, dtype=int)
    for i in config.get('brown_fragment', []):
        if not 0 <= i < size:
            raise ValueError('Invalid atom index for the second fragment.')
        group[i] = 1
    return pairs, weights, group


def load_step(row, base, unit, previous, min_overlap=MIN_OVERLAP_DEFAULT):
    """Require matching axes and labels, check preassigned orbitals and align signs."""
    cubes = [read_cube(Path(base) / path, unit) for path in row]
    a = cubes[0]
    for c in cubes[1:] + ([previous] if previous is not None else []):
        if not np.array_equal(a['labels'], c['labels']):
            raise ValueError('Element order changed between cubes/geometries.')
        if not all(np.allclose(a[key], c[key], rtol=0, atol=1e-5) for key in ('origin', 'delta')):
            raise ValueError('Register all fields on the same grid before interpolation '
                             '(origin/delta differ): re-export every cube with one reference grid.')
        if c is not previous and not np.allclose(a['xyz'], c['xyz'], atol=1e-5, rtol=0):
            raise ValueError('Coordinates are inconsistent within a geometry.')
    a['psi'] = np.stack([c['psi'] for c in cubes])
    diag = None
    if previous is not None:
        if a['psi'].shape != previous['psi'].shape:
            raise ValueError('Orbital count or grid shape changed.')
        def normalized(data):
            field = data['psi'].reshape(len(row), -1)
            norm = np.linalg.norm(field, axis=1, keepdims=True)
            if np.min(norm) < 1e-12:
                raise ValueError('Empty field.')
            return field / norm
        overlap = normalized(previous) @ normalized(a).T
        diag = np.diag(overlap)
        rivals = np.abs(overlap - np.diag(diag))
        if min(abs(diag)) < min_overlap or np.any(abs(diag) - np.maximum(rivals.max(0), rivals.max(1)) < .08):
            raise ValueError(
                'Orbital identity is not continuous here: grid overlap diagonal '
                f'{np.round(diag, 3).tolist()} (threshold {min_overlap}) with rival overlap '
                f'{np.round(np.maximum(rivals.max(0), rivals.max(1)), 3).tolist()}. '
                'Stop and re-track the orbitals (subspace alignment) instead of interpolating across it.')
        a['psi'] *= np.sign(diag)[:, None, None, None]
    return a, diag


def run(spec_path, out_dir, display_frames=76, upsample=1, min_overlap=MIN_OVERLAP_DEFAULT):
    spec_path = Path(spec_path)
    out = Path(out_dir)
    spec = json.loads(spec_path.read_text(encoding='utf8'))
    unit = spec['unit']
    rows = spec['frames']
    iso = float(spec['iso'])
    if len(rows) < 2 or not 1 <= len(rows[0]) <= 4 or not all(len(r) == len(rows[0]) for r in rows):
        raise ValueError('Use at least two geometries with the same one to four tracked orbitals.')
    if unit not in ('bohr', 'angstrom') or not iso > 0:
        raise ValueError('Check the geometry unit and isovalue.')
    display_frames = int(display_frames)
    if display_frames < 2:
        raise ValueError('display_frames must be at least 2.')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob('view_*.npz')):
        raise ValueError('Use a fresh output folder: view_*.npz already exists there.')
    right, _ = load_step(rows[0], spec_path.parent, unit, None, min_overlap)
    pairs, weights, group = coordinate_tables(spec, len(right['labels']))
    overlaps = []
    i = 0
    contours = 0
    for k in range(display_frames):
        t = .5 * (1 - np.cos(np.pi * k / (display_frames - 1))) * (len(rows) - 1)
        ix = min(int(t), len(rows) - 2)
        while i <= ix:
            left = right
            i += 1
            right, diag = load_step(rows[i], spec_path.parent, unit, left, min_overlap)
            if diag is not None:
                overlaps.append(float(np.min(np.abs(diag))))
        f = t - ix
        data = {key: left[key] for key in ('labels', 'origin', 'delta')}
        for key in ('psi', 'xyz'):
            data[key] = left[key] * (1 - f) + right[key] * f
        bonds = [(a, b, w[ix] * (1 - f) + w[ix + 1] * f) for (a, b), w in zip(pairs, weights)]
        contours = mesh(out / f'view_{k:03d}.npz', data, iso, bonds, group, upsample)['contours']
    return {
        'display_frames': display_frames,
        'geometries': len(rows),
        'orbitals_per_frame': len(rows[0]),
        'iso': iso,
        'unit': unit,
        'upsample': int(upsample or 1),
        'bonds': len(pairs),
        'brown_fragment_atoms': int(group.sum()),
        'min_adjacent_overlap': min(overlaps) if overlaps else None,
        'min_overlap_threshold': min_overlap,
        'last_frame_contours': contours,
    }
