"""Signed orbital cubes -> Blender-ready isosurface meshes.

Ported from the verified OrbitalStudio reference pipeline (surfaces.py). The one
addition is ``upsample``: an integer trilinear pre-resampling of the signed field
before marching cubes, which rounds off the voxel stair-steps of a coarse grid
without touching origin, delta or the isovalue. ``upsample`` multiplies voxel
counts and divides delta, so the physical grid is unchanged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes

ELEMENTS = (
    'X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr '
    'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu '
    'Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg '
    'Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'
).split()

BOHR_TO_ANGSTROM = 0.529177210903


def read_cube(path, unit='bohr'):
    """Parse a single volumetric dataset with z varying fastest. Coordinates become angstroms."""
    factor = BOHR_TO_ANGSTROM if unit == 'bohr' else 1.
    path = Path(path)
    with open(path) as f:
        next(f)
        next(f)
        row = next(f).split()
        nat = int(row[0])
        origin = np.array(row[1:4], float) * factor
        if len(row) > 4 and int(row[4]) != 1:
            raise ValueError(f'{path.name}: export exactly one orbital per cube (found {row[4]} values per voxel).')
        axes = [next(f).split() for _ in range(3)]
        shape = tuple(abs(int(r[0])) for r in axes)
        delta = np.array([r[1:4] for r in axes], float) * factor
        if abs(np.linalg.det(delta)) < 1e-12:
            raise ValueError(f'{path.name}: singular cube axes.')
        atoms = [next(f).split() for _ in range(abs(nat))]
        labels = [ELEMENTS[int(r[0])] for r in atoms]
        xyz = np.array([r[2:5] for r in atoms], float) * factor
        if nat < 0:
            line = next(f).split()
            if len(line) != 2 or int(line[0]) != 1:
                raise ValueError(f'{path.name}: supply exactly one orbital per file.')
        values = np.fromstring(f.read().replace('D', 'E').replace('d', 'e'), sep=' ', dtype='f')
        rebuild = None
    if values.size != int(np.prod(shape)) or not np.isfinite(values).all():
        raise ValueError(f'{path.name}: invalid volumetric data size or values '
                         f'({values.size} values for grid {shape}).')
    return dict(labels=np.array(labels), xyz=xyz, origin=origin, delta=delta, psi=values.reshape(shape))


def upsample_field(psi, delta, factor):
    """Trilinear pre-resampling of a signed field; returns (psi, delta) on the same physical grid."""
    factor = int(factor or 1)
    if factor <= 1:
        return psi, delta
    import scipy.ndimage as ndi
    zoomed = ndi.zoom(psi, (1,) + (factor,) * (psi.ndim - 1), order=1)
    return zoomed.astype(psi.dtype, copy=False), delta / factor


def mesh(target, data, iso, bonds, group, upsample=1):
    """Extract equal-magnitude surfaces without rescaling or moving their vertices."""
    psi, delta = upsample_field(data['psi'], data['delta'], upsample)
    arrays = dict(labels=data['labels'], xyz=data['xyz'], bonds=np.asarray(bonds, float).reshape(-1, 3),
                  group=group, iso=iso, is_demo=bool(data.get('is_demo', False)), upsample=int(upsample or 1))
    for j, field in enumerate(psi):
        for k, volume in enumerate((field, -field)):
            if volume.max() <= iso:
                continue
            boundary = max(volume[[0, -1], :, :].max(), volume[:, [0, -1], :].max(), volume[:, :, [0, -1]].max())
            if boundary >= iso:
                raise ValueError(
                    f'Contour {j} reaches the grid boundary (boundary |psi| = {boundary:.3e} >= iso {iso}). '
                    f'Enlarge the cube the orbitals were exported on; the surface would be cut open.')
            v, f, _, _ = marching_cubes(volume, level=iso, allow_degenerate=False)
            if np.linalg.det(delta) > 0:
                f = f[:, ::-1]
            key = str(j * 2 + k)
            arrays['v' + key] = (v @ delta + data['origin']).astype('f')
            arrays['t' + key] = f.astype('i')
    if not any(key.startswith('v') for key in arrays):
        raise ValueError(f'No isosurface at iso={iso}. Review the field magnitude and the requested level.')
    np.savez_compressed(target, **arrays)
    return {'contours': sum(1 for key in arrays if key.startswith('v'))}
