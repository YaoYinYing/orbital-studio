#!/usr/bin/env python3
"""Regenerate the synthetic example fixtures under inputs/example/.

These are SCHEMA and CONTRACT fixtures, not production data:

* three geometries + a minimal two-orbital Molden file, so the manifest contract,
  the orbital-range check and the alignment/identity code have something real to read;
* a 16x16x16 reference-grid cube (0.5 bohr, origin -3 bohr) that fixes the voxel grid
  for every export, plus the "already aligned" SOM cubes the build_display_frames
  example points at. The box is wide enough that the shipped iso=0.045 contour is
  closed (the field decays below 0.007 at every face), so the fixture walks through
  BOTH stage 1 and stage 2 instead of stopping at the boundary gate;
* one display mesh (view_000.npz) cut from the first fixture cube with the real
  marching-cubes code, so the render example has a genuine input.

The molecule is a formaldehyde-like C/O/H/H fragment in real angstrom geometry, so the
covalent-radius bond table finds three bonds and the scaffold-fragment colouring has a
carbon to colour. Nothing here is a validated QC result: the Molden file is synthetic
and the grid is still coarse. Do not treat any number as chemistry.

Run:  python3 tools/make_example_fixtures.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "inputs" / "example"
sys.path[:0] = [str(ROOT.parents[1] / "mcp" / "runner" / "pipeline")]

from fields import mesh, read_cube  # noqa: E402

BOHR = 0.529177210903

# Angstrom geometry: C 0, O 1, H 2, H 3. C-O 1.210 A, C-H 1.100 A, O...H 2.013 A.
ELEMENTS = ["C", "O", "H", "H"]
ATOMS_ANGSTROM = [
    (6, 0.000, 0.000, 0.000),
    (8, 0.000, 0.000, 1.210),
    (1, 0.000, 0.940, -0.570),
    (1, 0.000, -0.940, -0.570),
]
BASIS_PER_ATOM = {"C": 4, "O": 4, "H": 1}   # s+p, s+p, s
COUNTS = (16, 16, 16)
DELTA = ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))
ORIGIN = (-3.0, -3.0, -3.0)
DRIFT = [(0.0, 0.0, 0.0), (0.0, 0.02, 0.03), (0.0, 0.05, 0.07)]
FIELD_CENTER = (0.0, 0.0, 1.210 / BOHR)     # the oxygen site, in bohr
FIELD_WIDTH = 0.7                           # bohr; decays below 0.007 at every face
ISO = 0.045

GTO_BLOCKS = """  1 0
 s    2   1.00
      5.0000000   0.4000000
      1.5000000   0.6000000
 p    1   1.00
      1.2000000   1.0000000
  2 0
 s    2   1.00
      7.0000000   0.3000000
      2.0000000   0.7000000
 p    1   1.00
      1.5000000   1.0000000
  3 0
 s    1   1.00
      1.2000000   1.0000000
  4 0
 s    1   1.00
      1.2000000   1.0000000"""

MO_COEFFICIENTS = (
    [0.90, 0.10, 0.05, 0.02, 0.10, 0.70, -0.30, 0.05, 0.04, -0.03],
    [0.05, 0.95, -0.20, 0.15, -0.40, 0.30, 0.55, 0.20, -0.10, 0.25],
)


def atoms_molden() -> str:
    """[Atoms] AU block: the Molden flavour stores bohr coordinates."""
    return "\n".join(
        f"{el:<2s} {index:4d} {charge:3d}{x / BOHR:12.6f}{y / BOHR:12.6f}{z / BOHR:12.6f}"
        for index, (el, (charge, x, y, z)) in enumerate(zip(ELEMENTS, ATOMS_ANGSTROM), start=1))


def molden_text() -> str:
    basis = sum(BASIS_PER_ATOM[el] for el in ELEMENTS)
    assert all(len(row) == basis for row in MO_COEFFICIENTS), "every MO needs one coefficient per basis function"
    lines = ["[Molden Format]", "[Title]", "orbital-studio fixture (synthetic)", "", "[Atoms] AU", atoms_molden(),
             "", "[GTO]", GTO_BLOCKS, "", "[MO]"]
    for index, coefficients in enumerate(MO_COEFFICIENTS):
        lines += [f"Sym= A{index + 1}", f"Ene= {-20.5 + index * 19.3:10.6f}", "Spin= Alpha",
                  f"Occup= {2.0:10.6f}"]
        lines += [f"{row:4d} {coefficient:12.6f}" for row, coefficient in enumerate(coefficients, start=1)]
    return "\n".join(lines) + "\n"


def cube_text(atoms, field):
    """atoms are (atomic number, x, y, z) in ANGSTROM; a cube stores bohr."""
    lines = ["orbital-studio fixture cube", "signed orbital field, synthetic fixture",
             f"{len(atoms):5d}{ORIGIN[0]:12.6f}{ORIGIN[1]:12.6f}{ORIGIN[2]:12.6f}"]
    for axis in range(3):
        row = DELTA[axis]
        lines.append(f"{COUNTS[axis]:5d}{row[0]:12.6f}{row[1]:12.6f}{row[2]:12.6f}")
    for charge, x, y, z in atoms:
        lines.append(f"{charge:5d}{0.0:12.6f}{x / BOHR:12.6f}{y / BOHR:12.6f}{z / BOHR:12.6f}")
    flat = field.ravel()
    for start in range(0, flat.size, 6):
        lines.append(" ".join("%.5E" % v for v in flat[start:start + 6]))
    return "\n".join(lines) + "\n"


def gaussian(center, width=FIELD_WIDTH, sign=1.0):
    axis = [ORIGIN[i] + DELTA[i][i] * np.arange(COUNTS[i]) for i in range(3)]
    grid = np.meshgrid(*axis, indexing="ij")
    r2 = sum((grid[i] - center[i]) ** 2 for i in range(3))
    return sign * np.exp(-r2 / (2 * width ** 2))


def main() -> None:
    (ROOT / "aligned").mkdir(parents=True, exist_ok=True)
    (ROOT / "meshes").mkdir(parents=True, exist_ok=True)

    for index, (dx, dy, dz) in enumerate(DRIFT):
        lines = [str(len(ELEMENTS)), f"fixture geometry {index} (synthetic, angstrom)"]
        for el, (_, x, y, z) in zip(ELEMENTS, ATOMS_ANGSTROM):
            lines.append(f"{el:<2s} {x + dx:10.5f} {y + dy:10.5f} {z + dz:10.5f}")
        (ROOT / f"G{index:02d}.xyz").write_text("\n".join(lines) + "\n")
        (ROOT / f"G{index:02d}.molden.input").write_text(molden_text())

    manifest = ["key,xyz,molden"]
    for index in range(len(DRIFT)):
        manifest.append(f"G{index:02d},G{index:02d}.xyz,G{index:02d}.molden.input")
    (ROOT / "manifest.csv").write_text("\n".join(manifest) + "\n")

    atoms = [(charge, x, y, z) for charge, x, y, z in ATOMS_ANGSTROM]
    reference = gaussian(FIELD_CENTER)
    peak = float(reference.max())
    face = float(max(reference[[0, -1], :, :].max(), reference[:, [0, -1], :].max(),
                     reference[:, :, [0, -1]].max()))
    assert peak > ISO > face, f"fixture field must hold a closed iso={ISO} contour (peak {peak}, face {face})"
    (ROOT / "ref.cub").write_text(cube_text(atoms, reference))
    for index, (dx, dy, dz) in enumerate(DRIFT):
        center = (FIELD_CENTER[0] + dx, FIELD_CENTER[1] + dz, FIELD_CENTER[2] + dy)
        (ROOT / "aligned" / f"G{index:02d}_SOM1.cub").write_text(cube_text(atoms, gaussian(center)))

    # One genuine display mesh, cut from the first fixture cube with the same code the
    # build_display_frames stage runs, so the render example has a real input.
    cube = read_cube(ROOT / "aligned" / "G00_SOM1.cub", unit="bohr")
    bonds = [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0)]
    group = np.zeros(len(ELEMENTS), dtype=int)
    group[0] = 1    # the carbon carries the scaffold fragment colour
    data = dict(labels=np.array(cube["labels"]), xyz=cube["xyz"], origin=cube["origin"],
                delta=cube["delta"], psi=cube["psi"][None, ...])
    cut = mesh(ROOT / "meshes" / "view_000.npz", data, ISO, bonds, group, upsample=1)

    diagnostics = """key,pre_diag_1,subspace_sv_min,aligned_diag_min
G00,,,
G01,0.981,0.974,0.981
G02,0.966,0.959,0.966
"""
    (ROOT / "orbital_tracking_diagnostics.csv").write_text(diagnostics)
    print(f"fixtures written under {ROOT}: grid {COUNTS}, peak {peak:.3f}, face {face:.4f}, "
          f"{len(ELEMENTS)} atoms, {len(bonds)} bonds, {cut['contours']} contour(s) in view_000.npz")


if __name__ == "__main__":
    main()
