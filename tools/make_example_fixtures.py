#!/usr/bin/env python3
"""Regenerate the synthetic example fixtures under inputs/example/.

These are SCHEMA and CONTRACT fixtures, not production data:

* three geometries + a minimal two-orbital Molden file, so the manifest contract
  and the proposal/identity code have something real to read;
* an 8x8x8 reference-grid cube (0.5 bohr) that fixes the voxel grid for every
  export, plus the "already aligned" SOM cubes the build_display_frames example
  points at;
* one display mesh (view_000.npz) so the render example has real input.

The grid is far too coarse for a real isosurface (the mesh boundary check
correctly refuses a contour touching the border), and the Molden file is not a
validated QC result. Do not treat any number here as chemistry.

Run:  python3 tools/make_example_fixtures.py
"""
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "inputs" / "example"
ATOMS = [(8, 0.0, 0.0, 0.0), (1, 0.0, 1.4305, 1.1074), (1, 0.0, -1.4305, 1.1074)]
COUNTS = (8, 8, 8)
DELTA = ((0.5, 0.0, 0.0), (0.0, 0.5, 0.0), (0.0, 0.0, 0.5))
ORIGIN = (0.0, 0.0, 0.0)
DRIFT = [(0.0, 0.0, 0.0), (0.0, 0.02, 0.03), (0.0, 0.05, 0.07)]

MOLDEN = """[Molden Format]
[Title]
orbital-studio fixture

[Atoms] AU
O      1    8    0.000000    0.000000    0.000000
H      2    1    0.000000    1.430500    1.107400
H      3    1    0.000000   -1.430500    1.107400

[GTO]
  1 0
 s    2   1.00
      7.0000000   0.3000000
      2.0000000   0.7000000
 s    1   1.00
      0.8000000   1.0000000
 p    1   1.00
      1.5000000   1.0000000
  2 0
 s    1   1.00
      1.2000000   1.0000000
  3 0
 s    1   1.00
      1.2000000   1.0000000

[MO]
Sym= A1
Ene=   -20.500000
Spin= Alpha
Occup=   2.000000
   1    0.900000
   2    0.100000
   3    0.050000
   4    0.020000
   5    0.010000
   6    0.000000
Sym= A1
Ene=    -1.200000
Spin= Alpha
Occup=   2.000000
   1    0.100000
   2    0.700000
   3   -0.300000
   4    0.500000
   5   -0.200000
   6    0.400000
"""


def cube_text(atoms, field):
    lines = ["orbital-studio fixture cube", "signed orbital field, synthetic fixture",
             f"{len(atoms):5d}{ORIGIN[0]:12.6f}{ORIGIN[1]:12.6f}{ORIGIN[2]:12.6f}"]
    for axis in range(3):
        row = DELTA[axis]
        lines.append(f"{COUNTS[axis]:5d}{row[0]:12.6f}{row[1]:12.6f}{row[2]:12.6f}")
    for z, x, y, zz in atoms:
        lines.append(f"{z:5d}{0.0:12.6f}{x:12.6f}{y:12.6f}{zz:12.6f}")
    flat = field.ravel()
    for start in range(0, flat.size, 6):
        lines.append(" ".join("%.5E" % v for v in flat[start:start + 6]))
    return "\n".join(lines) + "\n"


def gaussian(center, width=1.4, sign=1.0):
    axis = [ORIGIN[i] + DELTA[i][i] * np.arange(COUNTS[i]) for i in range(3)]
    grid = np.meshgrid(*axis, indexing="ij")
    r2 = sum((grid[i] - center[i]) ** 2 for i in range(3))
    return sign * np.exp(-r2 / (2 * width ** 2))


def main() -> None:
    (ROOT / "aligned").mkdir(parents=True, exist_ok=True)
    (ROOT / "meshes").mkdir(parents=True, exist_ok=True)

    for index, (dx, dy, dz) in enumerate(DRIFT):
        lines = [str(len(ATOMS)), f"fixture geometry {index} (synthetic, angstrom)"]
        lines += [f"{el:2d} {x + dx:10.5f} {y + dy:10.5f} {z + dz:10.5f}" for el, x, y, z in ATOMS]
        (ROOT / f"G{index:02d}.xyz").write_text("\n".join(lines) + "\n")
        (ROOT / f"G{index:02d}.molden.input").write_text(MOLDEN)

    manifest = ["key,xyz,molden"]
    for index in range(len(DRIFT)):
        manifest.append(f"G{index:02d},G{index:02d}.xyz,G{index:02d}.molden.input")
    (ROOT / "manifest.csv").write_text("\n".join(manifest) + "\n")

    reference = gaussian((2.0, 2.0, 2.0))
    (ROOT / "ref.cub").write_text(cube_text(ATOMS, reference))
    for index, (dx, dy, dz) in enumerate(DRIFT):
        shifted = gaussian((2.0 + dx, 2.0 + dz, 2.0 + dy))
        (ROOT / "aligned" / f"G{index:02d}_SOM1.cub").write_text(cube_text(ATOMS, shifted))

    labels = np.array(["O", "H", "H"])
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]])
    bonds = np.array([[0, 1, 1.0], [0, 2, 1.0]])
    group = np.zeros(3, dtype=int)
    corners = np.array([[-0.4, -0.4, -0.4], [0.4, -0.4, -0.4], [0.4, 0.4, -0.4], [-0.4, 0.4, -0.4],
                        [-0.4, -0.4, 0.4], [0.4, -0.4, 0.4], [0.4, 0.4, 0.4], [-0.4, 0.4, 0.4]], dtype="f")
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1],
                      [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]], dtype="i")
    np.savez_compressed(ROOT / "meshes" / "view_000.npz", labels=labels, xyz=xyz, bonds=bonds, group=group,
                        iso=np.float64(0.045), is_demo=False, upsample=1, v0=corners + np.array([0.0, 0.0, 1.2]),
                        t0=faces)

    diagnostics = """key,pre_diag_1,subspace_sv_min,aligned_diag_min
G00,,,
G01,0.981,0.974,0.981
G02,0.966,0.959,0.966
"""
    (ROOT / "orbital_tracking_diagnostics.csv").write_text(diagnostics)
    print("fixtures written under", ROOT)


if __name__ == "__main__":
    main()
