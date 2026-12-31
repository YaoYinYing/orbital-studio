"""Domain logic for the Orbital Studio plugin.

Everything here is testable without a server, a Multiwfn binary or Blender:
manifest parsing, the Multiwfn menu sequence, orbital-subspace alignment and its
identity gate, bond detection, and binary discovery. The adapter and worker only
do workspace bookkeeping and subprocess plumbing.

Two boundaries are deliberate:

* the orbital-identity gate is a *hard* stop. A near-degenerate pair makes the
  canonical orbital order swap between geometries; a fixed-index sequence then
  silently animates a different orbital. The Procrustes subspace rotation plus
  the overlap diagonal is what proves the sequence is continuous, so a low
  diagonal refuses the path instead of drawing it.
* the plugin never runs SCF and never guesses a wavefunction. Missing .molden
  input is reported, not re-computed.
"""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from levin_plugin_sdk import PluginError

COVALENT_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "Fe": 1.32, "P": 1.07,
                  "Cl": 1.02, "F": 0.57, "B": 0.84}
MANIFEST_COLUMNS = ("key", "xyz", "molden")
BANNER_RE = re.compile(r"Version\s+([0-9][0-9.]*)")
DEFAULT_MIN_OVERLAP = 0.8
DEFAULT_ISO = 0.045
DEFAULT_DISPLAY_FRAMES = 76
DEFAULT_BOND_FACTOR = 1.30
ANIMATION_ORTHO_SCALE = 15.4   # angstrom: the fixed animation frame
STILL_ORTHO_FACTOR = 4.1       # still frame: 4.1 x the molecule radius


def fail(code: str, message: str, stage: str = "domain") -> None:
    raise PluginError(message, code=code, stage=stage)


# ---------------------------------------------------------------- manifest

def parse_manifest(text: str) -> list[dict]:
    """Read the frames manifest: one row per sampled geometry.

    Columns are ``key,xyz,molden``. ``key`` names the frame and must be unique;
    ``xyz`` is the geometry the cube is drawn with, ``molden`` the wavefunction
    (or ``.gbw``/``.molden.input``) that Multiwfn exports orbitals from.
    """
    reader = csv.DictReader(io.StringIO(text.strip()))
    if reader.fieldnames is None:
        fail("empty_manifest", "The manifest CSV is empty.", "manifest")
    missing = [c for c in MANIFEST_COLUMNS if c not in reader.fieldnames]
    if missing:
        fail("invalid_manifest",
             f"The manifest CSV must have columns {list(MANIFEST_COLUMNS)}; missing {missing}.", "manifest")
    rows, seen = [], set()
    for line, row in enumerate(reader, start=2):
        values = {c: (row.get(c) or "").strip() for c in MANIFEST_COLUMNS}
        if not values["key"]:
            fail("invalid_manifest", f"Manifest line {line} has no key.", "manifest")
        if values["key"] in seen:
            fail("invalid_manifest", f"Manifest line {line} repeats key {values['key']!r}; keys must be unique.",
                 "manifest")
        seen.add(values["key"])
        for column in ("xyz", "molden"):
            if not values[column]:
                fail("invalid_manifest", f"Manifest line {line} ({values['key']}) has no {column} path.", "manifest")
        rows.append(values)
    if len(rows) < 2:
        fail("invalid_manifest",
             f"The manifest has {len(rows)} row(s). A tracked orbital path needs at least two geometries.",
             "manifest")
    return rows


def resolve_manifest_path(value: str, manifest_dir: Path, workspace_root: Path) -> Path:
    """Paths inside the manifest resolve against the manifest's own directory."""
    candidate = Path(value).expanduser()
    path = candidate if candidate.is_absolute() else (manifest_dir / candidate)
    path = path.resolve()
    root = workspace_root.resolve()
    if path != root and root not in path.parents:
        fail("path_outside_workspace",
             f"{value} resolves to {path}, which is outside {root}. Keep manifest inputs inside the workspace.",
             "manifest")
    return path


# ---------------------------------------------------------------- Multiwfn

def cube_menu_script(orbital: int, reference_cube: str | Path) -> str:
    """Multiwfn menu sequence for one signed orbital on another cube's grid.

    5 (calculate grid data) -> 4 (orbital wavefunction value) -> index ->
    8 (use the grid of another cube file) -> reference cube -> 2 (export cube).
    The reference grid is what puts every frame on ONE voxel grid, which is the
    precondition for any grid-overlap comparison later.
    """
    orbital = int(orbital)
    if orbital < 1:
        fail("invalid_orbitals", f"Orbital indices are 1-based; got {orbital}.", "cube_export")
    return "5\n4\n%d\n8\n%s\n2\n0\nq\n" % (orbital, str(Path(reference_cube).resolve()))


def read_cube_header(path: str | Path) -> dict:
    """Read origin/delta/counts from a cube without parsing the volumetric data."""
    with open(path) as fh:
        next(fh)
        next(fh)
        row = next(fh).split()
        nat = abs(int(row[0]))
        origin = np.array(row[1:4], float)
        axes = [next(fh).split() for _ in range(3)]
        counts = tuple(abs(int(r[0])) for r in axes)
        delta = np.array([r[1:4] for r in axes], float)
    if abs(np.linalg.det(delta)) < 1e-12:
        fail("invalid_reference_cube", f"{path} has singular grid axes.", "cube_export")
    return {"origin": origin, "delta": delta, "counts": counts, "natoms": nat}


def assert_same_grid(reference: dict, candidate: dict, candidate_name: str) -> None:
    if tuple(reference["counts"]) != tuple(candidate["counts"]) or not (
            np.allclose(reference["origin"], candidate["origin"], atol=1e-5, rtol=0)
            and np.allclose(reference["delta"], candidate["delta"], atol=1e-6, rtol=0)):
        fail("grid_mismatch",
             f"{candidate_name} is not on the reference voxel grid "
             f"(counts {candidate['counts']} vs {reference['counts']}, "
             f"origin {candidate['origin'].tolist()} vs {reference['origin'].tolist()}). "
             f"Re-export it with menu 8 using the same reference cube.",
             "grid_check")


def read_cube_field(path: str | Path) -> np.ndarray:
    """Volumetric values of a cube file, z varying fastest."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    nat = abs(int(lines[2].split()[0]))
    counts = tuple(abs(int(lines[3 + i].split()[0])) for i in range(3))
    header = 6 + nat + (1 if int(lines[2].split()[0]) < 0 else 0)
    values = np.array(" ".join(lines[header:]).replace("D", "E").replace("d", "e").split(), dtype=float)
    if values.size != int(np.prod(counts)):
        fail("invalid_cube", f"{path}: {values.size} values for grid {counts}.", "cube_read")
    return values.reshape(counts)


def write_cube(target: str | Path, head_lines: list[str], field: np.ndarray) -> None:
    with open(target, "w") as fh:
        fh.write("\n".join(head_lines) + "\n")
        flat = field.ravel()
        for start in range(0, flat.size, 6):
            fh.write(" ".join("%.5E" % x for x in flat[start:start + 6]) + "\n")


# ---------------------------------------------------------------- alignment

def align_subspace(frames: dict[str, np.ndarray], keys: list[str], orbitals: list[int],
                   tracked_last: int = 3, min_overlap: float = DEFAULT_MIN_OVERLAP) -> dict:
    """Procrustes subspace alignment of a tracked orbital set across geometries.

    ``frames[key]`` is the stack of fields for ``orbitals`` (shape n_orb x grid).
    For every frame the orthogonal rotation A that best maps the previous frame's
    subspace onto this one is found from the grid-overlap matrix
    ``M = P_i P_{i-1}^T = U S V^T`` -> ``A = V U^T``, and the tracked orbitals are
    written from ``Q_i = A P_i``. The rotation acts inside the occupied subspace,
    so it changes the orbital basis and not the determinant wavefunction.

    Returns the tracked fields plus per-frame diagnostics: the fixed-index
    overlap diagonal (what a naive index sequence would have used), the smallest
    subspace singular value, and the smallest aligned overlap diagonal.
    """
    orbitals = [int(o) for o in orbitals]
    if len(orbitals) < 1:
        fail("invalid_orbitals", "Give at least one orbital.", "alignment")
    if tracked_last < 1 or tracked_last > len(orbitals):
        fail("invalid_orbitals",
             f"tracked_last={tracked_last} must be between 1 and the {len(orbitals)} orbitals given.",
             "alignment")
    if len(keys) != len(frames) or len(keys) < 2:
        fail("invalid_frames", f"Need at least two frames; got {len(keys)}.", "alignment")
    tracked = slice(len(orbitals) - tracked_last, len(orbitals))
    rows, aligned, previous, previous_raw, grid_shape = [], {}, None, None, None
    for index, key in enumerate(keys):
        raw = np.asarray(frames[key], dtype=float)
        if raw.ndim < 2 or raw.shape[0] != len(orbitals):
            fail("invalid_frames",
                 f"{key} has shape {raw.shape}; expected {len(orbitals)} orbital field(s) plus a voxel grid.",
                 "alignment")
        if grid_shape is None:
            grid_shape = raw.shape[1:]
        elif raw.shape[1:] != grid_shape:
            fail("invalid_frames",
                 f"{key} voxel grid {raw.shape[1:]} differs from the previous frame {grid_shape}. "
                 f"Register every frame on the same voxel grid.", "alignment")
        P = raw.reshape(len(orbitals), -1)
        norm = np.linalg.norm(P, axis=1, keepdims=True)
        if np.min(norm) < 1e-12:
            fail("empty_field", f"{key}: an orbital field is identically zero.", "alignment")
        Pn = P / norm
        if index == 0:
            Q, pre_diag, sv_min, aligned_min, subspace_min = P.copy(), None, None, None, None
            previous_raw = Pn
        else:
            M = Pn @ previous.T
            U, S, Vt = np.linalg.svd(M)
            Q = (Vt.T @ U.T) @ P
            Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
            # what a fixed-index sequence would have seen: the canonical orbitals of the
            # previous geometry, before any subspace rotation
            pre_diag = np.diag(Pn[tracked] @ previous_raw[tracked].T)
            aligned_diag = np.abs(np.diag(Qn @ previous.T))
            aligned_min = float(aligned_diag[tracked].min())
            subspace_min = float(aligned_diag.min())
            sv_min = float(S.min())
            previous, previous_raw = Qn, Pn
        if index == 0:
            previous = Pn
        aligned[key] = Q[tracked].reshape((tracked.stop - tracked.start,) + grid_shape)
        rows.append({
            "key": key,
            "pre_diag": None if pre_diag is None else [float(x) for x in pre_diag],
            "subspace_sv_min": sv_min,
            "aligned_diag_min": aligned_min,
            "subspace_aligned_diag_min": None if pre_diag is None else subspace_min,
        })
    summary = summarize_alignment(rows, min_overlap)
    return {"aligned": aligned, "rows": rows, "summary": summary}


def summarize_alignment(rows: list[dict], min_overlap: float = DEFAULT_MIN_OVERLAP) -> dict:
    appended = [r for r in rows if r["aligned_diag_min"] is not None]
    svs = [r["subspace_sv_min"] for r in appended if r["subspace_sv_min"] is not None]
    diags = [r["aligned_diag_min"] for r in appended]
    subspace = [r["subspace_aligned_diag_min"] for r in appended if r.get("subspace_aligned_diag_min") is not None]
    worst_pre = [min(abs(x) for x in r["pre_diag"]) for r in rows if r["pre_diag"]]
    flagged = [r["key"] for r in appended if r["aligned_diag_min"] < min_overlap]
    return {
        "frames": len(rows),
        "min_aligned_overlap": min(diags) if diags else None,
        "min_subspace_aligned_overlap": min(subspace) if subspace else None,
        "min_subspace_singular_value": min(svs) if svs else None,
        "min_fixed_index_overlap": min(worst_pre) if worst_pre else None,
        "threshold": min_overlap,
        "flagged_frames": flagged,
        "identity_gate_passed": not flagged and bool(diags),
    }


def diagnostics_csv(rows: list[dict], tracked_last: int) -> str:
    """Write the per-frame tracking diagnostics table."""
    header = ["key"] + [f"pre_diag_{i + 1}" for i in range(tracked_last)] + \
             ["subspace_sv_min", "aligned_diag_min", "subspace_aligned_diag_min"]
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(header)
    for r in rows:
        pre = r["pre_diag"]
        pre_cells = ["%.3f" % x for x in pre] if pre else [""] * tracked_last
        extra = ["" if r["subspace_sv_min"] is None else "%.3f" % r["subspace_sv_min"],
                 "" if r["aligned_diag_min"] is None else "%.3f" % r["aligned_diag_min"],
                 "" if r.get("subspace_aligned_diag_min") is None else "%.3f" % r["subspace_aligned_diag_min"]]
        writer.writerow([r["key"]] + pre_cells + extra)
    return out.getvalue()


def parse_diagnostics_csv(text: str) -> list[dict]:
    rows = []
    for row in csv.DictReader(io.StringIO(text.strip())):
        entry = {"key": row["key"]}
        for column, value in row.items():
            if column == "key":
                continue
            entry[column] = float(value) if value not in ("", None) else None
        rows.append(entry)
    if not rows:
        fail("empty_diagnostics", "The diagnostics CSV has no rows.", "diagnostics")
    return rows


def diagnostics_summary_from_csv(text: str, min_overlap: float = DEFAULT_MIN_OVERLAP) -> dict:
    rows = parse_diagnostics_csv(text)
    pre_columns = [c for c in rows[0] if c.startswith("pre_diag_")]
    aligned = [r for r in rows if r.get("aligned_diag_min") is not None]
    svs = [r["subspace_sv_min"] for r in aligned if r.get("subspace_sv_min") is not None]
    worst_pre = [min(abs(r[c]) for c in pre_columns) for r in rows
                 if pre_columns and all(r.get(c) is not None for c in pre_columns)]
    flagged = [r["key"] for r in aligned if r["aligned_diag_min"] < min_overlap]
    subspace = [r["subspace_aligned_diag_min"] for r in aligned if r.get("subspace_aligned_diag_min") is not None]
    return {
        "frames": len(rows),
        "min_aligned_overlap": min(r["aligned_diag_min"] for r in aligned) if aligned else None,
        "min_subspace_aligned_overlap": min(subspace) if subspace else None,
        "min_subspace_singular_value": min(svs) if svs else None,
        "min_fixed_index_overlap": min(worst_pre) if worst_pre else None,
        "threshold": min_overlap,
        "flagged_frames": flagged,
        "identity_gate_passed": not flagged and bool(aligned),
    }


# ---------------------------------------------------------------- wavefunction orbital range

def molden_orbital_count(text: str) -> int:
    """Number of MO blocks inside a Molden ``[MO]`` section (0 when there is none)."""
    in_mo, syms, occupancies = False, 0, 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_mo = stripped.lower().startswith("[mo]")
            continue
        if not in_mo:
            continue
        lowered = stripped.lower()
        if lowered.startswith("sym="):
            syms += 1
        elif lowered.startswith("occup="):
            occupancies += 1
    return occupancies or syms


def wavefunction_orbital_count(path: str | Path) -> tuple[int | None, str]:
    """(count, note) for a text Molden wavefunction; (None, note) when it cannot be counted."""
    path = Path(path)
    if path.name.lower().endswith((".gbw", ".gbw.gz")):
        return None, (
            f"{path.name} is an ORCA binary container: its orbital count is not readable here, so the "
            f"requested indices reach Multiwfn unchecked. Prefer the .molden.input of the same run, or "
            f"confirm the numbering yourself.")
    try:
        text = path.read_text(errors="replace")
    except OSError as error:
        return None, f"{path.name} could not be read as text ({error}); orbital indices reach Multiwfn unchecked."
    count = molden_orbital_count(text)
    if count < 1:
        return None, (
            f"{path.name} has no readable [MO] section, so its orbital count and index range are unknown "
            f"here; the requested indices reach Multiwfn unchecked.")
    return count, ""


def check_orbital_range(path: str | Path, orbitals) -> dict:
    """Fail when a requested orbital index lies outside the wavefunction's MO range.

    Multiwfn silently falls back to MO 1 for an out-of-range index, so a stale
    index (the classic ``orbitals=[215]`` copied from a larger wavefunction)
    would return a plausible-looking cube of the wrong orbital and pass the
    identity gate at overlap 1.0. Validate before any export.
    """
    count, note = wavefunction_orbital_count(path)
    wanted = sorted({int(o) for o in orbitals})
    if count is not None:
        outside = [o for o in wanted if o < 1 or o > count]
        if outside:
            fail("orbital_index_out_of_range",
                 f"{Path(path).name} contains {count} molecular orbital(s), so the only valid 1-based range is "
                 f"1..{count}; orbital(s) {outside} do not exist, and Multiwfn would silently export MO 1 "
                 f"instead of failing. Check the orbital numbering of this wavefunction (ORCA's molden export "
                 f"numbers alpha and beta blocks consecutively) or request a subspace inside 1..{count}.",
                 "orbital_range")
    return {"checked": count is not None, "orbital_count": count, "orbitals": wanted, "note": note}


# ---------------------------------------------------------------- render framing

def resolve_ortho_scale(scale: float, radius: float, mode: str) -> float:
    """Orthographic width in angstroms; an explicit value wins, 0 asks for automatic framing.

    The automatic frame depends on the render MODE, not on how many display meshes
    the folder happens to hold: a still is framed around the molecule radius even
    when it renders the first frame of a long display sequence, while an animation
    keeps the fixed 15.4 A frame. ``pipeline/studio.py`` applies the same rule with
    the same constants.
    """
    if scale:
        return float(scale)
    if mode == "stills":
        return float(radius) * STILL_ORTHO_FACTOR
    return ANIMATION_ORTHO_SCALE


def relative_paths(paths, base: str | Path) -> list[str]:
    """Paths relative to ``base`` so a saved spec survives moving the run folder."""
    base = Path(base).resolve()
    return [os.path.relpath(Path(path).resolve(), base) for path in paths]


# ---------------------------------------------------------------- geometry

def read_xyz(path: str | Path) -> tuple[list[str], np.ndarray]:
    lines = Path(path).read_text().splitlines()
    nat = int(lines[0])
    elements = [line.split()[0] for line in lines[2:2 + nat]]
    xyz = np.array([[float(x) for x in line.split()[1:4]] for line in lines[2:2 + nat]], dtype=float)
    if len(elements) != nat:
        fail("invalid_xyz", f"{path}: declared {nat} atoms but found {len(elements)}.", "geometry")
    return elements, xyz


def bond_pairs(xyz: np.ndarray, elements: list[str], factor: float = DEFAULT_BOND_FACTOR):
    """Covalent-radius distance criterion. This is a drawing aid, not a bond order."""
    n = len(elements)
    pairs = set()
    for i in range(n):
        for j in range(i + 1, n):
            if elements[i] == "H" and elements[j] == "H":
                continue
            radius = COVALENT_RADII.get(elements[i]), COVALENT_RADII.get(elements[j])
            if radius[0] is None or radius[1] is None:
                continue
            distance = float(np.linalg.norm(xyz[i] - xyz[j]))
            if 0.4 < distance <= (radius[0] + radius[1]) * factor:
                pairs.add((i, j))
    return pairs


def union_bonds(frames_pairs: list[set]) -> tuple[list[tuple[int, int]], list[list[int]]]:
    """Union of per-geometry pairs plus the per-geometry drawing weight (bonded or not)."""
    union = sorted(set().union(*frames_pairs)) if frames_pairs else []
    weights = [[1 if pair in frame else 0 for frame in frames_pairs] for pair in union]
    return union, weights


def brown_fragment(elements: list[str], substrate_1based: list[int] | None = None) -> list[int]:
    """Carbon atoms that belong to the scaffold rather than the substrate (0-based)."""
    substrate = {int(i) - 1 for i in (substrate_1based or [])}
    return [i for i, el in enumerate(elements) if el == "C" and i not in substrate]


# ---------------------------------------------------------------- binaries

def _require_executable(path: Path, label: str) -> Path:
    if not path.is_file() or not os.access(path, os.X_OK):
        fail("binary_not_found", f"{label} ({path}) is not an executable file.", "binary_resolution")
    return path.resolve()


def _version_key(path: Path):
    parts = re.findall(r"[0-9]+", str(path))
    return [int(p) for p in parts][-4:] if parts else [0]


def resolve_multiwfn(explicit: str | None = None) -> Path:
    required = explicit or os.environ.get("MULTIWFN_BIN")
    if required:
        return _require_executable(Path(required).expanduser(), "explicit Multiwfn binary/MULTIWFN_BIN")
    candidates: list[Path] = []
    home = os.environ.get("MULTIWFN_HOME")
    if home:
        prefix = Path(home).expanduser()
        candidates += [prefix / "bin" / "multiwfn-run", prefix / "bin" / "multiwfn", prefix / "multiwfn"]
    candidates += sorted(Path.home().glob("software/multiwfn/*/bin/multiwfn-run"), key=_version_key, reverse=True)
    on_path = shutil.which("multiwfn")
    if on_path:
        candidates.append(Path(on_path))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    fail("binary_not_found",
         "No Multiwfn executable found. Pass the tool's explicit binary path, set MULTIWFN_BIN, "
         "install a build under ~/software/multiwfn/<version>/bin/, or put 'multiwfn' on PATH.",
         "binary_resolution")
    raise AssertionError("unreachable")


def resolve_blender(explicit: str | None = None) -> Path:
    required = explicit or os.environ.get("ORBITAL_STUDIO_BLENDER")
    if required:
        return _require_executable(Path(required).expanduser(), "explicit Blender binary")
    candidates = [Path("/Applications/Blender.app/Contents/MacOS/Blender")]
    candidates += sorted(Path("/Applications").glob("Blender*.app/Contents/MacOS/Blender"))
    on_path = shutil.which("blender")
    if on_path:
        candidates.append(Path(on_path))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    fail("binary_not_found",
         "No Blender executable found. Pass the tool's explicit blender path, set ORBITAL_STUDIO_BLENDER, "
         "or install Blender.app under /Applications.", "binary_resolution")
    raise AssertionError("unreachable")


def resolve_ffmpeg(explicit: str | None = None) -> Path:
    required = explicit or os.environ.get("ORBITAL_STUDIO_FFMPEG")
    if required:
        return _require_executable(Path(required).expanduser(), "explicit ffmpeg binary")
    on_path = shutil.which("ffmpeg")
    if on_path:
        return Path(on_path).resolve()
    fail("binary_not_found",
         "No ffmpeg on PATH. Install ffmpeg, or pass the tool's explicit ffmpeg path; an H.264 "
         "encode needs it. The PNG sequence and the .blend are still usable without it.",
         "binary_resolution")
    raise AssertionError("unreachable")


def probe_multiwfn(binary: Path, timeout_s: int = 120) -> dict:
    try:
        result = subprocess.run([str(binary)], input="q\n", text=True, capture_output=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        fail("binary_timeout", f"{binary} did not exit after the banner probe.", "binary_probe")
    match = BANNER_RE.search(result.stdout or "")
    return {"binary": str(binary), "version": match.group(1) if match else None,
            "banner_recognized": bool(match), "exit_code": result.returncode}


def probe_version(binary: Path, args: list[str], pattern: str, timeout_s: int = 60) -> str | None:
    try:
        result = subprocess.run([str(binary), *args], text=True, capture_output=True, timeout=timeout_s)
    except Exception:
        return None
    match = re.search(pattern, (result.stdout or "") + (result.stderr or ""))
    return match.group(1) if match else None
