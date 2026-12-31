"""MCP handlers for the Orbital Studio plugin.

Handlers are thin: workspace/path validation, one request file, and a
``CommandJob`` for the SDK supervisor. Every decision that can be tested without
a server or a binary lives in domain.py.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import stat
import time
import uuid

from levin_plugin_sdk import Artifact, CommandJob

from domain import (
    DEFAULT_BOND_FACTOR,
    DEFAULT_DISPLAY_FRAMES,
    DEFAULT_ISO,
    DEFAULT_MIN_OVERLAP,
    check_orbital_range,
    diagnostics_summary_from_csv,
    fail,
    parse_manifest,
    probe_multiwfn,
    probe_version,
    read_cube_header,
    resolve_blender,
    resolve_ffmpeg,
    resolve_manifest_path,
    resolve_multiwfn,
)

WORKER = Path(__file__).with_name("worker.py")


def _workspace(context):
    workspace = getattr(context, "workspace", None)
    if workspace is None:
        fail("missing_workspace_dir", "workspace_dir is required", "workspace_validation")
    return workspace


FIXTURE_DEFAULTS = {
    "prepare": {"manifest": "inputs/example/manifest.csv", "orbitals": [1, 2],
                "reference_cube": "inputs/example/ref.cub", "tracked_last": 1},
    "frames": {"manifest": "inputs/example/manifest.csv", "aligned_dir": "inputs/example/aligned",
               "tracked_last": 1, "iso": 0.045, "frames": 76, "upsample": 1},
    "render": {"meshes_dir": "inputs/example/meshes", "mode": "stills", "camera": "fixed",
               "width": 640, "samples": 4, "scale": 8, "still_frames": [1]},
}


def _make_writable(path: Path) -> None:
    """The bundled fixtures are read-only; the workspace copy has to stay editable."""
    try:
        mode = path.stat().st_mode | stat.S_IWUSR
        path.chmod(mode | (stat.S_IXUSR if path.is_dir() else 0))
    except OSError:
        pass


def _materialize_fixtures(source: Path, target: Path) -> int:
    """Copy bundled inputs/example into the workspace, idempotently and writable.

    ``shutil.copytree`` reproduces the read-only bundle permissions (0444 files in
    0555 directories), so a second ``example="fixture"`` run in the same workspace
    failed with ``PermissionError``. Every directory is made writable before it is
    used and every file is replaced, so repeating the call is a no-op cost.
    """
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target:
        return 0
    target.mkdir(parents=True, exist_ok=True)
    _make_writable(target.parent)
    _make_writable(target)
    copied = 0
    for path in sorted(source.rglob("*")):
        destination = target / path.relative_to(source)
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            _make_writable(destination)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        _make_writable(destination.parent)
        if destination.exists():
            _make_writable(destination)
            destination.unlink()
        shutil.copyfile(path, destination)
        _make_writable(destination)
        copied += 1
    return copied


def _apply_example(context, workspace, stage: str, arguments: dict) -> tuple[dict, dict]:
    """`example="fixture"`: copy the bundled fixtures in and fill in their paths.

    The copy is a workspace side effect that happens even for ``preview=true`` (the
    paths must exist before the arguments can be validated); it is reported back so
    the request, the plan and the result all say so. Repeating it is safe.
    """
    source = Path(context.plugin_root) / "inputs" / "example"
    if not source.is_dir():
        fail("missing_example", f"The plugin bundle has no example fixtures at {source}.", "workspace_validation")
    target = workspace.root / "inputs" / "example"
    copied = _materialize_fixtures(source, target)
    merged = dict(FIXTURE_DEFAULTS[stage])
    merged.update({key: value for key, value in arguments.items() if value is not None})
    note = {"target": str(target.relative_to(workspace.root)), "files_copied": copied,
            "source": "bundled inputs/example", "note": "contract fixture, not chemistry"}
    return merged, note


def _run_dir(workspace, prefix: str, name: str | None) -> tuple[str, Path]:
    if not name:
        name = f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    if name.startswith("outputs/"):
        name = name[len("outputs/"):]
    relative = f"outputs/{name}"
    path = workspace.output(relative, create=True)
    if any(path.iterdir()):
        # The Host may hand the same default output_dir to a second job; never mix two runs.
        relative = f"outputs/{name}-{uuid.uuid4().hex[:4]}"
        path = workspace.output(relative, create=True)
    return relative, path


def _launch(context, arguments, stage: str, request: dict, timeout_seconds: int, output_relative: str,
            title: str, artifacts: list[Artifact] | None = None) -> CommandJob:
    workspace = context.workspace
    output = workspace.resolve(output_relative, area="outputs")
    request_path = output / f"{stage}-request.json"
    request_path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    declared = artifacts or [Artifact.file(f"{output_relative}/result.json", title=title, role="output")]
    return CommandJob(
        argv=[context.python, str(WORKER), str(request_path)],
        cwd=workspace.root,
        env={"PYTHONDONTWRITEBYTECODE": "1"},
        output_dir=output_relative,
        artifacts=declared,
        timeout_seconds=timeout_seconds,
    )


def _result_artifact(output_relative: str, title: str) -> Artifact:
    return Artifact.file(f"{output_relative}/result.json", title=title, role="output")


def _prepare_artifacts(output_relative: str, title: str, preview: bool,
                       tracked_last: int) -> list[Artifact]:
    """Everything the stage really writes, so a dashboard or a Remote download sees it.

    ``cubes/`` holds one export per requested orbital (often hundreds of MB) and
    stays undeclared: ``aligned/`` is the tracked result of the stage.
    """
    if preview:
        return [Artifact.file(f"{output_relative}/plan.json", title="Dry-run plan", role="output"),
                _result_artifact(output_relative, title)]
    return [
        Artifact.directory(f"{output_relative}/aligned",
                           title="Phase-aligned tracked orbital cubes <key>_SOM1..%d.cub" % tracked_last,
                           role="output"),
        Artifact.file(f"{output_relative}/orbital_tracking_diagnostics.csv",
                      title="Per-frame orbital tracking diagnostics", role="output"),
        _result_artifact(output_relative, title),
    ]


def _frames_artifacts(output_relative: str, title: str, preview: bool) -> list[Artifact]:
    if preview:
        return [Artifact.file(f"{output_relative}/plan.json", title="Dry-run plan", role="output"),
                _result_artifact(output_relative, title)]
    return [
        Artifact.file(f"{output_relative}/path.json",
                      title="Path spec: geometries, isovalue, bond weights, scaffold fragment", role="output"),
        Artifact.directory(f"{output_relative}/meshes",
                           title="Cosine-eased display meshes view_###.npz", role="output"),
        _result_artifact(output_relative, title),
    ]


def _render_artifacts(output_relative: str, title: str, preview: bool, mode: str,
                      still_frames: list[int], will_encode: bool) -> list[Artifact]:
    """Stills are registered one by one; a sequence registers its frame directory and movie."""
    if preview:
        return [Artifact.file(f"{output_relative}/plan.json", title="Dry-run plan", role="output"),
                _result_artifact(output_relative, title)]
    declared = [Artifact.file(f"{output_relative}/orbital_studio.blend",
                              title="Blender scene (camera, lights, atoms, lobes)", role="output")]
    if mode == "stills":
        declared += [Artifact.file(f"{output_relative}/stills/still_{frame:04d}.png",
                                   title=f"Rendered still, frame {frame}", role="output")
                     for frame in still_frames]
    else:
        declared.append(Artifact.directory(f"{output_relative}/renders",
                                           title="Rendered PNG sequence", role="output"))
        if will_encode:
            name = "preview.mp4" if mode == "preview" else "animation.mp4"
            declared.append(Artifact.file(f"{output_relative}/{name}",
                                          title="H.264 encode of the rendered frames", role="output"))
    declared.append(_result_artifact(output_relative, title))
    return declared


# ---------------------------------------------------------------- probes

def preflight(context, arguments):
    report = {"ok": True, "checks": {}}
    for label, resolver, probe in (
        ("multiwfn", lambda: resolve_multiwfn(arguments.get("multiwfn")),
         lambda path: probe_multiwfn(path)),
        ("blender", lambda: resolve_blender(arguments.get("blender")),
         lambda path: {"version": probe_version(path, ["--version"], r"Blender\s+([0-9][0-9.]*)")}),
        ("ffmpeg", lambda: resolve_ffmpeg(arguments.get("ffmpeg")),
         lambda path: {"version": probe_version(path, ["-version"], r"ffmpeg version\s+([0-9][0-9.\-]*)")}),
    ):
        try:
            path = resolver()
        except Exception as error:  # missing binary is a readiness fact, not a crash
            report["checks"][label] = {"available": False, "detail": str(error)}
            continue
        info = probe(path)
        report["checks"][label] = {"available": True, "binary": str(path), **info}
    dependencies = {}
    for module in ("numpy", "scipy", "skimage"):
        try:
            dependencies[module] = __import__(module).__version__
        except Exception as error:
            dependencies[module] = f"missing: {error}"
    report["python_dependencies"] = dependencies
    report["ready"] = all(
        entry.get("available") for entry in report["checks"].values()
    ) and all(not str(v).startswith("missing") for v in dependencies.values())
    report["notes"] = [
        "Multiwfn exports the signed orbital cubes, Blender/Cycles renders them, ffmpeg only encodes the "
        "final H.264 file. Without ffmpeg the PNG sequence and the .blend are still produced.",
        "This plugin never runs SCF: every wavefunction must already exist as .molden.input/.gbw.",
    ]
    return report


def inspect_diagnostics(context, arguments):
    workspace = _workspace(context)
    path = workspace.resolve(arguments["diagnostics"], must_exist=True)
    summary = diagnostics_summary_from_csv(
        path.read_text(errors="replace"), float(arguments.get("min_overlap") or DEFAULT_MIN_OVERLAP))
    summary["ok"] = True
    summary["diagnostics"] = str(path.relative_to(workspace.root))
    summary["verdict"] = (
        "Aligned overlap clears the threshold on every frame: the tracked orbital set is continuous."
        if summary["identity_gate_passed"] else
        "At least one frame falls below the overlap threshold. Do not interpolate across it; re-track the "
        "orbitals on a wider subspace or stop the path there."
    )
    return summary


# ---------------------------------------------------------------- stages

def prepare_orbital_cubes(context, arguments):
    workspace = _workspace(context)
    fixture = None
    if arguments.get("example"):
        arguments, fixture = _apply_example(context, workspace, "prepare", arguments)
    for key in ("manifest", "orbitals", "reference_cube"):
        if not arguments.get(key):
            fail("missing_arguments",
                 f"{key} is required. Pass manifest, orbitals and reference_cube, or example=\"fixture\" to run "
                 f"the bundled example.", "input_validation")
    manifest_path = workspace.input(arguments["manifest"], must_exist=True)
    rows = parse_manifest(manifest_path.read_text())

    orbitals = [int(o) for o in arguments["orbitals"]]
    if len(set(orbitals)) != len(orbitals):
        fail("invalid_orbitals", "orbitals must not repeat an index.", "input_validation")
    tracked_last = int(arguments.get("tracked_last") or min(3, len(orbitals)))
    if tracked_last > len(orbitals):
        fail("invalid_orbitals",
             f"tracked_last={tracked_last} exceeds the {len(orbitals)} orbital(s) in the subspace.", "input_validation")

    reference = workspace.resolve(arguments["reference_cube"], must_exist=True)
    grid = read_cube_header(reference)
    orbital_ranges = {}
    for row in rows:
        molden = resolve_manifest_path(row["molden"], manifest_path.parent, workspace.root)
        if not molden.is_file():
            fail("missing_wavefunction",
                 f"{row['key']}: {row['molden']} does not exist. This plugin does not run SCF; run the ORCA "
                 f"single point first (or fix the manifest path).", "input_validation")
        resolve_manifest_path(row["xyz"], manifest_path.parent, workspace.root)
        # Multiwfn falls back to MO 1 for an out-of-range index, so check the range first
        orbital_ranges[row["key"]] = check_orbital_range(molden, orbitals)

    binary = resolve_multiwfn(arguments.get("multiwfn"))
    output_relative, output = _run_dir(workspace, "orbital-prepare", arguments.get("output_dir"))
    preview = bool(arguments.get("preview"))
    request = {
        "stage": "prepare",
        "workspace_root": str(workspace.root),
        "output_dir": str(output),
        "manifest": str(manifest_path),
        "rows": [
            {"key": row["key"],
             "xyz": str(resolve_manifest_path(row["xyz"], manifest_path.parent, workspace.root)),
             "molden": str(resolve_manifest_path(row["molden"], manifest_path.parent, workspace.root))}
            for row in rows
        ],
        "orbitals": orbitals,
        "tracked_last": tracked_last,
        "reference_cube": str(reference),
        "grid": {"origin": grid["origin"].tolist(), "delta": grid["delta"].tolist(), "counts": list(grid["counts"])},
        "orbital_ranges": orbital_ranges,
        "min_overlap": float(arguments.get("min_overlap") or DEFAULT_MIN_OVERLAP),
        "multiwfn": str(binary),
        "preview": preview,
        "fixture": fixture,
        "plugin_version": context.plugin_version,
    }
    timeout = int(arguments.get("timeout_s") or min(21600, 300 + 25 * len(rows) * len(orbitals)))
    title = "Common-grid orbital cubes, aligned tracked orbitals and tracking diagnostics"
    return _launch(context, arguments, "prepare", request, timeout, output_relative, title,
                   _prepare_artifacts(output_relative, title, preview, tracked_last))


def build_display_frames(context, arguments):
    workspace = _workspace(context)
    fixture = None
    if arguments.get("example"):
        arguments, fixture = _apply_example(context, workspace, "frames", arguments)
    for key in ("manifest", "aligned_dir"):
        if not arguments.get(key):
            fail("missing_arguments",
                 f"{key} is required. Pass manifest and aligned_dir, or example=\"fixture\" to run the bundled "
                 f"example.", "input_validation")
    manifest_path = workspace.input(arguments["manifest"], must_exist=True)
    rows = parse_manifest(manifest_path.read_text())
    aligned_dir = workspace.resolve(arguments["aligned_dir"], must_exist=True)
    tracked_last = int(arguments.get("tracked_last") or 3)
    iso = float(arguments.get("iso") or DEFAULT_ISO)
    if iso <= 0:
        fail("invalid_isovalue", "iso must be positive (signed orbital amplitude in a.u.).", "input_validation")
    display_frames = int(arguments.get("frames") or DEFAULT_DISPLAY_FRAMES)
    if display_frames < 2:
        fail("invalid_frames", "frames must be at least 2 display samples.", "input_validation")
    upsample = int(arguments.get("upsample") or 1)
    if not 1 <= upsample <= 4:
        fail("invalid_upsample", "upsample must be an integer in [1, 4].", "input_validation")

    geometry_rows = []
    for row in rows:
        xyz = resolve_manifest_path(row["xyz"], manifest_path.parent, workspace.root)
        if not xyz.is_file():
            fail("missing_geometry", f"{row['key']}: {row['xyz']} does not exist.", "input_validation")
        cubes = [str(aligned_dir / f"{row['key']}_SOM{j}.cub") for j in range(1, tracked_last + 1)]
        missing = [c for c in cubes if not Path(c).is_file()]
        if missing:
            fail("missing_aligned_cube",
                 f"{row['key']}: missing aligned cube(s) {[Path(m).name for m in missing]} in "
                 f"{aligned_dir.name}. Run prepare_orbital_cubes first, with the same tracked_last.", "input_validation")
        geometry_rows.append({"key": row["key"], "xyz": str(xyz), "cubes": cubes})

    output_relative, output = _run_dir(workspace, "orbital-frames", arguments.get("output_dir"))
    preview = bool(arguments.get("preview"))
    request = {
        "stage": "frames",
        "workspace_root": str(workspace.root),
        "output_dir": str(output),
        "geometries": geometry_rows,
        "iso": iso,
        "unit": "bohr",
        "display_frames": display_frames,
        "upsample": upsample,
        "bond_factor": float(arguments.get("bond_factor") or DEFAULT_BOND_FACTOR),
        "substrate_indices": [int(i) for i in (arguments.get("substrate_indices") or [])],
        "brown_fragment": arguments.get("brown_fragment"),
        "min_overlap": float(arguments.get("min_overlap") or DEFAULT_MIN_OVERLAP),
        "preview": preview,
        "fixture": fixture,
        "plugin_version": context.plugin_version,
    }
    timeout = int(arguments.get("timeout_s") or min(21600, 900 + 90 * display_frames))
    title = "path.json and view_*.npz display meshes"
    return _launch(context, arguments, "frames", request, timeout, output_relative, title,
                   _frames_artifacts(output_relative, title, preview))


def render_orbitals(context, arguments):
    workspace = _workspace(context)
    fixture = None
    if arguments.get("example"):
        arguments, fixture = _apply_example(context, workspace, "render", arguments)
    if not arguments.get("meshes_dir"):
        fail("missing_arguments",
             "meshes_dir is required. Pass meshes_dir, or example=\"fixture\" to run the bundled example.",
             "input_validation")
    preview = bool(arguments.get("preview"))
    meshes_dir = workspace.resolve(arguments["meshes_dir"], must_exist=True)
    if not any(meshes_dir.glob("view_*.npz")):
        fail("missing_meshes",
             f"{arguments['meshes_dir']} has no view_*.npz. Run build_display_frames first.", "input_validation")
    mode = arguments.get("mode") or "preview"
    camera = arguments.get("camera") or "fixed"
    width = int(arguments.get("width") or 1920)
    if width < 320 or width % 2:
        fail("invalid_width", "width must be an even integer of at least 320 (H.264 needs even dimensions).",
             "input_validation")
    fps = int(arguments.get("fps") or 30)
    duration = float(arguments.get("duration") or 20.0)
    if fps < 1 or duration <= 0:
        fail("invalid_timing", "fps and duration must be positive.", "input_validation")
    frame_count = max(1, int(round(fps * duration)))
    samples = int(arguments.get("samples") or 16)
    blender = ffmpeg = None
    ffmpeg_note = None
    if not preview:
        blender = resolve_blender(arguments.get("blender"))
        if mode in ("preview", "production"):
            try:
                ffmpeg = resolve_ffmpeg(arguments.get("ffmpeg"))
            except Exception as error:
                if not arguments.get("allow_no_ffmpeg"):
                    fail("ffmpeg_unavailable",
                         f"{error} Pass allow_no_ffmpeg=true to render the PNG sequence without the H.264 encode.",
                         "readiness")
                ffmpeg_note = str(error)
        else:
            # a still never encodes, but the request should still record which ffmpeg this machine has
            try:
                ffmpeg = resolve_ffmpeg(arguments.get("ffmpeg"))
                ffmpeg_note = "resolved but not used: mode=stills renders single frames without an encode"
            except Exception as error:
                ffmpeg = None
                ffmpeg_note = f"not needed for mode=stills and not found: {error}"

    still_frames = arguments.get("still_frames") or sorted({1, max(1, frame_count // 2), frame_count})
    still_frames = [int(f) for f in still_frames]
    if mode == "stills" and any(f < 1 or f > frame_count for f in still_frames):
        fail("invalid_still_frames",
             f"still_frames {still_frames} must lie within 1..{frame_count}.", "input_validation")

    output_relative, output = _run_dir(workspace, "orbital-render", arguments.get("output_dir"))
    request = {
        "stage": "render",
        "workspace_root": str(workspace.root),
        "output_dir": str(output),
        "meshes_dir": str(meshes_dir),
        "mode": mode,
        "camera": camera,
        "width": width,
        "samples": samples,
        "fps": fps,
        "duration": duration,
        "frame_count": frame_count,
        "still_frames": still_frames,
        "scale": float(arguments.get("scale") or 0.0),
        "style": arguments.get("style") or "studio",
        "opacity": float(arguments.get("opacity") or 0.32),
        "tilt": float(arguments.get("tilt") if arguments.get("tilt") is not None else -43.0),
        "pitch": float(arguments.get("pitch") if arguments.get("pitch") is not None else 21.0),
        "azimuth": float(arguments.get("azimuth") if arguments.get("azimuth") is not None else -14.0),
        "rock_angle": float(arguments.get("rock_angle") if arguments.get("rock_angle") is not None else 12.0),
        "crf": int(arguments.get("crf") or 16),
        "blender": str(blender) if blender else None,
        "ffmpeg": str(ffmpeg) if ffmpeg else None,
        "ffmpeg_used": mode in ("preview", "production") and bool(ffmpeg),
        "ffmpeg_note": ffmpeg_note,
        "preview": preview,
        "fixture": fixture,
        "plugin_version": context.plugin_version,
    }
    per_frame = 3 if samples <= 32 else 6
    timeout = int(arguments.get("timeout_s") or min(86400, 900 + per_frame * frame_count))
    title = "Blender scene, PNG frames and H.264 animation of the tracked orbitals"
    will_encode = mode in ("preview", "production") and bool(ffmpeg)
    return _launch(context, arguments, "render", request, timeout, output_relative, title,
                   _render_artifacts(output_relative, title, preview, mode, still_frames, will_encode))
