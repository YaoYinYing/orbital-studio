"""Background worker for the three Orbital Studio stages.

The SDK supervisor starts this process with the request JSON as the last
argument and decides the job verdict from the exit code. The worker writes a
``result.json`` next to its outputs and prints one line per stage transition, so
the job log shows progress without polling.

Stages: ``prepare`` (common-grid cube export + subspace alignment) ->
``frames`` (path.json + display meshes) -> ``render`` (Blender scene, frames,
H.264). Each stage reads only the previous stage's declared outputs.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

RUNNER = Path(__file__).resolve().parent
VENDOR = Path(__file__).resolve().parents[2] / ".levin-plugin" / "vendor" / "python"
# The SDK supervisor already exports PYTHONPATH; adding the vendored SDK keeps a direct
# `python worker.py request.json` invocation working for manual and regression runs.
sys.path[:0] = [str(RUNNER), str(RUNNER / "pipeline"), str(VENDOR)]

import numpy as np  # noqa: E402

from domain import (  # noqa: E402
    align_subspace,
    assert_same_grid,
    bond_pairs,
    brown_fragment,
    check_orbital_range,
    cube_menu_script,
    diagnostics_csv,
    read_cube_field,
    read_cube_header,
    read_xyz,
    relative_paths,
    union_bonds,
    write_cube,
)

RUN_TIMEOUT = 3600


def log(message: str) -> None:
    print(f"[orbital-studio] {message}", flush=True)


def write_result(output: Path, payload: dict) -> dict:
    payload = {"ok": True, **payload}
    (output / "result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def run_command(argv, cwd=None, timeout=RUN_TIMEOUT, stdin_text=None, env=None):
    log("$ " + " ".join(str(a) for a in argv[:8]) + (" ..." if len(argv) > 8 else ""))
    result = subprocess.run(
        [str(a) for a in argv], cwd=str(cwd) if cwd else None, input=stdin_text, text=True,
        capture_output=True, timeout=timeout, env=env,
    )
    if result.returncode != 0:
        log(f"exit {result.returncode}; stderr tail: {result.stderr[-400:]}")
    return result


# ---------------------------------------------------------------- stage 1

def export_cube(multiwfn: Path, molden: Path, orbital: int, reference_cube: Path, target: Path,
                work_dir: Path) -> None:
    """One signed orbital on the reference voxel grid via Multiwfn's menu sequence."""
    script = cube_menu_script(orbital, reference_cube)
    work_dir.mkdir(parents=True, exist_ok=True)
    stale = work_dir / "MOvalue.cub"
    if stale.exists():
        stale.unlink()
    result = run_command([multiwfn, molden], cwd=work_dir, stdin_text=script)
    if not stale.exists():
        raise RuntimeError(
            f"Multiwfn produced no MOvalue.cub for orbital {orbital} of {molden.name} "
            f"(exit {result.returncode}). stdout tail: {result.stdout[-400:]}")
    target.parent.mkdir(parents=True, exist_ok=True)
    stale.replace(target)


def stage_prepare(request: dict, output: Path) -> dict:
    multiwfn = Path(request["multiwfn"])
    reference_cube = Path(request["reference_cube"])
    orbitals = [int(o) for o in request["orbitals"]]
    tracked_last = int(request["tracked_last"])
    min_overlap = float(request["min_overlap"])
    grid = read_cube_header(reference_cube)
    cubes_dir = output / "cubes"
    aligned_dir = output / "aligned"
    cubes_dir.mkdir(parents=True, exist_ok=True)
    aligned_dir.mkdir(parents=True, exist_ok=True)
    work_dir = output / ".multiwfn-work"

    keys, frame_fields, exported, reused = [], {}, 0, 0
    orbital_ranges = {}
    for row in request["rows"]:
        key = row["key"]
        keys.append(key)
        # Re-checked here as well: the adapter validates before submitting, but a hand-written
        # request must not reach Multiwfn with an index the wavefunction does not have.
        orbital_ranges[key] = check_orbital_range(row["molden"], orbitals)
        fields = []
        for orbital in orbitals:
            cube = cubes_dir / f"{key}_mo{orbital}.cub"
            if cube.exists():
                reused += 1
            else:
                log(f"{key}: orbital {orbital} -> {cube.name}")
                export_cube(multiwfn, Path(row["molden"]), orbital, reference_cube, cube, work_dir)
                exported += 1
            assert_same_grid(grid, read_cube_header(cube), cube.name)
            fields.append(read_cube_field(cube))
        frame_fields[key] = np.stack(fields)
        log(f"{key}: {len(fields)} orbital field(s) on the reference grid")

    log(f"aligning {len(keys)} frames over {orbitals}")
    aligned = align_subspace(frame_fields, keys, orbitals, tracked_last, min_overlap)
    head = (Path(reference_cube).read_text().splitlines())[: 6 + abs(grid["natoms"])]
    for key in keys:
        for j in range(tracked_last):
            write_cube(aligned_dir / f"{key}_SOM{j + 1}.cub", head, aligned["aligned"][key][j])
    (output / "orbital_tracking_diagnostics.csv").write_text(
        diagnostics_csv(aligned["rows"], tracked_last), encoding="utf-8")
    summary = aligned["summary"]
    payload = {
        "stage": "prepare",
        "frames": len(keys),
        "orbitals": orbitals,
        "orbital_ranges": orbital_ranges,
        "tracked_last": tracked_last,
        "cubes_exported": exported,
        "cubes_reused": reused,
        "reference_cube": str(Path(request["reference_cube"])),
        "grid": {"counts": list(grid["counts"]), "origin": grid["origin"].tolist(), "delta": grid["delta"].tolist()},
        "aligned_dir": "aligned",
        "diagnostics": "orbital_tracking_diagnostics.csv",
        "tracking": summary,
        "next": "build_display_frames with aligned_dir=outputs/<this run>",
    }
    if not summary["identity_gate_passed"]:
        payload["ok"] = False
        payload["error"] = {
            "code": "identity_gate_failed",
            "message": (
                "The aligned overlap diagonal falls below the threshold "
                f"({min_overlap}) on frame(s) {summary['flagged_frames']}. Canonical orbital order is not a "
                "tracked identity across these geometries and interpolating would animate a different orbital. "
                "Stop here: widen the subspace (include the mixing partner), reduce the geometry step, or cut "
                "the path at the discontinuity. Do not render across it."
            ),
            "stage": "alignment",
        }
    log(f"identity gate: passed={summary['identity_gate_passed']} "
        f"min_aligned_overlap={summary['min_aligned_overlap']}")
    return payload


# ---------------------------------------------------------------- stage 2

def stage_frames(request: dict, output: Path) -> dict:
    from frames import run as build_frames

    geometries = request["geometries"]
    iso = float(request["iso"])
    bond_factor = float(request["bond_factor"])
    elements0 = None
    frame_pairs = []
    for geometry in geometries:
        elements, xyz = read_xyz(geometry["xyz"])
        if elements0 is None:
            elements0 = elements
        elif elements != elements0:
            raise RuntimeError(f"{geometry['key']}: atom ordering differs from the first geometry.")
        frame_pairs.append(bond_pairs(xyz, elements, bond_factor))
    union, weights = union_bonds(frame_pairs)
    explicit = request.get("brown_fragment")
    brown = [int(i) for i in explicit] if explicit else brown_fragment(elements0, request.get("substrate_indices"))
    # Relative to path.json, so a saved run folder can be moved or archived and still resolve.
    relative_cubes = [relative_paths(geometry["cubes"], output) for geometry in geometries]
    spec = {
        "unit": request["unit"],
        "iso": iso,
        "frames": relative_cubes,
        "bonds": [[int(i), int(j), weights[k]] for k, (i, j) in enumerate(union)],
        "brown_fragment": brown,
    }
    spec_path = output / "path.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    log(f"path.json: {len(geometries)} geometries, {len(union)} bonds, {len(brown)} scaffold carbons")

    meshes = output / "meshes"
    summary = build_frames(spec_path, meshes, display_frames=int(request["display_frames"]),
                           upsample=int(request["upsample"]), min_overlap=float(request["min_overlap"]))
    return {
        "stage": "frames",
        "path_spec": "path.json",
        "cube_paths": "relative to path.json",
        "first_frame_cubes": relative_cubes[0] if relative_cubes else [],
        "meshes_dir": "meshes",
        "bonds": len(union),
        "scaffold_carbons": len(brown),
        **summary,
        "next": "render_orbitals with meshes_dir=outputs/<this run>/meshes",
    }


# ---------------------------------------------------------------- stage 3

def stage_render(request: dict, output: Path) -> dict:
    blender = Path(request["blender"])
    studio = RUNNER / "pipeline" / "studio.py"
    blend = output / "orbital_studio.blend"
    argv = [
        blender, "-b", "--factory-startup", "--python-exit-code", "1", "--python", studio, "--",
        request["meshes_dir"], blend,
        "--mode", request["mode"],
        "--camera", request["camera"],
        "--width", str(request["width"]),
        "--samples", str(request["samples"]),
        "--duration", str(request["duration"]),
        "--fps", str(request["fps"]),
        "--style", request["style"],
        "--opacity", str(request["opacity"]),
        "--tilt", str(request["tilt"]),
        "--pitch", str(request["pitch"]),
        "--azimuth", str(request["azimuth"]),
        "--rock-angle", str(request["rock_angle"]),
    ]
    if request["scale"]:
        argv += ["--scale", str(request["scale"])]
    result = run_command(argv, timeout=3600)
    if not blend.is_file():
        raise RuntimeError(f"Blender did not write {blend}. stdout tail: {result.stdout[-600:]}")

    display_samples = len(sorted(Path(request["meshes_dir"]).glob("view_*.npz")))
    payload = {
        "stage": "render",
        "display_samples": display_samples,
        "mode": request["mode"],
        "camera": request["camera"],
        "blend": blend.name,
        "width": request["width"],
        "height": round(request["width"] * 9 / 16),
        "samples": request["samples"],
        "fps": request["fps"],
        "duration": request["duration"],
        "frame_count": request["frame_count"],
        "ortho_scale": (
            request["scale"] if request["scale"] else
            ("auto: 4.1 x molecule radius (stills)" if request["mode"] == "stills"
             else "auto: 15.4 A (animation)")),
    }
    if display_samples and request["frame_count"] < display_samples:
        payload.setdefault("warnings", []).append(
            f"{request['frame_count']} render frames for {display_samples} display samples: some samples are "
            f"skipped. Increase duration*fps to at least {display_samples} frames to show every sample.")
    if request["mode"] == "stills":
        stills = output / "stills"
        stills.mkdir(exist_ok=True)
        written = []
        for frame in request["still_frames"]:
            out = stills / "still_####"
            render = run_command([blender, "-b", str(blend), "-o", str(out), "-f", str(frame)], timeout=3600)
            png = stills / f"still_{frame:04d}.png"
            if not png.is_file():
                raise RuntimeError(f"Blender wrote no still for frame {frame}. stderr tail: {render.stderr[-400:]}")
            written.append(str(png.relative_to(output)))
            log(f"still frame {frame} -> {png.name}")
        payload["stills"] = written
        return payload

    frames_dir = output / "renders"
    frames_dir.mkdir(exist_ok=True)
    prefix_name = "preview_" if request["mode"] == "preview" else "prod_"
    render = run_command([blender, "-b", str(blend), "-o", str(frames_dir / (prefix_name + "####")),
                          "-a"], timeout=86400)
    frames = sorted(frames_dir.glob("*.png"))
    payload["renders_dir"] = "renders"
    payload["rendered_frames"] = len(frames)
    if not frames:
        raise RuntimeError(f"Blender rendered no frames. stderr tail: {render.stderr[-600:]}")

    if request.get("ffmpeg"):
        name = "preview.mp4" if request["mode"] == "preview" else "animation.mp4"
        movie = output / name
        encode = run_command([
            Path(request["ffmpeg"]), "-y", "-framerate", str(request["fps"]),
            "-start_number", "1", "-i", str(frames_dir / f"{prefix_name}%04d.png"),
            "-c:v", "libx264", "-crf", str(request["crf"]), "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(movie),
        ], timeout=7200)
        if not movie.is_file():
            raise RuntimeError(f"ffmpeg wrote no {movie.name}. stderr tail: {encode.stderr[-400:]}")
        payload["movie"] = name
        payload["movie_bytes"] = movie.stat().st_size
        # the encode names frames by their index: the png prefix is per-frame, so verify the count
        if payload["rendered_frames"] < request["frame_count"]:
            payload.setdefault("warnings", []).append(
                f"rendered {payload['rendered_frames']} of {request['frame_count']} planned frames")
    else:
        payload["movie"] = None
        payload["warnings"] = ["No ffmpeg: the PNG sequence and the .blend were produced, no H.264 file was."]
    return payload


# ---------------------------------------------------------------- entry

STAGES = {"prepare": stage_prepare, "frames": stage_frames, "render": stage_render}


def dry_run(request: dict, output: Path) -> dict:
    """Validate-and-plan path: no Multiwfn export, no Blender process, no subprocess at all."""
    stage = request["stage"]
    plan = {"stage": stage, "dry_run": True}
    if stage == "prepare":
        plan.update({
            "frames": len(request["rows"]),
            "keys": [row["key"] for row in request["rows"]],
            "orbitals": request["orbitals"],
            "tracked_last": request["tracked_last"],
            "orbital_ranges": request.get("orbital_ranges"),
            "cubes_to_export": len(request["rows"]) * len(request["orbitals"]),
            "reference_cube": request["reference_cube"],
            "multiwfn": request["multiwfn"],
            "would_write": ["cubes/<key>_mo<orbital>.cub", "aligned/<key>_SOM<n>.cub",
                            "orbital_tracking_diagnostics.csv", "result.json"],
        })
    elif stage == "frames":
        plan.update({
            "geometries": len(request["geometries"]),
            "keys": [g["key"] for g in request["geometries"]],
            "iso": request["iso"],
            "display_frames": request["display_frames"],
            "upsample": request["upsample"],
            "bond_factor": request["bond_factor"],
            "would_write": ["path.json", "meshes/view_###.npz", "result.json"],
        })
    else:
        plan.update({
            "mode": request["mode"],
            "camera": request["camera"],
            "width": request["width"],
            "height": round(request["width"] * 9 / 16),
            "samples": request["samples"],
            "fps": request["fps"],
            "duration": request["duration"],
            "frame_count": request["frame_count"],
            "still_frames": request["still_frames"],
            "meshes_dir": request["meshes_dir"],
            "blender": request["blender"],
            "ffmpeg": request["ffmpeg"],
            "would_write": ["orbital_studio.blend", "renders/ or stills/", "animation.mp4 or preview.mp4", "result.json"],
        })
    plan["note"] = (
        "Dry run: the arguments passed validation and nothing was executed. Drop preview=true to run the stage."
    )
    if request.get("fixture"):
        plan["fixture"] = request["fixture"]
    (output / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return plan


def main() -> int:
    request_path = Path(sys.argv[-1])
    request = json.loads(request_path.read_text(encoding="utf-8"))
    output = Path(request["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    stage = request["stage"]
    if stage not in STAGES:
        print(f"unknown stage {stage!r}", file=sys.stderr)
        return 2
    started = time.time()
    if request.get("preview"):
        plan = dry_run(request, output)
        write_result(output, {"ok": True, **plan, "elapsed_seconds": 0,
                              "plugin_version": request.get("plugin_version")})
        print("[orbital-studio] dry run: nothing was executed", flush=True)
        return 0
    try:
        payload = STAGES[stage](request, output)
    except Exception as error:  # a stage failure is a job failure, with the reason recorded
        failure = {"ok": False, "stage": stage,
                   "error": {"code": getattr(error, "code", type(error).__name__), "message": str(error),
                             "stage": getattr(error, "stage", stage)}}
        (output / "result.json").write_text(json.dumps(failure, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf-8")
        print(f"[orbital-studio] FAILED {stage}: {error}", flush=True)
        return 1
    payload["elapsed_seconds"] = round(time.time() - started, 1)
    payload["plugin_version"] = request.get("plugin_version")
    write_result(output, payload)
    ok = payload.get("ok", True)
    print(f"[orbital-studio] {stage} done in {payload['elapsed_seconds']}s ok={ok}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
