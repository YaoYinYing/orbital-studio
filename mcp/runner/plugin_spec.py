from levin_plugin_sdk import Plugin, PythonRuntime, RuntimeCommand

plugin = Plugin(
    id="orbital-studio",
    version="0.2.0",
    display_name="Orbital Studio",
    description=(
        "Turn a sequence of ORCA wavefunctions on one common grid into a tracked, phase-aligned "
        "molecular-orbital animation: common-grid signed cubes, Procrustes subspace alignment with an "
        "identity gate, display-frame isosurfaces, and Blender/Cycles stills, previews and H.264 renders."
    ),
    server_name="runner",
    runtime=PythonRuntime(
        id="runner",
        python="3.12",
        project="./mcp/runner",
        cache_key="runner",
        packages=("numpy==2.5.0", "scikit-image==0.26.0"),
        sources=(),
        install=(
            RuntimeCommand(
                command="${python}",
                args=("./mcp/runner/setup_runtime.py",),
                timeout_ms=600000,
                idle_timeout_ms=60000,
            ),
        ),
        verify=("python", "-c", "import numpy, skimage, scipy; print(numpy.__version__, skimage.__version__)"),
        note=(
            "Control plane only. Multiwfn (freeware, closed source), Blender and ffmpeg are operator-installed "
            "and never bundled; the plugin resolves them per call from arguments, environment variables or "
            "standard install locations."
        ),
    ),
    author="Levin Project",
    category="Chemistry",
    capabilities=(
        "molecular orbital visualization",
        "isosurface",
        "Multiwfn",
        "Blender",
        "ORCA wavefunction",
        "animation",
    ),
    local_supported=True,
    remote_ssh=False,
    skills="./skills",
)


def schema(properties, required):
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


workspace = {"type": "string", "minLength": 1, "description": "Absolute path to a real project workspace."}
manifest = {
    "type": "string",
    "minLength": 1,
    "description": (
        "Workspace-relative CSV under inputs/ with columns key,xyz,molden (one row per sampled geometry). "
        "Paths inside it resolve against the manifest's own directory."
    ),
}
binary_hint = {"type": "string", "minLength": 1, "description": "Optional explicit executable path."}

plugin.metadata_probe(
    "preflight",
    description=(
        "Report which Multiwfn, Blender and ffmpeg the plugin would use, their versions, and the managed "
        "Python dependencies. Read-only; never runs a cube export or a render."
    ),
    handler="adapter:preflight",
    timeout_ms=60000,
    input_schema=schema({"multiwfn": binary_hint, "blender": binary_hint, "ffmpeg": binary_hint}, []),
    success_fixture={},
)

plugin.metadata_probe(
    "inspect_diagnostics",
    description=(
        "Read an orbital tracking diagnostics CSV produced by prepare_orbital_cubes and report whether the "
        "tracked orbital set is continuous (min aligned overlap, subspace singular values, flagged frames). "
        "Pure parsing; no execution."
    ),
    handler="adapter:inspect_diagnostics",
    input_schema=schema(
        {
            "workspace_dir": workspace,
            "diagnostics": {"type": "string", "minLength": 1,
                            "description": "Workspace-relative orbital_tracking_diagnostics.csv."},
            "min_overlap": {"type": "number", "minimum": 0.1, "maximum": 1.0,
                            "description": "Overlap threshold below which a frame fails the identity gate (default 0.8)."},
        },
        ["workspace_dir", "diagnostics"],
    ),
    success_fixture={"workspace_dir": ".", "diagnostics": "inputs/example/orbital_tracking_diagnostics.csv"},
)

plugin.background_tool(
    "prepare_orbital_cubes",
    description=(
        "Export a signed orbital subspace for every sampled geometry onto ONE common voxel grid with "
        "Multiwfn (menu 5>4>orbital>8>reference cube>2), align it across geometries by Procrustes subspace "
        "rotation with phase fixing, and return per-frame tracking diagnostics. Rejects orbital indices "
        "outside the wavefunction's MO range and fails the identity gate instead of returning a path that "
        "mixes orbitals."
    ),
    handler="adapter:prepare_orbital_cubes",
    input_schema=schema(
        {
            "manifest": manifest,
            "orbitals": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "items": {"type": "integer", "minimum": 1},
                "description": (
                    "1-based orbital indices forming the tracked subspace, ascending. Include the mixing "
                    "partner of a near-degenerate pair, e.g. [213,214,215,216,217] for three alpha SOMO(S). "
                    "Indices outside the wavefunction's own MO range fail with orbital_index_out_of_range "
                    "and name the available range: Multiwfn would otherwise fall back to MO 1 silently."
                ),
            },
            "reference_cube": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "Workspace-relative cube file whose voxel grid (origin, delta, counts) every export "
                    "reuses. One existing cube from an earlier run is enough."
                ),
            },
            "tracked_last": {
                "type": "integer",
                "minimum": 1,
                "maximum": 12,
                "description": "How many trailing orbitals of the subspace become tracked SOM*.cub files (default 3).",
            },
            "min_overlap": {"type": "number", "minimum": 0.1, "maximum": 1.0,
                           "description": "Identity-gate threshold on the aligned overlap diagonal (default 0.8)."},
            "example": {
                "type": "string",
                "enum": ["fixture"],
                "description": (
                    "Materialize the bundled inputs/example fixtures into the workspace inputs/example/ and "
                    "use them. Repeatable: the copy is made writable, so a second call overwrites it instead "
                    "of failing. Materializing is a workspace side effect that also happens with "
                    "preview=true. Schema/contract fixture (16^3 grid, synthetic Molden), not production data."
                ),
            },
            "preview": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Validate the arguments and return the plan as a dry run: no Multiwfn export, no Blender "
                    "process, nothing written except plan.json and result.json."
                ),
            },
            "multiwfn": binary_hint,
            "timeout_s": {"type": "integer", "minimum": 30, "maximum": 86400},
        },
        [],
    ),
    compute_class="cpu",
    success_fixture={"workspace_dir": ".", "example": "fixture", "preview": True},
)

plugin.background_tool(
    "build_display_frames",
    description=(
        "Build path.json (explicit geometry list, isovalue, per-geometry bond drawing weights, scaffold "
        "fragment) from the aligned tracked cubes and resample it into cosine-eased display meshes "
        "(view_*.npz) with marching cubes, optionally trilinearly upsampled for a rounder surface."
    ),
    handler="adapter:build_display_frames",
    input_schema=schema(
        {
            "manifest": manifest,
            "aligned_dir": {
                "type": "string",
                "minLength": 1,
                "description": "Directory holding <key>_SOM<n>.cub from prepare_orbital_cubes.",
            },
            "tracked_last": {"type": "integer", "minimum": 1, "maximum": 12,
                            "description": "Must match the prepare run: how many SOM<n>.cub per geometry (default 3)."},
            "iso": {"type": "number", "exclusiveMinimum": 0,
                    "description": "Signed orbital amplitude isovalue in a.u. (default 0.045; too low fuses lobes)."},
            "frames": {"type": "integer", "minimum": 2, "maximum": 400,
                       "description": "Display samples after cosine-eased resampling (default 76)."},
            "upsample": {"type": "integer", "minimum": 1, "maximum": 4,
                        "description": "Trilinear pre-resampling before marching cubes; 1 = raw grid, 2 rounds off voxel steps."},
            "bond_factor": {"type": "number", "minimum": 1.0, "maximum": 2.0,
                            "description": "Covalent-radius sum multiplier for the drawing bonds (default 1.30)."},
            "substrate_indices": {
                "type": "array", "items": {"type": "integer", "minimum": 1},
                "description": (
                    "1-based substrate atoms; their carbons keep the default carbon material. Scaffold "
                    "carbons (all other C) get the second fragment colour. Omit to colour no carbon separately."
                ),
            },
            "brown_fragment": {
                "type": "array", "items": {"type": "integer", "minimum": 0},
                "description": "Explicit 0-based scaffold atom indices; overrides substrate_indices.",
            },
            "min_overlap": {"type": "number", "minimum": 0.1, "maximum": 1.0,
                            "description": "Adjacent-geometry identity check inside the resampling (default 0.8)."},
            "example": {
                "type": "string",
                "enum": ["fixture"],
                "description": (
                    "Materialize the bundled inputs/example fixtures into the workspace inputs/example/ and "
                    "use them. Repeatable: the copy is made writable, so a second call overwrites it instead "
                    "of failing. Materializing is a workspace side effect that also happens with "
                    "preview=true. Schema/contract fixture (16^3 grid, synthetic Molden), not production data."
                ),
            },
            "preview": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Validate the arguments and return the plan as a dry run: no Multiwfn export, no Blender "
                    "process, nothing written except plan.json and result.json."
                ),
            },
            "timeout_s": {"type": "integer", "minimum": 30, "maximum": 86400},
        },
        [],
    ),
    compute_class="cpu",
    success_fixture={"workspace_dir": ".", "example": "fixture", "preview": True},
)

plugin.background_tool(
    "render_orbitals",
    description=(
        "Build the Blender/Cycles scene from the display meshes and render stills, a short preview or the "
        "full animation: orthographic studio camera, translucent Fresnel lobes, sphere-and-rod atoms, "
        "#EEEEEE camera-ray background, fixed/turntable/PyMOL-style rock camera, optional H.264 encode. "
        "scale=0 frames automatically by mode: 4.1x the molecule radius for stills, 15.4 A for animations."
    ),
    handler="adapter:render_orbitals",
    input_schema=schema(
        {
            "meshes_dir": {"type": "string", "minLength": 1,
                           "description": "Directory holding view_*.npz from build_display_frames."},
            "mode": {"type": "string", "enum": ["stills", "preview", "production"], "default": "preview"},
            "camera": {
                "type": "string",
                "enum": ["fixed", "turntable", "rock"],
                "default": "fixed",
                "description": (
                    "fixed = holds the staged view; turntable = one full turn over the duration; "
                    "rock = PyMOL-style wobble about the vertical screen axis."
                ),
            },
            "width": {"type": "integer", "minimum": 320, "maximum": 7680,
                      "description": "Render width in pixels, even (height = width * 9/16; default 1920)."},
            "samples": {"type": "integer", "minimum": 1, "maximum": 1024,
                        "description": "Cycles samples per pixel (default 16; 64 for hero stills)."},
            "duration": {"type": "number", "exclusiveMinimum": 0, "maximum": 600,
                         "description": "Animation length in seconds (default 20). Display samples span it evenly."},
            "fps": {"type": "integer", "minimum": 1, "maximum": 60, "description": "Frames per second (default 30)."},
            "still_frames": {"type": "array", "items": {"type": "integer", "minimum": 1},
                             "description": "Frames to render in mode=stills (default: first, middle, last)."},
            "scale": {"type": "number", "minimum": 0,
                      "description": "Orthographic width in angstroms; 0 selects 15.4 (animation) or 4.1x the molecule radius (still)."},
            "style": {"type": "string", "enum": ["studio", "glass", "opaque"], "default": "studio"},
            "opacity": {"type": "number", "minimum": 0.05, "maximum": 1.0, "default": 0.32},
            "tilt": {"type": "number", "minimum": -180, "maximum": 180},
            "pitch": {"type": "number", "minimum": -180, "maximum": 180},
            "azimuth": {"type": "number", "minimum": -180, "maximum": 180},
            "rock_angle": {"type": "number", "minimum": 0, "maximum": 45,
                           "description": "Amplitude of the rock camera in degrees (default 12)."},
            "crf": {"type": "integer", "minimum": 0, "maximum": 51,
                    "description": "libx264 quality for the encode (default 16, lower is better)."},
            "allow_no_ffmpeg": {"type": "boolean", "default": False,
                                "description": "Render the PNG sequence and .blend even when ffmpeg is missing."},
            "example": {
                "type": "string",
                "enum": ["fixture"],
                "description": (
                    "Materialize the bundled inputs/example fixtures into the workspace inputs/example/ and "
                    "use them. Repeatable: the copy is made writable, so a second call overwrites it instead "
                    "of failing. Materializing is a workspace side effect that also happens with "
                    "preview=true. Schema/contract fixture (16^3 grid, synthetic Molden), not production data."
                ),
            },
            "preview": {
                "type": "boolean",
                "default": False,
                "description": (
                    "Validate the arguments and return the plan as a dry run: no Multiwfn export, no Blender "
                    "process, nothing written except plan.json and result.json."
                ),
            },
            "blender": binary_hint,
            "ffmpeg": binary_hint,
            "timeout_s": {"type": "integer", "minimum": 30, "maximum": 172800},
        },
        [],
    ),
    compute_class="cpu",
    success_fixture={"workspace_dir": ".", "example": "fixture", "preview": True},
)
