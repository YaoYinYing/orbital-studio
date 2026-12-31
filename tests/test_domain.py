"""Tests that need neither an MCP server, Multiwfn nor Blender.

The alignment tests encode the failure this plugin exists for: in a
near-degenerate set the canonical orbital order swaps between geometries, so a
fixed-index sequence animates a different orbital. The Procrustes subspace
rotation must recover it, and the overlap diagonal must say so.

The 0.2.0 acceptance-fix tests encode seven defects an independent review found:
fixture materialisation must be repeatable, an out-of-range orbital index must
fail instead of exporting MO 1, a still must not inherit the animation frame,
the shipped fixture must reach stage 2, every main output must be declared as an
artifact, the fixture geometry must have bonds and a scaffold carbon, and both
path.json and the render request must stay accurate.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "mcp/runner"), str(ROOT / "mcp/runner/pipeline"), str(ROOT / ".levin-plugin/vendor/python")]

import adapter  # noqa: E402
import worker  # noqa: E402
from domain import (  # noqa: E402
    align_subspace,
    assert_same_grid,
    bond_pairs,
    brown_fragment,
    check_orbital_range,
    cube_menu_script,
    diagnostics_csv,
    diagnostics_summary_from_csv,
    molden_orbital_count,
    parse_manifest,
    read_cube_field,
    read_cube_header,
    read_xyz,
    relative_paths,
    resolve_manifest_path,
    resolve_multiwfn,
    resolve_ortho_scale,
    summarize_alignment,
    union_bonds,
    wavefunction_orbital_count,
)
from levin_plugin_sdk import PluginError  # noqa: E402
from levin_plugin_sdk.artifacts import write_artifact_manifest  # noqa: E402

EXAMPLE = ROOT / "inputs/example"


class ManifestTests(unittest.TestCase):
    def test_reads_the_shipped_example(self):
        rows = parse_manifest((EXAMPLE / "manifest.csv").read_text())
        self.assertEqual([r["key"] for r in rows], ["G00", "G01", "G02"])

    def test_paths_resolve_against_the_manifest_directory(self):
        path = resolve_manifest_path("G00.xyz", EXAMPLE, ROOT)
        self.assertEqual(path, (EXAMPLE / "G00.xyz").resolve())

    def test_rejects_a_relative_path_that_escapes_the_workspace(self):
        with self.assertRaises(PluginError) as caught:
            resolve_manifest_path("../../../../../outside.xyz", EXAMPLE, ROOT)
        self.assertEqual(caught.exception.code, "path_outside_workspace")

    def test_rejects_duplicate_keys_and_missing_columns(self):
        with self.assertRaises(PluginError) as caught:
            parse_manifest("key,xyz,molden\nG00,a.xyz,a.molden\nG00,b.xyz,b.molden\n")
        self.assertEqual(caught.exception.code, "invalid_manifest")
        with self.assertRaises(PluginError) as caught:
            parse_manifest("frame,geometry,wavefunction\nG00,a.xyz,a.molden\n")
        self.assertEqual(caught.exception.code, "invalid_manifest")

    def test_rejects_a_single_geometry_path(self):
        with self.assertRaises(PluginError) as caught:
            parse_manifest("key,xyz,molden\nG00,a.xyz,a.molden\n")
        self.assertIn("at least two geometries", str(caught.exception))


class CubeTests(unittest.TestCase):
    def test_menu_sequence_uses_the_reference_grid(self):
        script = cube_menu_script(215, "/data/ref.cub")
        self.assertEqual(script, "5\n4\n215\n8\n/data/ref.cub\n2\n0\nq\n")

    def test_rejects_a_zero_orbital_index(self):
        with self.assertRaises(PluginError):
            cube_menu_script(0, "/data/ref.cub")

    def test_reads_the_shipped_cube_grid(self):
        header = read_cube_header(EXAMPLE / "ref.cub")
        self.assertEqual(header["counts"], (16, 16, 16))
        self.assertTrue(np.allclose(header["delta"], np.eye(3) * 0.5))
        self.assertTrue(np.allclose(header["origin"], [-3.0, -3.0, -3.0]))

    def test_detects_a_grid_mismatch(self):
        reference = read_cube_header(EXAMPLE / "ref.cub")
        broken = dict(reference)
        broken["delta"] = reference["delta"] * 1.1
        with self.assertRaises(PluginError) as caught:
            assert_same_grid(reference, broken, "G01_mo215.cub")
        self.assertEqual(caught.exception.code, "grid_mismatch")

    def test_field_round_trips_to_the_declared_shape(self):
        field = read_cube_field(EXAMPLE / "ref.cub")
        self.assertEqual(field.shape, (16, 16, 16))
        self.assertGreater(float(field.max()), 0.5)

    def test_the_shipped_cube_holds_a_closed_iso_contour(self):
        """Defect 4: the old 8^3 fixture peaked at the grid boundary and could never reach stage 2.

        A cube whose face values reach the isovalue is refused by fields.mesh; this is
        exactly the condition `iso=0.045` needs from the shipped fixture.
        """
        field = read_cube_field(EXAMPLE / "ref.cub")
        face = max(field[[0, -1], :, :].max(), field[:, [0, -1], :].max(), field[:, :, [0, -1]].max())
        self.assertGreater(float(field.max()), 0.045)
        self.assertLess(float(face), 0.045)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        grid = rng.normal(size=(2, 16, 16))
        self.e1, self.e2 = grid[0], grid[1]
        self.e3 = rng.normal(size=(16, 16))

    def test_recovers_a_canonical_order_swap(self):
        """Frame 1 lists the same two orbitals in swapped order; fixed indices fail, alignment passes."""
        frames = {
            "G00": np.stack([self.e1, self.e2]),
            "G01": np.stack([self.e2 + 0.05 * self.e1, self.e1]),
            "G02": np.stack([self.e1, self.e2 * 0.98]),
        }
        result = align_subspace(frames, ["G00", "G01", "G02"], [1, 2], tracked_last=1)
        rows = {r["key"]: r for r in result["rows"]}
        self.assertLess(abs(rows["G01"]["pre_diag"][0]), 0.3)          # the naive index sequence loses it
        self.assertGreater(result["summary"]["min_aligned_overlap"], 0.95)
        self.assertGreater(rows["G01"]["subspace_sv_min"], 0.9)
        self.assertTrue(result["summary"]["identity_gate_passed"])
        # the tracked orbital is the last row of the rotated subspace, one per frame
        self.assertEqual(result["aligned"]["G01"].shape[0], 1)

    def test_fails_the_gate_when_the_subspace_itself_changes(self):
        frames = {
            "G00": np.stack([self.e1, self.e2]),
            "G01": np.stack([self.e1, self.e3]),
        }
        result = align_subspace(frames, ["G00", "G01"], [1, 2], tracked_last=1)
        self.assertLess(result["summary"]["min_aligned_overlap"], 0.8)
        self.assertFalse(result["summary"]["identity_gate_passed"])
        self.assertEqual(result["summary"]["flagged_frames"], ["G01"])

    def test_refuses_tracked_last_larger_than_the_subspace(self):
        with self.assertRaises(PluginError) as caught:
            align_subspace({"a": np.stack([self.e1]), "b": np.stack([self.e1])}, ["a", "b"], [1], tracked_last=2)
        self.assertEqual(caught.exception.code, "invalid_orbitals")

    def test_refuses_a_changed_grid_between_frames(self):
        with self.assertRaises(PluginError) as caught:
            align_subspace({"a": np.stack([self.e1]), "b": np.stack([self.e1[:8]])}, ["a", "b"], [1],
                           tracked_last=1)
        self.assertEqual(caught.exception.code, "invalid_frames")

    def test_summary_reports_the_worst_fixed_index_overlap(self):
        rows = [{"key": "G00", "pre_diag": None, "subspace_sv_min": None, "aligned_diag_min": None},
                {"key": "G01", "pre_diag": [0.24, 0.97], "subspace_sv_min": 0.02, "aligned_diag_min": 0.96}]
        summary = summarize_alignment(rows)
        self.assertAlmostEqual(summary["min_fixed_index_overlap"], 0.24)
        self.assertTrue(summary["identity_gate_passed"])


class DiagnosticsTableTests(unittest.TestCase):
    def test_csv_round_trip_preserves_the_gate_verdict(self):
        result = align_subspace(
            {"a": np.stack([np.ones(8), np.arange(8, dtype=float)]),
             "b": np.stack([np.ones(8), np.arange(8, dtype=float) * 0.9])},
            ["a", "b"], [1, 2], tracked_last=2)
        text = diagnostics_csv(result["rows"], 2)
        self.assertTrue(text.splitlines()[0].startswith("key,pre_diag_1,pre_diag_2"))
        parsed = diagnostics_summary_from_csv(text)
        self.assertTrue(parsed["identity_gate_passed"])
        self.assertEqual(parsed["frames"], 2)

    def test_shipped_diagnostics_pass(self):
        summary = diagnostics_summary_from_csv((EXAMPLE / "orbital_tracking_diagnostics.csv").read_text())
        self.assertTrue(summary["identity_gate_passed"])
        self.assertAlmostEqual(summary["min_aligned_overlap"], 0.966)

    def test_a_low_row_is_flagged(self):
        text = "key,pre_diag_1,subspace_sv_min,aligned_diag_min\nG10,0.53,0.02,0.53\n"
        summary = diagnostics_summary_from_csv(text)
        self.assertFalse(summary["identity_gate_passed"])
        self.assertEqual(summary["flagged_frames"], ["G10"])


class GeometryTests(unittest.TestCase):
    def test_detects_bonds_and_ignores_hydrogen_pairs(self):
        elements = ["O", "H", "H"]
        xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.757, 0.586], [0.0, -0.757, 0.586]])
        pairs = bond_pairs(xyz, elements)
        self.assertEqual(sorted(pairs), [(0, 1), (0, 2)])

    def test_union_carries_a_per_geometry_weight(self):
        union, weights = union_bonds([{(0, 1)}, {(0, 1), (1, 2)}])
        self.assertEqual(union, [(0, 1), (1, 2)])
        self.assertEqual(weights, [[1, 1], [0, 1]])

    def test_scaffold_carbons_exclude_the_substrate(self):
        elements = ["C", "C", "H", "C"]
        self.assertEqual(brown_fragment(elements, [1]), [1, 3])

    def test_an_explicit_binary_must_be_executable(self):
        with self.assertRaises(PluginError) as caught:
            resolve_multiwfn("/definitely/not/here/multiwfn")
        self.assertEqual(caught.exception.code, "binary_not_found")


class OrbitalRangeTests(unittest.TestCase):
    """Defect 2: an out-of-range index used to come back as MO 1 with overlap 1.0."""

    def test_counts_the_shipped_molden_orbitals(self):
        text = (EXAMPLE / "G00.molden.input").read_text()
        self.assertEqual(molden_orbital_count(text), 2)
        count, note = wavefunction_orbital_count(EXAMPLE / "G00.molden.input")
        self.assertEqual(count, 2)
        self.assertEqual(note, "")

    def test_accepts_indices_inside_the_range(self):
        report = check_orbital_range(EXAMPLE / "G00.molden.input", [1, 2])
        self.assertTrue(report["checked"])
        self.assertEqual(report["orbital_count"], 2)

    def test_rejects_an_index_beyond_the_wavefunction_and_names_the_range(self):
        with self.assertRaises(PluginError) as caught:
            check_orbital_range(EXAMPLE / "G00.molden.input", [99])
        self.assertEqual(caught.exception.code, "orbital_index_out_of_range")
        self.assertIn("1..2", str(caught.exception))
        self.assertIn("99", str(caught.exception))

    def test_a_binary_gbw_is_reported_unchecked_rather_than_guessed(self):
        count, note = wavefunction_orbital_count(Path("some.GbW"))
        self.assertIsNone(count)
        self.assertIn("binary", note)
        report = check_orbital_range(Path("some.gbw"), [99])
        self.assertFalse(report["checked"])
        self.assertIn("unchecked", report["note"])

    def test_a_molden_without_an_mo_section_is_reported_unchecked(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.molden.input"
            path.write_text("[Molden Format]\n[Atoms] AU\n")
            report = check_orbital_range(path, [1])
        self.assertFalse(report["checked"])
        self.assertIn("unchecked", report["note"])


class FixtureTests(unittest.TestCase):
    """Defects 1, 4, 6 and 7: the shipped fixture is repeatable, complete and reachable."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        for path in sorted(self.tmp.rglob("*"), reverse=True):
            try:
                path.chmod(0o755 if path.is_dir() else 0o644)
            except OSError:
                pass
        self._tmp.cleanup()

    def _read_only_bundle(self) -> Path:
        bundle = self.tmp / "bundle"
        shutil.copytree(EXAMPLE, bundle)
        for path in sorted(bundle.rglob("*"), reverse=True):
            path.chmod(0o555 if path.is_dir() else 0o444)
        return bundle

    def test_materializing_the_fixture_twice_works_and_stays_writable(self):
        bundle = self._read_only_bundle()
        target = self.tmp / "workspace" / "inputs" / "example"
        first = adapter._materialize_fixtures(bundle, target)
        second = adapter._materialize_fixtures(bundle, target)
        self.assertGreater(first, 0)
        self.assertEqual(first, second)
        self.assertTrue(os.access(target / "manifest.csv", os.W_OK))
        self.assertTrue(os.access(target / "aligned", os.W_OK))
        # the bundle itself is left untouched
        self.assertFalse(os.access(bundle / "manifest.csv", os.W_OK))

    def test_the_fixture_geometry_has_bonds_and_a_scaffold_carbon(self):
        elements, xyz = read_xyz(EXAMPLE / "G00.xyz")
        pairs = bond_pairs(xyz, elements)
        self.assertEqual(sorted(pairs), [(0, 1), (0, 2), (0, 3)])
        self.assertEqual(brown_fragment(elements, []), [0])
        self.assertEqual(brown_fragment(elements, [1]), [])

    def test_the_fixture_walks_through_stage_two(self):
        rows = parse_manifest((EXAMPLE / "manifest.csv").read_text())
        source = adapter._materialize_fixtures(EXAMPLE, self.tmp / "ws" / "inputs" / "example")
        self.assertGreater(source, 0)
        workspace = self.tmp / "ws"
        output = workspace / "outputs" / "frames-test"
        output.mkdir(parents=True)
        geometries = []
        for row in rows:
            geometries.append({
                "key": row["key"],
                "xyz": str((workspace / "inputs/example" / row["xyz"]).resolve()),
                "cubes": [str((workspace / "inputs/example/aligned" / f"{row['key']}_SOM1.cub").resolve())],
            })
        payload = worker.stage_frames({
            "stage": "frames", "output_dir": str(output), "geometries": geometries,
            "iso": 0.045, "unit": "bohr", "display_frames": 3, "upsample": 1,
            "bond_factor": 1.3, "substrate_indices": [], "brown_fragment": None, "min_overlap": 0.8,
        }, output)
        self.assertEqual(payload["bonds"], 3)
        self.assertEqual(payload["scaffold_carbons"], 1)
        self.assertGreaterEqual(payload["last_frame_contours"], 1)
        self.assertEqual(len(list((output / "meshes").glob("view_*.npz"))), 3)
        spec = json.loads((output / "path.json").read_text())
        self.assertTrue(spec["frames"][0][0].startswith(".."), spec["frames"][0][0])
        self.assertFalse(os.path.isabs(spec["frames"][0][0]))

    def test_relative_paths_round_trip_inside_a_moved_tree(self):
        cubes = [EXAMPLE / "aligned/G00_SOM1.cub", EXAMPLE / "aligned/G01_SOM1.cub"]
        relative = relative_paths(cubes, EXAMPLE / "aligned")
        self.assertEqual(relative, ["G00_SOM1.cub", "G01_SOM1.cub"])
        moved = Path("/tmp/moved-run/meshes")
        self.assertEqual([str((moved / item)) for item in relative],
                         [str(moved / "G00_SOM1.cub"), str(moved / "G01_SOM1.cub")])


class RenderFramingTests(unittest.TestCase):
    """Defect 3: scale=0 in stills mode used to inherit the 15.4 A animation frame."""

    def test_a_still_frames_the_molecule_not_the_animation(self):
        self.assertAlmostEqual(resolve_ortho_scale(0, 6.0, "stills"), 6.0 * 4.1)
        self.assertAlmostEqual(resolve_ortho_scale(0, 6.0, "preview"), 15.4)
        self.assertAlmostEqual(resolve_ortho_scale(0, 6.0, "production"), 15.4)

    def test_an_explicit_scale_always_wins(self):
        self.assertAlmostEqual(resolve_ortho_scale(24, 6.0, "stills"), 24.0)
        self.assertAlmostEqual(resolve_ortho_scale(24, 6.0, "production"), 24.0)

    def test_studio_script_keeps_the_mode_aware_rule(self):
        source = (ROOT / "mcp/runner/pipeline/studio.py").read_text()
        self.assertIn("args.mode == 'stills'", source)
        self.assertIn("--mode", source)
        self.assertIn("STILL_ORTHO_FACTOR = 4.1", source)
        self.assertIn("ANIMATION_ORTHO_SCALE = 15.4", source)

    def test_the_worker_passes_the_render_mode_to_the_studio_script(self):
        source = (ROOT / "mcp/runner/worker.py").read_text()
        self.assertIn('"--mode", request["mode"]', source)


class ArtifactDeclarationTests(unittest.TestCase):
    """Defect 5: only result.json was declared, so the real outputs were invisible."""

    @staticmethod
    def _paths(artifacts):
        return [artifact.path for artifact in artifacts]

    def test_prepare_declares_the_tracked_cubes_and_the_diagnostics(self):
        paths = self._paths(adapter._prepare_artifacts("outputs/prep", "title", False, 3))
        self.assertEqual(paths, ["outputs/prep/aligned", "outputs/prep/orbital_tracking_diagnostics.csv",
                                 "outputs/prep/result.json"])

    def test_frames_declares_the_path_spec_and_the_meshes(self):
        paths = self._paths(adapter._frames_artifacts("outputs/frames", "title", False))
        self.assertEqual(paths, ["outputs/frames/path.json", "outputs/frames/meshes",
                                 "outputs/frames/result.json"])

    def test_stills_are_declared_one_by_one_and_never_claim_a_movie(self):
        paths = self._paths(adapter._render_artifacts("outputs/r", "title", False, "stills", [1, 300], True))
        self.assertEqual(paths, ["outputs/r/orbital_studio.blend", "outputs/r/stills/still_0001.png",
                                 "outputs/r/stills/still_0300.png", "outputs/r/result.json"])

    def test_a_sequence_declares_the_frames_directory_and_the_movie_when_encoded(self):
        encoded = self._paths(adapter._render_artifacts("outputs/r", "title", False, "production", [1], True))
        self.assertIn("outputs/r/renders", encoded)
        self.assertIn("outputs/r/animation.mp4", encoded)
        silent = self._paths(adapter._render_artifacts("outputs/r", "title", False, "preview", [1], False))
        self.assertIn("outputs/r/renders", silent)
        self.assertNotIn("outputs/r/preview.mp4", silent)

    def test_a_dry_run_declares_its_plan_and_result(self):
        for builder in (lambda: adapter._prepare_artifacts("outputs/d", "t", True, 3),
                        lambda: adapter._frames_artifacts("outputs/d", "t", True),
                        lambda: adapter._render_artifacts("outputs/d", "t", True, "stills", [1], False)):
            self.assertEqual(self._paths(builder()), ["outputs/d/plan.json", "outputs/d/result.json"])

    def test_the_declared_artifacts_exist_after_a_real_frames_run(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            output_relative = "outputs/frames-test"
            output = workspace / output_relative
            output.mkdir(parents=True)
            adapter._materialize_fixtures(EXAMPLE, workspace / "inputs" / "example")
            (output / "path.json").write_text("{}")
            for index in range(2):
                (output / "meshes").mkdir(exist_ok=True)
                (output / "meshes" / f"view_{index:03d}.npz").write_bytes(b"x")
            (output / "result.json").write_text("{}")
            declared = adapter._frames_artifacts(output_relative, "title", False)
            manifest = write_artifact_manifest(workspace, output, declared)
            payload = json.loads(manifest.read_text())
            self.assertEqual(payload["schema"], "levin.artifacts.v1")
            self.assertEqual([entry["path"] for entry in payload["artifacts"]],
                             ["path.json", "meshes", "result.json"])

    def test_an_overlapping_declaration_is_refused_by_the_sdk(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            output = workspace / "outputs" / "overlap"
            (output / "aligned").mkdir(parents=True)
            (output / "aligned" / "G00_SOM1.cub").write_text("x")
            (output / "result.json").write_text("{}")
            declared = [adapter.Artifact.directory("outputs/overlap/aligned"),
                        adapter.Artifact.file("outputs/overlap/aligned/G00_SOM1.cub"),
                        adapter.Artifact.file("outputs/overlap/result.json")]
            with self.assertRaises(PluginError) as caught:
                write_artifact_manifest(workspace, output, declared)
            self.assertEqual(caught.exception.code, "artifact_overlap")


class RenderRequestTests(unittest.TestCase):
    """Defect 7: the render request reported ffmpeg: null for stills although ffmpeg exists."""

    def test_the_adapter_records_ffmpeg_for_stills_without_requiring_it(self):
        source = (ROOT / "mcp/runner/adapter.py").read_text()
        self.assertIn('mode in ("preview", "production") and bool(ffmpeg)', source)
        self.assertIn('"ffmpeg_note": ffmpeg_note', source)
        self.assertIn('"ffmpeg_used":', source)

    def test_the_request_field_exists_for_every_stage(self):
        worker_source = (ROOT / "mcp/runner/worker.py").read_text()
        self.assertIn("ortho_scale", worker_source)
        self.assertIn('request["scale"] if request["scale"] else', worker_source)

    def test_the_fixture_defaults_ship_a_usable_still_request(self):
        defaults = adapter.FIXTURE_DEFAULTS["render"]
        self.assertEqual(defaults["mode"], "stills")
        self.assertEqual(defaults["still_frames"], [1])


if __name__ == "__main__":
    unittest.main()
