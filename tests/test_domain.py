"""Tests that need neither an MCP server, Multiwfn nor Blender.

The alignment tests encode the failure this plugin exists for: in a
near-degenerate set the canonical orbital order swaps between geometries, so a
fixed-index sequence animates a different orbital. The Procrustes subspace
rotation must recover it, and the overlap diagonal must say so.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "mcp/runner"), str(ROOT / "mcp/runner/pipeline"), str(ROOT / ".levin-plugin/vendor/python")]

from domain import (  # noqa: E402
    align_subspace,
    assert_same_grid,
    bond_pairs,
    brown_fragment,
    cube_menu_script,
    diagnostics_csv,
    diagnostics_summary_from_csv,
    parse_manifest,
    read_cube_field,
    read_cube_header,
    resolve_manifest_path,
    resolve_multiwfn,
    summarize_alignment,
    union_bonds,
)
from levin_plugin_sdk import PluginError  # noqa: E402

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
        self.assertEqual(header["counts"], (8, 8, 8))
        self.assertTrue(np.allclose(header["delta"], np.eye(3) * 0.5))

    def test_detects_a_grid_mismatch(self):
        reference = read_cube_header(EXAMPLE / "ref.cub")
        broken = dict(reference)
        broken["delta"] = reference["delta"] * 1.1
        with self.assertRaises(PluginError) as caught:
            assert_same_grid(reference, broken, "G01_mo215.cub")
        self.assertEqual(caught.exception.code, "grid_mismatch")

    def test_field_round_trips_to_the_declared_shape(self):
        field = read_cube_field(EXAMPLE / "ref.cub")
        self.assertEqual(field.shape, (8, 8, 8))
        self.assertAlmostEqual(float(field.max()), 1.0, places=3)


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


if __name__ == "__main__":
    unittest.main()
