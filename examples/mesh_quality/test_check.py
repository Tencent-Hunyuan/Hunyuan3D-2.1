"""Real geometry and export checks; no model, GPU, Blender or LLM needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from check import prepare_for_texturing
from agentic_mesh.geometry import Surface
from agentic_mesh.io import save_mesh as save_plain_mesh


class QualityGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_intended_through_opening_survives_export(self):
        mesh = trimesh.creation.annulus(r_min=0.4, r_max=1.0, height=0.5, sections=12)
        points, faces = mesh.vertices.copy(), mesh.faces.copy()
        contract = {"require_closed": True, "expected_components": 1, "expected_genus": 1}
        result = prepare_for_texturing(mesh, self.root / "ring", acceptance=contract)
        self.assertEqual(result["status"], "ready")
        self.assertTrue(Path(result["mesh_path"]).is_file())
        self.assertEqual(result["export_review"]["status"], "ready")
        np.testing.assert_array_equal(mesh.vertices, points)
        np.testing.assert_array_equal(mesh.faces, faces)
        self.assertEqual(contract, result["acceptance"])

    def test_open_boundary_is_not_filled_to_satisfy_closed_contract(self):
        box = trimesh.creation.box()
        mesh = trimesh.Trimesh(box.vertices, box.faces[:-1], process=False)
        result = prepare_for_texturing(
            mesh, self.root / "open", repair=True,
            acceptance={"require_closed": True},
        )
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["mesh_path"])
        self.assertFalse((self.root / "open" / "candidate.obj").exists())

    def test_surface_profile_preserves_intended_boundary(self):
        box = trimesh.creation.box()
        mesh = trimesh.Trimesh(box.vertices, box.faces[:-1], process=False)
        result = prepare_for_texturing(mesh, self.root / "surface")
        self.assertEqual(result["status"], "ready")
        self.assertGreater(result["review"]["before"]["topology"]["boundary_edges"], 0)

    def test_incomplete_intersection_search_blocks_painting(self):
        result = prepare_for_texturing(
            trimesh.creation.box(), self.root / "budget",
            acceptance={"max_tests": 1, "max_broadphase_tests": 1},
        )
        self.assertEqual(result["status"], "needs_review")
        self.assertIsNone(result["mesh_path"])

    def test_repair_duplicate_faces_preserves_input(self):
        box = trimesh.creation.box()
        faces = np.vstack([box.faces, box.faces[:1]])
        mesh = trimesh.Trimesh(box.vertices, faces, process=False)
        result = prepare_for_texturing(
            mesh, self.root / "repair", repair=True,
            acceptance={"require_closed": True, "expected_components": 1},
        )
        self.assertEqual(result["status"], "ready")
        self.assertTrue(result["review"]["guard"]["exact_indexed_surface"])
        self.assertEqual(result["review"]["after"]["topology"]["duplicate_faces"], 0)
        np.testing.assert_array_equal(mesh.faces, faces)

    def test_declared_component_count_is_not_relaxed(self):
        first = trimesh.creation.box()
        second = first.copy()
        second.apply_translation([3, 0, 0])
        mesh = trimesh.util.concatenate([first, second])
        result = prepare_for_texturing(
            mesh, self.root / "components", repair=True,
            acceptance={"expected_components": 1},
        )
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["mesh_path"])

    def test_attributed_mesh_is_rejected_before_writing(self):
        mesh = trimesh.creation.box()
        mesh.visual.vertex_colors = [255, 0, 0, 255]
        with self.assertRaisesRegex(ValueError, "before UVs"):
            prepare_for_texturing(mesh, self.root / "colors")
        self.assertFalse((self.root / "colors").exists())

    def test_existing_output_is_preserved(self):
        target = self.root / "existing"
        target.mkdir()
        marker = target / "keep.txt"
        marker.write_text("keep")
        with self.assertRaises(FileExistsError):
            prepare_for_texturing(trimesh.creation.box(), target)
        self.assertEqual(marker.read_text(), "keep")

    def test_changed_export_cannot_pass_geometry_only_checks(self):
        # The substituted OBJ is still a valid closed mesh, but not the selected one.
        altered = trimesh.creation.box(extents=[2, 2, 2])
        def changed_export(surface, path):
            return save_plain_mesh(Surface(altered.vertices, altered.faces), path)
        with patch("check.save_plain_mesh", side_effect=changed_export):
            result = prepare_for_texturing(trimesh.creation.box(), self.root / "changed")
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["export_geometry_unchanged"])
        self.assertIsNone(result["mesh_path"])


if __name__ == "__main__":
    unittest.main()
