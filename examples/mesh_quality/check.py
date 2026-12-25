"""Optional, CPU-only geometry review between shape generation and painting.

Community example: install this directory's requirements separately. The core
Hunyuan pipeline does not import or depend on Mesh Repair MCP.
"""

from copy import deepcopy
import json
from pathlib import Path

import trimesh
from agentic_mesh.geometry import Surface
from agentic_mesh.io import load_mesh as load_plain_mesh, save_mesh as save_plain_mesh
from mesh_repair_advanced import MeshData
from mesh_repair_advanced.auto_repair import auto_repair
from mesh_repair_advanced.io import load_mesh, save_mesh


def prepare_for_texturing(mesh, output_dir, *, repair=False, acceptance=None):
    """Review one untextured Trimesh and return a path only after OBJ readback.

    `acceptance` is fixed before any operation and uses the mesh's coordinates.
    The surface profile permits intentional open boundaries. Declare
    require_closed / expected_components / expected_genus when the asset needs
    them. A ready result covers these geometry checks, not texture quality.
    """
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("Pass one Trimesh from the shape pipeline, not a Scene")
    if type(repair) is not bool:
        raise TypeError("repair must be a boolean")
    if mesh.visual.defined or mesh.vertex_attributes or mesh.face_attributes:
        raise ValueError("Use this example before UVs, materials, colors or custom attributes")
    contract = deepcopy({} if acceptance is None else acceptance)
    original = MeshData(mesh.vertices, mesh.faces)
    directory = Path(output_dir).expanduser().absolute()
    directory.mkdir(parents=True, exist_ok=False)
    source = save_mesh(original, directory / "shape-input.npz")
    review = auto_repair(
        source, output_dir=directory / "review", profile="surface",
        mode="repair" if repair else "inspect", acceptance=contract,
    )
    result = {
        "status": review["status"], "mesh_path": None,
        "acceptance": contract, "review": review, "export_review": None,
        "scope": "Declared geometry checks before UV wrapping and painting",
    }
    if review["status"] == "ready":
        selected = load_mesh(review["output_path"] or source)
        staged = directory / "candidate.obj"
        # The plain writer preserves float64 coordinates, including tiny values,
        # and emits only vertices/faces (no material or external file references).
        save_plain_mesh(Surface(selected.vertices, selected.faces), staged)
        decoded = load_plain_mesh(staged)
        exact = MeshData(decoded.points, decoded.triangles).fingerprint() == selected.fingerprint()
        result["export_geometry_unchanged"] = exact
        readback = auto_repair(
            staged, output_dir=directory / "export-review", profile="surface",
            mode="inspect", acceptance=contract,
        )
        result["export_review"] = readback
        result["status"] = readback["status"] if exact else "failed"
        if not exact:
            result["export_error"] = "OBJ readback changed the selected indexed geometry"
        elif readback["status"] == "ready":
            result["mesh_path"] = str(staged)
        # candidate.obj stays available for inspection if readback is incomplete.
    with (directory / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the no-model quality-gate demo")
    parser.add_argument("output_dir", type=Path, help="A new directory")
    args = parser.parse_args()
    # A closed annulus has an intentional through opening (genus 1).
    mesh = trimesh.creation.annulus(r_min=0.4, r_max=1.0, height=0.5, sections=16)
    result = prepare_for_texturing(
        mesh, args.output_dir,
        acceptance={"require_closed": True, "expected_components": 1, "expected_genus": 1},
    )
    print(json.dumps({k: result[k] for k in ("status", "mesh_path")}, indent=2))
    raise SystemExit({"ready": 0, "failed": 1, "needs_review": 3}[result["status"]])
