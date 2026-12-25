# Optional geometry review before texturing

This community example adds a CPU geometry check between shape generation (or
your selected postprocessors) and UV wrapping/painting. It uses the optional
[Mesh Repair MCP](https://github.com/alphadl/mesh-repair-mcp) Python package;
the Hunyuan model code and default dependencies are unchanged.

The report records topology, independently tested self-intersections, the fixed
requirements and any incomplete checks. Only `ready` yields a `mesh_path`.
`failed` and `needs_review` stop the automatic handoff to painting. A ready verdict
covers the declared geometry checks; it does not establish visual similarity,
texture quality or manufacturing suitability.

## CPU-only demo and tests

```sh
python -m pip install -r examples/mesh_quality/requirements.txt
python examples/mesh_quality/check.py ./ring-review
python examples/mesh_quality/test_check.py
```

Use a new output directory for each run. The demo checks a closed annulus with
one intentional through opening and requires genus 1. It writes JSON evidence,
offline HTML reports, the source geometry and a checked OBJ. No model weights,
GPU, Blender, MCP server or external API are needed for these checks.

## Connect to the shape and paint stages

In the [root example](../../README.md#code-usage), remove the line that creates
the temporary `shape.glb` path. Keep shape generation and any postprocessors you
want. **Replace** `mesh.export(mesh_path)` and the remaining lines with this
block. Exporting the original mesh again could overwrite the checked OBJ.

```python
from pathlib import Path
from examples.mesh_quality.check import prepare_for_texturing

quality = prepare_for_texturing(
    mesh,
    "./shape-quality-review",  # Use a new directory for every run.
    repair=False,              # Opt in to cleanup only when needed.
    acceptance={"require_closed": True, "expected_components": 1},
)
if quality["status"] != "ready":
    raise RuntimeError(f"Review geometry before painting: {quality['status']}")

config = Hunyuan3DPaintConfig(max_num_view=6, resolution=512)
config.realesrgan_ckpt_path = 'hy3dpaint/ckpt/RealESRGAN_x4plus.pth'
paint_pipeline = Hunyuan3DPaintPipeline(config)
checked_obj = Path(quality["mesh_path"])
textured_obj = paint_pipeline(
    mesh_path=str(checked_obj),
    image_path=image_path,
    output_mesh_path=str(checked_obj.with_name("textured_mesh.obj")),
    use_remesh=False,
    save_glb=False,
)
print(textured_obj)
```

The [paint pipeline](../../hy3dpaint/textureGenPipeline.py) remeshes its input by
default. `use_remesh=False` skips that step. The report covers `candidate.obj`
at handoff. Loading it in Trimesh and unwrapping UVs can still change vertex
indexing. Check the painted output separately.

Choose requirements for the intended asset before the check. For an intentionally
open surface, omit `require_closed`. Components are not assumed to be floaters.
Set `expected_genus` only when the intended closed topology is known. All lengths
use input coordinates; no scaling or normalization happens here.

`repair=True` permits only the package's conservative exact-geometry cleanup and
winding correction. It does not fill holes, remove components or remesh. The
same requirements apply before repair, afterward, and to the exported OBJ read
back from disk. If proof or intersection coverage is incomplete, no painting path
is returned. A withheld `candidate.obj`, if present, is for manual inspection.

Use one untextured `trimesh.Trimesh`. Scenes, UV/material/color-bearing meshes and
custom per-vertex/per-face attributes are rejected rather than discarded. The
source object is preserved. A repairable duplicate-face fixture, an intentional
opening, a missing face, extra components and a constrained search budget are
covered by the CPU tests. These tests do not run the Hunyuan GPU model or paint
pipeline.
