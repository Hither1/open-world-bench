"""Check the actual Cycles material on the exported sky mesh without rendering."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def test_cloud_banks_have_gaps_and_let_sunlight_through(tmp_path):
    import pytest
    from owb.render.presentation import resolve_blender
    from owb.render.rivetcliff_assets import sky_cloud_sea_mesh
    from owb.render.scene_export import SceneSnapshot

    try:
        blender = resolve_blender()
    except RuntimeError:
        pytest.skip("Requires Blender for shader inspection")

    scene = SceneSnapshot({})
    triangles, colors = sky_cloud_sea_mesh((640, 704), 704, 78, ("cloud-sea", 7))
    scene.add("Sky cloud sea", triangles, colors, smooth=True, material="cloud")
    snapshot = scene.save(tmp_path / "cloud.npz")
    subprocess.run([blender, "--background", "--factory-startup", "--python-exit-code", "1",
                    "--python", __file__, "--", str(snapshot)], check=True, timeout=180)


if __name__ == "__main__":
    # Run inside Blender so a missing material cannot pass as an ordinary surface.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "owb/render"))
    import blender_scene

    with np.load(sys.argv[-1], allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        blender_scene.haze_group()
        materials = blender_scene.build_materials(metadata)
        cloud = blender_scene.add_mesh(data, 0, metadata["meshes"][0], materials)
    assert not cloud.visible_shadow
    mat = cloud.data.materials[0]
    assert mat != materials["surface"]
    output = mat.node_tree.nodes["Material Output"]
    mix = output.inputs["Surface"].links[0].from_node
    assert mix.type == "MIX_SHADER" and mix.inputs[0].is_linked
    assert mix.inputs[1].links[0].from_node.type == "BSDF_TRANSPARENT"
    assert mix.inputs[2].is_linked
