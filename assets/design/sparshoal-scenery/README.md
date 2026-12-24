# Sparshoal Survey shared island scenery (archive)

Open [the comparison viewer](index.html) locally and drag across a scene to compare it at the same step. The first three scenes use matching character positions, state digests, camera poses and lighting. Two additional images show closer views from the same runs.

| Scene | Original | Updated |
| --- | --- | --- |
| Desert crossing | [Step 215](desert-215-before.png) | [Step 215](desert-215.png) |
| Temple court | [Step 392](desert-392-before.png) | [Step 392](desert-392.png) |
| Valley shrine | [Step 289](cleansing-289-before.png) | [Step 289](cleansing-289.png) |

The views follow native actions from the campaign v3 reference controller at geography scale 2, seed 7, with the chase camera. Each export checked the state digest and all four simulator RNG states before and after capture. Blender 4.5.4 LTS rendered the PNGs at 1280 × 720 using Cycles OptiX on an NVIDIA H200, 64 samples and OpenImageDenoise. [Settings and validation results](settings.json) include per-frame camera coordinates and image hashes.

## What changed

[The shared island layout](../../../owb/render/dressing.py) now includes work areas at camps, shrines, temples and isolated landmarks. [Regional scenery](../../../owb/render/sparshoal_scenery.py) groups materials and tools by use, breaks up the open ground with groves, acacias and layered sandstone, and places loose gravel and leaves on the terrain triangles. All campaigns use the same island layout. Camera movement changes which patches are in view while their world coordinates and appearance stay fixed.

The additions affect Cycles presentation only. They have no interaction prompts, physics or policy RGB representation. Full-scale scenery groups increased from 1,053 to 2,223, excluding the low ground cover. The island still has open sightlines along the travel routes.

## Checks

Run `python -m pytest -q tests/test_sparshoal_scenery.py` to check placement, model bounds, ground cover stability and clearance along archived approaches. The archived v2 positions are used only for spatial checks. The images and the nine validation runs in the settings file use the current v3 controller. Clearance is the minimum horizontal distance from a sampled agent position to a scenery group's footprint, excluding low ground cover. The checks cover these runs and do not guarantee clearance for arbitrary off-route movement.
