# Presentation camera: before and after

Old (left): fixed ~20 m overhead diagonal. New (right): `chase_camera` in
`owb/render/camera.py`, a ~5.3 m low three-quarter chase view.

Seed 7, task A, milestones A01–A05, reached live by the privileged reference
controllers. The camera-only change left the simulation state digest unchanged.
Rendered with Blender 4.5.4 Cycles, OptiX GPU, 64 samples, 960 × 540, each
frame downscaled to 640 × 360 in the sheet. These are compact reference courses,
not the full-scale Skylands campaign.

`skylands-raft-sheet.png`: the lashed log raft (`owb/render/craft.py`) that
replaces the solid plank-box craft. Compact Skylands course, task A at
milestones A02 and A03, with the craft's policy-view stand-in boxes hidden for the
preview (the campaign renderer does not draw them). Same Cycles settings.
