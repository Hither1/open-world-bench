# Milestone figures

The [manifest](recorded.json) lists 20 frames from the archived seed-1
[lemon tart recording](../../videos/lemon-tart/README.md). The controller
reached 20 of 21 milestones. It stopped before `tools_restored`.

Run `python assets/milestones/extract_recorded.py` with FFmpeg on PATH to
recreate the 960-pixel-wide WebP files. Each frame comes from native MuJoCo
footage at the logged step, with the recording’s 6× playback speed applied.
The explorer marks missing stills explicitly. Earlier world recordings have
different tasks and cannot supply stills for the current milestones.
