# Guest dessert videos

- [Seed 1 reference run](middle/guest-dessert-middle-seed-1.mp4) and [chapter times](middle/guest-dessert-middle-seed-1.json). The scripted middle-interface controller completes 30 milestones. Native MuJoCo, 960 × 540, 10× simulated time.

- [guest-dessert-seed-1-progress.mp4](guest-dessert-seed-1-progress.mp4): one continuous run of the skill oracle from `reset` on seed 1, recorded live with the development code of 2026-12-07 (`2643ce6` plus uncommitted controller fixes). It is **not a verified reference trace**.
  - 5 min 08 s at 6x, 960x540, MuJoCo's own renderer. A free camera follows the robot from room to room.
  - 74 skill calls, 36,601 control steps, 7 of 30 milestones: `living_room_found`, `cards_read`, `back_in_kitchen`, `recipe_stowed`, `tools_out`, `ingredients_out` and `butter_cut`.
  - The run stopped at skill 71, `cut strawberry_1`, which was refused because that strawberry was already cut.
  - [guest-dessert-seed-1-progress.json](guest-dessert-seed-1-progress.json) gives the video time and control step of each milestone and the label and start time of every skill call.
  - Rendered by `owb/scripts/guest_dessert_progress_render.py OUT.mp4 --seed 1 --steps 90 --stop-on-fail --retries 4`.
