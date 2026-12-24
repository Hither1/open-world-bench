# Project page

Source for the GitHub Pages site at https://hither1.github.io/open-world-bench/.

- `index.html`, `style.css`, `main.js`: the page (static, no JavaScript framework).
- `task-explorer.js`, `task-explorer.css`: the five-environment overview and
  interactive task diagrams. Task, stage and milestone selections have shareable
  `#explore/<environment>/<task>/<stage>/<milestone>` URLs. Stages support keyboard
  navigation, and diagrams scroll horizontally on small screens.
- `build_task_data.py`: draws each documented task with one box per milestone,
  labelled with an editorial stage name, and reads milestone descriptions from
  `docs/`. Box positions follow the milestone dependencies. It generates
  `_site/task-data.js` using Python 3's standard library. The build rejects
  missing, duplicate or unassigned milestone IDs and memory links to unknown
  milestones. It also checks both static task tables against the explorer.
  When a title, task link or milestone count changes, update the tables in
  `index.html` and `blog/memory-pilots/index.html` together. The pilot tables
  retain their original counts. Edit the source documents for milestone text and this file for
  stage labels, branches and milestone-to-milestone memory connections.
- `reference_videos.py`, `reference-player.js`: associate each task with its
  available recordings, render settings, scope and chapter timestamps. The
  build copies declared media and provenance files, rejects missing assets and
  invalid chapter times, and records explicit availability for unrecorded tasks.
- `milestone_figures.py`: attaches one still per milestone from
  [`assets/milestones`](../assets/milestones/README.md) and copies it into
  `_site/media/milestones/`. A milestone without a still gets an explicit reason;
  the build fails on a missing image, an unknown milestone or an unexplained gap.
- `leaderboard-data.js`, `leaderboard.js`: published result data and the
  interactive leaderboard, with condition/world filters and model details.
- `build.sh`: assembles `_site/` by copying the page plus the GIFs, Cycles stills
  and MP4 clips it uses from `assets/` and `videos/`, so media is not duplicated.
- `../.github/workflows/pages.yml`: runs `build.sh` and deploys on pushes to `main`
  that touch the page, task documents or media.

Preview locally:

```bash
bash website/build.sh
python website/preview.py --port 8000   # open http://127.0.0.1:8000
```

Example task link: `http://localhost:8000/#explore/rivetcliff/three-layer-lifeline`.
The preview server supports byte-range requests so browsers can seek in videos.
The explorer is a presentation of task designs, not simulated progress. Its
labels distinguish playable tasks, compact courses and unimplemented designs.
Solid edges show the documented structure (or a reference itinerary); dashed
edges show information and procedures carried between stages. The task-specific
note explains branch order and optional routes. Existing demonstration videos,
renderer metadata, the leaderboard and task catalogue remain available below.

## Task recordings

The three native simulators show recording availability for each task.
Older Sparshoal recordings remain in the repository.
The task player can still show Minecraft and robot footage. Where a recording
has chapters, the selector seeks to a milestone. Switching tasks stops playback.

The [freight](../videos/rivetcliff/README.md) and [patrol](../videos/redpine/README.md)
archives preserve action logs and render records. The regular build uses tracked files and Python’s
standard library.

To feature a different clip, update the `data-src`, link and `<img>` in
`index.html` and the matching `cp` line in `build.sh`. Keep the renderer and
settings in the caption (see AGENTS.md).

All five worlds use the covers in [`assets/covers`](../assets/covers/README.md),
with WebP sources and PNG fallbacks. Sparshoal Survey, Redpine Patrol, and Rivetcliff Freight use Cycles;
Minecraft and mobile manipulation retain their native game/MuJoCo captures.
Their concise descriptions and alt text are collected in
[`copy.json`](../assets/covers/copy.json). Keep the cover caption separate from
the video caption: the cover and clip can show different courses.

## Milestone figures

The explorer uses 20 recorded [lemon tart frames](../assets/milestones/README.md).
It explains gaps for other tasks, including those awaiting current Cycles renders.

## Leaderboard

The leaderboard borrows the horizontal ranking chart, segmented filters, and
world-by-world comparison from [Embodied First Exam](https://www.embodied-first-exam.ai/leaderboard/),
using OWB's existing typography and palette. It is part of the existing GitHub
Pages build; no separate hosting or dependencies are needed.

Edit `leaderboard-data.js` to publish results. The three planned models match the
repository README. Their `results` objects are deliberately empty: demonstrations
and privileged reference solutions are not model evaluations. Missing results
display as pending/unscored, with no numeric rank or filled score bar. An actual
published zero-success evaluation displays as 0%.

Each model's `results` is keyed first by information condition (`native`,
`perception`, `privileged`), then by world (`minecraft`, `sparshoal`, `redpine`,
`rivetcliff`, `mobile`) or `overall`. A result has integer `successes` and `episodes`
fields, with `0 <= successes <= episodes` and `episodes > 0`, plus a `reportUrl`
link to its published evaluation report. The chart displays
`100 * successes / episodes`, sorted descending, with tied scores sharing a rank.
Missing or invalid counts never become zero scores.

Before adding a result, its report must identify the suite/version, task set,
seeds, episode counts and exclusions, information condition, harness/model
configuration, and action/model-call budgets. Compare only matching protocols
within a condition and world. Leave tasks with no success criterion unscored.
`overall` must be an explicitly published aggregate with a documented protocol;
the UI never averages partial world results or mixes information conditions.

The static HTML comparison is also a no-JavaScript fallback. When publishing
results or changing the model roster, update that fallback table in `index.html`
as well. The normal interactive table, bars, counts, and detail panels all read
from `leaderboard-data.js`.
