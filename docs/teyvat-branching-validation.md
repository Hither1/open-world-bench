# Sparshoal Survey branching-task validation

> **Archive.** The island, mountain and freight recordings and results here describe earlier builds. See the [current world guide](world-identities.md) before replaying or comparing runs.

Suite: `teyvat-campaign-v2`. All three tasks run on one shared island (`teyvat-shared-world-v2`, which adds the town of Emberwick and the camp road; the reference controller takes exactly the same actions and reaches the same final states as on v1): terrain, vegetation, buildings, and gate frames are identical for every task and seed at each geography scale. These are privileged reference-controller feasibility runs, not model or memory-performance results. Every action uses the native control interface; the controller is checked for simulator-state mutation.

| Task | Scale | Seed / branch order | Milestones | Native actions | Simulated minutes | Travel (m) | Success / exact replay |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| summit | Full (2) | 7 / forward | 9 | 2,436 | 8.12 | 2429.6 | [Pass / pass](../assets/evaluation/teyvat-campaign-v2/full-seed7/summit-seed-7-forward/verification.json) |
| cleansing | Full (2) | 7 / forward | 17 | 3,151 | 10.50 | 3223.7 | [Pass / pass](../assets/evaluation/teyvat-campaign-v2/full-seed7/cleansing-seed-7-forward/verification.json) |
| desert | Full (2) | 7 / forward | 15 | 4,984 | 16.61 | 5259.8 | [Pass / pass](../assets/evaluation/teyvat-campaign-v2/full-seed7/desert-seed-7-forward/verification.json) |
| desert | Compact (0.5) | 7 / forward | 15 | 1,580 | 5.27 | 1586.4 | [Pass / pass](../assets/evaluation/teyvat-campaign-v2/compact-seed7/desert-seed-7-forward/verification.json) |
| summit | Compact (0.5) | 19 / reverse | 9 | 992 | 3.31 | 783.1 | [Pass / pass](../assets/evaluation/teyvat-campaign-v2/alternate-seed19/summit-seed-19-reverse/verification.json) |
| cleansing | Compact (0.5) | 19 / reverse | 17 | 1,493 | 4.98 | 1408.3 | [Pass / pass](../assets/evaluation/teyvat-campaign-v2/alternate-seed19/cleansing-seed-19-reverse/verification.json) |
| desert | Compact (0.5) | 19 / reverse | 15 | 1,601 | 5.34 | 1619.9 | [Pass / pass](../assets/evaluation/teyvat-campaign-v2/alternate-seed19/desert-seed-19-reverse/verification.json) |

All **16,237 actions** were independently replayed in fresh environments. The decision interval is 0.2 simulated seconds. Run lengths describe this privileged controller and are not difficulty calibration or expected model performance.

Checks include exact before/after positions, event streams, reward, terminal flags, state digests, initial/final geometry hashes (including the other regions' closed seals), dependency order, final predicates, and resource accounting. State digests include character/camera state, party health and continuous cooldowns, elemental state, entities, task mechanisms and inventory, RNG states, and the completion ledger. Source hashes and Python/NumPy versions are stored with every episode.

Each run awards exactly +1 on its final action and zero on all earlier actions. Mountain traces contain twelve separately charged ice hits. Cleansing traces open exactly two boss exposure windows. Desert traces record three locked-archive revisits and two recharges. Forward and reversed branch orders both reach success.

## Tests

- **27 focused task tests passed:** the 19 original task tests (observation/privacy contracts, deterministic seeds, native swing cooldown, quartz consumption and expiry, cold/warmth, shard prerequisites, unique wards, wrong-pattern recovery, remote-cast rejection, unbreakable puzzle seals, two boss phases, clearance/charge gates, final-door geometry, walkable final terrain, Gym/shared adapters, snapshot immutability, reward, truncation, state-digest coverage) plus 8 shared-island tests: identical landscape, architecture and initial seals across all tasks and seeds at both scales; seeds still vary puzzles but never sites; each task's fixtures lie in its own region; other regions' seals collide but stay outside task progress; snow only on the massif, sand only in the desert.
- **314 tests passed in the broader regression run** (Slurm, 24 min): branching tasks and shared island, legacy Sparshoal Survey reference/model behavior, full-scale worlds, architecture, shared framework, combat, scene export, asset diversity, presentation, landscape rendering, world map, and release checks. This run overlaps the focused suite; the counts are not a unique combined total.
- The public benchmark CLI completed a two-action random-policy smoke run using `--env teyvat --task summit`; it correctly truncated with zero reward and no success.

[Task test log](../assets/evaluation/teyvat-campaign-v2/campaign-tests.log) · [Regression log](../assets/evaluation/teyvat-campaign-v2/regression-tests.log) · [Machine-readable aggregate](../assets/evaluation/teyvat-campaign-v2/validation.json)

## Artifacts and reproduction

Each linked episode directory contains `manifest.json`, `actions.jsonl`, `summary.json`, and `verification.json`. Manifests contain evaluator-only goals, milestone graphs, source hashes, seed, scale, and controller settings. Action traces contain native controls and simulator evidence. Keep these privileged artifacts outside model context.

```bash
python -m owb.scripts.teyvat_campaign --verify \
  assets/evaluation/teyvat-campaign-v2/full-seed7/desert-seed-7-forward
```

Replay requires matching source files. These results cover the listed seeds and scales, not arbitrary layouts or every policy. The corrected terrain and collision definitions are hashed and used in both collection and replay; no render-only terrain changes are substituted. The traces were collected from a frozen snapshot of the sources they hash. `validation.json` also records one task-independent island digest per scale. Version 1 runs ([`teyvat-campaign-v1`](../assets/evaluation/teyvat-campaign-v1/validation.json)) used a separate map per task with seed-dependent site positions; they no longer replay with current sources. The legacy 12/24-step course and full-scale recordings were removed along with those tasks.

Validation deliberately uses inexpensive headless zero-RGB observations. No screenshots or videos were generated for these results. User-facing presentation continues to use the actual scene through Blender Cycles, with renderer/settings recorded when rendered.

See [task design and API](teyvat-long-horizon-tasks.md) for the three dependency graphs, local observation contract, and proposed memory-ablation protocol.
