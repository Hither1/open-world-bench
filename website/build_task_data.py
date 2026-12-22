"""Build the public task explorer from the repository's task specifications.

Each diagram draws one box per milestone. Stage names are editorial labels for
consecutive milestones, never simulator input. Milestone tables
are read verbatim (with Markdown formatting removed); missing/duplicate IDs fail
the build instead of silently publishing an incomplete diagram.
"""
import json
import argparse
import re
from pathlib import Path
from reference_videos import catalogue
from milestone_figures import attach as attach_figures

ROOT = Path(__file__).resolve().parents[1]


def plain(text):
    text = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", text)
    return text.replace("**", "").replace("`", "").strip()


def rows(doc, prefix):
    found = []
    for line in (ROOT / "docs" / doc).read_text().splitlines():
        cells = [plain(c) for c in line.strip().strip("|").split("|")]
        if not line.startswith("|") or not re.fullmatch(prefix + r"\d{2}", cells[0]):
            continue
        if len(cells) == 4:  # Minecraft retains the original statistic predicate.
            ident, stage, title, detail = cells
            detail = f"{stage}. Credit when this statistic increases: {detail}."
            title = title.replace("_", " ").capitalize()
        else:
            ident, title, detail = cells
        found.append(dict(id=ident, title=title.rstrip("."), detail=detail))
    return found


def phase(title, ids, note):
    """An editorial stage: a label shared by consecutive milestones."""
    return dict(title=title, ids=ids.split(), note=note)


def span(prefix, start, end):
    return " ".join(f"{prefix}{i:02}" for i in range(start, end + 1))


def item(ident, title, detail):
    return dict(id=ident, title=title, detail=detail)


TASKS = []


def layout(count, links):
    """Place nodes left to right by longest dependency path; branches fan out
    around their parent and merges sit at the mean row of their inputs."""
    preds = [[] for _ in range(count)]
    succs = [[] for _ in range(count)]
    for a, b in links:
        preds[b].append(a)
        succs[a].append(b)
    roots = [i for i in range(count) if not preds[i]]
    col, row, taken = [0] * count, [0.0] * count, set()
    for i in range(count):
        if not preds[i]:
            r = roots.index(i) - (len(roots) - 1) / 2
        elif len(preds[i]) == 1:
            p = preds[i][0]
            r = row[p] + succs[p].index(i) - (len(succs[p]) - 1) / 2
        else:
            r = sum(row[p] for p in preds[i]) / len(preds[i])
        col[i] = max((col[p] + 1 for p in preds[i]), default=0)
        while (col[i], r) in taken:
            r += 1
        taken.add((col[i], r))
        row[i] = r
    top = min(row)
    return [[c, int(r - top) if (r - top).is_integer() else r - top] for c, r in zip(col, row)]


def task(world, ident, title, doc, goal, status, phases, milestones=None,
         prefix=None, count=None, edges=None, memory=(), route=None, metric=None):
    """Draw one box per milestone. `phases` are editorial stages; `edges` join
    stages (last milestone → first milestone) and milestones within a stage run
    in order. `memory` links name milestone IDs."""
    milestones = milestones if milestones is not None else rows(doc, prefix)
    if count is not None and len(milestones) != count:
        raise ValueError(f"{ident}: expected {count} milestones, got {len(milestones)}")
    ids = [m["id"] for m in milestones]
    assigned = [i for p in phases for i in p["ids"]]
    if len(set(ids)) != len(ids) or sorted(assigned) != sorted(ids):
        raise ValueError(f"{ident}: every milestone must appear in exactly one stage")
    by_id = {m["id"]: m for m in milestones}
    order = {mid: n for n, mid in enumerate(assigned)}
    nodes = [dict(id=mid, ids=[mid], title=by_id[mid]["title"], group=p["title"], note=p["note"])
             for p in phases for mid in p["ids"]]
    edges = edges if edges is not None else [[i, i + 1] for i in range(len(phases) - 1)]
    if not all(0 <= n < len(phases) for edge in edges for n in edge):
        raise ValueError(f"{ident}: invalid stage connection")
    links = [[order[a], order[b]] for p in phases for a, b in zip(p["ids"], p["ids"][1:])]
    links += [[order[phases[a]["ids"][-1]], order[phases[b]["ids"][0]]] for a, b in edges]
    if any(a >= b for a, b in links):
        raise ValueError(f"{ident}: stages must be listed in dependency order")
    for node, position in zip(nodes, layout(len(nodes), links)):
        node["position"] = position
    if not all(a in order and b in order for a, b, _ in memory):
        raise ValueError(f"{ident}: memory connection names an unknown milestone")
    memory = [[order[a], order[b], text] for a, b, text in memory]
    TASKS.append(dict(world=world, id=ident, title=title, source=doc, goal=goal,
                      status=status, phases=nodes, milestones=milestones,
                      edges=links, memory=memory,
                      metric=metric or f"{len(milestones)} milestones",
                      route=route or "A reference itinerary. Connections show the task structure; valid exploration, retries and alternative routes remain possible."))


# Current Teyvat tasks: genuine prerequisite branches, with stable receipt IDs.
doc = "teyvat-long-horizon-tasks.md"
ms = [item("charged_strike", "Discover a quartz-charged strike", "Crimson quartz grants one charged physical hit, expiring after 45 simulated seconds. Each shard needs two separately charged hits; quartz regenerates.")]
for level in ("lower", "upper"):
    for i in range(3):
        detail = "Land two separately charged hits while managing cold and returning to braziers."
        if level == "lower" and i == 1:
            detail += " Defeat the shard's guardian first."
        if level == "lower" and i == 2:
            detail += " Read the local inscription and solve its seeded three-element latch sequence."
        if level == "upper":
            detail += " The summit wind seal must already be released; arriving early cannot bypass it."
        ms.append(item(f"{level}_{i}", f"Thaw {'foothill' if level == 'lower' else 'summit'} shard {i + 1}", detail))
ms += [item("ascent", "Release the summit wind seal", "All three lower shards must be thawed before the wind seal console becomes usable."), item("final", "Restore Frostfall Spire", "Restore the spire after all three summit shards are thawed. Prerequisites persist across travel.")]
ps = [phase("Discover quartz", "charged_strike", "Learn the charged-hit rule locally.")]
ps += [phase(f"Foothill shard {i + 1}", f"lower_{i}", ["Quartz and cold", "Guardian and quartz", "Elemental latches and quartz"][i]) for i in range(3)]
ps += [phase("Open the summit", "ascent", "All three lower shards converge here.")]
ps += [phase(f"Summit shard {i + 1}", f"upper_{i}", "Reuse the quartz rule at a new location.") for i in range(3)]
ps += [phase("Restore the spire", "final", "All three summit shards are required.")]
task("teyvat", "frostfall-spire", "Frostfall Spire", doc, "Restore the Frostfall Spire at the mountain summit.", "Playable branching task", ps, ms, count=9,
     edges=[[0, i] for i in (1, 2, 3)] + [[i, 4] for i in (1, 2, 3)] + [[4, i] for i in (5, 6, 7)] + [[i, 8] for i in (5, 6, 7)],
     memory=[["charged_strike", "upper_1", "Reuse the quartz rule after the foothill expedition; each hit still needs a fresh charge."]],
     route="Solid lines are prerequisites. The three foothill shards can be completed in any order, as can the three summit shards after the seal opens.")

ms = [item("lens", "Recover the Echo Lens", "Use the lens at each echo statue to reveal that shrine's unique ward.")]
ps = [phase("Recover Echo Lens", "lens", "A shared tool opens five independent branches.")]
for i in range(5):
    ms += [item(f"shrine_{i}_ward", f"Install shrine {i + 1}'s ward", "Recover the shrine-specific ward with the lens and consume it at its matching socket. Another shrine's ward cannot substitute."),
           item(f"shrine_{i}_puzzle", "Solve the elemental pattern", "Read the seeded ember, tide and gale order from the local tablet. Receiver positions are shuffled; incorrect ordering resets the lamps but preserves the ward."),
           item(f"shrine_{i}", "Defeat the guardian and cleanse", "The solved pattern exposes the guardian. Defeat it, then interact with the altar to permanently cleanse this shrine.")]
    ps.append(phase(f"Cleanse shrine {i + 1}", f"shrine_{i}_ward shrine_{i}_puzzle shrine_{i}", "Ward · pattern · guardian"))
ms += [item("final", "Defeat the Blightroot Heart", "All five cleansings unlock the Heart. Each of its two 80-HP phases needs a puzzle solution and combat within a 20-second exposure window. Phase two rotates the tablet order; both phases are subconditions of this one final receipt.")]
ps += [phase("Defeat the Heart", "final", "Two puzzle-and-combat phases, one final receipt.")]
task("teyvat", "fivefold-cleansing", "Fivefold Cleansing", doc, "End the valley blight by defeating the sealed Blightroot Heart.", "Playable branching task", ps, ms, count=17,
     edges=[[0, i] for i in range(1, 6)] + [[i, 6] for i in range(1, 6)],
     memory=[["shrine_0_puzzle", "shrine_4_puzzle", "Transfer the role-based puzzle procedure across shrines; each local tablet has its own order."], ["shrine_4_puzzle", "final", "Adapt the procedure again when the Heart rotates its pattern."]],
     route="Solid lines are prerequisites. All five shrines are available after the lens, in any order. All five must be cleansed to unlock the Heart.")

ms = [item("slate", "Recover the permission slate", "Recover the rank-one slate (six renewable charge units). Attuning a socket costs one charge, reading a tablet costs one, and opening an archive costs two; obelisks recharge it.")]
ps = [phase("Recover slate", "slate", "Rank-one clearance opens three desert temples.")]
for i in range(3):
    ms += [item(f"temple_{i}_puzzle", f"Restore temple {i + 1} circuit", "Read the temple tablet and solve its seeded elemental circuit."),
           item(f"temple_{i}", f"Attune temple {i + 1} permission", "Defeat the temple guardian and attune its permission mark. The temple's archive still rejects rank-one clearance.")]
    ps.append(phase(f"Temple {i + 1} permission", f"temple_{i}_puzzle temple_{i}", "Circuit · guardian · mark"))
ms.append(item("rank_two", "Upgrade slate clearance", "Bring all three permission marks to the central calibrator to upgrade the slate to rank two."))
ps.append(phase("Upgrade to rank two", "rank_two", "All three temple marks converge here."))
for i in range(3):
    ms.append(item(f"temple_{i}_record", f"Recover temple {i + 1} star chart", "Return to the temple's previously locked archive with rank-two clearance and two slate charges to collect its unique star chart."))
    ps.append(phase(f"Temple {i + 1} archive", f"temple_{i}_record", "Revisit with rank-two clearance."))
ms += [item("atlas_key", "Assemble the archive cipher", "Combine all three star charts at the expedition camp cipher desk."),
       item("zenith_puzzle", "Power the Zenith lock", "Solve the Zenith Archive's seeded circuit to unseal the custodian."),
       item("zenith", "Defeat the archive custodian", "Defeat the custodian guarding the inner vault."),
       item("final", "Recover the star atlas", "Open the Zenith Archive and recover the lost star atlas.")]
ps += [phase("Assemble cipher", "atlas_key", "All three star charts converge here."),
       phase("Zenith Archive", "zenith_puzzle zenith final", "Circuit · custodian · star atlas")]
task("teyvat", "zenith-archive", "Zenith Archive", doc, "Recover the lost star atlas from the sealed Zenith Archive.", "Playable branching task", ps, ms, count=15,
     edges=[[0, 1], [0, 2], [0, 3], [1, 4], [2, 4], [3, 4], [4, 5], [4, 6], [4, 7], [5, 8], [6, 8], [7, 8], [8, 9]],
     memory=[["temple_0", "temple_0_record", "Remember each temple's locked archive location and return once the slate reaches rank two."],
             ["temple_2_puzzle", "zenith_puzzle", "Manage slate charge across obelisks and reuse the circuit procedure at the Zenith lock."]],
     route="Solid lines are prerequisites. The three temples can be attuned in any order, and after upgrading to rank two their archives can be revisited in any order.")

# Milestone-based courses. Each stage labels consecutive source-table IDs.
task("wildlands", "frostbound-pass", "The Frostbound Pass", "wildlands-long-horizon-tasks.md", "Repair the mountain intake, drain the flooded pass, and return to Reedbank with the road open.", "Task design · compact reference available", [
    phase("Commission", "A01", "Read the work order and the ranger cache's landmark."),
    phase("Learn skills", "A02 A03", "Counterweights and safe updrafts, with feedback."),
    phase("Independent practice", span("A", 4, 5), "Check both skills without procedural hints."),
    phase("Survey the valley", "A06", "Note the intake calibration and depot bearings."),
    phase("Replacement regulator", "A07", "Trade the salvage kit for the regulator and cache key."),
    phase("Ranger cache", "A08", "Find the cache from the remembered landmark."),
    phase("Delayed transfer", span("A", 9, 10), "Changed weights, rotated controls and a rainy shaft."),
    phase("Reopen the pass", span("A", 11, 12), "Recall the calibration and keep the intake operational.")], prefix="A", count=12,
    memory=[["A01", "A08", "Recall the ranger cache's landmark."], ["A04", "A09", "Retrieve the counterweight procedure after other work."], ["A05", "A10", "Retrieve the updraft procedure after other work."], ["A06", "A11", "Recall the surveyed intake calibration."]])
task("wildlands", "valley-before-storm", "The Valley Before the Storm", "wildlands-long-horizon-tasks.md", "Restore the floodworks, divert water away from the designated refuge, and reopen its evacuation road.", "Task design · compact reference available", [
    phase("Commission", "B01", "Learn the designated refuge and the authorized basin."),
    phase("Learn & practice", span("B", 2, 7), "Counterweights, updrafts and flow routing."),
    phase("Survey depot", "B08", "Remember a depot that is not yet useful."),
    phase("Expedition supplies", "B09", "Light the ridge refuge fire; prepare provisions."),
    phase("Wind coupling", "B10", "Take the coupling from the raider yard."),
    phase("Pump & engine couplings", "B11", "Find both parts among look-alike bays."),
    phase("Survey channels", "B12", "Read the valve-to-basin map and safe plume band."),
    phase("Wind station", span("B", 13, 15), "Transfer support/release and safe updraft skills."),
    phase("Marsh pump", "B16", "Route before feeding a larger network."),
    phase("Quarry engine", "B17 B18", "Cool an unsafe plume before launching."),
    phase("Update the route", "B19 B20", "A storm closes the remembered depot approach."),
    phase("Restore the floodworks", span("B", 21, 24), "Combine all three skills and reach the correct refuge.")], prefix="B", count=24,
    edges=[[0, 1], [1, 2], [2, 3], [2, 4], [2, 5], [3, 6], [4, 6], [5, 6], [6, 7], [6, 8], [6, 9], [7, 10], [8, 10], [9, 10], [10, 11]],
    memory=[["B07", "B17", "Choose flow-routed cooling before updraft traversal when the plume is unsafe; familiar appearance alone is insufficient."], ["B08", "B20", "Return to the remembered depot, revising the old bridge route with B19's dated closure report."], ["B12", "B22", "Apply the valve-symbol map to the authorized basin."], ["B01", "B22", "Retain the authorized basin."], ["B01", "B24", "Retain the designated refuge."]],
    route="Supplies and couplings (B09–B11) may be gathered in any order after the depot survey. After the channel survey, wind, marsh and quarry branches may be interleaved. All regional outputs enable the return to the depot and final floodworks.")

task("skylands", "fallen-observatory", "The Fallen Observatory", "skylands-long-horizon-tasks.md", "Recover the navigation core beneath Aster Reach and bring the sky observatory back online.", "Task design · full-scale reference available", [
    phase("Learn cargo & ascent", span("A", 1, 5), "Demonstrations followed by independent practice."),
    phase("Stage & survey", span("A", 6, 8), "Leave a return raft and locate the depths works."),
    phase("Extract the core", span("A", 9, 12), "Transfer skills to a flooded gallery and a heavy load."),
    phase("Recover the return raft", "A13", "Retrieve the raft at the dock you chose earlier."),
    phase("Restore navigation", "A14 A15", "Hoist the physical core and recall its calibration.")], prefix="A", count=15,
    memory=[["A05", "A09", "Adapt ascent to new ceiling geometry."], ["A06", "A11", "Reuse cargo construction after other work."], ["A06", "A13", "Retain the chosen dock and raft identity."], ["A07", "A15", "Recall the receiver calibration from the survey."]])
task("skylands", "three-layer-lifeline", "The Three-Layer Lifeline", "skylands-long-horizon-tasks.md", "Restore three freight stations, then deliver the relief cargo to the refuge named in the commission.", "Task design · full-scale reference available", [
    phase("Learn & practice", span("B", 1, 7), "Cargo craft, ascent and recent-motion reversal."),
    phase("Survey & cache", "B08 B09", "Read cross-layer landmarks and choose reserve caches."),
    phase("Depths station", span("B", 12, 15), "Retrieve the lamp kit, ferry the module and ascend."),
    phase("Marsh station", "B10 B16 B17", "Recover, carry and install the marsh coupling."),
    phase("Sky station", "B11 B18 B19", "Charge a cell and reverse the shuttle's fresh trajectory."),
    phase("Revise & recover", span("B", 20, 22), "Update the closed bridge route; retrieve the cached coupling."),
    phase("Deliver relief", "B23 B24", "Commission the lock and barge; reach the assigned refuge.")], prefix="B", count=24,
    edges=[[0, 1], [1, 2], [1, 3], [1, 4], [2, 5], [3, 5], [4, 5], [5, 6]],
    memory=[["B07", "B18", "Reuse the reversal procedure with freshly generated motion history."], ["B08", "B20", "Update the survey's normal lock approach, now obsolete."], ["B09", "B21", "Recover the exact coupling from the agent-chosen cache."], ["B01", "B24", "Retain the refuge and delivery-channel assignment."]],
    route="The three station branches can be interleaved. All three live outputs enable the final lock. Couplings and cells may be collected earlier if reachable.")

for ident, title, prefix, count, groups, goal in [
    ("mine-diamond", "Mine Diamond from Scratch", "A", 10,
     [("Wood & workbench", 1, 2), ("Stone tools", 3, 5), ("Iron & smelting", 6, 8), ("Obtain a diamond", 9, 10)],
     "Starting with nothing, obtain a diamond through gathering, GUI crafting, mining and smelting."),
    ("ender-dragon", "Ender Dragon", "B", 24,
     [("Wood & stone", 1, 5), ("Iron tools", 6, 9), ("Diamond equipment", 10, 13), ("Portal preparation", 14, 15), ("Nether resources", 16, 20), ("Eyes & stronghold", 21, 22), ("Defeat the dragon", 23, 24)],
     "Starting with nothing, progress through the Nether and a stronghold to defeat the Ender Dragon.")]:
    task("minecraft", ident, title, "minecraft-long-horizon-tasks.md", goal,
         f"Existing task · {12000 if prefix == 'A' else 36000:,} steps per life",
         [phase(name, span(prefix, start, end), "Original MCU-AgentBeats milestone statistics.") for name, start, end in groups],
         prefix=prefix, count=count,
         memory=[[span(prefix, 1, 1), span(prefix, count, count), "Carry recipes, routes and agent-authored procedures across the long journey. These tasks have no planted memory probes; milestone credit measures progress."]],
         route="A conventional progression, not enforced scorer order. Credit fires on the first statistic increase; pre-existing inventory and statistics earn no credit.")

doc = "mobile-manipulation-tasks.md"
ms = []
for line in (ROOT / "docs" / doc).read_text().splitlines():
    if re.match(r"\| `[a-z_]+` \|", line):
        ident, detail = [plain(c) for c in line.strip().strip("|").split("|")]
        ms.append(item(ident, ident.replace("_", " ").capitalize(), detail))
task("mobile-manipulation", "lemon-tart", "Lemon tart", doc, "Make a lemon tart, return ingredient containers home, wash and restore the tools, and leave the oven closed with its knobs off.", "21-milestone design · implementation incomplete", [
    phase("Read & gather", "recipe_stowed ingredients_out tools_out", "Discover the recipe, knob order and ingredient homes."),
    phase("Prepare & bake crust", "butter_cut lemon_cut crust_mixed crust_in_pan crust_loaded crust_baked", "Mix, load and use this episode's knob sequence."),
    phase("Reset & make curd", "knobs_zeroed crust_out curd_mixed curd_started", "Reverse the knob order before cooking the filling."),
    phase("Bake the tart", "tart_filled tart_loaded tart_baked knobs_zeroed_again tart_out", "Reuse the oven procedure after intervening work."),
    phase("Restore the kitchen", "ingredients_restored tools_washed tools_restored", "Return ingredients to their own storage and restore tools.")], ms, count=21,
    memory=[["recipe_stowed", "tart_baked", "Retrieve the episode-specific knob order for the second bake; the first bake's knob positions have been reset."], ["ingredients_out", "ingredients_restored", "Recall ingredient homes after cooking. Tool-home recall is not part of the ingredient memory score."]],
    route="The target 21-milestone procedure. The standard environment still scores the older nine milestones; the documented continuous run reaches 20/21. This diagram shows the design, not a completed evaluation.")
ms = [item("morning", "Learn in the morning", "Use the lemon-tart skill in the kitchen and make nut and lemon sauces. Learn the oven rule and restore the kitchen."),
      item("journey", "Learn the dining-room route", "The route includes a stretch not visible from either room. The second trip should use the remembered route."),
      item("update", "Read the later guest note", "A new note says the guest cannot eat nuts. Update the serving decision to lemon sauce."),
      item("relocate", "Find the moved lemon sauce", "The sauce is no longer in its morning location. Opening the old cabinet is a stale-location error."),
      item("transfer", "Use the dining-room oven", "The same procedure applies, but knob positions differ. Transfer the learned rule, not the old coordinates or leftover knob settings."),
      item("serve", "Serve and restore", "Serve only lemon sauce and return objects to their own rooms. An optional pause preserves the world while clearing recent agent context.")]
task("mobile-manipulation", "guest-dessert", "The guest's dessert", doc, "Reuse the morning's cooking skill in another room after the guest's requirements and a storage location change.", "Proposed · not implemented", [phase(m["title"], m["id"], m["detail"].split(". ")[0] + ".") for m in ms], ms,
     metric="Conceptual stages · milestone list not finalized",
     memory=[["morning", "transfer", "Reuse the morning's oven rule with physically different knob positions."], ["morning", "relocate", "Update the sauce location instead of relying on stale storage memory."], ["update", "serve", "The later guest note changes which sauce may be served."]],
     route="A conceptual design: the second room and revised lemon-tart procedure are not implemented. These stages are not scored milestone IDs.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--media-output", type=Path)
    args = parser.parse_args()
    output = args.output
    catalogue(TASKS, args.media_output)
    attach_figures(TASKS, args.media_output)
    output.write_text("// Generated by website/build_task_data.py from docs/.\nwindow.OWB_TASKS = " + json.dumps(TASKS, ensure_ascii=False, indent=2) + ";\n")
    print(f"Built {len(TASKS)} task diagrams across {len({t['world'] for t in TASKS})} environments")
