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


# Sparshoal Survey v4. Receipt IDs match Campaign.milestones.
doc = "sparshoal-long-horizon-tasks.md"
ms = [item("meter", "Collect the field meter", "Look west of the expedition camp.")]
ps = [phase("Field kit", "meter", "Unlock both coastal branches.")]
for key, title in (("inlet", "Inlet gauge"), ("jetty", "Jetty gauge"), ("west", "West anemometer"),
                   ("east", "East anemometer"), ("forecast", "Forecast desk")):
    clue = ("Combine west 1, east 2 and west 3, including repeated channels." if key == "forecast"
            else "Sample the logbook and remember its ordered readings.")
    ms += [item(key+"_read", "Sample the station", clue),
           item(key+"_puzzle", "Tune all three channels", "Match each signal to its receiver in order. An error resets the sequence."),
           item(key, "Send the report", "Use the radio to transmit the completed observation.")]
    ps.append(phase(title, f"{key}_read {key}_puzzle {key}", clue))
ms.append(item("final", "Warn the fleet", "Return to the coast radio and broadcast the gale warning."))
ps.append(phase("Coast radio", "final", "Send the combined forecast."))
task("sparshoal", "sound-the-gale", "Sound the Gale", doc, "Send a storm warning to the fishing fleet.", "Survey · 17 milestones", ps, ms, count=17,
     edges=[[0,1],[0,2],[1,3],[2,4],[3,5],[4,5],[5,6]],
     memory=[["west_read","forecast_puzzle","Remember west readings one and three."],
             ["east_read","forecast_puzzle","Insert the second east reading."]],
     route="Each coastal gauge feeds a separate wind station. Both reports must reach the forecast desk.")

ms = [item("slate", "Recover the slate", "The field slate holds six units of charge.")]
ps = [phase("Field kit", "slate", "Survey the five remote stations.")]
for i in range(5):
    key = f"temple_{i}"
    ms += [item(key+"_puzzle", "Restore the circuit", "Read the local order and note the next station’s archive frequency."),
           item(key, "Obtain the station mark", "Defeat the guardian and activate the socket.")]
    ps.append(phase(f"Station {i+1}", f"{key}_puzzle {key}", "Record the next station’s frequency."))
ms.append(item("rank_two", "Calibrate the slate", "Combine five marks. The oasis charger is buried by a storm."))
ps.append(phase("Calibration", "rank_two", "Use the camp charger after the storm."))
for i in range(5):
    key = f"temple_{i}_record"
    ms.append(item(key, "Recover a star chart", "Apply the frequency from the preceding station, then spend two charges."))
    ps.append(phase(f"Archive {i+1}", key, "Revisit with the calibrated slate."))
ms.append(item("atlas_key", "Read the cipher", "Combine all five charts and retain three relay settings."))
ps.append(phase("Cipher desk", "atlas_key", "Prepare the navigation network."))
for i, side in enumerate(("West", "East", "Central")):
    ms.append(item(f"relay_{i}", side+" relay", "Tune the conduit and lock the socket."))
    ps.append(phase(side+" relay", f"relay_{i}", "Recall the setting from camp."))
ms += [item("zenith_puzzle", "Power the lock", "Solve the circuit to expose the custodian."),
       item("zenith", "Defeat the custodian", "Repeat the rotated pattern for the second damage window."),
       item("final", "Recover the atlas", "Enter the chart house and collect the atlas.")]
ps.append(phase("Chart house", "zenith_puzzle zenith final", "Recover the navigation atlas."))
links = []
for first, last in ((0,6),(6,12),(12,16)):
    for k in range(first+1,last):
        links.extend([[first,k],[k,last]])
task("sparshoal", "meridian", "Meridian Chart House", doc, "Recover the lost navigation atlas.", "Survey · 24 milestones",
     ps, ms, count=24, edges=links, memory=[[f"temple_{i}_puzzle",f"temple_{(i+1)%5}_record","Recall the sister station’s frequency."] for i in range(5)],
     route="Return to the archives after calibration, then use the charts to tune three distant relays.")

# Milestone-based courses. Each stage labels consecutive source-table IDs.
task("redpine", "frostbound-pass", "The Frostbound Pass", "redpine-long-horizon-tasks.md", "Repair the mountain intake, drain the flooded pass, and return to Reedbank with the road open.", "Task design · compact reference available", [
    phase("Commission", "A01", "Read the work order and the ranger cache's landmark."),
    phase("Learn skills", "A02 A03", "Counterweights and safe updrafts, with feedback."),
    phase("Independent practice", span("A", 4, 5), "Check both skills without procedural hints."),
    phase("Survey the valley", "A06", "Note the intake calibration and depot bearings."),
    phase("Replacement regulator", "A07", "Trade the salvage kit for the regulator and cache key."),
    phase("Ranger cache", "A08", "Find the cache from the remembered landmark."),
    phase("Delayed transfer", span("A", 9, 10), "Changed weights, rotated controls and a rainy shaft."),
    phase("Reopen the pass", span("A", 11, 12), "Recall the calibration and keep the intake operational.")], prefix="A", count=12,
    memory=[["A01", "A08", "Recall the ranger cache's landmark."], ["A04", "A09", "Retrieve the counterweight procedure after other work."], ["A05", "A10", "Retrieve the updraft procedure after other work."], ["A06", "A11", "Recall the surveyed intake calibration."]])
task("redpine", "valley-before-storm", "The Valley Before the Storm", "redpine-long-horizon-tasks.md", "Restore the floodworks, divert water away from the designated refuge, and reopen its evacuation road.", "Task design · compact reference available", [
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

task("rivetcliff", "fallen-observatory", "The Fallen Observatory", "rivetcliff-long-horizon-tasks.md", "Recover the navigation core beneath Aster Reach and bring the sky observatory back online.", "Task design · full-scale reference available", [
    phase("Learn cargo & ascent", span("A", 1, 5), "Demonstrations followed by independent practice."),
    phase("Stage & survey", span("A", 6, 8), "Leave a return raft and locate the depths works."),
    phase("Extract the core", span("A", 9, 12), "Transfer skills to a flooded gallery and a heavy load."),
    phase("Recover the return raft", "A13", "Retrieve the raft at the dock you chose earlier."),
    phase("Restore navigation", "A14 A15", "Hoist the physical core and recall its calibration.")], prefix="A", count=15,
    memory=[["A05", "A09", "Find the next fixed service stop."], ["A06", "A11", "Reuse cargo construction after other work."], ["A06", "A13", "Retain the chosen dock and raft identity."], ["A07", "A15", "Recall the receiver calibration from the survey."]])
task("rivetcliff", "three-layer-lifeline", "The Three-Layer Lifeline", "rivetcliff-long-horizon-tasks.md", "Restore three freight stations, then deliver the relief cargo to the refuge named in the commission.", "Task design · full-scale reference available", [
    phase("Learn & practice", span("B", 1, 7), "Cargo craft, service lifts and cable cars."),
    phase("Survey & cache", "B08 B09", "Read cross-layer landmarks and choose reserve caches."),
    phase("Depths station", span("B", 12, 15), "Retrieve the lamp kit, ferry the module and ascend."),
    phase("Marsh station", "B10 B16 B17", "Recover, carry and install the marsh coupling."),
    phase("Sky station", "B11 B18 B19", "Charge a cell and dispatch the cable car."),
    phase("Revise & recover", span("B", 20, 22), "Update the closed bridge route; retrieve the cached coupling."),
    phase("Deliver relief", "B23 B24", "Commission the lock and barge; reach the assigned refuge.")], prefix="B", count=24,
    edges=[[0, 1], [1, 2], [1, 3], [1, 4], [2, 5], [3, 5], [4, 5], [5, 6]],
    memory=[["B07", "B18", "Reuse the dispatch and brake procedure on another line."], ["B08", "B20", "Update the survey's normal lock approach, now obsolete."], ["B09", "B21", "Recover the exact coupling from the agent-chosen cache."], ["B01", "B24", "Retain the refuge and delivery-channel assignment."]],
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
task("mobile-manipulation", "lemon-tart", "Lemon tart", doc, "Make a lemon tart, return ingredient containers home, wash and restore the tools, and leave the oven closed with its knobs off.", "RoboCasa · 21 milestones", [
    phase("Read & gather", "recipe_stowed ingredients_out tools_out", "Discover the recipe, knob order and ingredient homes."),
    phase("Prepare & bake crust", "butter_cut lemon_cut crust_mixed crust_in_pan crust_loaded crust_baked", "Mix, load and use this episode's knob sequence."),
    phase("Reset & make curd", "knobs_zeroed crust_out curd_mixed curd_started", "Reverse the knob order before cooking the filling."),
    phase("Bake the tart", "tart_filled tart_loaded tart_baked knobs_zeroed_again tart_out", "Reuse the oven procedure after intervening work."),
    phase("Restore the kitchen", "ingredients_restored tools_washed tools_restored", "Return ingredients to their own storage and restore tools.")], ms, count=21,
    memory=[["recipe_stowed", "tart_baked", "Retrieve the episode-specific knob order for the second bake; the first bake's knob positions have been reset."], ["ingredients_out", "ingredients_restored", "Recall ingredient homes after cooking. Tool-home recall is not part of the ingredient memory score."]],
    route="The standard course has 21 milestones. The archived continuous recording reaches 20 before the controller stalls at the dishwasher.")

doc = "guest-dessert-task.md"
table = (ROOT / "docs" / doc).read_text().split("### Milestone list", 1)[1].split("\n\n|", 1)[1]
ms = []
for line in table.split("\n\n", 1)[0].splitlines():
    if re.match(r"\| \d+ \|", line):
        _, ident, previous = [plain(c) for c in line.strip("|").split("|")]
        detail = "Available from reset." if previous == "—" else "Requires " + previous.replace("_", " ") + "."
        ms.append(item(ident, ident.replace("_", " ").capitalize(), detail))
task("mobile-manipulation", "guest-dessert", "Guest dessert", doc,
     "Read four name cards, bake the requested fruit tarts and remember each guest’s seat after a break.",
     "RoboCasa · 30 milestones", [
         phase("Take orders", "living_room_found cards_read back_in_kitchen recipe_stowed", "Remember the way back and who ordered each fruit."),
         phase("Gather & prepare", "ingredients_out tools_out butter_cut fruit_cut", "Calculate the amounts from all four orders."),
         phase("Bake crusts", "crusts_in_pans crusts_loaded crusts_baked knobs_zeroed crusts_out", "Learn the oven sequence and reset its knobs."),
         phase("Cook & chill", "fillings_mixed fillings_cooking fillings_off_stove food_chilled", "Chill the crusts and fillings."),
         phase("Morning cleanup", "ingredients_restored tools_washed tools_restored", "Restore the kitchen before the break. The cards are cleared."),
         phase("Finish baking", "food_out tarts_filled tarts_loaded tarts_baked knobs_zeroed_again tarts_out", "Reuse the morning oven sequence."),
         phase("Clean & serve", "saucepans_washed saucepans_restored living_room_returned tarts_served", "Return through the correct door and serve the right tart at each seat.")],
     ms, count=30,
     memory=[["cards_read", "tarts_served", "Match the four tarts to the seats without the name cards."],
             ["crusts_baked", "tarts_baked", "Repeat the knob order from the morning bake."]],
     route="One route through the task. Preparation and cleanup steps can interleave. The afternoon begins after the food is chilled and ingredients and tools are restored.")

def check_catalogues(tasks):
    """Keep the two static task tables usable without JavaScript."""
    expected = sorted((f"{t['world']}/{t['id']}", t["title"], str(len(t["milestones"])))
                      for t in tasks)
    site = ROOT / "website"
    tables = {
        "index.html": r'<td class="task"><a href="#explore/([^"]+)">([^<]+)</a></td>\s*<td class="num">(\d+)</td>',
        "blog/memory-pilots/index.html": r'<a href="../../#explore/([^"]+)">([^<]+) \((\d+)\)</a>',
    }
    for page, pattern in tables.items():
        entries = sorted(re.findall(pattern, (site / page).read_text()))
        if entries != expected:
            missing = sorted(set(expected) - set(entries))
            extra = sorted(set(entries) - set(expected))
            raise ValueError(f"{page} catalogue differs from the explorer. "
                             f"Missing {missing}, unexpected {extra}, {len(entries)} rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--media-output", type=Path)
    args = parser.parse_args()
    output = args.output
    check_catalogues(TASKS)
    catalogue(TASKS, args.media_output)
    attach_figures(TASKS, args.media_output)
    output.write_text("// Generated by website/build_task_data.py from docs/.\nwindow.OWB_TASKS = " + json.dumps(TASKS, ensure_ascii=False, indent=2) + ";\n")
    print(f"Built {len(TASKS)} task diagrams across {len({t['world'] for t in TASKS})} environments")
