"""Check an installed OWB wheel from outside the source checkout."""
from importlib import resources
import xml.etree.ElementTree as ET

import owb
from owb.bench.evaluation import load_suite
from owb.bench.tasks import get_task


assets = resources.files("owb").joinpath("assets")
kitchens = {
    "lemon_tart": ("lemon", ["butter_halves", "knife", "lemon_halves", "recipe_card", "tart_pan"]),
    "guest_dessert": ("strawberry", ["butter_halves_small", "name_card", "tart_pan_mini"]),
}
for kitchen, (fruit, models) in kitchens.items():
    folder = assets.joinpath(kitchen)
    for model in ["egg_cup_open", "flour_bag_open", "sugar_bag_open", *models]:
        ET.fromstring(folder.joinpath(f"{model}.xml").read_text())
    for half in ("a", "b"):
        for suffix in ("", "_col"):
            assert folder.joinpath(f"{fruit}_half_{half}{suffix}.obj").is_file()
for room in ("bedroom", "living_room", "storeroom"):
    assert assets.joinpath("guest_dessert", f"plaque_{room}.png").is_file()

covered = set()
for name in ("smoke-v1", "core-v1", "memory-v1"):
    suite = load_suite(name)
    for entry in suite["tasks"]:
        spec = get_task(entry["task"])
        assert spec.id == entry["task"] == spec.public_id
        covered.add(spec.id)
assert covered == {spec.id for spec in owb.task_specs()}
print("Installed package resources and task registry OK:", owb.__file__)
