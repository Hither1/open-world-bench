"""Run from outside the checkout with only an installed OWB wheel on sys.path."""
from importlib import resources
import xml.etree.ElementTree as ET

import owb
from owb.bench.evaluation import load_suite
from owb.bench.tasks import get_task


root = resources.files("owb")
for name in ("butter_halves", "egg_cup_open", "flour_bag_open", "knife",
             "lemon_halves", "sugar_bag_open", "tart_pan"):
    asset = root.joinpath(f"assets/lemon_tart/{name}.xml")
    ET.fromstring(asset.read_text())
for name in ("smoke-v1", "core-v1"):
    suite = load_suite(name)
    for entry in suite["tasks"]:
        get_task(entry["task"])
assert len(owb.task_specs()) == 12
print("Installed package resources and task registry OK:", owb.__file__)
