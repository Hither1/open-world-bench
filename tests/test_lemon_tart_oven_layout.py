"""The scripted controller's oven stances and counter spots follow the layout.

No simulation: the fixtures are stand-ins with the poses that seeds 1, 31 and
39 of the lemon tart sample (layout 1, style 1).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from owb.scripts.lemon_tart_full import FullChef


class ToasterOven(SimpleNamespace):
    pass


class CoffeeMachine(SimpleNamespace):
    pass


class Toaster(SimpleNamespace):
    pass


class Accessory(SimpleNamespace):
    pass


class Sink(SimpleNamespace):
    pass


class Stove(SimpleNamespace):
    pass


# (oven x, oven y), (coffee machine x, y), (toaster x, y), (paper towel x, y), whisk size
LAYOUTS = {
    1: ((2.4400675044, -0.25135606), (0.434, -0.225), (4.085, -0.264), (1.975, -0.123), (0.06, 0.273, 0.06)),
    31: ((1.9897023300, -0.26764289), (0.612, -0.326), (3.851, -0.179), (2.515, -0.137), (0.078, 0.183, 0.082)),
    39: ((2.1377042097, -0.23945707), (0.611, -0.271), (3.866, -0.211), (2.546, -0.112), (0.049, 0.219, 0.049)),
}
SIZES = {"flour": (0.06, 0.06, 0.09), "sugar": (0.052, 0.052, 0.075), "egg": (0.054, 0.054, 0.065),
         "bowl": (0.18, 0.18, 0.09), "tart_pan": (0.144, 0.144, 0.024), "knife": (0.022, 0.23, 0.028),
         "butter": (0.027, 0.132, 0.03), "lemon": (0.07, 0.07, 0.07)}


def chef_for(seed):
    oven, coffee, toaster, towel, whisk = LAYOUTS[seed]
    stove = Stove(pos=np.array([3.132, -0.359, 0.63]), size=np.array([0.765, 0.66, 0.859]))
    fixtures = {
        "toaster_oven_main_group": ToasterOven(pos=np.array([oven[0], oven[1], 1.106]), size=np.array([0.4345, 0.38, 0.366])),
        "coffee_machine_main_group": CoffeeMachine(pos=np.array([coffee[0], coffee[1], 1.103]), size=np.array([0.27, 0.384, 0.36])),
        "toaster_main_group": Toaster(pos=np.array([toaster[0], toaster[1], 1.018]), size=np.array([0.168, 0.271, 0.19])),
        "paper_towel_main_group": Accessory(pos=np.array([towel[0], towel[1], 1.088]), size=np.array([0.18, 0.18, 0.33])),
        "knife_block_main_group": Accessory(pos=np.array([0.0, 0.0, -5.0]), size=np.array([0.12, 0.286, 0.326])),
        "sink_main_group": Sink(pos=np.array([1.25, -0.3, 0.943]), size=np.array([0.924, 0.53, 0.286])),
        "stove_main_group": stove,
    }
    objects = {n: SimpleNamespace(size=np.array(s)) for n, s in SIZES.items()}
    objects["whisk"] = SimpleNamespace(size=np.array(whisk))
    env = SimpleNamespace(fixtures=fixtures, objects=objects, stove=stove, toaster_oven=fixtures["toaster_oven_main_group"])
    chef = FullChef.__new__(FullChef)
    chef.env = env
    return chef


def test_seed1_stances_and_spots_unchanged():
    chef = chef_for(1)
    assert chef.oven_shift() == 0.0
    assert chef.OVEN_X == 2.44
    assert chef.TRAY_STANCE == (2.50, -1.13)
    assert chef.KNOB_STANCE == (2.47, -1.0)
    assert chef.PAN_ON_TRAY_X == 2.385
    assert chef.DISH_X == 2.385
    assert chef.counter_spots_clear_of_appliances() == {}


@pytest.mark.parametrize("seed", [31, 39])
def test_moved_oven(seed):
    chef = chef_for(seed)
    ox = chef.env.toaster_oven.pos[0]
    assert abs(chef.OVEN_X - (ox - 0.0000675)) < 2e-4
    assert abs(chef.TRAY_STANCE[0] - (chef.OVEN_X + 0.06)) < 1e-9
    spots = dict(chef.FLOW_SPOTS, **chef.counter_spots_clear_of_appliances())
    boxes = chef.appliance_footprints()
    for name, xy in spots.items():
        for fixture, box in boxes.items():
            assert not chef.hits(xy, chef.item_half(name), box), (name, xy, fixture)
    row = sorted(spots[n][0] for n in chef.ROW)
    assert all(b - a >= chef.ROW_PITCH - 1e-9 for a, b in zip(row, row[1:]))
    assert row[0] >= chef.ROW_STRETCH_LEFT and row[-1] <= 3.132 - 0.3825 - 0.07 + 1e-9
    # the whisk does not end up in the sink
    sink = (1.25 - 0.462, 1.25 + 0.462)
    wx, hx = spots["whisk"][0], chef.item_half("whisk")[0]
    assert wx + hx <= sink[0] or wx - hx >= sink[1]
