import numpy as np

from owb.render.route_map import RouteMap


def _rows(points, milestones):
    rows = []
    for i in range(1, len(points)):
        events = [dict(type="milestone_complete", milestone=milestones[i])] if i in milestones else []
        rows.append(dict(step=i, milestone="M", title="t", position_before=points[i - 1],
                         position_after=points[i], events=events))
    return rows


def _route(points, milestones, layered=False):
    base = np.full((64, 64, 3), 90, np.uint8)
    layers = [("low", base, (1, 2, 3)), ("high", base, (4, 5, 6))] if layered else [("world", base, (1, 2, 3))]
    return RouteMap(layers, (64, 64), _rows(points, milestones), (lambda y: int(y > 20)) if layered else (lambda y: 0))


def test_route_points_milestones_and_layers():
    pts = [[10.0 + i, 5.0 if i < 6 else 30.0, 20.0] for i in range(12)]
    route = _route(pts, {3: "A01", 11: "A02"}, layered=True)
    assert [m.id for m in route.milestones] == ["A01", "A02"]
    assert route.milestones[0].layer == 0 and route.milestones[1].layer == 1
    assert route.layers_used() == [0, 1]
    assert route.step_index(0) == 0 and route.step_index(7) == 7
    x0, z0, x1, z1 = route.bounds
    assert 0 <= x0 < 10 and x1 > 21 and 0 <= z0 < 20 < z1 <= 64


def test_jumps_break_the_drawn_route():
    pts = [[5.0 + i, 0.0, 5.0] for i in range(5)] + [[50.0 + i, 0.0, 50.0] for i in range(5)]
    route = _route(pts, {9: "A01"})
    assert [len(run) for run in route._segments(0)] == [5, 5]


def test_drawing_is_deterministic_and_sized():
    pts = [[8.0 + i, 0.0, 8.0 + i / 2] for i in range(30)]
    route = _route(pts, {29: "A01"})
    a = np.asarray(route.panel(270, 190, 12))
    b = np.asarray(route.panel(270, 190, 12))
    assert a.shape == (190, 270, 3) and (a == b).all()
    still = route.poster("t", "s", "f")
    assert still.size[0] > 800
