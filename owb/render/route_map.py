"""Route maps for the voxel worlds (Redpine, Rivetcliff), in the style of the
Sparshoal route-preview map.

The base is a north-up top-down map painted from the world's voxels by
owb.sim.world_map.voxel_surface: block colour, hillshade and height tint. It is
a diagnostic drawing, not a Cycles render. The reference route is drawn over
it: the whole route faint, the part already travelled in gold, numbered
milestone markers, and the agent. Positions come from a replay-verified trace;
building a map reads the reset world and never steps it or reads its RNG.

Layered worlds (Rivetcliff) get one map per layer, and each part of the route is
drawn on the layer the agent was in, using the environment's own layer rule.
Conventions follow the in-game map: +x (east) right, +z (south) down.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROUTE = (255, 255, 255)
TRAVELLED = (255, 196, 64)
AGENT = (255, 80, 60)
DONE = (120, 200, 140)
INK = (232, 238, 240)
MUTED = (150, 166, 170)
PANEL = (14, 22, 27)
JUMP = 24.0        # metres in one action: a respawn or teleport, not walked
SUPERSAMPLE = 2


def _font(size, bold=False):
    from PIL import ImageFont
    import matplotlib
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


@dataclass
class Milestone:
    id: str
    title: str
    index: int       # route point at which it completed
    xz: tuple
    layer: int


class RouteMap:
    """A stable map of one reference trace.

    ``layers`` is ``[(name, base_rgb (size_x, size_z, 3) uint8, colour)]``;
    ``layer_of(y)`` gives a point's layer. ``rows`` are the trace rows with
    ``position_before`` / ``position_after`` / ``events`` / ``milestone``.
    Route point ``i`` is the position after action ``i`` (point 0 is the start).
    """

    def __init__(self, layers, world_size, rows, layer_of=lambda y: 0, *, margin=0.10, min_extent=48.0):
        self.layers = layers
        self.world_size = tuple(float(v) for v in world_size)
        pts = [rows[0]["position_before"]] + [r["position_after"] for r in rows]
        self.points = np.asarray(pts, np.float64)
        self.layer = np.array([layer_of(p[1]) for p in self.points], np.int64)
        self.steps = [0] + [r["step"] for r in rows]
        self.milestones = []
        for i, row in enumerate(rows, start=1):
            for e in row["events"]:
                if e["type"] == "milestone_complete":
                    mid = e.get("milestone", row["milestone"])
                    title = e.get("title") or (row["title"] if mid == row["milestone"] else mid)
                    self.milestones.append(Milestone(mid, title, i,
                                                     (self.points[i, 0], self.points[i, 2]), int(self.layer[i])))
        self.bounds = self._frame(margin, min_extent)

    def _frame(self, margin, min_extent):
        """The route's bounding box with a margin, the same for every layer and frame."""
        xz = self.points[:, [0, 2]]
        lo, hi = xz.min(0), xz.max(0)
        centre, half = (lo + hi) / 2, np.maximum((hi - lo) / 2 * (1 + 2 * margin), min_extent / 2)
        size = np.array(self.world_size)
        half = np.minimum(half, size / 2)
        centre = np.clip(centre, half, size - half)
        return (*(centre - half), *(centre + half))

    def step_index(self, step):
        """Route point index after action ``step``."""
        return int(np.searchsorted(self.steps, step, side="right") - 1)

    def layers_used(self):
        return sorted(set(self.layer.tolist()))

    # ------------------------------------------------------------------ drawing
    def _fit(self, width, height):
        x0, z0, x1, z1 = self.bounds
        scale = min(width / (x1 - x0), height / (z1 - z0))
        w, h = int(round((x1 - x0) * scale)), int(round((z1 - z0) * scale))
        return scale, w, h

    def _segments(self, layer, upto=None):
        """Runs of consecutive route points on ``layer``, broken at jumps."""
        end = len(self.points) if upto is None else upto + 1
        xz, on = self.points[:end, [0, 2]], self.layer[:end] == layer
        step = np.r_[0.0, np.linalg.norm(np.diff(xz, axis=0), axis=1)]
        runs, cur = [], []
        for i in range(end):
            if not on[i] or step[i] > JUMP:
                if len(cur) > 1:
                    runs.append(xz[cur])
                cur = [i] if on[i] else []
            else:
                cur.append(i)
        if len(cur) > 1:
            runs.append(xz[cur])
        return runs

    def draw(self, width, height, *, layer=0, upto=None, agent=True, labels=True):
        """An RGB PIL image of one layer, fitted inside ``width`` x ``height``.

        ``upto`` is the route point reached so far (None: the whole trip, as a
        still). The full route is faint; the travelled part is gold.
        """
        from PIL import Image, ImageDraw
        scale, w, h = self._fit(width, height)
        s = SUPERSAMPLE
        x0, z0, x1, z1 = self.bounds
        base = self.layers[layer][1]
        crop = base[int(np.floor(x0)):int(np.ceil(x1)), int(np.floor(z0)):int(np.ceil(z1))]
        image = Image.fromarray(np.ascontiguousarray(crop.transpose(1, 0, 2)))
        image = image.resize((w * s, h * s), Image.Resampling.NEAREST if scale >= 2 else Image.Resampling.LANCZOS)
        # Dim the map a touch so the route reads first.
        image = Image.blend(image, Image.new("RGB", image.size, PANEL), 0.18).convert("RGBA")
        k = scale * s

        def px(q):
            return ((q[0] - np.floor(x0)) * k, (q[1] - np.floor(z0)) * k)

        reached = len(self.points) - 1 if upto is None else int(upto)
        layer_now = int(self.layer[reached])
        over = Image.new("RGBA", image.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        lw = max(1, round(1.2 * s))
        for run in self._segments(layer):
            d.line([px(q) for q in run[::2]] + [px(run[-1])], fill=ROUTE + (150,), width=lw, joint="curve")
        image = Image.alpha_composite(image, over)
        over = Image.new("RGBA", image.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        if upto is not None:
            for run in self._segments(layer, reached):
                d.line([px(q) for q in run[::2]] + [px(run[-1])], fill=TRAVELLED + (255,), width=3 * s, joint="curve")
        else:
            for run in self._segments(layer):
                d.line([px(q) for q in run[::2]] + [px(run[-1])], fill=TRAVELLED + (235,), width=round(2.5 * s),
                       joint="curve")
        # Start marker.
        if self.layer[0] == layer:
            u, v = px(self.points[0, [0, 2]])
            r = 6 * s
            d.rectangle((u - r, v - r, u + r, v + r), fill=(250, 250, 250, 255), outline=(20, 20, 20, 255), width=s)
        # Milestones: numbered, filled once done.
        small = width < 400                     # a video side panel, not a still
        font = _font(int((7 if small else 9) * s), True)
        r = (6 if small else 8) * s
        for n, m in enumerate(self.milestones, start=1):
            if m.layer != layer:
                continue
            u, v = px(m.xz)
            done = m.index <= reached
            d.ellipse((u - r, v - r, u + r, v + r), fill=(DONE if done else (30, 40, 46)) + (255,),
                      outline=(250, 250, 250, 255), width=s)
            if labels:
                d.text((u, v + 0.5 * s), str(n), font=font, anchor="mm",
                       fill=(18, 28, 22, 255) if done else (235, 240, 240, 255))
        if agent and upto is not None and layer_now == layer:
            u, v = px(self.points[reached, [0, 2]])
            r = (6 if small else 7) * s
            d.ellipse((u - r, v - r, u + r, v + r), fill=AGENT + (255,), outline=(255, 255, 255, 255), width=2 * s)
        image = Image.alpha_composite(image, over).convert("RGB")
        return image.resize((w, h), Image.Resampling.LANCZOS)

    def panel(self, width, height, step, *, title="Route map"):
        """A video side panel: the agent's current layer, the travelled route and a caption."""
        from PIL import Image, ImageDraw
        upto = self.step_index(step)
        layer = int(self.layer[upto])
        caption_h = 22
        art = self.draw(width, height - caption_h, layer=layer, upto=upto)
        image = Image.new("RGB", (width, height), PANEL)
        image.paste(art, ((width - art.width) // 2, 0))
        d = ImageDraw.Draw(image)
        name = f"{title} · {self.layers[layer][0]}" if len(self.layers) > 1 else title
        d.text((2, art.height + 4), name, font=_font(13), fill=MUTED)
        return image

    def poster(self, title, subtitle, footer, *, map_size=820):
        """A still of the whole route: one map per layer used, and a milestone key."""
        from PIL import Image, ImageDraw
        used = self.layers_used()
        maps = [self.draw(map_size if len(used) == 1 else map_size * 3 // 4,
                          map_size if len(used) == 1 else map_size * 3 // 4, layer=i) for i in used]
        gap, pad, key_w = 24, 36, 470
        maps_w = sum(m.width for m in maps) + gap * (len(maps) - 1)
        rows_h = 26 * len(self.milestones)
        top = 112
        width = pad * 2 + maps_w + gap + key_w
        height = top + max(max(m.height for m in maps) + 30, rows_h + 60) + 64
        image = Image.new("RGB", (width, height), PANEL)
        d = ImageDraw.Draw(image)
        d.text((pad, 26), title, font=_font(30, True), fill=INK)
        d.text((pad, 68), subtitle, font=_font(17), fill=MUTED)
        x = pad
        for i, m in zip(used, maps):
            image.paste(m, (x, top))
            if len(used) > 1:
                d.text((x, top + m.height + 6), self.layers[i][0].upper(), font=_font(15, True),
                       fill=self.layers[i][2])
            x += m.width + gap
        kx = pad + maps_w + gap + 12
        d.text((kx, top - 4), "MILESTONES", font=_font(15, True), fill=MUTED)
        y = top + 26
        names = [self.layers[i][0] for i in range(len(self.layers))]
        for n, m in enumerate(self.milestones, start=1):
            d.ellipse((kx, y + 1, kx + 18, y + 19), fill=DONE)
            d.text((kx + 9, y + 10), str(n), font=_font(10, True), anchor="mm", fill=(18, 28, 22))
            label = f"{m.id}  {m.title}"
            if len(label) > 44:
                label = label[:43] + "…"
            d.text((kx + 28, y), label, font=_font(15), fill=INK)
            if len(self.layers) > 1:
                d.text((kx + key_w - 20, y), names[m.layer], font=_font(13), fill=MUTED, anchor="ra")
            y += 26
        ly = height - 54
        d.rectangle((pad, ly + 5, pad + 12, ly + 17), fill=(250, 250, 250), outline=(20, 20, 20))
        d.text((pad + 20, ly), "start", font=_font(14), fill=MUTED)
        d.line((pad + 80, ly + 11, pad + 112, ly + 11), fill=TRAVELLED, width=3)
        d.text((pad + 120, ly), "reference route", font=_font(14), fill=MUTED)
        d.text((pad, ly + 24), footer, font=_font(13), fill=MUTED)
        return image


def voxel_layers(env):
    """``(layers, layer_of)`` for a reset Redpine-family env, from its own map layers."""
    from owb.sim.world_map import voxel_surface
    spec = env._map_layers()
    layers = [(name, voxel_surface(env.world, lo, hi), tuple(colour)) for name, lo, hi, colour in spec]
    if len(spec) == 1:
        return layers, lambda y: 0
    _, surface, sky = env.world.meta["layer_heights"]     # the rule of RivetcliffEnv._layer
    return layers, lambda y: 2 if y >= sky - 4 else (1 if y >= surface - 2 else 0)
