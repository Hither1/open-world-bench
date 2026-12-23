"""Two graduated field gauges for the patrol and freight crews."""
import numpy as np


def draw_hud(rgb, agent, *, freight=False):
    height, width = rgb.shape[:2]
    scale = max(1, min(width // 200, height // 100))
    x, y = 6 * scale, 6 * scale
    span = min(60 * scale, width - 2*x)
    if span < 10 or height < y + 14*scale:
        return
    frame = rgb[y:y+14*scale, x:x+span]
    frame[:] = (26, 32, 47) if freight else (24, 49, 43)
    gauges = ((agent.health, agent.max_health, (255, 139, 69)),
              (agent.stamina, agent.stamina_cap, (110, 206, 255) if freight else (245, 222, 160)))
    for i, (value, maximum, color) in enumerate(gauges):
        top = (2 + 6*i)*scale
        bar = frame[top:top+4*scale, 2*scale:-2*scale]
        bar[:] = (76, 83, 86)
        fill = round(bar.shape[1]*np.clip(value/max(maximum, 1e-6), 0, 1))
        bar[:, :fill] = color
        for tick in range(1, 5):
            k = tick*bar.shape[1]//5
            bar[:2*scale, k:k+scale] = frame[0, 0]
